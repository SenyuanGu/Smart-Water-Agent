"""
skill_layer/skills/diagnose.py

Root cause analysis of SCADA anomalies + next-step routing.

Design (rules → LLM hybrid, mirroring OptimiseSkill):
  - Program: detect anomaly windows + enumerate candidate causes from
             plant_config.diagnose (sensor faults, violation flags, checklists).
             Each anomaly type also has a DEFAULT next-action mapped from the
             operator troubleshooting heuristic (high NH4 → aeration tuning,
             settling problem → RAS tuning, nitrifier issue → SRT tuning, etc.).
  - LLM:     rank candidates by likelihood, refine the next-action choice
             within a constrained set, optionally add one extra hypothesis if
             it cites concrete data evidence.

The Recommendation.action is constrained to _ALLOWED_NEXT_ACTIONS so the
Planner can route deterministically (tune_aeration → optimise(dimensions=
['aeration']); verify_sensor → escalate to operator; etc.).

Input contract: a data_ref pointing to a DataFrame already in data_manager
(typically produced by load_data → anomaly_clean upstream). The skill does
not load files itself; the agent should sequence load_data first.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from skill_layer.base import Recommendation, Skill, SkillResult

logger = logging.getLogger(__name__)

# Permit-limit keys follow the convention `<canonical_column>_mgL`.
# The canonical column itself is defined in ww_model_config*.xlsx -> Sensors
# (see skill_layer.model_registry.ModelBundle.measurement_column_mapping).
# We derive the column name by stripping the unit suffix, no per-skill
# hardcoded candidate list.
_PERMIT_KEY_SUFFIX = "_mgL"

# Constrained set of next actions Diagnose may recommend. Each maps to a
# concrete downstream call the Planner can make.
#
# tune_aeration           -> optimise(dimensions=['aeration'])  or
# realtime_aeration_control directly
# tune_ras                -> optimise(dimensions=['ras'])  or set_ras_control
# tune_srt                -> optimise(dimensions=['srt'])  or set_srt_control
# tune_full               -> optimise()  (let it pick dimensions from baseline)
# verify_sensor           -> operator action; agent should escalate / not auto-fix
# investigate_data_quality-> re-run anomaly_clean; check load_data source
# escalate                -> human in the loop (compliance breach, safety risk)
# monitor                 -> no immediate change; keep watching the signal
_ALLOWED_NEXT_ACTIONS = {
    "tune_aeration",
    "tune_ras",
    "tune_srt",
    "tune_full",
    "verify_sensor",
    "investigate_data_quality",
    "escalate",
    "monitor",
}

# Default next-action per anomaly type - encodes the operator troubleshooting
# heuristic from the Planner prompt (#17): high NH4 -> aeration, high COD ->
# RAS/settling, etc. LLM may override but must stay within _ALLOWED_NEXT_ACTIONS.
_DEFAULT_NEXT_ACTION: Dict[str, str] = {
    "high_NH4":      "tune_aeration",
    "high_TN":       "tune_full",   # TN is multi-causal - let optimise decide
    "high_COD":      "tune_ras",    # COD elevation often = solids carryover
    "high_TSS":      "tune_ras",
    "stuck_sensor":  "verify_sensor",
    "missing_data":  "investigate_data_quality",
}


class DiagnoseSkill(Skill):
    name = "diagnose"
    description = (
        "Detect SCADA anomalies, rank root causes, and recommend a constrained next action "
        "(tune_aeration / tune_ras / tune_srt / tune_full / verify_sensor / investigate_data_quality / "
        "escalate / monitor). Call when effluent violates limits, sensors look faulty, or operators "
        "report symptoms (SVI, sludge loss, NH4 excursion, N2O spike)."
    )

    def run(self, data_ref: Optional[str] = None,
            focus: Optional[str] = None,
            input_data_ref: Optional[str] = None,
            **kwargs: Any) -> SkillResult:
        # Tolerate the Planner's arg-key improvisation: it variously passes
        # 'input_data_ref', 'scada_data_ref', etc. instead of 'data_ref'.
        data_ref = data_ref or input_data_ref
        if not data_ref:
            for k, v in kwargs.items():
                if isinstance(v, str) and v.startswith("df_") and (
                        "data_ref" in k.lower() or k.lower().endswith("_ref")):
                    data_ref = v
                    break
        df = self._load_df(data_ref)
        if df is None:
            return SkillResult(
                summary="Diagnose requires a data_ref from load_data/anomaly_clean upstream.",
                warnings=[f"data_ref='{data_ref}' not found in data_manager"],
                confidence=0.0,
            )

        anomalies = self._detect_anomalies(df, focus)
        if not anomalies:
            return SkillResult(
                summary="No anomalies detected in the supplied window.",
                findings=[f"Inspected {len(df)} samples across {len(df.columns)} channels."],
                confidence=0.9,
            )

        candidates = self._enumerate_candidates(anomalies)
        ranking = self._rank_with_llm(anomalies, candidates, df)
        return self._build_result(anomalies, candidates, ranking, df)

    # prompt block injected into Planner system prompt

    def prompt_section(self) -> str:
        plant_cfg = self.plant_config
        diag      = (plant_cfg.diagnose or {}) if plant_cfg else {}

        lines = ["", "=" * 60,
                 "SKILL: diagnose  (Root cause analysis + next-step routing)",
                 "=" * 60,
                 f"When to invoke: {self.description}",
                 "",
                 "What this skill DOES:",
                 "  1. Detects permit-limit violations, stuck sensors, and missing-data gaps",
                 "     in the supplied DataFrame.",
                 "  2. Matches each anomaly to candidate root causes from plant_config",
                 "     (effluent_violation_flags, sensor_fault_patterns, debug_checklist).",
                 "  3. Picks a DEFAULT next-action per anomaly type (operator heuristic;",
                 "     e.g. high NH4 → tune_aeration). LLM may refine within the allowed set.",
                 "  4. Returns ranked causes with one constrained next_action each. The",
                 "     Planner uses next_action to route to the right downstream skill/tool.",
                 "",
                 "Symptom → action heuristic (operator playbook, encoded as rule defaults):",
                 "  • Effluent NH4 high       → tune_aeration   (DO often too low)",
                 "  • Effluent TN high        → tune_full       (multi-causal; dimension left open)",
                 "  • Effluent COD/TSS high   → tune_ras        (solids carryover signal)",
                 "  • Sensor reading frozen   → verify_sensor   (operator action; not auto-fix)",
                 "  • >10% missing data       → investigate_data_quality (re-run cleaning step)",
                 "  • Long-term nitrification → tune_srt        (LLM may override default)",
                 "",
                 "Args:",
                 "  data_ref  str  required; from load_data → anomaly_clean upstream.",
                 "                  Diagnose does NOT load files itself.",
                 "  focus     str  optional substring filter; keeps only anomalies whose",
                 "                  type or channel name contains this string. Examples:",
                 "                  'high_TN', 'high_NH4', 'AIT', 'n2o', 'stuck_sensor'.",
                 "",
                 "Output: Recommendation.action ∈ "
                 f"{sorted(_ALLOWED_NEXT_ACTIONS)}",
                 "        Action enum semantics (what each value MEANS — routing to a specific",
                 "        skill/tool is the caller's decision):",
                 "          tune_aeration            adjust aeration (uniform / mode / per-tank)",
                 "          tune_ras                 adjust RAS ratio / settling regime",
                 "          tune_srt                 adjust sludge retention time",
                 "          tune_full                dimension left open; multi-dim adjustment",
                 "          verify_sensor            human/operator action; not auto-fixable",
                 "          investigate_data_quality re-run the cleaning step / check source",
                 "          escalate                 compliance / safety risk; human in the loop",
                 "          monitor                  no immediate change; keep watching",
                 "",
                 "Invocation examples:",
                 "  • User: 'effluent TN is high, what's wrong?'",
                 "      {\"skill\":\"diagnose\", \"args\":{\"data_ref\":\"df_2\", \"focus\":\"high_TN\"}}",
                 "",
                 "  • User: 'the plant has been unstable this week, check what's going on'",
                 "      {\"skill\":\"diagnose\", \"args\":{\"data_ref\":\"df_2\"}}",
                 "",
                 "  • User: 'is sensor AIT101 reading correctly?'",
                 "      {\"skill\":\"diagnose\", \"args\":{\"data_ref\":\"df_2\", \"focus\":\"AIT101\"}}",
                 "",
                 "Self-imposed constraints (will refuse or warn):",
                 "  ✗ No data_ref provided or the ref is not in data_manager — refuse.",
                 "  ✗ Recommendation.action values outside the allowed set above are dropped",
                 "    and replaced with the rule-default for that anomaly type.",
                 "  ✗ Recommendation.action is a ROUTING HINT, not the fix itself; the caller",
                 "    must run the downstream operation it names (or escalate, for verify_sensor",
                 "    / escalate values, which mean a human needs to be involved)."]

        # Plant-specific knowledge pulled from plant_config.yaml
        faults = diag.get("sensor_fault_patterns", {})
        if faults:
            lines += ["", "── Known sensor fault patterns ──"]
            for tag, info in faults.items():
                if isinstance(info, dict):
                    sym = info.get("symptom", "")
                    cause = info.get("likely_cause", "")
                    lines.append(f"  {tag}: {sym} → {cause}")

        flags = diag.get("effluent_violation_flags", {})
        if flags:
            lines += ["", "── Effluent violation flags + priority actions ──"]
            for flag, info in flags.items():
                if isinstance(info, dict):
                    lines.append(f"  {flag.upper()}: {info.get('condition', '')}")
                    for a in info.get("priority_actions", []) or []:
                        lines.append(f"      → {a}")

        checks = diag.get("debug_checklist", {})
        if checks:
            lines += ["", "── Debug checklists (used as LLM context for ranking) ──"]
            for symptom, steps in checks.items():
                lines.append(f"  {symptom}:")
                for s in (steps or []):
                    lines.append(f"      {s}")

        risks = (plant_cfg.risk_register or []) if plant_cfg else []
        if risks:
            lines += ["", "── Known operational risks ──"]
            for r in risks:
                lines.append(f"  - {r.get('risk', '')}: {r.get('mitigation', '')}")

        return "\n".join(lines)

    # internals

    def _load_df(self, data_ref: Optional[str]) -> Optional[pd.DataFrame]:
        if not data_ref:
            return None
        from data_manager import data_manager
        return data_manager.get_dataframe(data_ref)

    # Synonyms so a permit measure token (NH4/TN/NO3/COD/TSS) can be matched
    # against raw SCADA column names when no canonical mapping resolves it.
    _MEASURE_SYNONYMS = {
        "NH4": ["nh4", "ammon"], "TN": ["tn", "total n", "totaln"],
        "NO3": ["no3", "nitrate"], "NO2": ["no2", "nitrite"],
        "COD": ["cod"], "BOD": ["bod"], "TSS": ["tss", "mlss"],
    }

    def _resolve_permit_column(self, canonical: str, df: pd.DataFrame) -> Optional[str]:
        """Map a permit canonical (e.g. 'effluent_NH4') to the actual data column.

        Permit keys, the model's measurement_column_mapping canonicals, and the
        raw SCADA column names often disagree (effluent_NH4 vs NH4_DEAR vs
        'Ammonia'). Resolve in order: exact column, then measurement mapping by
        measure token, then a synonym/substring match on the raw columns."""
        if canonical in df.columns:
            return canonical
        measure = (canonical.split("effluent_", 1)[1]
                   if canonical.startswith("effluent_") else canonical)
        ml = measure.lower()
        # via the model's measurement_column_mapping {mapping_canonical: raw_col}
        mapping = getattr(self.model_bundle, "measurement_column_mapping", None) or {}
        for map_canon, raw_col in mapping.items():
            if ml in str(map_canon).lower() and raw_col in df.columns:
                return raw_col
        # via synonym / substring match on the data columns
        needles = [ml] + self._MEASURE_SYNONYMS.get(measure.upper(), [])
        for c in df.columns:
            cl = str(c).lower()
            if any(n in cl for n in needles):
                return c
        return None

    def _detect_anomalies(self, df: pd.DataFrame,
                          focus: Optional[str]) -> List[Dict[str, Any]]:
        """Return a list of anomaly dicts: {type, channel, summary, severity}."""
        out: List[Dict[str, Any]] = []
        cfg = self.plant_config

        # 1. Permit-limit violations. Permit keys are `<canonical>_mgL`, so
        # the column to inspect is the suffix-stripped canonical name set in
        # ww_model_config*.xlsx -> Sensors. No candidate-list / substring search.
        permits = (cfg.permit_limits or {}) if cfg else {}
        for permit_key, limit in permits.items():
            if limit is None:
                continue
            if not permit_key.endswith(_PERMIT_KEY_SUFFIX):
                continue
            canonical = permit_key[: -len(_PERMIT_KEY_SUFFIX)]
            col = self._resolve_permit_column(canonical, df)
            if col is None:
                continue
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if series.empty:
                continue
            violation_frac = float((series > limit).mean())
            if violation_frac > 0:
                # Anomaly type derived from the canonical name: 'effluent_NH4'
                # -> 'high_NH4'. Falls back to the canonical itself when the
                # canonical lacks the 'effluent_' prefix (custom sensors).
                measure = (canonical.split("effluent_", 1)[1]
                           if canonical.startswith("effluent_") else canonical)
                out.append({
                    "type":     f"high_{measure}",
                    "channel":  canonical,
                    "summary":  f"{canonical}: {violation_frac*100:.1f}% of samples exceed permit ({limit})",
                    "severity": "high" if violation_frac > 0.1 else "medium",
                })

        # 2. Stuck sensors (variance ~ 0 over the window)
        for col in df.select_dtypes(include="number").columns:
            series = df[col].dropna()
            if len(series) < 20:
                continue
            std = float(series.std())
            mean = float(series.mean())
            if std < 1e-9 and abs(mean) > 0:  # constant non-zero reading
                out.append({
                    "type":     "stuck_sensor",
                    "channel":  col,
                    "summary":  f"{col}: constant value {mean:.3g} for {len(series)} samples (sensor likely frozen)",
                    "severity": "medium",
                })

        # 3. Missing-data ratio
        for col in df.columns:
            missing_frac = float(df[col].isna().mean())
            if missing_frac > 0.1:
                out.append({
                    "type":     "missing_data",
                    "channel":  col,
                    "summary":  f"{col}: {missing_frac*100:.1f}% missing",
                    "severity": "low" if missing_frac < 0.3 else "medium",
                })

        # 4. Trend / co-variation patterns (data-driven root-cause signatures
        # from plant_config.diagnose.trend_patterns). Unlike the threshold
        # checks above, these look at HOW channels move together over the
        # window - e.g. effluent NH4 rising while aerobic DO falls = an
        # in-progress nitrification failure, not just a static breach.
        out.extend(self._detect_trends(df))

        # 5. Optional focus filter - keep only anomalies matching the focus tag.
        # The Planner often passes a verbose SENTENCE as 'focus' instead of a
        # short tag like 'high_NH4'. A literal-substring filter then removes
        # everything and the skill wrongly reports "no anomalies". So: try
        # substring; if empty, try per-token overlap; if STILL empty, ignore the
        # focus rather than discard a real diagnosis.
        if focus:
            f = focus.lower()
            filtered = [a for a in out if f in a["type"].lower() or f in a["channel"].lower()]
            if not filtered:
                toks = [w for w in re.split(r"[^a-z0-9]+", f) if len(w) > 2]
                filtered = [a for a in out
                            if any(tok in a["type"].lower() or tok in a["channel"].lower()
                                   for tok in toks)]
            out = filtered or out

        return out

    def _detect_trends(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect named co-occurring drifts defined in trend_patterns.

        Algorithm (matches the spec documented in plant_config.yaml):
          • split the window into thirds; compare the early third vs the late
            third of each numeric channel.
          • per channel:  z = (late_mean - early_mean) / overall_std
                          rel_change = (late_mean - early_mean) / |early_mean|
          • a channel "matches" a {channel_glob, direction} rule when
            |z| >= z_min AND |rel_change| >= rel_change_min AND the sign of the
            change agrees with `direction` (up = increasing, down = decreasing).
          • a pattern fires when EVERY require_all glob has >=1 matching channel
            AND >=1 require_any glob has a matching channel.
            min_samples (optional) skips the pattern on short windows.
        """
        cfg  = self.plant_config
        diag = (cfg.diagnose or {}) if cfg else {}
        patterns = diag.get("trend_patterns", {}) or {}
        if not patterns:
            return []

        numeric = df.select_dtypes(include="number")
        n = len(numeric)
        if n < 9:                      # need enough rows to form thirds
            return []

        out: List[Dict[str, Any]] = []
        for name, spec in patterns.items():
            if not isinstance(spec, dict):
                continue
            det     = spec.get("detection", {}) or {}
            if n < int(det.get("min_samples", 0) or 0):
                continue
            z_min   = float(det.get("z_min", 2.0))
            rc_min  = float(det.get("rel_change_min", 0.0))
            third   = max(n // 3, 1)
            early   = numeric.iloc[:third]
            late    = numeric.iloc[-third:]

            def matches(rule: Dict[str, Any]) -> List[Tuple[str, float, float]]:
                glob      = str(rule.get("channel_glob", ""))
                direction = str(rule.get("direction", "")).lower()
                hits: List[Tuple[str, float, float]] = []
                for col in numeric.columns:
                    if not fnmatch.fnmatch(col, glob):
                        continue
                    e = float(early[col].mean())
                    l = float(late[col].mean())
                    s = float(numeric[col].std())
                    if not np.isfinite(s) or s < 1e-12:
                        continue
                    z   = (l - e) / s
                    rel = (l - e) / abs(e) if abs(e) > 1e-12 else 0.0
                    if abs(z) < z_min or abs(rel) < rc_min:
                        continue
                    if direction == "up" and z <= 0:
                        continue
                    if direction == "down" and z >= 0:
                        continue
                    hits.append((col, round(z, 2), round(rel, 2)))
                return hits

            req_all = det.get("require_all", []) or []
            req_any = det.get("require_any", []) or []

            all_hits: Dict[str, List[Tuple[str, float, float]]] = {}
            ok = True
            for rule in req_all:
                h = matches(rule)
                if not h:
                    ok = False
                    break
                all_hits[str(rule.get("channel_glob"))] = h
            if not ok:
                continue

            any_hits: Dict[str, List[Tuple[str, float, float]]] = {}
            for rule in req_any:
                h = matches(rule)
                if h:
                    any_hits[str(rule.get("channel_glob"))] = h
            if req_any and not any_hits:
                continue

            evid = {**all_hits, **any_hits}
            cols = sorted({c for hits in evid.values() for (c, _, _) in hits})
            detail = "; ".join(f"{c}: z={z}, Δrel={rc}"
                               for hits in evid.values() for (c, z, rc) in hits)
            out.append({
                "type":     f"trend_{name}",
                "channel":  ", ".join(cols),
                "summary":  (f"{name}: {spec.get('description', 'co-varying trend')} "
                             f"[early→late thirds: {detail}]"),
                "severity": "high",
                "_trend": {
                    "root_causes":        spec.get("root_causes", []),
                    "priority_actions":   spec.get("priority_actions", []),
                    "default_next_action": spec.get("default_next_action", "tune_full"),
                    "evidence":           {k: [list(t) for t in v] for k, v in evid.items()},
                },
            })
        return out

    def _enumerate_candidates(self, anomalies: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        For each anomaly, look up matching entries in plant_config.diagnose.
        Sensor-fault matching is deterministic: anomaly.channel (canonical) →
        scada_tag_map (from xlsx Sensors) → SCADA tag → yaml fault pattern.
        No substring matching, no per-skill hardcoded fallbacks.
        Returns {anomaly_index: [candidate_cause_dict, ...]}.
        """
        diag   = (self.plant_config.diagnose or {}) if self.plant_config else {}
        flags  = diag.get("effluent_violation_flags", {}) or {}
        faults = diag.get("sensor_fault_patterns", {}) or {}
        checks = diag.get("debug_checklist", {}) or {}

        # canonical -> scada_tag, sourced from the active ModelBundle. Empty
        # when no plant is active or the xlsx has no Sensors sheet.
        scada_tag_map = self._scada_tag_map()

        out: Dict[str, List[Dict[str, Any]]] = {}
        for i, a in enumerate(anomalies):
            cands: List[Dict[str, Any]] = []

            # Trend patterns carry their own root_causes / priority_actions
            # (matched on the data, not looked up by type) - surface them first.
            tr = a.get("_trend")
            if isinstance(tr, dict):
                cands.append({
                    "source": f"trend_patterns.{a['type'].replace('trend_', '', 1)}",
                    "root_causes": tr.get("root_causes", []),
                    "priority_actions": tr.get("priority_actions", []),
                    "evidence": tr.get("evidence", {}),
                })

            # Match violation flags by type prefix (high_TN matches high_tn)
            for flag, info in flags.items():
                if isinstance(info, dict) and a["type"].lower() == flag.lower():
                    cands.append({
                        "source": f"effluent_violation_flags.{flag}",
                        "root_causes": info.get("root_causes", []),
                        "priority_actions": info.get("priority_actions", []),
                    })

            # Match sensor faults by reverse-looking up the canonical channel
            # in scada_tag_map and reading the fault pattern keyed by SCADA tag.
            scada_tag = scada_tag_map.get(a["channel"])
            if scada_tag and scada_tag in faults and isinstance(faults[scada_tag], dict):
                info = faults[scada_tag]
                cands.append({
                    "source":       f"sensor_fault_patterns.{scada_tag}",
                    "scada_tag":    scada_tag,
                    "symptom":      info.get("symptom", ""),
                    "likely_cause": info.get("likely_cause", ""),
                    "action":       info.get("action", ""),
                })

            # Attach matching debug checklist if one looks relevant
            for symptom_key, steps in checks.items():
                if symptom_key.lower() in a["type"].lower() or symptom_key.lower() in a["summary"].lower():
                    cands.append({
                        "source": f"debug_checklist.{symptom_key}",
                        "steps": list(steps) if isinstance(steps, list) else [],
                    })

            out[str(i)] = cands
        return out

    def _scada_tag_map(self) -> Dict[str, str]:
        """Return {canonical_column → scada_tag} from the active ModelBundle.
        Empty when no plant is active or xlsx has no Sensors sheet."""
        try:
            from skill_layer.plant_config_loader import get_active_plant_config
            from skill_layer.model_registry import get_or_build_model
            cfg = get_active_plant_config()
            if cfg is None:
                return {}
            bundle = get_or_build_model(cfg)
            return dict(getattr(bundle, "scada_tag_map", {}) or {})
        except Exception as e:
            logger.debug(f"scada_tag_map unavailable: {e}")
            return {}

    def _default_action_for(self, anomaly: Dict[str, Any]) -> str:
        """Map an anomaly to its default next action (operator heuristic).

        Trend patterns specify their own default_next_action in plant_config;
        honour it when it's in the allowed set, else fall back to the per-type
        heuristic table.
        """
        tr = anomaly.get("_trend")
        if isinstance(tr, dict):
            act = tr.get("default_next_action")
            if act in _ALLOWED_NEXT_ACTIONS:
                return act
        return _DEFAULT_NEXT_ACTION.get(anomaly.get("type", ""), "monitor")

    def _window_change_digest(self, df: pd.DataFrame,
                              top_n: int = 14) -> List[Dict[str, Any]]:
        """Neutral early→late co-movement digest for every numeric channel.

        For each numeric column: compare the first third vs the last third of the
        window and report pct_change and z = (late_mean - early_mean)/overall_std.
        This is raw EVIDENCE (which channels moved together, and by how much) — it
        states NO causes and imposes NO ordering. The LLM uses it to reason about
        the causal chain itself. Sorted by |z| so the strongest movers come first.
        """
        num = df.select_dtypes(include="number")
        n = len(num)
        if n < 9 or num.empty:
            return []
        third = max(n // 3, 1)
        early, late = num.iloc[:third], num.iloc[-third:]
        out: List[Dict[str, Any]] = []
        for col in num.columns:
            if col.lower() in ("t", "index"):
                continue
            e, l = float(early[col].mean()), float(late[col].mean())
            s = float(num[col].std())
            if not np.isfinite(s) or s < 1e-12:
                continue
            z = (l - e) / s
            pct = (l - e) / abs(e) * 100 if abs(e) > 1e-12 else float("nan")
            out.append({
                "channel": col,
                "early_mean": round(e, 4), "late_mean": round(l, 4),
                "pct_change": (round(pct, 1) if np.isfinite(pct) else None),
                "z": round(z, 2),
                "direction": "up" if z > 0 else "down",
            })
        out.sort(key=lambda d: abs(d["z"]), reverse=True)
        return out[:top_n]

    def _rank_with_llm(self, anomalies: List[Dict[str, Any]],
                       candidates: Dict[str, List[Dict[str, Any]]],
                       df: pd.DataFrame) -> Dict[str, Any]:
        if self.llm is None:
            return {"ranked_causes": [], "note": "LLM not provided; using rule defaults only."}

        # Compact data summary for the LLM (don't dump the whole frame)
        summary = {
            "n_samples": int(len(df)),
            "columns":   list(df.columns)[:30],
            "head":      df.head(3).to_dict("list"),
            "stats":     df.describe(include="number").head(8).to_dict() if not df.empty else {},
            # Neutral co-movement evidence over the window (no causes implied) —
            # lets the LLM see which channels changed TOGETHER and build the chain.
            "window_change_early_to_late": self._window_change_digest(df),
        }
        # Hint default action per anomaly so the LLM only deviates when justified
        default_actions = {str(i): self._default_action_for(a) for i, a in enumerate(anomalies)}

        prompt = (
            "You are diagnosing a wastewater treatment plant. Deterministic screening has "
            "detected anomalies and matched them to candidate causes from the plant knowledge "
            "base. Each anomaly comes with a DEFAULT next-action from the operator heuristic — "
            "you MAY override it but only within the allowed action set. Rank causes by "
            "likelihood, citing data evidence. You may add one extra hypothesis only if you "
            "cite specific evidence from the data summary.\n\n"
            "CAUSAL REASONING (do this BEFORE ranking):\n"
            "  • The 'window_change_early_to_late' digest shows which channels moved, in which\n"
            "    direction, and by how much (pct_change, z) over the SAME window — i.e. which\n"
            "    changes co-occur. The candidate list is UNORDERED; do not assume its first\n"
            "    item is the root cause.\n"
            "  • Build the causal chain root_driver → mechanism → symptom. If an UPSTREAM /\n"
            "    independent variable changed and can mechanistically explain a DOWNSTREAM\n"
            "    change, the upstream change is the ROOT cause and the downstream one is the\n"
            "    mechanism or symptom. Rank the ROOT cause first — do NOT stop at the most\n"
            "    proximate symptom just because it is the one that breached a limit.\n"
            "  • A variable that is operator-controllable is often the FIX lever, but the\n"
            "    fix lever is not necessarily the root cause — state both.\n"
            "  • Cite the specific channel changes (with their pct_change / z) as evidence.\n\n"
            f"ANOMALIES (indexed):\n{json.dumps(anomalies, indent=2, default=str)}\n\n"
            f"CANDIDATES (per anomaly index):\n{json.dumps(candidates, indent=2, default=str)}\n\n"
            f"DEFAULT NEXT-ACTION per anomaly index:\n{json.dumps(default_actions, indent=2)}\n\n"
            f"ALLOWED NEXT-ACTIONS: {sorted(_ALLOWED_NEXT_ACTIONS)}\n\n"
            f"DATA SUMMARY:\n{json.dumps(summary, indent=2, default=str)}\n\n"
            "Action enum semantics — what each value MEANS as a next-step intent:\n"
            "  tune_aeration            adjust aeration (uniform / mode / per-tank)\n"
            "  tune_ras                 adjust RAS ratio / settling regime\n"
            "  tune_srt                 adjust sludge retention time\n"
            "  tune_full                multi-dimension adjustment; dimension left open\n"
            "  verify_sensor            human/operator action; NOT auto-fixable\n"
            "  investigate_data_quality re-run the data cleaning step / check source\n"
            "  escalate                 compliance breach / safety risk; human in the loop\n"
            "  monitor                  no immediate change; keep watching\n\n"
            "Return STRICT JSON, no prose:\n"
            "{\n"
            '  "root_cause_chain": "one line: root_driver -> mechanism -> symptom, citing the\n'
            '                       channel changes (pct/z) that justify each link",\n'
            '  "ranked_causes": [\n'
            '    {"rank": 1, "anomaly_index": 0, "cause": "...", "role": "root|mechanism|symptom",\n'
            '     "confidence": 0.0-1.0, "evidence": "...", "next_action": "<from ALLOWED_NEXT_ACTIONS>",\n'
            '     "expected_effect": "...", "risk": "..."}\n'
            "  ],\n"
            '  "extra_hypothesis": {"cause": "...", "evidence": "..."}  // optional\n'
            "}"
        )

        try:
            raw = self.llm.invoke(prompt).content
        except Exception as e:
            logger.warning(f"LLM ranking failed: {e}")
            return {"ranked_causes": [], "note": f"LLM call failed: {e}"}

        return self._parse_llm_json(raw)

    def _parse_llm_json(self, raw: str) -> Dict[str, Any]:
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return {"ranked_causes": [], "note": "Could not parse LLM JSON"}
        try:
            return json.loads(m.group(0))
        except Exception as e:
            logger.debug(f"LLM JSON parse error: {e}; raw={raw[:300]}")
            return {"ranked_causes": [], "note": f"JSON parse error: {e}"}

    def _build_result(self,
                       anomalies: List[Dict[str, Any]],
                       candidates: Dict[str, List[Dict[str, Any]]],
                       ranking: Dict[str, Any],
                       df: pd.DataFrame) -> SkillResult:
        findings = [a["summary"] for a in anomalies]
        warnings: List[str] = []
        if ranking.get("note"):
            warnings.append(ranking["note"])

        recommendations: List[Recommendation] = []
        ranked = ranking.get("ranked_causes") or []

        # LLM path: validate each ranked cause against allowed actions; fall
        # back to the rule default for that anomaly when the LLM returns
        # something disallowed or omits the field.
        for item in ranked:
            if not isinstance(item, dict):
                continue
            action = str(item.get("next_action", "")).strip()
            idx = item.get("anomaly_index")
            anomaly = (anomalies[idx] if isinstance(idx, int) and 0 <= idx < len(anomalies)
                       else None)
            if action not in _ALLOWED_NEXT_ACTIONS:
                fallback = (self._default_action_for(anomaly) if anomaly else "monitor")
                warnings.append(
                    f"LLM proposed disallowed/missing next_action '{action}' for cause "
                    f"'{item.get('cause','')}'; using rule default '{fallback}'."
                )
                action = fallback
            recommendations.append(Recommendation(
                action          = action,
                target_value    = item.get("cause", ""),
                expected_effect = item.get("expected_effect", ""),
                risk            = item.get("risk", ""),
                confidence      = float(item.get("confidence", 0.5)),
            ))

        # Deterministic fallback: if LLM is unavailable or returned nothing,
        # emit one Recommendation per anomaly using the rule default. This is
        # new - the v1 skill returned no recommendations in that path.
        if not recommendations and anomalies:
            for a in anomalies:
                recommendations.append(Recommendation(
                    action          = self._default_action_for(a),
                    target_value    = a.get("summary", ""),
                    expected_effect = "Heuristic next-step from operator playbook (no LLM ranking).",
                    risk            = "",
                    confidence      = 0.4,
                ))

        evidence: Dict[str, Any] = {
            "anomalies": anomalies,
            "candidates": candidates,
            "default_actions": {str(i): self._default_action_for(a)
                                for i, a in enumerate(anomalies)},
            "data_shape": list(df.shape),
        }
        if "extra_hypothesis" in ranking and ranking["extra_hypothesis"]:
            evidence["llm_extra_hypothesis"] = ranking["extra_hypothesis"]
        chain = ranking.get("root_cause_chain")
        if chain:
            evidence["root_cause_chain"] = chain
        evidence["window_change_early_to_late"] = self._window_change_digest(df)

        top = recommendations[0] if recommendations else None
        chain_str = f"  Causal chain: {chain}" if chain else ""
        summary = (
            f"Detected {len(anomalies)} anomaly(ies); top cause: '{top.target_value}' "
            f"→ next action: {top.action}.{chain_str}"
            if top else
            f"Detected {len(anomalies)} anomaly(ies); no actionable recommendation."
        )

        confidence = float(recommendations[0].confidence) if recommendations else 0.4
        return SkillResult(
            summary         = summary,
            findings        = findings,
            recommendations = recommendations,
            evidence        = evidence,
            confidence      = confidence,
            warnings        = warnings,
        )
