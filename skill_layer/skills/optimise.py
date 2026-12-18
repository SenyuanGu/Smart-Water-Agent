"""
skill_layer/skills/optimise.py

Judgment-based multi-objective control optimisation.

Design (v2 — replaces the fixed 4-config enumerate-and-Pareto flow):

  Stage A  Run baseline simulation.
  Stage B  Rule-based assessment of aeration / SRT / RAS using plant_config
           guidance + baseline observables; LLM augments with extra hypotheses
           or modifications (hybrid: rules first, LLM second).
  Stage C  Greedy sequential search in priority order (aeration → RAS → SRT)
           over ONLY the dimensions flagged as needing adjustment. Each later
           dimension is tuned with the best modifiers found for earlier ones.
  Stage D  Pareto front on (energy ↓, GHG ↓, compliance ↑) across baseline +
           all scored configs.
  Stage E  LLM explains the trade-off and picks one config from the Pareto
           front, constrained to ALLOWED_ACTIONS.

If the assessment finds no dimension needing adjustment, the skill runs a
small sanity grid (aeration ±10%) to verify baseline is near-optimal rather
than returning prematurely with no comparison points.

Legacy escape hatch: passing `configs=[...]` bypasses the judgment flow and
runs the old enumerate-and-Pareto search exactly as before.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from skill_layer.base import Recommendation, Skill, SkillResult

logger = logging.getLogger(__name__)

# Greedy search order - matches plant_config.recommended_workflow and the
# energy_minimisation.priority_order in yaml (aeration is largest lever).
_DIMENSION_PRIORITY: List[str] = ["aeration", "ras", "srt"]

_ALLOWED_ACTIONS = {
    "apply_config",
    "tune_aeration",
    "tune_ras",
    "tune_srt",
    "schedule_trial",
    "monitor",
    "escalate",
}

# Objective the search optimises for (⑤). "energy" ranks by total electricity,
# "ghg" by total CO2-eq, "balanced" by an equal blend of the two INDEPENDENT axes
# (energy and PROCESS GHG = N2O+CH4). The Pareto front (②) is always built over
# (energy, process_ghg, compliance) because total GHG is ~collinear with energy
# via the electricity term, so process GHG (driven by N2O) is the real 2nd axis.
_OBJECTIVES = ("energy", "ghg", "balanced")
_DEFAULT_OBJECTIVE = "balanced"

# Aeration is searched as a comparison of CONTROL MODES (not a flat multiplier).
# Candidates are derived intelligently from the baseline state (NH4/DO headroom →
# direction; DO setpoints anchored on current DO) and may be LLM-refined within
# plant_config ranges. Each runs via realtime_aeration_control_tool.
_AERATION_MODES = ("do_setpoint", "nh4_based", "intermittent", "always_on")
_DO_FLOOR = 0.8   # lowest DO setpoint we will trial (relaxed nitrification floor)

# When the lowest-energy compliant config sits within this fractional margin of a
# permit limit, warn that the energy/GHG strategy is operating toward the compliance
# edge (a load increase, temperature drop, or any further aeration cut can breach it).
_COMPLIANCE_EDGE_FRAC = 0.20

# Process-level simulation memo. A simulation is deterministic in
# (plant, data_ref, duration, modifiers) — data refs are immutable — so identical
# runs are computed once and reused. This is MODULE-level (not per-instance) so the
# reuse survives across separate optimise invocations in the same process (e.g. when
# the Planner calls optimise more than once: the shared baseline + the deterministic
# rule-derived candidates are not recomputed the second time).
_SIM_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_sim_cache() -> None:
    """Drop all memoised simulations (mainly for tests / fresh runs)."""
    _SIM_CACHE.clear()

# Sanity grid used when assessment marks all dimensions OK. Small on purpose -
# the point is to confirm "baseline is already near-optimal", not search.
_SANITY_GRID_MODIFIERS: List[Tuple[str, Dict[str, Any]]] = [
    ("aeration_-10%_sanity", {"aeration_multiplier": 0.9}),
    ("aeration_+10%_sanity", {"aeration_multiplier": 1.1}),
]


# Assessment data shape

@dataclass
class DimensionAssessment:
    """One dimension's verdict from Stage B."""
    verdict:     str                  # "over" | "under" | "ok"
    direction:   Optional[str]        # "reduce" | "increase" | None
    test_values: List[float] = field(default_factory=list)
    evidence:    List[str]    = field(default_factory=list)
    source:      str          = "rules"   # "rules" | "rules+llm"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict":     self.verdict,
            "direction":   self.direction,
            "test_values": self.test_values,
            "evidence":    self.evidence,
            "source":      self.source,
        }


class OptimiseSkill(Skill):
    name = "optimise"
    description = (
        "Assess current operation and search for energy/GHG improvements on the dimensions "
        "(aeration / SRT / RAS) that actually show room to adjust. Returns ranked candidates "
        "with one recommended config. Call when the user asks to reduce energy, lower emissions, "
        "or improve overall efficiency."
    )

    # public

    def run(self,
            baseline_data_ref: Optional[str] = None,
            simulation_duration: int = 40,
            dimensions: Optional[List[str]] = None,
            configs: Optional[List[Dict[str, Any]]] = None,
            objective: Optional[str] = None,
            **_: Any) -> SkillResult:

        warnings: List[str] = []
        # ⑤ Resolve the optimisation objective the caller asked for (also tolerates
        # the Planner's habit of passing objectives=[...] instead of objective=...).
        objective = self._resolve_objective(objective, _)

        # Legacy: explicit-grid mode. Caller knows exactly what to test.
        if configs is not None:
            return self._run_explicit_grid(baseline_data_ref, simulation_duration,
                                           configs, warnings, objective)

        # Stage A - baseline
        baseline_sim = self._run_sim(baseline_data_ref, simulation_duration, modifiers=None)
        if not baseline_sim.get("simulation_successful"):
            return SkillResult(
                summary="Baseline simulation failed; cannot assess optimisation.",
                warnings=[baseline_sim.get("error", "unknown error")],
                confidence=0.0,
            )
        baseline_scored = self._score_baseline(baseline_sim)

        # Stage B - assessment
        assessment = self._assess_with_rules(baseline_sim)
        if self.llm is not None:
            assessment = self._augment_with_llm(assessment, baseline_sim, warnings, objective)

        # Stage C - pick dimensions to tune.
        # When the caller EXPLICITLY names dimensions, search them regardless of the
        # assessment verdict: "optimise RAS" must actually sweep RAS even though the
        # MLSS-blind rule almost always judges it 'ok'. The default "all dimensions"
        # mode still restricts the search to flagged ('over'/'under') dimensions.
        explicit = dimensions is not None
        requested = list(dimensions) if explicit else _DIMENSION_PRIORITY
        dims_to_test = [d for d in _DIMENSION_PRIORITY
                        if d in requested and (explicit or assessment[d].verdict != "ok")]

        # An explicitly-requested dimension the rules judged 'ok' carries no
        # direction-derived grid (test_values=[]); give it a full-range sweep so it
        # is genuinely explored instead of being silently skipped as "no test values".
        if explicit:
            opt = (self.plant_config.optimisation or {}) if self.plant_config else {}
            for d in dims_to_test:
                if not assessment[d].test_values:
                    assessment[d].test_values = self._full_range_test_values(d, opt)

        scored_all: List[Dict[str, Any]] = [baseline_scored]
        best_modifiers: Dict[str, Any] = {}

        if not dims_to_test:
            warnings.append(
                "Assessment found no dimension needing adjustment; running sanity grid "
                "to verify baseline is near-optimal."
            )
            sanity_grid = [{"label": label, "modifiers": dict(mods)}
                           for label, mods in _SANITY_GRID_MODIFIERS]
            scored_all.extend(self._score_grid(baseline_data_ref, simulation_duration,
                                                sanity_grid, warnings))
        else:
            opt_cfg = (self.plant_config.optimisation or {}) if self.plant_config else {}
            # Aeration is searched as a CONTROL-MODE comparison. Candidates are
            # derived from the baseline state (direction-aware) and LLM-refined once,
            # up front (aeration is first in the greedy order → carried mods empty).
            aer_cands: List[Dict[str, Any]] = []
            aer_ctx: Dict[str, Any] = {}
            if "aeration" in dims_to_test:
                aer_cands, aer_ctx = self._aeration_candidates(baseline_sim, opt_cfg)
                if self.llm is not None:
                    aer_cands = self._refine_aeration_candidates_with_llm(
                        aer_cands, baseline_sim, aer_ctx, warnings)
                warnings.append(
                    f"Aeration searched as control modes (direction={aer_ctx.get('direction')}, "
                    f"avg DO={aer_ctx.get('avg_do')}): {[c['label'] for c in aer_cands]}")

            for dim in dims_to_test:
                if dim == "aeration":
                    grid = [{"label": c["label"],
                             "modifiers": self._merge_modifiers(best_modifiers, c["modifiers"])}
                            for c in aer_cands]
                else:
                    grid = self._build_dim_grid(dim, assessment[dim], best_modifiers)
                if not grid:
                    warnings.append(f"No test values produced for dimension '{dim}'; skipped.")
                    continue
                dim_scored = self._score_grid(baseline_data_ref, simulation_duration,
                                               grid, warnings)
                scored_all.extend(dim_scored)

                pick = self._pick_best_for_dim(dim_scored, baseline_scored, objective)
                if pick is not None:
                    best_modifiers = dict(pick["modifiers"])
                else:
                    warnings.append(
                        f"No improvement found while tuning '{dim}'; "
                        f"keeping prior best modifiers ({best_modifiers or 'baseline'})."
                    )

        # Stage D - Pareto (compliance-first; see _pareto_front)
        pareto = self._pareto_front(scored_all)
        if not any(s["scores"].get("compliant", 0) >= 1.0 for s in scored_all):
            warnings.append(
                "No tested configuration met the discharge permit — the Pareto front "
                "shows least-bad NON-COMPLIANT trade-offs only; treat as escalation, "
                "not a ready-to-apply setpoint.")

        # Boundary-risk hint: the energy/GHG optimum is reached by REDUCING aeration,
        # which monotonically raises effluent N. Never present the energy cut without
        # flagging that the strategy operates toward the compliance edge.
        warnings.extend(self._strategy_edge_warnings(scored_all, objective))

        # Stage E - LLM explanation + recommendation
        analysis = (self._llm_explain(assessment, scored_all, pareto, baseline_sim, objective)
                    if self.llm is not None
                    else {"summary": "", "recommendations": []})
        recs = self._coerce_recommendations(analysis.get("recommendations", []),
                                             scored_all, warnings)

        return self._build_result(assessment, baseline_scored, scored_all,
                                   pareto, analysis, recs, warnings, dims_to_test,
                                   objective)

    @staticmethod
    def _resolve_objective(objective: Optional[str], extra: Dict[str, Any]) -> str:
        """Normalise the requested objective to one of _OBJECTIVES.
        Accepts objective="energy|ghg|balanced" (or free text containing those),
        and also infers from a Planner-style objectives=[...] list."""
        cand = objective
        if cand is None and isinstance(extra, dict):
            objs = extra.get("objectives")
            if isinstance(objs, list) and objs:
                s = " ".join(str(o).lower() for o in objs)
                has_e = "energ" in s
                has_g = any(k in s for k in ("ghg", "carbon", "emiss", "n2o"))
                cand = "energy" if has_e and not has_g else \
                       "ghg"    if has_g and not has_e else "balanced"
        if isinstance(cand, str):
            c = cand.strip().lower()
            if c in _OBJECTIVES:
                return c
            if "energ" in c:
                return "energy"
            if any(k in c for k in ("ghg", "carbon", "emiss", "n2o")):
                return "ghg"
        return _DEFAULT_OBJECTIVE

    def prompt_section(self) -> str:
        lines = ["", "=" * 60,
                 "SKILL: optimise  (Judgment-based control optimisation)",
                 "=" * 60,
                 f"When to invoke: {self.description}",
                 "",
                 "What this skill DOES:",
                 "  1. Runs a baseline simulation under current settings.",
                 "  2. Assesses each dimension (aeration / SRT / RAS) against plant guidance",
                 "     and baseline observables — verdict is 'over' / 'under' / 'ok' with",
                 "     cited evidence (avg aerobic DO, effluent NH4 vs permit, AOB biomass, etc.).",
                 "  3. Searches greedily in priority order (aeration → RAS → SRT), but ONLY on",
                 "     dimensions flagged 'over' or 'under'. Best compliant config for each",
                 "     dimension is carried forward when tuning the next one.",
                 "  4. Returns a Pareto front (energy ↓, GHG ↓, compliance ↑) and one",
                 "     recommended config explained by the LLM.",
                 "",
                 "  Notes on this skill's behavior:",
                 "    • AERATION is searched as a comparison of CONTROL MODES — do_setpoint",
                 "      (DO PID), nh4_based (effluent-NH4 PID), intermittent (duty/period)",
                 "      and always_on — NOT a flat airflow multiplier. Candidates are",
                 "      derived from the baseline state",
                 "      (NH4/DO headroom → save-energy vs protect-nitrification direction)",
                 "      and LLM-refined within plant bounds; the baseline (current run) is",
                 "      the reference. RAS/SRT are still numeric sweeps.",
                 "    • Test values per dimension are derived from the assessment; no caller-",
                 "      side enumeration of '5 × 5 × 5' grids needed (or wanted — see configs= arg).",
                 "    • Drives prediction with modifiers internally and calls energy +",
                 "      carbon_footprint per candidate; the caller does not orchestrate that.",
                 "    • If the assessment marks every dimension 'ok', the skill runs a small",
                 "      sanity grid (aeration ±10%) to confirm baseline is near-optimal rather",
                 "      than returning empty.",
                 "",
                 "ARG CONTRACT (STRICT — obey exactly):",
                 "  • The ONLY accepted args are: baseline_data_ref, simulation_duration,",
                 "    dimensions, configs, objective. ANY other key (objectives,",
                 "    constraints, decision_variables, simulation_duration_days,",
                 "    recommend_single_*, compare_against_baseline, …) is SILENTLY",
                 "    IGNORED. Do not invent a generic-optimizer API; use the args below.",
                 "  • Call this skill ONCE per request. It internally runs baseline +",
                 "    per-dimension assessment + greedy search + Pareto + recommendation,",
                 "    so a single call returns the full result. Re-calling with slightly",
                 "    different args adds NO information — it just re-runs the same search.",
                 "",
                 "Args:",
                 "  baseline_data_ref    str   required for a meaningful run; the data_ref",
                 "                              produced by load_data → anomaly_clean upstream.",
                 "  simulation_duration  int   days, default 40. Do NOT lower below 40 —",
                 "                              system needs 2-3 SRT cycles (~24-36 d) to reach",
                 "                              steady state.",
                 "  dimensions           list  optional subset of ['aeration','ras','srt'].",
                 "                              Use when the user explicitly scopes the request",
                 "                              (e.g. 'only tune aeration', 'optimise RAS').",
                 "                              An explicitly-named dimension is ALWAYS searched",
                 "                              (full-range sweep) even if the assessment judged",
                 "                              it 'ok' — so 'optimise RAS' really sweeps RAS.",
                 "                              Omit this arg to auto-search only flagged dims.",
                 "  objective            str   'energy' | 'ghg' | 'balanced' (default).",
                 "                              Sets what the recommended config minimises:",
                 "                              energy=electricity, ghg=total CO2-eq,",
                 "                              balanced=energy + process GHG (N2O). The Pareto",
                 "                              front is always energy vs process GHG vs",
                 "                              compliance; objective only picks within it.",
                 "  configs              list  optional explicit grid; BYPASSES the judgment",
                 "                              flow entirely. Use only when caller specifies",
                 "                              exact configurations to test.",
                 "",
                 "Invocation examples:",
                 "  • User: 'reduce energy and emissions while staying compliant'",
                 "      {\"skill\":\"optimise\", \"args\":{\"baseline_data_ref\":\"df_2\"}}",
                 "",
                 "  • User: 'full / systematic / overall / comprehensive optimisation",
                 "    across all our control levers (aeration, RAS, SRT)'",
                 "      → a SYSTEMATIC request means sweep EVERY dimension; do not let the",
                 "        assessment skip one for looking 'ok'. Pass all three explicitly:",
                 "      {\"skill\":\"optimise\", \"args\":{\"baseline_data_ref\":\"df_2\",",
                 "                                 \"dimensions\":[\"aeration\",\"ras\",\"srt\"]}}",
                 "",
                 "  • User: 'is our current aeration setpoint already optimal?'",
                 "      {\"skill\":\"optimise\", \"args\":{\"baseline_data_ref\":\"df_2\",",
                 "                                 \"dimensions\":[\"aeration\"]}}",
                 "",
                 "  • User: 'compare SRT = 8, 10, 12, 15, 18 days with current aeration/RAS'",
                 "      {\"skill\":\"optimise\", \"args\":{\"baseline_data_ref\":\"df_2\",",
                 "        \"configs\":[",
                 "          {\"label\":\"SRT=8\",  \"modifiers\":{\"extra_params\":{\"SRT\":8}}},",
                 "          {\"label\":\"SRT=10\", \"modifiers\":{\"extra_params\":{\"SRT\":10}}},",
                 "          {\"label\":\"SRT=12\", \"modifiers\":{\"extra_params\":{\"SRT\":12}}},",
                 "          {\"label\":\"SRT=15\", \"modifiers\":{\"extra_params\":{\"SRT\":15}}},",
                 "          {\"label\":\"SRT=18\", \"modifiers\":{\"extra_params\":{\"SRT\":18}}}",
                 "        ]}}",
                 "",
                 "Self-imposed constraints (will refuse or warn):",
                 "  ✗ No baseline_data_ref AND no upstream data — assessment needs a DataFrame.",
                 "  ✗ simulation_duration < 40 — transient state would dominate; reject.",
                 "  ✗ An 'all dimensions ok + sanity grid' result is NOT failure. It means",
                 "    current operation is within guidance and baseline is near-optimum.",
                 f"  ✗ LLM recommendations outside {sorted(_ALLOWED_ACTIONS)} are dropped.",
                 "",
                 f"Allowed recommended actions: {sorted(_ALLOWED_ACTIONS)}"]

        # Plant-specific guidance pulled from plant_config.yaml
        opt = (self.plant_config.optimisation or {}) if self.plant_config else {}

        em = opt.get("energy_minimisation", {})
        if em.get("priority_order"):
            lines += ["", "── Energy minimisation priority (from plant_config) ──"]
            for item in em["priority_order"]:
                lines.append(f"  {item}")

        srt_g = opt.get("srt_guidance", {})
        if srt_g:
            lines += ["", "── SRT guidance (assessment uses this) ──",
                      f"  range_days   : {srt_g.get('range_days', 'n/a')}",
                      f"  too low risk : {srt_g.get('too_low_risk', '')}",
                      f"  too high risk: {srt_g.get('too_high_risk', '')}"]

        ras_g = opt.get("ras_guidance", {})
        if ras_g:
            lines += ["", "── RAS guidance (assessment uses this) ──",
                      f"  range_ratio  : {ras_g.get('range_ratio', 'n/a')}",
                      f"  too low risk : {ras_g.get('too_low_risk', '')}",
                      f"  too high risk: {ras_g.get('too_high_risk', '')}"]

        n2o = opt.get("carbon_footprint_scope", {}).get("scope1_n2o_reduction", [])
        if n2o:
            lines += ["", "── N2O hotspot rules (drive aeration 'under' verdict) ──"]
            for item in n2o:
                lines.append(f"  {item}")

        return "\n".join(lines)

    # Stage A: baseline simulation

    def _sim_key(self, data_ref: Optional[str], duration: int,
                 modifiers: Dict[str, Any]) -> str:
        """Stable signature of a simulation request (cache key)."""
        pid = getattr(self.plant_config, "plant_id", None) if self.plant_config else None
        try:
            msig = json.dumps(modifiers or {}, sort_keys=True, default=str)
        except Exception:
            msig = str(modifiers)
        return f"{pid}|{data_ref}|{duration}|{msig}"

    def _run_sim(self, data_ref: Optional[str], duration: int,
                  modifiers: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        modifiers = modifiers or {}
        # Memo: identical (plant, data_ref, duration, modifiers) → reuse the prior
        # result instead of re-simulating (saves the expensive baseline + PID mode
        # sims when optimise is invoked more than once in a process).
        key = self._sim_key(data_ref, duration, modifiers)
        hit = _SIM_CACHE.get(key)
        if hit is not None:
            return hit

        # Aeration control-mode candidates run via the aeration-mode tool (which
        # computes the mode's airflow schedule); RAS/SRT for that candidate are
        # injected through the override queue. Everything else (baseline, RAS/SRT-
        # only, legacy aeration_multiplier) runs via predict_result as before.
        if modifiers.get("aeration_mode"):
            result = self._run_aeration_mode_sim(
                data_ref, duration, modifiers["aeration_mode"],
                modifiers.get("extra_params"))
        else:
            from tools.prediction import predict_result
            params: Dict[str, Any] = {"simulation_duration": duration}
            if data_ref:
                params["input_data"] = {"data_ref": data_ref}
            for k, v in modifiers.items():
                if k != "aeration_mode":
                    params[k] = v
            result = predict_result(params)

        # Cache only successful sims so a transient failure can be retried.
        if isinstance(result, dict) and result.get("simulation_successful"):
            _SIM_CACHE[key] = result
        return result

    def _run_aeration_mode_sim(self, data_ref: Optional[str], duration: int,
                               mode_spec: Dict[str, Any],
                               extra_params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Run one aeration CONTROL-MODE candidate via realtime_aeration_control_tool.
        RAS/SRT (if carried) are applied through the srt_backflow override queue and
        ALWAYS cleared in `finally` so global state never leaks to later sims."""
        from tools.realtime_aeration_tool import realtime_aeration_control_tool
        from tools.srt_backflow_control import (set_ras_control, set_srt_control,
                                                clear_pending_overrides)
        ep = extra_params or {}
        try:
            clear_pending_overrides()                      # clean slate in
            if ep.get("ras_ratio") is not None:
                set_ras_control({"ras_ratio": float(ep["ras_ratio"])})
            if ep.get("SRT") is not None:
                set_srt_control({"srt_days": float(ep["SRT"])})
            out = realtime_aeration_control_tool({
                "control_mode":        mode_spec.get("control_mode", "do_setpoint"),
                "control_params":      mode_spec.get("control_params", {}) or {},
                "simulation_duration": duration,
                "input_data":          {"data_ref": data_ref} if data_ref else {},
            })
        except Exception as e:
            return {"simulation_successful": False, "error": str(e)}
        finally:
            clear_pending_overrides()                      # clean slate out (no leak)
        out = dict(out or {})
        if out.get("status") == "success":
            out["simulation_successful"] = True
        else:
            out["simulation_successful"] = False
            out.setdefault("error", out.get("message", "aeration-mode sim failed"))
        return out

    def _score_baseline(self, baseline_sim: Dict[str, Any]) -> Dict[str, Any]:
        return self._score_sim_result("baseline", {}, baseline_sim)

    # Stage B: rule-based assessment

    def _assess_with_rules(self, baseline_sim: Dict[str, Any]) -> Dict[str, DimensionAssessment]:
        eq = baseline_sim.get("results", {}).get("effluent_quality", {}) or {}
        pp = baseline_sim.get("results", {}).get("process_performance", {}) or {}

        opt     = (self.plant_config.optimisation or {}) if self.plant_config else {}
        permits = (self.plant_config.permit_limits  or {}) if self.plant_config else {}

        return {
            "aeration": self._assess_aeration(eq, pp, opt, permits),
            "ras":      self._assess_ras(eq, pp, opt, permits),
            "srt":      self._assess_srt(eq, pp, opt, permits),
        }

    def _assess_aeration(self, eq, pp, opt, permits) -> DimensionAssessment:
        ae_dos = [v for k, v in pp.items()
                  if k.startswith("avg_") and k.endswith("_DO_mg_L")
                  and isinstance(v, (int, float))]
        avg_do = sum(ae_dos) / len(ae_dos) if ae_dos else None

        nh4         = eq.get("NH4_N_mg_L")
        nh4_permit  = permits.get("effluent_NH4_mgL") or 5.0   # fallback if permit not set
        n2o         = eq.get("N2O_mg_L")
        # plant_config.optimisation.aeration_control_modes.do_setpoint.recommended_setpoints
        # are strings like "1.5-2.0 mg/L" - parse upper bound, fall back to 2.0
        do_high = self._parse_do_upper_bound(opt) or 2.0
        do_low_n2o_risk = 1.0  # from carbon_footprint_scope.scope1_n2o_reduction

        evidence: List[str] = []
        if avg_do is not None:
            evidence.append(f"avg aerobic DO={avg_do:.2f} mg/L (recommended ≤ {do_high})")
        if nh4 is not None:
            evidence.append(f"effluent NH4={nh4:.2f} mg/L (permit {nh4_permit})")
        if n2o is not None:
            evidence.append(f"effluent N2O={n2o:.4f} mg/L")

        # Over-aerated: DO well above recommended AND NH4 well below permit
        if (avg_do is not None and avg_do > do_high
                and nh4 is not None and nh4 < nh4_permit * 0.5):
            return DimensionAssessment(
                verdict="over", direction="reduce",
                test_values=[0.6, 0.7, 0.8, 0.9],
                evidence=evidence + ["Headroom present: DO above guidance, NH4 well below permit."],
            )

        # Under-aerated: NH4 near or over permit OR DO low enough to risk N2O
        if ((nh4 is not None and nh4 > nh4_permit * 0.8)
                or (avg_do is not None and avg_do < do_low_n2o_risk)):
            return DimensionAssessment(
                verdict="under", direction="increase",
                test_values=[1.1, 1.25, 1.4, 1.6],
                evidence=evidence + ["Nitrification stress or N2O hotspot risk indicated."],
            )

        return DimensionAssessment(
            verdict="ok", direction=None, test_values=[],
            evidence=evidence + ["Aerobic DO and effluent NH4 both within guidance."],
        )

    def _assess_srt(self, eq, pp, opt, permits) -> DimensionAssessment:
        srt_range = self._parse_range(opt.get("srt_guidance", {}).get("range_days"),
                                       default=(8.0, 12.0))
        srt_lo, srt_hi = srt_range

        aob = pp.get("AOB_biomass_mg_L")
        nob = pp.get("NOB_biomass_mg_L")
        nh4 = eq.get("NH4_N_mg_L")
        nh4_permit = permits.get("effluent_NH4_mgL") or 5.0

        evidence: List[str] = []
        if aob is not None:
            evidence.append(f"AOB biomass={aob:.2f} mg/L")
        if nob is not None:
            evidence.append(f"NOB biomass={nob:.2f} mg/L")
        if nh4 is not None:
            evidence.append(f"effluent NH4={nh4:.2f} mg/L (permit {nh4_permit})")

        # Too short: NH4 near/over permit AND AOB low -> nitrifier washout suspected
        if (nh4 is not None and nh4 > nh4_permit * 0.8
                and aob is not None and aob < 50.0):
            return DimensionAssessment(
                verdict="under", direction="increase",
                test_values=[srt_hi, srt_hi + 3, srt_hi + 6],
                evidence=evidence + ["Possible nitrifier washout — SRT may be too short."],
            )

        # Too long: AOB very high (excess sludge production) AND NH4 well below permit
        if (aob is not None and aob > 150.0
                and nh4 is not None and nh4 < nh4_permit * 0.3):
            return DimensionAssessment(
                verdict="over", direction="reduce",
                test_values=[max(srt_lo - 2, 5), srt_lo, (srt_lo + srt_hi) / 2],
                evidence=evidence + ["AOB high and NH4 well below permit — SRT can likely shorten."],
            )

        return DimensionAssessment(
            verdict="ok", direction=None, test_values=[],
            evidence=evidence + [f"Nitrifier biomass and NH4 consistent with SRT in range "
                                  f"{srt_lo}-{srt_hi} d."],
        )

    def _assess_ras(self, eq, pp, opt, permits) -> DimensionAssessment:
        # We don't have direct MLSS distribution or sludge blanket from the
        # current simulation return. Use effluent COD as the primary signal:
        # solids loss from clarifier raises COD. This is necessarily a weaker
        # judgment than aeration/SRT - flag warning if COD permit not set.
        ras_range = self._parse_range(opt.get("ras_guidance", {}).get("range_ratio"),
                                       default=(0.5, 2.0))
        ras_lo, ras_hi = ras_range

        cod        = eq.get("COD_mg_L")
        cod_permit = permits.get("effluent_COD_mgL") or 100.0

        evidence: List[str] = []
        if cod is not None:
            evidence.append(f"effluent COD={cod:.1f} mg/L (permit {cod_permit})")

        # Solids loss signal: COD high -> suspect RAS too low (sludge blanket rising)
        if cod is not None and cod > cod_permit * 0.8:
            mid = (ras_lo + ras_hi) / 2
            return DimensionAssessment(
                verdict="under", direction="increase",
                test_values=[mid, ras_hi - 0.3, ras_hi],
                evidence=evidence + ["Effluent COD near/over permit — possible solids carryover; "
                                      "consider raising RAS."],
            )

        # We have no strong signal to flag "RAS too high" without MLSS data.
        # Mark ok with a note.
        return DimensionAssessment(
            verdict="ok", direction=None, test_values=[],
            evidence=evidence + ["No solids-carryover signal from effluent COD; "
                                  "RAS assessment limited without MLSS observation."],
        )

    # Stage B': LLM augmentation

    def _augment_with_llm(self, assessment: Dict[str, DimensionAssessment],
                           baseline_sim: Dict[str, Any],
                           warnings: List[str],
                           objective: str = _DEFAULT_OBJECTIVE) -> Dict[str, DimensionAssessment]:
        """
        LLM sees the rule-based verdicts and the baseline observables, and may
        propose modifications: flip a verdict (must cite evidence), add test
        values, or strengthen evidence. Disallowed: invent new dimensions.

        ④ Objective-aware guard: on a pure-energy objective, an LLM flip of an 'ok'
        dimension into a higher-energy direction (increase aeration/RAS) is rejected
        unless it cites a compliance/process risk — otherwise it injects energy-
        spending candidates the user explicitly did NOT ask for.
        """
        eq = baseline_sim.get("results", {}).get("effluent_quality", {}) or {}
        pp = baseline_sim.get("results", {}).get("process_performance", {}) or {}
        cc = baseline_sim.get("results", {}).get("compliance_check", {}) or {}
        opt = (self.plant_config.optimisation or {}) if self.plant_config else {}

        prompt = (
            "You are reviewing an automated assessment of a wastewater plant for control "
            "optimisation. Below are (a) the deterministic rule verdicts, (b) the baseline "
            "observables, and (c) plant guidance. For each dimension you MAY:\n"
            "  - flip the verdict ONLY if you cite specific evidence the rules missed,\n"
            "  - add/modify test_values within the plant's allowed range,\n"
            "  - strengthen the evidence list.\n"
            "You MUST NOT invent new dimensions; only 'aeration', 'srt', 'ras' are allowed.\n\n"
            f"RULE VERDICTS:\n{json.dumps({k: v.to_dict() for k, v in assessment.items()}, indent=2, default=str)}\n\n"
            f"BASELINE EFFLUENT  : {json.dumps(eq, default=str)}\n"
            f"BASELINE PROCESS   : {json.dumps(pp, default=str)}\n"
            f"BASELINE COMPLIANCE: {json.dumps(cc, default=str)}\n\n"
            f"PLANT GUIDANCE (truncated):\n"
            f"  srt_guidance: {opt.get('srt_guidance', {})}\n"
            f"  ras_guidance: {opt.get('ras_guidance', {})}\n"
            f"  aeration_modes: {list(opt.get('aeration_control_modes', {}).keys())}\n"
            f"  carbon_scope1: {opt.get('carbon_footprint_scope', {}).get('scope1_n2o_reduction', [])}\n\n"
            "Return STRICT JSON, no prose. Only include dimensions where you have an "
            "augmentation to suggest:\n"
            "{\n"
            '  "augmentations": {\n'
            '    "aeration": {"verdict": "over"|"under"|"ok", "direction": "reduce"|"increase"|null,\n'
            '                 "test_values": [..], "added_evidence": ["..."]},\n'
            '    "srt": {...},\n'
            '    "ras": {...}\n'
            "  }\n"
            "}\n"
            "Omit a dimension entirely if you agree with the rules."
        )

        try:
            raw = self.llm.invoke(prompt).content
        except Exception as e:
            warnings.append(f"LLM augmentation failed: {e}")
            return assessment

        parsed = self._parse_llm_json(raw)
        augs = parsed.get("augmentations", {}) if isinstance(parsed, dict) else {}

        for dim_name, aug in augs.items():
            if dim_name not in assessment or not isinstance(aug, dict):
                warnings.append(f"LLM proposed augmentation for unknown dim '{dim_name}' — ignored")
                continue
            cur = assessment[dim_name]
            new_verdict   = aug.get("verdict",   cur.verdict)
            new_direction = aug.get("direction", cur.direction)
            # The LLM sometimes returns test_values containing dicts or mode-name
            # strings (e.g. 'do_setpoint'); coerce to numbers. Fallback order:
            #   1. usable numeric values from the LLM, else
            #   2. the rule-based values already on `cur`, else
            #   3. if the LLM FLIPPED an 'ok' verdict to non-ok (cur was empty),
            #      synthesise direction-appropriate defaults — otherwise the
            #      dimension is flagged 'under'/'over' with an empty grid and gets
            #      silently skipped ("No test values produced"), so nothing is
            #      actually tested.
            coerced_tests = self._coerce_numeric_list(aug.get("test_values"))
            if coerced_tests:
                new_tests = coerced_tests
            elif cur.test_values:
                new_tests = cur.test_values
            elif new_verdict in ("over", "under"):
                new_tests = self._default_test_values(dim_name, new_direction, opt)
            else:
                new_tests = []
            added_ev      = aug.get("added_evidence", []) or []

            if new_verdict not in ("over", "under", "ok"):
                warnings.append(f"LLM proposed invalid verdict '{new_verdict}' for {dim_name} — ignored")
                continue

            # ④ Objective-aware flip guard: under a pure-energy objective, refuse a
            # flip that turns an 'ok' dimension into a higher-energy direction
            # (increase aeration/RAS) unless the added evidence cites a real
            # compliance/process risk. Keeps the LLM from spending energy the user
            # asked to minimise.
            if (objective == "energy" and cur.verdict == "ok"
                    and new_verdict in ("over", "under")
                    and new_direction == "increase"
                    and dim_name in ("aeration", "ras")):
                _risk_kw = ("n2o", "nitrif", "washout", "permit", "complian",
                            "ammonia", "nh4", "no2", "violat")
                _ev_text = " ".join(str(e) for e in added_ev).lower()
                if not any(k in _ev_text for k in _risk_kw):
                    warnings.append(
                        f"[obj-guard] LLM flipped {dim_name} ok→increase against the "
                        f"energy objective with no cited compliance/risk reason — kept "
                        f"the rule verdict 'ok'.")
                    continue

            assessment[dim_name] = DimensionAssessment(
                verdict=new_verdict,
                direction=new_direction,
                test_values=list(new_tests) if isinstance(new_tests, list) else cur.test_values,
                evidence=cur.evidence + [f"[LLM] {e}" for e in added_ev if isinstance(e, str)],
                source="rules+llm" if new_verdict != cur.verdict or added_ev else "rules",
            )

        return assessment

    # Stage C0: intelligent aeration CONTROL-MODE candidates

    def _aeration_candidates(self, baseline_sim: Dict[str, Any],
                             opt: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Build aeration control-mode candidates by sweeping each mode across its
        FULL allowed band (DO / target-NH4 / duty / always_on multiplier). Compliance
        is a hard constraint and the objective is minimised, so _pick_best_for_dim
        selects the least-aeration compliant point downstream — no baseline-derived
        direction pruning (which could drop lower-energy setpoints, and is unreliable
        on a corrupted baseline). `direction` is still computed but only as advisory
        context for logs / LLM. Returns (candidates, context) where each candidate is
        {label, modifiers} carrying an `aeration_mode` spec."""
        eq = baseline_sim.get("results", {}).get("effluent_quality", {}) or {}
        pp = baseline_sim.get("results", {}).get("process_performance", {}) or {}
        permits = (self.plant_config.permit_limits or {}) if self.plant_config else {}

        # Only average DO values inside a physical band: a corrupted sim can emit
        # e.g. avg_AE1_DO_mg_L ≈ -5e15, which would otherwise poison the anchor and
        # (historically) the direction call below.
        do_vals = [v for k, v in pp.items()
                   if k.startswith("avg_") and k.endswith("_DO_mg_L")
                   and isinstance(v, (int, float)) and 0.0 <= v <= 15.0]
        avg_do     = sum(do_vals) / len(do_vals) if do_vals else 1.8
        nh4        = eq.get("NH4_N_mg_L")
        nh4_permit = permits.get("effluent_NH4_mgL") or 5.0
        do_high    = self._parse_do_upper_bound(opt) or 2.2

        if nh4 is not None and nh4 < 0.60 * nh4_permit:
            direction = "save"      # large NH4 headroom → explore lower aeration
        elif nh4 is not None and nh4 > 0.85 * nh4_permit:
            direction = "protect"   # near permit → explore higher aeration
        else:
            direction = "bracket"

        # nh4_based targets EFFLUENT NH4 (mg/L): keep a compliance margin (never above
        # 0.9 x permit) and a sensible floor (don't over-aerate to ~0).
        nh4_ceiling = round(0.9 * nh4_permit, 1)

        # PRINCIPLE: compliance is a HARD constraint; the objective (energy / balanced /
        # ghg) is what we minimise. So we do NOT pre-bias the search by a baseline guess
        # ("protect → only test higher aeration") — that prunes away the lower-energy
        # setpoints we're looking for, and a corrupted baseline makes the guess wrong
        # anyway. Each mode is swept across its FULL allowed band; _pick_best_for_dim
        # then picks the best-objective config among the COMPLIANT ones — i.e. the
        # least-aeration point that still meets permit ("if 1.5 complies, try lower").
        # `direction` is advisory only (logs / LLM context); it no longer gates the grid.
        do_floor = self._resolve_do_floor(opt)                  # configurable per plant
        do_sps  = self._span(do_floor, round(do_high, 2), 5)    # aerobic DO band floor→do_high
        nh4_sps = self._span(1.0, nh4_ceiling, 4)               # target effluent NH4
        duties  = [0.4, 0.6, 0.8]                               # intermittent duty cycle
        ao_lvls = [0.5, 0.7, 0.9, 1.1]                          # always_on multiplier

        period = 6.0
        cands: List[Dict[str, Any]] = []
        for sp in sorted(set(do_sps)):
            cands.append({"label": f"aeration:do_setpoint@{sp:g}",
                          "modifiers": {"aeration_mode": {"control_mode": "do_setpoint",
                                                          "control_params": {"setpoint": sp}}}})
        for sp in sorted(set(nh4_sps)):
            cands.append({"label": f"aeration:nh4_based@{sp:g}",
                          "modifiers": {"aeration_mode": {"control_mode": "nh4_based",
                                                          "control_params": {"setpoint": sp}}}})
        for d in sorted(set(duties)):
            cands.append({"label": f"aeration:intermittent@d{d:g}p{period:g}",
                          "modifiers": {"aeration_mode": {"control_mode": "intermittent",
                                                          "control_params": {"duty_cycle": d,
                                                                              "cycle_period": period}}}})
        for lv in sorted(set(ao_lvls)):
            cands.append({"label": f"aeration:always_on@{lv:g}",
                          "modifiers": {"aeration_mode": {"control_mode": "always_on",
                                                          "control_params": {"multiplier": lv}}}})
        ctx = {"direction": direction, "avg_do": round(avg_do, 2),
               "nh4": nh4, "nh4_permit": nh4_permit,
               "do_high": do_high, "do_floor": do_floor}
        return cands, ctx

    def _refine_aeration_candidates_with_llm(self, cands: List[Dict[str, Any]],
                                             baseline_sim: Dict[str, Any],
                                             ctx: Dict[str, Any],
                                             warnings: List[str]) -> List[Dict[str, Any]]:
        """Let the LLM refine the aeration candidate list within the allowed modes
        and plant bounds (same constrained pattern as _augment_with_llm). Invalid /
        out-of-range items are dropped; if nothing valid survives, keep the rules."""
        if self.llm is None:
            return cands
        eq = baseline_sim.get("results", {}).get("effluent_quality", {}) or {}
        pp = baseline_sim.get("results", {}).get("process_performance", {}) or {}
        prompt = (
            "You are refining the AERATION control-mode candidates a wastewater "
            "optimiser will simulate. The rules already sweep each mode across its "
            "FULL allowed band; you may ADD or fine-tune candidates (you CANNOT remove "
            "the rule-provided anchors), but ONLY within these constraints:\n"
            f"  - allowed modes: {list(_AERATION_MODES)}\n"
            f"  - do_setpoint.setpoint (aerobic DO) in [{ctx.get('do_floor', _DO_FLOOR)}, {ctx.get('do_high')}] mg/L\n"
            f"  - nh4_based.setpoint (target effluent NH4) in [1.0, {round(0.9*(ctx.get('nh4_permit') or 5.0),1)}] mg/L (keep margin below permit)\n"
            "  - intermittent.duty_cycle in [0.3, 0.9], cycle_period in [3, 9] h\n"
            "  - always_on.multiplier in [0.3, 1.2]\n"
            "Only ADD points you think the sweep is missing. Treat the direction below "
            "as ADVISORY context, NOT an instruction to skew the set toward higher or "
            f"lower aeration (current: {ctx.get('direction')}; avg DO={ctx.get('avg_do')}, "
            f"effluent NH4={eq.get('NH4_N_mg_L')} vs permit {ctx.get('nh4_permit')}).\n"
            f"PER-TANK DO: {[f'{k}={v}' for k, v in pp.items() if k.endswith('_DO_mg_L')]}\n"
            f"RULE CANDIDATES:\n{json.dumps([c['label'] for c in cands], default=str)}\n\n"
            "Return STRICT JSON, no prose:\n"
            '{ "candidates": [ {"mode":"do_setpoint","params":{"setpoint":1.5}},'
            ' {"mode":"intermittent","params":{"duty_cycle":0.5,"cycle_period":6}},'
            ' {"mode":"always_on","params":{"multiplier":0.7}} ] }'
        )
        try:
            parsed = self._parse_llm_json(self.llm.invoke(prompt).content)
        except Exception as e:
            warnings.append(f"Aeration candidate LLM refinement failed: {e}")
            return cands
        items = parsed.get("candidates") if isinstance(parsed, dict) else None
        if not isinstance(items, list) or not items:
            return cands
        refined = self._validate_aeration_candidates(items, ctx, warnings)
        if not refined:
            return cands
        # UNION rather than REPLACE: the LLM may ADD candidates but must not strip the
        # deterministic energy-saving anchors (the low end of the full-range sweep).
        # Otherwise the LLM — cued by a "protect" direction from a possibly corrupted
        # baseline — can silently drop the lower-energy setpoints, forcing an
        # upward-only search even when a lower aeration already complies.
        merged: List[Dict[str, Any]] = []
        seen = set()
        for c in list(cands) + list(refined):
            if c["label"] not in seen:
                seen.add(c["label"])
                merged.append(c)
        return merged

    def _validate_aeration_candidates(self, items: List[Any], ctx: Dict[str, Any],
                                      warnings: List[str]) -> List[Dict[str, Any]]:
        """Coerce LLM candidate dicts to valid {label, modifiers}, clamped to bounds."""
        do_hi  = ctx.get("do_high") or 2.2
        do_lo  = ctx.get("do_floor") or _DO_FLOOR
        nh4_hi = round(0.9 * (ctx.get("nh4_permit") or 5.0), 1)
        out: List[Dict[str, Any]] = []
        seen = set()
        for it in items:
            if not isinstance(it, dict):
                continue
            mode = str(it.get("mode", "")).strip()
            p    = it.get("params", {}) if isinstance(it.get("params"), dict) else {}
            if mode not in _AERATION_MODES:
                warnings.append(f"LLM proposed disallowed aeration mode '{mode}' — dropped")
                continue
            if mode == "do_setpoint":
                sp = self._as_number(p.get("setpoint"))
                if sp is None:
                    continue
                sp = round(max(do_lo, min(do_hi, sp)), 2)
                cp, label = {"setpoint": sp}, f"aeration:do_setpoint@{sp:g}"
            elif mode == "nh4_based":
                sp = self._as_number(p.get("setpoint"))
                if sp is None:
                    continue
                sp = round(max(1.0, min(nh4_hi, sp)), 1)
                cp, label = {"setpoint": sp}, f"aeration:nh4_based@{sp:g}"
            elif mode == "intermittent":
                d  = self._as_number(p.get("duty_cycle"))
                pr = self._as_number(p.get("cycle_period")) or 6.0
                if d is None:
                    continue
                d  = round(max(0.3, min(0.9, d)), 2)
                pr = round(max(3.0, min(9.0, pr)), 1)
                cp, label = {"duty_cycle": d, "cycle_period": pr}, f"aeration:intermittent@d{d:g}p{pr:g}"
            else:  # always_on
                m = self._as_number(p.get("multiplier"))
                if m is None:
                    continue
                m = round(max(0.3, min(1.2, m)), 2)
                cp, label = {"multiplier": m}, f"aeration:always_on@{m:g}"
            if label in seen:
                continue
            seen.add(label)
            out.append({"label": label,
                        "modifiers": {"aeration_mode": {"control_mode": mode, "control_params": cp}}})
        return out

    # Stage C: dimension-specific grids

    def _build_dim_grid(self, dim: str, da: DimensionAssessment,
                         carried_modifiers: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Build the config list for tuning a single dimension on top of
        `carried_modifiers` (best from prior dimensions in the greedy order).

        Non-numeric test values are skipped defensively: LLM augmentation can
        inject dicts or mode-name strings (e.g. 'do_setpoint') into test_values,
        and _modifier_for would otherwise crash on float(val).
        """
        grid: List[Dict[str, Any]] = []
        for raw_val in da.test_values:
            val = self._as_number(raw_val)
            if val is None:
                logger.debug(f"Skipping non-numeric test value for '{dim}': {raw_val!r}")
                continue
            cfg_modifiers = self._merge_modifiers(carried_modifiers,
                                                   self._modifier_for(dim, val))
            label = f"{dim}={self._fmt(val)}"
            if carried_modifiers:
                label += f" | carried={self._fmt_modifiers(carried_modifiers)}"
            grid.append({"label": label, "modifiers": cfg_modifiers})
        return grid

    def _default_test_values(self, dim: str, direction: Optional[str],
                             opt: Dict[str, Any]) -> List[float]:
        """Direction-appropriate fallback grid, mirroring the rule-based defaults
        in _assess_*. Used when a dimension is flagged non-ok but no numeric
        test_values survive (e.g. the LLM flipped an 'ok' verdict without giving
        usable values), so a flagged dimension is never left with an empty grid."""
        if dim == "aeration":
            return [1.1, 1.25, 1.4, 1.6] if direction == "increase" else [0.6, 0.7, 0.8, 0.9]
        if dim == "srt":
            lo, hi = self._parse_range(opt.get("srt_guidance", {}).get("range_days"),
                                       default=(8.0, 12.0))
            if direction == "increase":
                return [hi, hi + 3, hi + 6]
            return [max(lo - 2, 5), lo, (lo + hi) / 2]
        if dim == "ras":
            lo, hi = self._parse_range(opt.get("ras_guidance", {}).get("range_ratio"),
                                       default=(0.5, 2.0))
            mid = (lo + hi) / 2
            if direction == "increase":
                return [mid, hi - 0.3, hi]
            return [lo, mid]
        return []

    def _full_range_test_values(self, dim: str, opt: Dict[str, Any]) -> List[float]:
        """A spread of points across the dimension's guidance range, used when a
        dimension is EXPLICITLY requested but the assessment judged it 'ok' (no
        direction → no grid). Lets 'optimise just RAS / SRT' actually sweep the
        range instead of returning baseline-only."""
        if dim == "aeration":
            return [0.8, 0.9, 1.0, 1.1, 1.2]   # airflow multipliers around current
        if dim == "srt":
            lo, hi = self._parse_range(opt.get("srt_guidance", {}).get("range_days"),
                                       default=(8.0, 12.0))
        elif dim == "ras":
            lo, hi = self._parse_range(opt.get("ras_guidance", {}).get("range_ratio"),
                                       default=(0.5, 2.0))
        else:
            return []
        n = 5
        step = (hi - lo) / (n - 1) if n > 1 and hi > lo else 0
        return [round(lo + step * i, 3) for i in range(n)]

    @staticmethod
    def _span(lo: float, hi: float, n: int) -> List[float]:
        """n evenly-spaced points across [lo, hi], DESCENDING, rounded to 2 dp.
        Used to sweep an aeration mode over its full allowed band so the compliant
        min-objective pick can settle on the least-aeration operating point."""
        if n <= 1 or hi <= lo:
            return [round(hi, 2)]
        step = (hi - lo) / (n - 1)
        return [round(hi - step * i, 2) for i in range(n)]

    @staticmethod
    def _resolve_do_floor(opt: Dict[str, Any]) -> float:
        """Lowest DO setpoint the search will trial. Configurable per plant via
        optimisation.aeration_control_modes.do_setpoint.min_setpoint (mg/L); falls
        back to the module default _DO_FLOOR (0.8 mg/L, relaxed nitrification floor).
        Below ~0.8 mg/L nitrification is DO-limited and N2O production rises, so this
        floor guards the search from picking a 'cheap' but non-compliant / high-N2O
        operating point — lower it only if the model's low-DO N2O behaviour is trusted."""
        try:
            v = (((opt or {}).get("aeration_control_modes") or {})
                 .get("do_setpoint", {}) or {}).get("min_setpoint")
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        except Exception:
            pass
        return _DO_FLOOR

    @staticmethod
    def _modifier_for(dim: str, val: Any) -> Dict[str, Any]:
        if dim == "aeration":
            return {"aeration_multiplier": float(val)}
        if dim == "srt":
            return {"extra_params": {"SRT": float(val)}}
        if dim == "ras":
            return {"extra_params": {"ras_ratio": float(val)}}
        raise ValueError(f"Unknown dimension '{dim}'")

    @staticmethod
    def _merge_modifiers(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two modifier dicts; `extra_params` is dict-merged, others overwrite."""
        out = dict(base)
        for k, v in new.items():
            if k == "extra_params" and isinstance(v, dict):
                merged = dict(out.get("extra_params", {}))
                merged.update(v)
                out["extra_params"] = merged
            else:
                out[k] = v
        return out

    # Stage C': scoring

    def _score_grid(self, data_ref: Optional[str], duration: int,
                     grid: List[Dict[str, Any]],
                     warnings: List[str]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for cfg in grid:
            label     = str(cfg.get("label", "unnamed"))
            modifiers = cfg.get("modifiers", {}) or {}
            sim       = self._run_sim(data_ref, duration, modifiers)
            if not sim.get("simulation_successful"):
                warnings.append(f"Config '{label}' simulation failed: {sim.get('error','unknown')}")
                continue
            out.append(self._score_sim_result(label, modifiers, sim))
        return out

    def _score_sim_result(self, label: str, modifiers: Dict[str, Any],
                           sim: Dict[str, Any]) -> Dict[str, Any]:
        results_ref = sim.get("results_ref")
        input_ref   = sim.get("input_data_ref")
        compliance  = sim.get("results", {}).get("compliance_check", {}) or {}
        eq          = sim.get("results", {}).get("effluent_quality", {}) or {}
        # Energy reads the AirFlow_* INPUT columns (sim results have none) and must
        # reflect THIS config's modifiers (e.g. aeration_multiplier), so rebuild the
        # modified input the sim actually used. Carbon needs N2O (results) + Inflow.
        # Energy reads AirFlow from the side that actually carries this config's
        # airflow: for a control-MODE candidate the tool writes the mode's schedule
        # into the RESULTS frame; for predict_result configs it is the (scaled)
        # INPUT. Carbon reads N2O+Inflow from the same frame.
        if modifiers.get("aeration_mode"):
            energy_src = results_ref
        else:
            energy_src = self._modified_input_ref(input_ref, modifiers)
        energy_kwh = self._safe_call_energy(energy_src, modifiers)
        ghg        = self._safe_call_carbon(results_ref, energy_src, energy_kwh) or {}

        return {
            "label":     label,
            "modifiers": modifiers,
            "scores": {
                "energy_kwh":         energy_kwh,
                "ghg_kg_CO2eq":       ghg.get("total"),        # total = elec + process
                "ghg_process_kg":     ghg.get("process"),      # N2O + CH4 (2nd Pareto axis)
                "ghg_elec_kg":        ghg.get("electricity"),  # = energy x grid factor
                "compliant":          1.0 if compliance.get("overall_compliant") else 0.0,
                "effluent_TN_mg_L":   self._safe_num(eq.get("TN_mg_L")),
                "effluent_NH4_mg_L":  self._safe_num(eq.get("NH4_N_mg_L")),
                "effluent_COD_mg_L":  self._safe_num(eq.get("COD_mg_L")),
            },
            "refs": {"results_ref": results_ref,
                     "input_data_ref": sim.get("input_data_ref")},
        }

    @staticmethod
    def _safe_num(v: Any) -> Optional[float]:
        return float(v) if isinstance(v, (int, float)) else None

    def _pick_best_for_dim(self, dim_scored: List[Dict[str, Any]],
                            baseline_scored: Dict[str, Any],
                            objective: str = _DEFAULT_OBJECTIVE) -> Optional[Dict[str, Any]]:
        """
        Among the configs scored for one dimension, prefer compliant ones with the
        best value of the requested OBJECTIVE (⑤). Return None if every config is
        worse than a compliant baseline.
        """
        compliant = [c for c in dim_scored if c["scores"]["compliant"] >= 1.0]
        pool = compliant if compliant else dim_scored
        if not pool:
            return None

        base = baseline_scored["scores"]

        def key(c):
            return (
                0 if c["scores"]["compliant"] >= 1.0 else 1,
                self._objective_value(c["scores"], base, objective),
            )

        best = min(pool, key=key)
        # Don't carry forward a worse-than-baseline pick if baseline was compliant
        if (baseline_scored["scores"]["compliant"] >= 1.0
                and best["scores"]["compliant"] < 1.0):
            return None
        return best

    @staticmethod
    def _objective_value(sc: Dict[str, Any], base: Dict[str, Any], objective: str) -> float:
        """Scalar to MINIMISE for the given objective, expressed as a ratio to
        baseline so energy and GHG are comparable in 'balanced' mode.
          energy   → total electricity (kWh)
          ghg      → total CO2-eq (electricity + process)
          balanced → equal blend of energy (electricity) and TOTAL GHG

        The GHG axis is TOTAL CO2-eq (electricity + process), NOT process/N2O
        alone. 'balanced' considers BOTH total GHG and energy/electricity.
        (User override: use total GHG, not process GHG.)"""
        def ratio(k: str) -> float:
            v = sc.get(k)
            if v is None:
                return float("inf")
            bv = base.get(k)
            return v / bv if bv else float(v)
        if objective == "energy":
            return ratio("energy_kwh")
        if objective == "ghg":
            return ratio("ghg_kg_CO2eq")
        # balanced: consider BOTH total GHG and energy/electricity
        return 0.5 * ratio("energy_kwh") + 0.5 * ratio("ghg_kg_CO2eq")

    # Stage D: Pareto front.
    # Compliance is a HARD CONSTRAINT, not a co-equal objective: a config that
    # breaches the permit must never appear as a 'best' option. So we restrict the
    # front to COMPLIANT configs whenever any exist, and only fall back to the full
    # set (least-bad trade-off, flagged by the caller) when nothing is compliant.
    # Within that compliant pool the recommendation minimises TOTAL GHG
    # (electricity + process CO2-eq). The reporting front is drawn on
    # (energy ↓, total GHG ↓); since electricity ≈ energy × grid factor, the two
    # axes are partly collinear and the front tends to collapse toward the single
    # lowest-total-GHG point — which is exactly the intended selection.
    # (Overrides the earlier process-GHG-only objective.)

    def _pareto_front(self, scored: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cmp = [s for s in scored
               if s["scores"].get("energy_kwh") is not None
               and s["scores"].get("ghg_kg_CO2eq") is not None]
        compliant = [s for s in cmp if s["scores"].get("compliant", 0) >= 1.0]
        pool = compliant if compliant else cmp     # compliance-first; fall back if none
        front: List[Dict[str, Any]] = []
        for a in pool:
            dominated = False
            for b in pool:
                if a is b:
                    continue
                if self._dominates(b["scores"], a["scores"]):
                    dominated = True
                    break
            if not dominated:
                front.append(a)
        return front

    @staticmethod
    def _dominates(b: Dict[str, Any], a: Dict[str, Any]) -> bool:
        # Two-axis domination (energy, TOTAL GHG). Compliance is handled by
        # filtering the pool in _pareto_front, so the pool is a single compliance
        # tier here and need not appear in the domination test.
        better_or_equal = (b["energy_kwh"]      <= a["energy_kwh"]
                           and b["ghg_kg_CO2eq"] <= a["ghg_kg_CO2eq"])
        if not better_or_equal:
            return False
        strictly_better = (b["energy_kwh"]      <  a["energy_kwh"]
                           or b["ghg_kg_CO2eq"] <  a["ghg_kg_CO2eq"])
        return strictly_better

    def _strategy_edge_warnings(self, scored: List[Dict[str, Any]],
                                objective: str) -> List[str]:
        """The energy/GHG optimum is usually reached by REDUCING aeration, which
        monotonically raises effluent N. Warn when the recommended (lowest-energy)
        compliant config either trades N-removal headroom for savings or already sits
        close to a permit limit — so a report never presents the energy cut without
        flagging that the strategy operates toward the compliance edge."""
        out: List[str] = []
        compliant = [s for s in scored if s["scores"].get("compliant", 0) >= 1.0]
        if not compliant:
            return out                                  # 'no compliant config' warned elsewhere
        inf = float("inf")
        best = min(compliant, key=lambda c: c["scores"].get("energy_kwh", inf))
        bs = best["scores"]
        permits = (self.plant_config.permit_limits or {}) if self.plant_config else {}

        # Relative margin to each configured permit limit; keep the tightest.
        tight: List[Tuple[float, str, float, float]] = []
        for skey, pkey, name in (("effluent_TN_mg_L",  "effluent_TN_mgL",  "TN"),
                                 ("effluent_NH4_mg_L", "effluent_NH4_mgL", "NH4"),
                                 ("effluent_COD_mg_L", "effluent_COD_mgL", "COD")):
            val, lim = bs.get(skey), permits.get(pkey)
            if isinstance(val, (int, float)) and isinstance(lim, (int, float)) and lim > 0:
                tight.append(((lim - val) / lim, name, val, lim))
        tight.sort()

        # Headroom-trading: is there a more-aerated compliant config with LOWER effluent
        # TN but HIGHER energy? Then `best` deliberately spent N-removal headroom to save.
        tns = [s["scores"].get("effluent_TN_mg_L") for s in compliant
               if isinstance(s["scores"].get("effluent_TN_mg_L"), (int, float))]
        min_tn = min(tns) if tns else None
        trades = (min_tn is not None and isinstance(bs.get("effluent_TN_mg_L"), (int, float))
                  and bs["effluent_TN_mg_L"] > min_tn + 1e-6)

        if tight:
            frac, name, val, lim = tight[0]
            edge = frac < _COMPLIANCE_EDGE_FRAC
            if edge or trades:
                msg = (f"[strategy-edge] The recommended low-energy config '{best['label']}' "
                       f"operates TOWARD the compliance boundary: it lowers aeration to cut "
                       f"energy, and effluent N rises monotonically as aeration drops. "
                       f"Tightest margin is {name}={val:g} vs permit {lim:g} "
                       f"({frac*100:.0f}% headroom left). ")
                if edge:
                    msg += ("This margin is THIN — a load increase, temperature drop, or any "
                            "further aeration reduction is likely to breach the permit. ")
                if trades:
                    msg += (f"A more-aerated compliant config reaches lower effluent N "
                            f"(TN~{min_tn:g}) at higher energy; the recommendation deliberately "
                            f"trades that N-removal headroom for savings. ")
                msg += ("Do not extrapolate further aeration cuts without re-verifying under "
                        "peak load / low temperature, and keep an NH4/DO feedback guard.")
                out.append(msg)
        return out

    # Stage E: LLM explanation + recommendation

    def _llm_explain(self, assessment: Dict[str, DimensionAssessment],
                      scored: List[Dict[str, Any]],
                      pareto: List[Dict[str, Any]],
                      baseline_sim: Dict[str, Any],
                      objective: str = _DEFAULT_OBJECTIVE) -> Dict[str, Any]:
        if self.llm is None:
            return {"summary": "LLM not provided; skipping explanation.",
                    "recommendations": []}

        obj_rule = {
            "energy":   "the user's objective is to MINIMISE ENERGY (electricity). "
                        "Pick the lowest-energy compliant config on the front.",
            "ghg":      "the user's objective is to MINIMISE GHG (total CO2-eq). "
                        "Pick the lowest total-GHG compliant config on the front.",
            "balanced": "the user wants to BALANCE energy and GHG. Note that GHG total "
                        "= electricity (∝ energy) + process (N2O+CH4); the real trade-off "
                        "is energy vs PROCESS GHG (N2O). Pick the best compromise.",
        }.get(objective, "balance energy and GHG.")

        prompt = (
            "You are advising a wastewater plant operator on control optimisation. "
            "A targeted search has been run based on a per-dimension assessment of "
            "the current operation.\n\n"
            f"OBJECTIVE: {obj_rule}\n\n"
            "Each config's scores carry: energy_kwh, ghg_kg_CO2eq (total), "
            "ghg_process_kg (N2O+CH4 — the part NOT explained by electricity), and "
            "ghg_elec_kg (electricity, ∝ energy). Explain the trade-off in 2-3 sentences "
            "and recommend ONE configuration FROM THE PARETO FRONT, consistent with the "
            "objective above. COMPLIANCE IS A HARD CONSTRAINT: never recommend a config "
            "with compliant=0 if any compliant option exists on the front.\n\n"
            f"ASSESSMENT:\n{json.dumps({k: v.to_dict() for k, v in assessment.items()}, indent=2, default=str)}\n\n"
            f"ALL SCORED CONFIGS:\n{json.dumps([{'label': s['label'], 'modifiers': s['modifiers'], 'scores': s['scores']} for s in scored], indent=2, default=str)}\n\n"
            f"PARETO FRONT (labels): {[s['label'] for s in pareto]}\n\n"
            f"ALLOWED ACTIONS: {sorted(_ALLOWED_ACTIONS)}\n\n"
            "Return STRICT JSON, no prose:\n"
            "{\n"
            '  "summary": "2-3 sentences explaining the trade-off",\n'
            '  "recommendations": [\n'
            '    {"action": "apply_config", "target_value": "<config label from Pareto front>",\n'
            '     "expected_effect": "...", "risk": "...", "confidence": 0.0-1.0}\n'
            "  ]\n"
            "}"
        )

        try:
            raw = self.llm.invoke(prompt).content
        except Exception as e:
            logger.warning(f"Optimise LLM call failed: {e}")
            return {"summary": f"LLM call failed: {e}", "recommendations": []}
        return self._parse_llm_json(raw)

    # Recommendation coercion

    def _coerce_recommendations(self, raw_recs: List[Any],
                                  scored: List[Dict[str, Any]],
                                  warnings: List[str]) -> List[Recommendation]:
        valid_labels = {s["label"] for s in scored}
        out: List[Recommendation] = []
        for item in raw_recs or []:
            if not isinstance(item, dict):
                continue
            action = str(item.get("action", "")).strip()
            if action not in _ALLOWED_ACTIONS:
                warnings.append(f"LLM proposed disallowed action '{action}' — dropped")
                continue
            target = item.get("target_value")
            if action == "apply_config" and target not in valid_labels:
                warnings.append(f"LLM picked unknown config '{target}' — dropped")
                continue
            out.append(Recommendation(
                action          = action,
                target_value    = target,
                expected_effect = str(item.get("expected_effect", "")),
                risk            = str(item.get("risk", "")),
                confidence      = float(item.get("confidence", 0.5)),
            ))
        return out

    # Result assembly

    def _build_result(self, assessment: Dict[str, DimensionAssessment],
                       baseline_scored: Dict[str, Any],
                       scored_all: List[Dict[str, Any]],
                       pareto: List[Dict[str, Any]],
                       analysis: Dict[str, Any],
                       recs: List[Recommendation],
                       warnings: List[str],
                       dims_tuned: List[str],
                       objective: str = _DEFAULT_OBJECTIVE) -> SkillResult:
        findings: List[str] = []
        for dim in _DIMENSION_PRIORITY:
            da = assessment.get(dim)
            if da is None:
                # Legacy explicit-grid path passes assessment={} — there are no
                # per-dimension verdicts to report; skip rather than KeyError.
                continue
            findings.append(
                f"[{dim}] {da.verdict.upper()} ({da.source}): "
                + ("; ".join(da.evidence) if da.evidence else "no evidence")
            )

        def _r(v, n=1):
            return v if v is None else round(v, n)
        for s in scored_all:
            sc = s["scores"]
            findings.append(
                f"  {s['label']}: energy={_r(sc.get('energy_kwh'))} kWh, "
                f"GHG_total={_r(sc.get('ghg_kg_CO2eq'),2)} "
                f"(process={_r(sc.get('ghg_process_kg'),2)}, "
                f"elec={_r(sc.get('ghg_elec_kg'),2)}) kgCO2eq, "
                f"compliant={'Y' if sc['compliant'] else 'N'}"
            )

        if dims_tuned:
            summary_lead = f"[objective={objective}] Tuned {' → '.join(dims_tuned)} " \
                           f"(single-pass greedy); "
        else:
            summary_lead = f"[objective={objective}] No dimension needed adjustment " \
                           f"(sanity grid confirms); "
        summary = summary_lead + (analysis.get("summary") or
                                   f"{len(scored_all)} configs scored, {len(pareto)} on Pareto front.")

        evidence = {
            "objective":           objective,
            "assessment":          {k: v.to_dict() for k, v in assessment.items()},
            "dimensions_tuned":    dims_tuned,
            "scored":              [{"label": s["label"], "modifiers": s["modifiers"],
                                      "scores": s["scores"]} for s in scored_all],
            "pareto_front_labels": [s["label"] for s in pareto],
            "results_refs":        {s["label"]: s["refs"].get("results_ref")
                                     for s in scored_all},
        }
        confidence = recs[0].confidence if recs else (0.7 if dims_tuned else 0.5)
        return SkillResult(
            summary         = summary,
            findings        = findings,
            recommendations = recs,
            evidence        = evidence,
            confidence      = confidence,
            warnings        = warnings,
        )

    # Legacy explicit-grid path

    def _run_explicit_grid(self, data_ref: Optional[str], duration: int,
                            configs: List[Dict[str, Any]],
                            warnings: List[str],
                            objective: str = _DEFAULT_OBJECTIVE) -> SkillResult:
        """Backward-compatible path: caller supplies the exact configs to test."""
        scored = self._score_grid(data_ref, duration, configs, warnings)
        if not scored:
            return SkillResult(
                summary="All caller-supplied configurations failed to simulate.",
                warnings=warnings,
                confidence=0.0,
            )
        pareto   = self._pareto_front(scored)
        if not any(s["scores"].get("compliant", 0) >= 1.0 for s in scored):
            warnings.append(
                "No supplied configuration met the discharge permit — the Pareto front "
                "shows least-bad NON-COMPLIANT trade-offs only.")
        analysis = (self._llm_explain({}, scored, pareto, {}, objective)
                    if self.llm is not None else {"summary": "", "recommendations": []})
        recs     = self._coerce_recommendations(analysis.get("recommendations", []),
                                                  scored, warnings)
        return self._build_result({}, scored[0], scored, pareto, analysis, recs,
                                   warnings, dims_tuned=["(explicit grid)"], objective=objective)

    # Tool helpers (energy / carbon)

    def _modified_input_ref(self, input_ref: Optional[str],
                            modifiers: Dict[str, Any]) -> Optional[str]:
        """Rebuild the modified model input (scaled AirFlow / Inflow) implied by a
        config's column multipliers/offsets, so energy/carbon reflect the actual
        change. predict_result modifies the input internally but returns the
        ORIGINAL ref, so without this every config would score baseline energy.
        Returns the original ref when there are no column multipliers/offsets."""
        if not input_ref:
            return None
        mult = {k: v for k, v in (modifiers or {}).items()
                if k.endswith("_multiplier") or k.endswith("_offset")}
        if not mult:
            return input_ref
        try:
            from data_manager import data_manager
            from tools.load_data import modify_input_data
            inp = data_manager.get_dataframe(input_ref)
            if inp is None:
                return input_ref
            mod = modify_input_data(inp, mult)
            return data_manager.store_dataframe(mod, f"optimise scaled input {mult}")
        except Exception as e:
            logger.debug(f"_modified_input_ref failed: {e}")
            return input_ref

    def _safe_call_energy(self, input_ref: Optional[str],
                          modifiers: Optional[Dict[str, Any]] = None) -> Optional[float]:
        # Aeration energy reads AirFlow_* columns → must be the INPUT (sim results
        # have only state columns S*/X*, no AirFlow). RAS-pump / WAS energy, however,
        # depend on ras_ratio / SRT, which are NOT columns — pass the candidate's
        # values through so energy reflects this scenario, not the bundle defaults.
        if not input_ref:
            return None
        payload: Dict[str, Any] = {"data_ref": input_ref}
        ep = (modifiers or {}).get("extra_params", {}) or {}
        if ep.get("ras_ratio") is not None:
            payload["ras_ratio"] = ep["ras_ratio"]
        if ep.get("SRT") is not None:
            payload["srt_days"] = ep["SRT"]
        try:
            from tools.energy_calculation import calculate_energy_consumption
            out = calculate_energy_consumption(payload)
            if out.get("status") == "success":
                return float(out["energy_summary"]["total_energy_kwh"])
        except Exception as e:
            logger.debug(f"energy_calculation failed: {e}")
        return None

    def _safe_call_carbon(self, results_ref: Optional[str],
                          input_ref: Optional[str] = None,
                          energy_kwh: Optional[float] = None) -> Optional[Dict[str, float]]:
        # Carbon needs N2O state (results) AND Inflow (CH4 IPCC). Sim results have
        # N2O but no Inflow, so merge Inflow from the input before calling. Read the
        # actual return key: carbon_footprint_summary.total_co2_equivalent_kg.
        # Pass the already-computed plant electricity (scenario-correct) as scope2 so
        # GHG includes electricity AND reflects ras_ratio/SRT — the results frame has
        # no AirFlow columns, so letting carbon recompute energy would yield scope2=0.
        if not results_ref:
            return None
        try:
            from data_manager import data_manager
            from tools.carbon_footprint import calculate_carbon_footprint
            res = data_manager.get_dataframe(results_ref)
            if res is None:
                return None
            ref = results_ref
            # Carbon needs Inflow (CH4 IPCC) AND the AirFlow_* inputs (N2O stripping
            # reconstructs kla_val = k*dt*airflow^n). predict_result sim frames carry
            # neither, so merge both from the input/energy frame, which does.
            if input_ref:
                inp = data_manager.get_dataframe(input_ref)
                if inp is not None:
                    add_cols = []
                    if "Inflow" not in res.columns and "Inflow" in inp.columns:
                        add_cols.append("Inflow")
                    add_cols += [c for c in inp.columns
                                 if c.startswith("AirFlow") and c not in res.columns]
                    if add_cols:
                        n = min(len(res), len(inp))
                        merged = res.iloc[:n].copy()
                        for c in add_cols:
                            merged[c] = inp[c].to_numpy()[:n]
                        ref = data_manager.store_dataframe(
                            merged, "optimise carbon input (results+Inflow)")
            payload: Dict[str, Any] = {"data_ref": ref}
            if energy_kwh is not None:
                payload["electricity_kwh"] = energy_kwh
            out = calculate_carbon_footprint(payload)
            if out.get("status") == "success":
                cs = out.get("carbon_footprint_summary", {}) or {}
                total = cs.get("total_co2_equivalent_kg")
                if total is not None:
                    # process = Scope-1 (N2O + CH4); electricity = Scope-2. The
                    # PROCESS term (driven by N2O) is the GHG axis that is NOT
                    # collinear with energy, so it is the real 2nd Pareto objective.
                    return {
                        "total":       float(total),
                        "process":     float(cs.get("scope1_total_kg_co2eq") or 0.0),
                        "electricity": float(cs.get("scope2_total_kg_co2eq") or 0.0),
                    }
        except Exception as e:
            logger.debug(f"carbon_footprint failed: {e}")
        return None

    # Parsing helpers

    def _parse_llm_json(self, raw: str) -> Dict[str, Any]:
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except Exception as e:
            logger.debug(f"Optimise LLM JSON parse error: {e}; raw={raw[:300]}")
            return {}

    @staticmethod
    def _parse_range(s: Optional[str],
                      default: Tuple[float, float]) -> Tuple[float, float]:
        """Parse yaml strings like '8-12' or '0.5-2.0'. Returns (lo, hi)."""
        if not s or not isinstance(s, str):
            return default
        m = re.match(r"\s*([\d.]+)\s*[-–]\s*([\d.]+)", s)
        if not m:
            return default
        try:
            return float(m.group(1)), float(m.group(2))
        except Exception:
            return default

    @staticmethod
    def _parse_do_upper_bound(opt: Dict[str, Any]) -> Optional[float]:
        """
        Pull a representative DO upper bound from
        plant_config.optimisation.aeration_control_modes.do_setpoint.recommended_setpoints,
        which looks like {AE1: "1.5-2.0 mg/L", ...}. Use the largest upper bound.
        """
        modes = opt.get("aeration_control_modes", {}) or {}
        do_mode = modes.get("do_setpoint", {}) or {}
        setpoints = do_mode.get("recommended_setpoints", {}) or {}
        highs: List[float] = []
        for v in setpoints.values():
            if not isinstance(v, str):
                continue
            m = re.search(r"[-–]\s*([\d.]+)", v)
            if m:
                try:
                    highs.append(float(m.group(1)))
                except Exception:
                    pass
        return max(highs) if highs else None

    @staticmethod
    def _as_number(v: Any) -> Optional[float]:
        """Coerce a single test value to float, or None if it isn't numeric.
        Guards against LLM-supplied dicts / mode-name strings in test_values."""
        if isinstance(v, bool):          # bool is an int subclass — reject explicitly
            return None
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            try:
                return float(v.strip())
            except (ValueError, AttributeError):
                return None
        return None

    @classmethod
    def _coerce_numeric_list(cls, vals: Any) -> List[float]:
        """Filter a list down to the values that coerce to float; [] otherwise."""
        if not isinstance(vals, list):
            return []
        return [n for n in (cls._as_number(v) for v in vals) if n is not None]

    @staticmethod
    def _fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:g}"
        return str(v)

    @classmethod
    def _fmt_modifiers(cls, mods: Dict[str, Any]) -> str:
        parts: List[str] = []
        for k, v in mods.items():
            if k == "extra_params" and isinstance(v, dict):
                parts.extend(f"{kk}={cls._fmt(vv)}" for kk, vv in v.items())
            else:
                parts.append(f"{k}={cls._fmt(v)}")
        return ",".join(parts)
