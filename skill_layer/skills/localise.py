"""
skill_layer/skills/localise.py

Model localisation for a wastewater plant: stand up a model from xlsx,
quantify how well it matches historical SCADA data, optionally calibrate
the kinetic parameter families that look off.

Flow:
  Stage 0  Ensure model exists (get_or_build_model triggers xlsx → Python
           code generation if not already cached).
  Stage A  Validate historical_data_ref + extract measured effluent columns.
  Stage B  Run a baseline simulation, compute per-metric fit_stats (mean
           comparison against measured means).
  Stage C  LLM interprets fit quality and recommends which calibratable
           parameter family (or none) is most likely off, constrained to
           the _ALLOWED_ACTIONS enum.
  Stage D  (if calibrate=True) Call tools/calibration.calibrate_kinetics for
           each LLM-recommended calibratable family, optionally persisting
           tuned values to plant_config.yaml.kinetic_overrides.
  Stage E  (if calibrate=True) Re-run the baseline simulation under the tuned
           parameters and compute fit_stats_after for before/after comparison.
  Stage F  Assemble SkillResult.

Division of labour:
  Program — Stage 0, A, B, D, E. All numerical work.
  LLM     — Stage C only. Constrained to _ALLOWED_ACTIONS.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from skill_layer.base import Recommendation, Skill, SkillResult

logger = logging.getLogger(__name__)


# Metric resolution is driven by ww_model_config*.xlsx -> Sensors via the shared
# resolver `find_measured_column` in tools/calibration. `_METRIC_SENSOR_SPEC`
# (also in calibration) defines metric -> (measures, tank) and is the only place
# that bridges prediction-result keys to physical sensor types.
from tools.calibration import (
    find_measured_column, _METRIC_SENSOR_SPEC, _build_measured_profile,
)

# Which dict in the prediction result envelope each metric lives in.
_METRIC_LOCATION: Dict[str, str] = {
    "NH4_N_mg_L":      "effluent_quality",
    "NO3_mg_L":        "effluent_quality",
    "TN_mg_L":         "effluent_quality",
    "COD_mg_L":        "effluent_quality",
    "avg_AE1_DO_mg_L": "process_performance",
    "avg_AE2_DO_mg_L": "process_performance",
}

# Max allowed drop in a DO probe's fit_score (0-1) after a downstream stage
# before the staged plan flags a cross-stage DO regression (see _run_staged_plan).
_DO_REGRESSION_DROP = 0.05

# Calibratable parameter families (must match tools/calibration.py).
_CALIBRATABLE_FAMILIES = {
    "AOB_kinetics", "NOB_kinetics", "heterotroph", "oxygen_transfer", "nitrate",
    "nitrate_nitrite", "nitrate_nitrite_ho", "n2o",
}

# Constrained action enum the LLM can propose.
# investigate_<family>  -> caller may invoke calibrate_kinetics on this family
# monitor               -> fit is acceptable, no calibration needed
# escalate              -> suspected geometry / inlet sensor / external issue
# (calibration cannot fix); human operator action
_ALLOWED_ACTIONS = {f"investigate_{fam}" for fam in _CALIBRATABLE_FAMILIES} | {
    "monitor", "escalate",
}

# Built-in default calibration workflow for localise.
#
# Calibration is hierarchical (aeration/physical transfer first, then nitrogen
# kinetics, then N2O) — each stage's fit depends on the prior being correct, so we
# run an ordered, staged plan rather than one combined optimisation. This is the
# localise skill's DEFAULT workflow: it runs whenever the active plant config does
# NOT define its own calibration_plan (and no plan is passed explicitly). When a
# plant declares calibration_plan, it OVERRIDES this default entirely.
#
# The default is built ADAPTIVELY per plant in _build_default_plan() so it spans
# the full DO -> Nitrogen -> N2O workflow while degrading gracefully to whatever
# data the plant actually has — a family whose data is absent is SKIPPED with a
# note, never a hard error:
#   DO       -> oxygen_transfer (KLa) via scalar avg_AE*_DO means.
#   Nitrogen -> if grab-sample profiles exist (calibration_sampling): profile fit
#               AOB_kinetics[NH] + nitrate_nitrite[NO3,NO2]; else scalar means
#               AOB_kinetics[NH4] + NOB_kinetics[NO3].
#   N2O      -> n2o trajectory fit against every declared+resolvable N2O probe
#               ("N2O@<tank>"); skipped if no N2O probe resolves in the data.
#
# _SCALAR_DEFAULT_PLAN is the minimal floor (no plant calibration data at all):
# the family-only stages each fall back to their _DEFAULT_TARGET_METRICS scalar
# means in tools/calibration.py.
_SCALAR_DEFAULT_PLAN: List[Dict[str, Any]] = [
    {"stage": "DO",       "families": ["oxygen_transfer"]},
    {"stage": "Nitrogen", "families": ["AOB_kinetics", "NOB_kinetics"]},
]

# Maps a calibration-target sensor's Measures value to (parameter family, stage
# name, stage order). This is how the xlsx Sensors-sheet "Fit Method" directives
# are turned into a default STAGED plan: each marked sensor contributes a target
# to its family's stage, and stages run in ascending `order` (textbook ASM
# calibration order: physical transfer -> carbon -> nitrogen -> N2O). A Measures
# value not listed here has no default family mapping — such a target must be
# declared explicitly in a plant_config calibration_plan instead.
_MEASURE_TO_FAMILY: Dict[str, Tuple[str, str, int]] = {
    "DO":  ("oxygen_transfer", "DO",       1),
    "COD": ("heterotroph",     "Carbon",   2),
    "NH4": ("AOB_kinetics",    "Nitrogen", 3),
    "NO3": ("NOB_kinetics",    "Nitrogen", 3),
    "N2O": ("n2o",             "N2O",      4),
}


class LocaliseSkill(Skill):
    name = "localise"
    description = (
        "Stand up and localise a plant model from its xlsx config. Assesses how well the "
        "model matches historical SCADA effluent data and (optionally) calibrates kinetic "
        "parameter families that show drift. Call when adapting the agent to a new plant "
        "or when simulation outputs persistently drift from observed reality."
    )

    # public

    def run(self,
            historical_data_ref: Optional[str] = None,
            simulation_duration: Optional[int] = None,
            calibrate: bool = False,
            persist_calibrated: bool = False,
            calibration_mode: str = "balanced",
            calibration_workers: Optional[int] = None,
            calibration_plan: Optional[List[Any]] = None,
            **_: Any) -> SkillResult:

        warnings: List[str] = []

        if not historical_data_ref:
            return SkillResult(
                summary="localise needs historical_data_ref (DataFrame with input cols + measured effluent).",
                warnings=["No historical_data_ref provided"],
                confidence=0.0,
            )

        # Stage 0 - ensure model exists / is built from xlsx
        bundle, model_info = self._ensure_model(warnings)
        if bundle is None:
            return SkillResult(
                summary="Stage 0 failed: could not build or load model.",
                warnings=warnings,
                confidence=0.0,
            )

        # Stage A - fetch historical data and extract measured columns
        hist_df = self._fetch_dataframe(historical_data_ref)
        if hist_df is None:
            return SkillResult(
                summary=f"Historical data ref '{historical_data_ref}' not found in data_manager.",
                warnings=[f"data_ref '{historical_data_ref}' missing"],
                confidence=0.0,
            )
        measured = self._extract_measured(hist_df, warnings)
        if not measured:
            return SkillResult(
                summary="No recognised measured effluent columns in historical data.",
                warnings=warnings + [
                    "Declare your measurement columns in ww_model_config*.xlsx → Sensors "
                    f"(canonical names for {sorted(_METRIC_SENSOR_SPEC.keys())})."
                ],
                confidence=0.0,
            )

        # Stage B - baseline sim + fit_stats
        duration = int(simulation_duration or max(7, len(hist_df) // 96))  # 96 samples/day at 15min
        sim_before = self._run_simulation(historical_data_ref, duration)
        if not sim_before.get("simulation_successful"):
            return SkillResult(
                summary="Baseline simulation failed during fit assessment.",
                warnings=warnings + [sim_before.get("error", "unknown error")],
                confidence=0.0,
            )
        fit_before = self._compute_fit(sim_before, measured)

        # Stage C - LLM interprets which families look off
        analysis = self._llm_interpret(fit_before, measured) if self.llm is not None \
                   else {"summary": "LLM not provided; skipping interpretation.",
                         "recommendations": []}

        # Stage D - optional calibration.
        # Two execution modes:
        #   (a) staged plan  - ordered staged workflow. Source priority: the
        #                      calibration_plan arg > plant_config.calibration_plan
        #                      (e.g. WWTP A DO->N->N2O) > the localise built-in
        #                      default (_build_default_plan), which itself prefers
        #                      the xlsx Sensors 'Fit Method' column (mean/trajectory
        #                      per sensor) and otherwise auto-adapts DO->N->N2O to
        #                      the plant's data. A plant's own plan overrides all of
        #                      this. Each stage is persisted before the next so later
        #                      stages calibrate on top of earlier tuned params.
        #   (b) LLM single-round - fallback only if the resolved plan is empty
        #                      (e.g. every stage's families were dropped as
        #                      non-calibratable); the LLM picks families to tune.
        calibration_results: Dict[str, Dict[str, Any]] = {}
        stage_order: List[str] = []
        if calibrate:
            plan = self._resolve_calibration_plan(calibration_plan, hist_df, warnings)
            if plan:
                calibration_results, stage_order = self._run_staged_plan(
                    plan, historical_data_ref, duration, persist_calibrated,
                    calibration_mode, calibration_workers, measured, warnings,
                )
            else:
                target_families = self._extract_calibratable_families(
                    analysis.get("recommendations", []), warnings
                )
                if not target_families:
                    warnings.append(
                        "calibrate=True but no calibration_plan configured and the "
                        "LLM did not recommend any calibratable family; no calibration run."
                    )
                for family in target_families:
                    calibration_results[family] = self._run_calibration(
                        family, historical_data_ref, duration, persist_calibrated,
                        calibration_mode, calibration_workers,
                    )

        # Stage E - re-evaluate fit after successful calibrations
        fit_after: Optional[Dict[str, Dict[str, float]]] = None
        if calibration_results and any(
            r.get("status") == "success" for r in calibration_results.values()
        ):
            sim_after = self._run_simulation(historical_data_ref, duration)
            if sim_after.get("simulation_successful"):
                fit_after = self._compute_fit(sim_after, measured)
            else:
                warnings.append("Post-calibration simulation failed; cannot compute fit_after.")

        # Stage F - assemble result
        recs = self._coerce_recommendations(analysis.get("recommendations", []),
                                              warnings, calibration_results)
        return self._build_result(
            fit_before, fit_after, calibration_results,
            sim_before, analysis, recs, warnings, model_info, calibrate,
            stage_order,
        )

    def prompt_section(self) -> str:
        lines = ["", "=" * 60,
                 "SKILL: localise  (Model localisation + kinetic calibration)",
                 "=" * 60,
                 f"When to invoke: {self.description}",
                 "",
                 "What this skill DOES:",
                 "  1. Ensures a model exists for the active plant (triggers xlsx → Python",
                 "     code generation via model_registry.get_or_build_model if not cached).",
                 "  2. Runs a baseline simulation over the historical window and compares",
                 "     simulated mean against measured mean per recognised metric.",
                 "  3. LLM identifies which CALIBRATABLE family (AOB / NOB / heterotroph /",
                 "     oxygen_transfer) shows the largest gap — or recommends monitor",
                 "     (fit is fine) / escalate (suspected geometry / inlet sensor / external).",
                 "  4. (calibrate=True) Runs a STAGED calibration workflow. Plan source",
                 "     priority: plant_config.calibration_plan > xlsx Sensors 'Fit Method'",
                 "     column (mean/trajectory per sensor -> staged plan by Measures) >",
                 "     auto-adaptive default (DO -> Nitrogen -> N2O, degrading to available",
                 "     data). Each stage persists before the next so later stages tune on",
                 "     top of earlier params. Optionally writes yaml.kinetic_overrides.",
                 "  5. (calibrate=True) Re-runs simulation with tuned params and reports",
                 "     fit-before vs fit-after per metric.",
                 "",
                 "  Notes on this skill's behavior:",
                 "    • Fit method is MEAN comparison only (sim mean vs measured mean over",
                 "      the window). Does NOT validate dynamic / transient response. Time-",
                 "      series alignment is deferred to a future revision.",
                 "    • Calibratable families do not cover geometry (reactor volumes) or",
                 "      inlet_loading (influent sensor values). Those map to action=escalate.",
                 "    • Persist mode (persist_calibrated=True) writes only the block",
                 "      kinetic_overrides: in plant_config.yaml — surgical replacement that",
                 "      preserves comments elsewhere in the file.",
                 "",
                 "Args:",
                 "  historical_data_ref  str   required; DataFrame ref containing input",
                 "                              columns + measured effluent columns (NH4_eff,",
                 "                              NO3_eff, COD_eff, DO_AE1, etc.).",
                 "  simulation_duration  int   optional days; defaults to len(df)//96 (15-min",
                 "                              sampling) clipped to min 7 days.",
                 "  calibrate            bool  default False. If False, skill only reports",
                 "                              fit_stats + LLM commentary. If True, runs a",
                 "                              STAGED calibration workflow (priority: arg >",
                 "                              plant_config.calibration_plan > xlsx Sensors",
                 "                              'Fit Method' column > built-in adaptive default",
                 "                              DO -> Nitrogen -> N2O). Falls back to LLM",
                 "                              single-round only if the resolved plan is empty.",
                 "  persist_calibrated   bool  default False. Forwarded to calibrate_kinetics",
                 "                              as `persist`. Only takes effect when",
                 "                              calibrate=True.",
                 "  calibration_mode     str   default 'balanced'. Compute profile for the",
                 "                              DE optimiser (only matters when calibrate=True):",
                 "                                fast      laptop quick-look (15 iter, 1 core)",
                 "                                balanced  default (30 iter, 1 core)",
                 "                                thorough  workstation (80 iter, ALL cores,",
                 "                                          local polish) — much slower, tighter fit",
                 "                                auto      thorough on >=4-core machines, else balanced",
                 "  calibration_workers  int   optional override of the mode's parallelism:",
                 "                              1 = serial, n = n processes, -1 = all cores.",
                 "                              Multi-core uses PROCESSES (sim is GIL-bound).",
                 "",
                 "Recognised measurement metrics (column resolved via",
                 "ww_model_config*.xlsx → Sensors; canonical first, then raw_column):"]

        bundle  = self.model_bundle
        sensors = (getattr(bundle, "sensors", []) or []) if bundle else []
        for metric, (measures, tank_filter) in _METRIC_SENSOR_SPEC.items():
            match = next(
                (s for s in sensors
                 if isinstance(s, dict) and s.get("measures") == measures
                 and (not tank_filter or s.get("tank") == tank_filter)),
                None,
            )
            if match:
                lines.append(f"  {metric:18s} -> {match.get('canonical','')}"
                             f"  (raw: {match.get('raw_column','')})")
            else:
                tf = f", Tank={tank_filter}" if tank_filter else ""
                lines.append(f"  {metric:18s} -> (no sensor with Measures={measures}{tf})")

        lines += ["",
                  "Action enum semantics (Recommendation.action values):",
                  *(f"  investigate_{fam:18s} run calibrate_kinetics on this family"
                    for fam in sorted(_CALIBRATABLE_FAMILIES)),
                  "  monitor                       fit is acceptable, no calibration needed",
                  "  escalate                      suspected geometry / inlet sensor /",
                  "                                external issue; human operator action.",
                  "",
                  "Invocation examples:",
                  "  • Assess fit only (no calibration):",
                  "      {\"skill\":\"localise\", \"args\":{\"historical_data_ref\":\"df_2\"}}",
                  "",
                  "  • Assess + calibrate, keep tuned values in memory:",
                  "      {\"skill\":\"localise\", \"args\":{\"historical_data_ref\":\"df_2\",",
                  "                                 \"calibrate\":true}}",
                  "",
                  "  • Assess + calibrate + persist to yaml.kinetic_overrides:",
                  "      {\"skill\":\"localise\", \"args\":{\"historical_data_ref\":\"df_2\",",
                  "                                 \"calibrate\":true,",
                  "                                 \"persist_calibrated\":true}}",
                  "",
                  "Self-imposed constraints (will refuse or warn):",
                  "  ✗ No historical_data_ref or ref not in data_manager — refuse.",
                  "  ✗ No measured effluent columns recognised — refuse with column hint list.",
                  "  ✗ Baseline simulation fails — refuse; Stage 0 model is built but caller",
                  "    must fix input data before fit can be assessed.",
                  "  ✗ calibrate=True but LLM only recommends monitor/escalate — no calibration",
                  "    runs; warning issued.",
                  "  ✗ Calibration returns status=error (no improvement over baseline) — that",
                  "    family is NOT persisted even if persist_calibrated=True."]

        return "\n".join(lines)

    # Stage 0: model

    def _ensure_model(self, warnings: List[str]) -> Tuple[Any, Dict[str, Any]]:
        if self.plant_config is None:
            warnings.append("No active plant config; cannot build model.")
            return None, {}
        try:
            from skill_layer.model_registry import get_or_build_model, get_model_info
            bundle = get_or_build_model(self.plant_config)
            return bundle, {
                "plant_id":    bundle.plant_id,
                "xlsx_hash":   bundle.xlsx_hash,
                "n_reactors":  bundle.N_R,
                "n_variables": bundle.N_V,
                "reactor_names": bundle.REACTOR_NAMES,
            }
        except Exception as e:
            warnings.append(f"Model build/load failed: {e}")
            logger.warning(f"Stage 0 failed: {e}")
            return None, {}

    # Stage A: data

    def _fetch_dataframe(self, data_ref: str):
        from data_manager import data_manager
        return data_manager.get_dataframe(data_ref)

    def _extract_measured(self, df: pd.DataFrame,
                            warnings: List[str]) -> Dict[str, float]:
        """For each known metric, resolve its measured column via
        bundle.sensors (canonical → raw fallback) and compute its mean."""
        bundle = self.model_bundle
        out: Dict[str, float] = {}
        for metric in _METRIC_SENSOR_SPEC.keys():
            col = find_measured_column(df.columns, bundle, metric)
            if col is None:
                continue
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if not series.empty:
                out[metric] = float(series.mean())
        if not out:
            warnings.append(
                "No measured effluent columns matched any sensor in "
                "ww_model_config*.xlsx → Sensors."
            )
        return out

    # Stage B: baseline simulation + fit stats

    def _run_simulation(self, data_ref: str, duration_days: int) -> Dict[str, Any]:
        from tools.prediction import predict_result
        return predict_result({
            "input_data":          {"data_ref": data_ref},
            "simulation_duration": duration_days,
        })

    def _compute_fit(self, sim: Dict[str, Any],
                      measured: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        """
        v1: simulated MEAN vs measured MEAN per metric. Returns per-metric
        stats including a 0-1 fit_score (rough surrogate for "close to truth").
        """
        eq = sim.get("results", {}).get("effluent_quality", {}) or {}
        pp = sim.get("results", {}).get("process_performance", {}) or {}
        stats: Dict[str, Dict[str, float]] = {}
        for metric, meas_mean in measured.items():
            location = _METRIC_LOCATION.get(metric, "effluent_quality")
            sim_val = (eq if location == "effluent_quality" else pp).get(metric)
            if not isinstance(sim_val, (int, float)):
                continue
            abs_err = abs(float(sim_val) - meas_mean)
            rel_err = (abs_err / meas_mean * 100) if meas_mean else float("inf")
            # fit_score: 1.0 means simulated == measured; degrades with rel error.
            # Cap so 100% rel error -> 0; better than nothing for ranking metrics.
            score = max(0.0, 1.0 - rel_err / 100.0)
            stats[metric] = {
                "simulated_mean": round(float(sim_val), 4),
                "measured_mean":  round(float(meas_mean), 4),
                "abs_error":      round(float(abs_err), 4),
                "rel_error_pct":  round(float(rel_err), 2),
                "fit_score_0to1": round(float(score), 3),
            }
        return stats

    # Stage C: LLM interpretation

    def _llm_interpret(self, fit_stats: Dict[str, Dict[str, float]],
                        measured: Dict[str, float]) -> Dict[str, Any]:
        if self.llm is None:
            return {"summary": "LLM not provided.", "recommendations": []}

        # Compact context - fit stats are small, no truncation needed
        prompt = (
            "You are calibrating a wastewater plant simulation model against historical "
            "SCADA data. The deterministic fit assessment below shows per-metric "
            "simulated vs measured means. Recommend ONE action per under-fit metric, "
            "using ONLY the allowed action set.\n\n"
            f"FIT STATISTICS (per-metric):\n{json.dumps(fit_stats, indent=2, default=str)}\n\n"
            f"ALLOWED ACTIONS: {sorted(_ALLOWED_ACTIONS)}\n\n"
            "Action semantics:\n"
            "  investigate_AOB_kinetics    NH4 mismatch suggests AOB growth/decay/half-sat off\n"
            "  investigate_NOB_kinetics    NO3 mismatch suggests NOB kinetics off\n"
            "  investigate_heterotroph     COD mismatch suggests heterotroph kinetics off\n"
            "  investigate_oxygen_transfer Aerobic DO mismatch suggests KLa off\n"
            "  monitor                     all metrics fit acceptably (fit_score >= ~0.9)\n"
            "  escalate                    suspected reactor geometry / inlet-sensor /\n"
            "                              external issue; calibration cannot fix\n\n"
            "Return STRICT JSON, no prose:\n"
            "{\n"
            '  "summary": "1-2 sentence fit assessment",\n'
            '  "recommendations": [\n'
            '    {"action": "<from ALLOWED_ACTIONS>", "target_value": "<family or empty>",\n'
            '     "expected_effect": "...", "risk": "...", "confidence": 0.0-1.0}\n'
            "  ]\n"
            "}"
        )

        try:
            raw = self.llm.invoke(prompt).content
        except Exception as e:
            logger.warning(f"Localise LLM call failed: {e}")
            return {"summary": f"LLM call failed: {e}", "recommendations": []}

        return self._parse_llm_json(raw)

    def _parse_llm_json(self, raw: str) -> Dict[str, Any]:
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return {"summary": "Could not parse LLM JSON", "recommendations": []}
        try:
            return json.loads(m.group(0))
        except Exception as e:
            logger.debug(f"Localise LLM JSON parse error: {e}; raw={raw[:300]}")
            return {"summary": f"JSON parse error: {e}", "recommendations": []}

    # Stage D: calibration dispatch

    def _extract_calibratable_families(self, raw_recs: List[Any],
                                         warnings: List[str]) -> List[str]:
        """From LLM recommendations, extract which families are flagged for
        calibration. Drop unknown / non-calibratable actions with warning."""
        out: List[str] = []
        for item in raw_recs or []:
            if not isinstance(item, dict):
                continue
            action = str(item.get("action", "")).strip()
            if action.startswith("investigate_"):
                family = action[len("investigate_"):]
                if family in _CALIBRATABLE_FAMILIES and family not in out:
                    out.append(family)
                elif family not in _CALIBRATABLE_FAMILIES:
                    warnings.append(
                        f"LLM proposed non-calibratable investigate target '{family}' "
                        f"— dropped (allowed: {sorted(_CALIBRATABLE_FAMILIES)})."
                    )
        return out

    def _build_plan_from_sensors(self, hist_df: Optional[pd.DataFrame],
                                  warnings: List[str]) -> List[Dict[str, Any]]:
        """Build a staged calibration plan from the xlsx Sensors sheet's
        "Fit Method" column. Each sensor whose Fit Method is 'mean' or 'trajectory'
        becomes a calibration target; its parameter family + stage + order come
        from _MEASURE_TO_FAMILY (keyed on Measures). Returns [] when no sensor
        declares a Fit Method (caller then uses the auto-adaptive default).

        Target resolution per sensor:
          - in-reactor probe (Tank in REACTOR_NAMES) -> "MEASURE@TANK" (works for
            both mean, via per-tank state-mean, and trajectory, per-point).
          - effluent/clarifier sensor (Tank not a reactor) -> the aggregated scalar
            metric key (e.g. NH4 -> NH4_N_mg_L); MEAN only (no per-tank time series).
        A target whose Measures has no family mapping, whose trajectory request is
        not an in-reactor probe, or whose column is absent from the historical data
        is skipped with a warning (never a hard error)."""
        bundle = self.model_bundle
        sensors = [s for s in (getattr(bundle, "sensors", []) or [])
                   if isinstance(s, dict)
                   and str(s.get("fit_method", "")).strip().lower()
                   in ("mean", "trajectory")]
        if not sensors:
            return []

        reactor_names = set(getattr(bundle, "REACTOR_NAMES", []) or [])
        # measures -> aggregated (tank-agnostic) scalar metric key, for effluent.
        effluent_key = {meas: key for key, (meas, tf) in _METRIC_SENSOR_SPEC.items()
                        if tf is None}

        # stage_name -> {"order": int, "families": {family: {"metrics":[], "trajectories":[]}}}
        stages: Dict[str, Dict[str, Any]] = {}
        for s in sensors:
            cname    = s.get("canonical", "?")
            method   = str(s.get("fit_method", "")).strip().lower()
            measures = str(s.get("measures", "")).strip()
            tank     = str(s.get("tank", "")).strip()

            fam_spec = _MEASURE_TO_FAMILY.get(measures)
            if not fam_spec:
                warnings.append(
                    f"Sensors '{cname}': Fit Method='{method}' but Measures="
                    f"'{measures}' has no default family mapping "
                    f"({sorted(_MEASURE_TO_FAMILY)}); declare it in a plant_config "
                    "calibration_plan. Skipped."
                )
                continue
            family, stage_name, order = fam_spec

            if tank and tank in reactor_names:
                target = f"{measures}@{tank}"
            elif method == "trajectory":
                warnings.append(
                    f"Sensors '{cname}': trajectory fit needs an in-reactor probe "
                    f"(Tank in REACTOR_NAMES); Tank='{tank}' is not one. Skipped."
                )
                continue
            else:  # effluent mean
                target = effluent_key.get(measures)
                if not target:
                    warnings.append(
                        f"Sensors '{cname}': no aggregated effluent metric for "
                        f"Measures='{measures}'. Skipped."
                    )
                    continue

            if hist_df is not None and \
               find_measured_column(hist_df.columns, bundle, target) is None:
                warnings.append(
                    f"Sensors '{cname}': no column in historical data resolves for "
                    f"target '{target}'. Skipped."
                )
                continue

            st = stages.setdefault(stage_name, {"order": order, "families": {}})
            fam = st["families"].setdefault(family, {"metrics": [], "trajectories": []})
            bucket = "trajectories" if method == "trajectory" else "metrics"
            if target not in fam[bucket]:
                fam[bucket].append(target)

        plan: List[Dict[str, Any]] = []
        for stage_name in sorted(stages, key=lambda n: (stages[n]["order"], n)):
            fams = stages[stage_name]["families"]
            stage: Dict[str, Any] = {"stage": stage_name, "families": list(fams.keys())}
            tm = {f: d["metrics"] for f, d in fams.items() if d["metrics"]}
            tt = {f: d["trajectories"] for f, d in fams.items() if d["trajectories"]}
            if tm:
                stage["target_metrics"] = tm
            if tt:
                stage["target_trajectories"] = tt
            plan.append(stage)

        if plan:
            desc = "; ".join(f"{st['stage']}({','.join(st['families'])})"
                             for st in plan)
            warnings.append(
                "Built default calibration plan from xlsx Sensors 'Fit Method' "
                f"column: {desc}. Declare calibration_plan in plant_config.yaml "
                "to override."
            )
        return plan

    def _build_default_plan(self, hist_df: Optional[pd.DataFrame],
                             warnings: List[str]) -> List[Dict[str, Any]]:
        """Construct the built-in default workflow ADAPTIVELY for the active plant.

        Resolution order:
          1. If any xlsx Sensors row declares a "Fit Method" (mean/trajectory),
             build the plan from those directives (_build_plan_from_sensors) —
             this is the operator-controlled, Excel-driven path.
          2. Otherwise fall back to the auto-adaptive plan below, which spans the
             full DO -> Nitrogen -> N2O staged order but degrades to whatever data
             the plant has (a family whose data is absent is skipped, not errored):
               DO       -> oxygen_transfer (scalar avg_AE*_DO means).
               Nitrogen -> grab-sample profiles present : AOB_kinetics[NH] +
                                                          nitrate_nitrite[NO3/NO2];
                           else                          : scalar AOB_kinetics[NH4]
                                                          + NOB_kinetics[NO3].
               N2O      -> n2o trajectory fit against every declared+resolvable N2O
                           probe ("N2O@<tank>"); skipped if none resolves.
        """
        sensor_plan = self._build_plan_from_sensors(hist_df, warnings)
        if sensor_plan:
            return sensor_plan

        plan: List[Dict[str, Any]] = [
            {"stage": "DO", "families": ["oxygen_transfer"]},
        ]

        # Nitrogen: prefer the grab-sample spatial-profile fit when the plant
        # supplies calibration_sampling for NH plus at least one of NO3/NO2.
        nh_profile  = self._profile_available("NH")
        no3_profile = self._profile_available("NO3")
        no2_profile = self._profile_available("NO2")
        if nh_profile and (no3_profile or no2_profile):
            no_vars = [v for v in ("NO3", "NO2")
                       if self._profile_available(v)]
            plan.append({
                "stage": "Nitrogen",
                "families": ["AOB_kinetics", "nitrate_nitrite"],
                "target_profiles": {"AOB_kinetics": ["NH"],
                                    "nitrate_nitrite": no_vars},
            })
        else:
            plan.append({
                "stage": "Nitrogen",
                "families": ["AOB_kinetics", "NOB_kinetics"],
            })

        # N2O: include only if at least one declared N2O probe resolves to a
        # column in the historical data (otherwise the trajectory fit has no
        # target — skip rather than error).
        n2o_targets = self._discover_n2o_trajectory_targets(hist_df)
        if n2o_targets:
            plan.append({
                "stage": "N2O",
                "families": ["n2o"],
                "target_trajectories": {"n2o": n2o_targets},
            })

        # Transparency: describe the adaptive default that was chosen and what,
        # if anything, was skipped for lack of plant calibration data.
        nstage = ("profile (AOB+nitrate_nitrite)" if nh_profile and
                  (no3_profile or no2_profile) else "scalar means (AOB+NOB)")
        skipped = []
        if not n2o_targets:
            skipped.append("N2O (no resolvable N2O probe — declare an N2O sensor "
                           "in xlsx Sensors with a column in the historical data, "
                           "or add an N2O stage to calibration_plan)")
        msg = ("No calibration_plan in plant config; using localise built-in "
               f"default workflow: DO -> Nitrogen [{nstage}]"
               + (" -> N2O [trajectory: " + ", ".join(n2o_targets) + "]"
                  if n2o_targets else ""))
        if skipped:
            msg += ". Skipped: " + "; ".join(skipped)
        msg += ". Declare calibration_plan in plant_config.yaml to override."
        warnings.append(msg)
        return plan

    def _profile_available(self, var: str) -> bool:
        """True if the plant's calibration_sampling supplies a usable grab-sample
        profile for `var` (same check the calibration tool applies)."""
        try:
            prof = _build_measured_profile(self.plant_config, [var])
        except Exception:
            return False
        return var in prof

    def _discover_n2o_trajectory_targets(self, hist_df: Optional[pd.DataFrame]) -> List[str]:
        """"N2O@<tank>" for every declared N2O probe whose measured column is
        present in the historical data. Empty if none / no data."""
        if hist_df is None:
            return []
        bundle = self.model_bundle
        targets: List[str] = []
        for s in (getattr(bundle, "sensors", []) or []):
            if not isinstance(s, dict):
                continue
            if s.get("measures") != "N2O" or not s.get("tank"):
                continue
            metric = f"N2O@{s['tank']}"
            if metric in targets:
                continue
            if find_measured_column(hist_df.columns, bundle, metric):
                targets.append(metric)
        return targets

    def _resolve_calibration_plan(self, explicit: Optional[List[Any]],
                                    hist_df: Optional[pd.DataFrame],
                                    warnings: List[str]) -> List[Tuple[str, List[str], Dict[str, Dict[str, List[str]]]]]:
        """Normalise a calibration plan to [(stage_name, [families], specs), ...]
        where specs[family] = {"metrics": [...], "profiles": [...]} (either may be
        empty -> tool defaults / not used). Source priority: explicit arg >
        plant_config.calibration_plan > the localise skill's built-in adaptive
        default workflow (_build_default_plan). A plant that declares its own
        calibration_plan therefore overrides the default entirely. Each stage may
        be a {"stage", "families", "target_metrics", "target_profiles"} dict or a
        bare family-name list. Families not in _CALIBRATABLE_FAMILIES (e.g. an N2O
        stage not yet wired in) are dropped with a warning so the rest of the plan
        still runs."""
        plant_plan = getattr(self.plant_config, "calibration_plan", None)
        if explicit is not None:
            raw = explicit
        elif plant_plan:
            raw = plant_plan
        else:
            raw = self._build_default_plan(hist_df, warnings)
        stages: List[Tuple[str, List[str], Dict[str, Dict[str, List[str]]]]] = []
        for item in raw:
            metrics_map: Dict[str, List[str]] = {}
            profiles_map: Dict[str, List[str]] = {}
            trajectories_map: Dict[str, List[str]] = {}
            traj_cap = None
            traj_warmup = None
            if isinstance(item, dict):
                fams = list(item.get("families") or [])
                name = str(item.get("stage") or "+".join(fams))
                metrics_map = dict(item.get("target_metrics") or {})
                profiles_map = dict(item.get("target_profiles") or {})
                trajectories_map = dict(item.get("target_trajectories") or {})
                traj_cap = item.get("trajectory_spike_cap")
                traj_warmup = item.get("trajectory_warmup_days")
            elif isinstance(item, (list, tuple)):
                fams = list(item)
                name = "+".join(fams)
            else:
                continue
            valid = [f for f in fams if f in _CALIBRATABLE_FAMILIES]
            dropped = [f for f in fams if f not in _CALIBRATABLE_FAMILIES]
            if dropped:
                warnings.append(
                    f"calibration_plan stage '{name}': skipped non-calibratable "
                    f"families {dropped} (not in {sorted(_CALIBRATABLE_FAMILIES)})."
                )
            if valid:
                specs = {f: {"metrics": metrics_map.get(f),
                             "profiles": profiles_map.get(f),
                             "trajectories": trajectories_map.get(f),
                             "traj_cap": traj_cap,
                             "traj_warmup": traj_warmup}
                         for f in valid}
                stages.append((name, valid, specs))
        return stages

    def _run_staged_plan(self, plan: List[Tuple[str, List[str], Dict[str, Dict[str, List[str]]]]],
                          data_ref: str, duration: int, persist: bool,
                          mode: str, workers: Optional[int],
                          measured: Optional[Dict[str, float]] = None,
                          warnings: Optional[List[str]] = None,
                          ) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
        """Run an ordered calibration plan. After each successful (or partial)
        family calibration, merge its tuned params into the in-memory plant
        config so subsequent stages calibrate on top of them — even when
        persist=False (persist=True already does this on disk + in memory).

        Cross-stage DO regression gate: a stage that tunes nitrification (AOB)
        changes O2 DEMAND, so DO can drift even with KLa fixed. After the DO
        stage we snapshot the DO fit; after every later stage we re-check it and
        warn if any DO probe's fit_score dropped > _DO_REGRESSION_DROP — that
        signals KLa↔kinetics coupling that should be revisited, not ignored."""
        measured = measured or {}
        warnings = warnings if warnings is not None else []
        results: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []

        do_metrics = [m for m in measured
                      if _METRIC_SENSOR_SPEC.get(m, (None,))[0] == "DO"]
        # Entry-state DO fit: the reference for plans that don't re-run the DO
        # stage (e.g. a Nitrogen-only re-calibration on an already-DO-tuned model).
        do_baseline = self._do_fit(data_ref, duration, do_metrics, measured)

        for stage_name, families, specs in plan:
            logger.info(f"localise staged calibration: stage '{stage_name}' "
                        f"-> {families}")
            for family in families:
                spec = specs.get(family) or {}
                r = self._run_calibration(
                    family, data_ref, duration, persist, mode, workers,
                    target_metrics=spec.get("metrics"),
                    target_profiles=spec.get("profiles"),
                    target_trajectories=spec.get("trajectories"),
                    trajectory_spike_cap=spec.get("traj_cap"),
                    trajectory_warmup_days=spec.get("traj_warmup"),
                )
                r["stage"] = stage_name
                results[family] = r
                order.append(family)
                if r.get("status") in ("success", "partial") and r.get("tuned_params"):
                    try:
                        self.plant_config.kinetic_overrides.update(
                            {k: float(v) for k, v in r["tuned_params"].items()}
                        )
                    except Exception as e:
                        logger.warning(f"staged: could not merge tuned params "
                                       f"for {family} in memory: {e}")

            # DO regression gate (once per stage, after its families are merged)
            if do_metrics:
                if "oxygen_transfer" in families:
                    # this stage IS the DO calibration -> reset the reference
                    do_baseline = self._do_fit(data_ref, duration, do_metrics, measured) \
                                  or do_baseline
                elif do_baseline:
                    do_now = self._do_fit(data_ref, duration, do_metrics, measured)
                    regressed = [(m, do_baseline[m], do_now[m]) for m in do_now
                                 if m in do_baseline
                                 and do_baseline[m] - do_now[m] > _DO_REGRESSION_DROP]
                    if regressed:
                        detail = "; ".join(f"{m} fit {b:.3f}->{n:.3f}"
                                           for m, b, n in regressed)
                        warnings.append(
                            f"DO regression after stage '{stage_name}': {detail}. "
                            "This stage changed O2 demand (nitrification) and degraded "
                            "the DO fit fixed in the DO stage — KLa and these kinetics "
                            "are coupled. Re-bound or jointly re-fit before trusting "
                            "downstream stages."
                        )
        return results, order

    def _do_fit(self, data_ref: str, duration: int,
                 do_metrics: List[str], measured: Dict[str, float]) -> Dict[str, float]:
        """{metric: fit_score} for the DO metrics, from a fresh sim under the
        CURRENT in-memory kinetic_overrides. Empty if no DO metrics / sim fails."""
        if not do_metrics:
            return {}
        sim = self._run_simulation(data_ref, duration)
        if not sim.get("simulation_successful"):
            return {}
        fit = self._compute_fit(sim, {m: measured[m] for m in do_metrics if m in measured})
        return {m: v["fit_score_0to1"] for m, v in fit.items()}

    def _run_calibration(self, family: str, data_ref: str,
                           duration: int, persist: bool,
                           mode: str = "balanced",
                           workers: Optional[int] = None,
                           target_metrics: Optional[List[str]] = None,
                           target_profiles: Optional[List[str]] = None,
                           target_trajectories: Optional[List[str]] = None,
                           trajectory_spike_cap: Any = None,
                           trajectory_warmup_days: Optional[float] = None) -> Dict[str, Any]:
        from tools.calibration import calibrate_kinetics
        args: Dict[str, Any] = {
            "historical_data_ref": data_ref,
            "parameter_family":    family,
            "simulation_duration": duration,
            "persist":             persist,
            "mode":                mode,
        }
        if workers is not None:
            args["workers"] = workers
        if target_metrics:
            args["target_metrics"] = target_metrics
        if target_profiles:
            args["target_profiles"] = target_profiles
        if target_trajectories:
            args["target_trajectories"] = target_trajectories
        if trajectory_spike_cap is not None:
            args["trajectory_spike_cap"] = trajectory_spike_cap
        if trajectory_warmup_days is not None:
            args["trajectory_warmup_days"] = trajectory_warmup_days
        return calibrate_kinetics(args)

    # Recommendation coercion

    def _coerce_recommendations(self, raw_recs: List[Any],
                                  warnings: List[str],
                                  calibration_results: Dict[str, Dict[str, Any]]) -> List[Recommendation]:
        out: List[Recommendation] = []
        for item in raw_recs or []:
            if not isinstance(item, dict):
                continue
            action = str(item.get("action", "")).strip()
            if action not in _ALLOWED_ACTIONS:
                warnings.append(f"Localise: dropped LLM action '{action}' (not in allowed set).")
                continue
            target = item.get("target_value", "")

            # Annotate with calibration outcome if available
            extra = ""
            if action.startswith("investigate_"):
                fam = action[len("investigate_"):]
                cal = calibration_results.get(fam)
                if cal is not None:
                    if cal.get("status") == "success":
                        extra = f" [calibrated: improvement {cal.get('improvement_pct')}%]"
                    elif cal.get("status") == "partial":
                        extra = " [calibrated but persist failed]"
                    elif cal.get("status") == "error":
                        extra = " [calibration did not improve fit]"

            out.append(Recommendation(
                action          = action,
                target_value    = target,
                expected_effect = str(item.get("expected_effect", "")) + extra,
                risk            = str(item.get("risk", "")),
                confidence      = float(item.get("confidence", 0.5)),
            ))
        return out

    # Stage F: result assembly

    def _build_result(self,
                       fit_before: Dict[str, Dict[str, float]],
                       fit_after: Optional[Dict[str, Dict[str, float]]],
                       calibration_results: Dict[str, Dict[str, Any]],
                       sim_before: Dict[str, Any],
                       analysis: Dict[str, Any],
                       recs: List[Recommendation],
                       warnings: List[str],
                       model_info: Dict[str, Any],
                       calibrate_requested: bool,
                       stage_order: Optional[List[str]] = None) -> SkillResult:
        findings: List[str] = []
        worst_before = 1.0
        for metric, st in fit_before.items():
            line = (f"[before] {metric}: sim={st['simulated_mean']} meas={st['measured_mean']} "
                    f"|err|={st['abs_error']} rel={st['rel_error_pct']}% fit={st['fit_score_0to1']}")
            if fit_after and metric in fit_after:
                st2 = fit_after[metric]
                line += (f"  →  [after] sim={st2['simulated_mean']} fit={st2['fit_score_0to1']}")
            findings.append(line)
            worst_before = min(worst_before, st["fit_score_0to1"])

        worst_after: Optional[float] = None
        if fit_after:
            worst_after = min(st["fit_score_0to1"] for st in fit_after.values())

        if calibrate_requested:
            # Preserve staged execution order when present; else dict order.
            ordered = [(f, calibration_results[f]) for f in (stage_order or [])
                       if f in calibration_results]
            ordered += [(f, r) for f, r in calibration_results.items()
                        if f not in (stage_order or [])]
            cal_summary = []
            for fam, r in ordered:
                stage = f"[{r.get('stage')}] " if r.get("stage") else ""
                cal_summary.append(
                    f"{stage}{fam}: status={r.get('status')}, "
                    f"obj {r.get('objective_before','?')} → {r.get('objective_after','?')}, "
                    f"persisted={r.get('persisted', False)}"
                )
            if cal_summary:
                findings.append("Calibration: " + "; ".join(cal_summary))

        head = analysis.get("summary") or \
               f"Assessed {len(fit_before)} channel(s); worst fit_score={worst_before:.2f}."
        if worst_after is not None:
            head += f" After calibration: worst fit_score={worst_after:.2f}."
        summary = head

        evidence: Dict[str, Any] = {
            "model_info":          model_info,
            "fit_before":          fit_before,
            "fit_after":           fit_after or {},
            "calibration_results": calibration_results,
            "calibration_order":   stage_order or [],
            "sim_results_ref":     sim_before.get("results_ref"),
            "input_data_ref":      sim_before.get("input_data_ref"),
        }

        # Confidence: when calibration ran and improved, use worst_after;
        # otherwise use worst_before. Clamped.
        confidence = float(worst_after if worst_after is not None else worst_before)
        return SkillResult(
            summary         = summary,
            findings        = findings,
            recommendations = recs,
            evidence        = evidence,
            confidence      = confidence,
            warnings        = warnings,
        )
