"""
skill_layer/skills/control.py

Model-predictive control skill: unified entry for "apply a control intervention,
simulate, report effect, recommend corrective actions".

Replaces the v1 PredictSkill. Built on top of these Worker-level tools, which
remain independently callable:

    prediction                 — atomic forward simulation
    realtime_aeration_control  — atomic aeration-mode simulation
    set_srt_control            — persistent SRT override
    set_ras_control            — persistent RAS-ratio override

control's value-add over a raw tool call: baseline comparison, effluent delta,
permit-limit guardrail, and LLM-narrated corrective actions from a constrained
action set. One intervention per call; does not commit operating changes
(`set_srt_control` / `set_ras_control` are for that).

API: two intervention types, each optional, may be combined.

  scenario           Influent / parameter changes applied uniformly:
                       flow_multiplier        × influent flow rate
                       aeration_multiplier    × airflow (all aerobic tanks)
                       extra_params           model parameter overrides
                                                {SRT: ..., ras_ratio: ...,
                                                 <kinetic param>: ...}
                     SRT and ras_ratio here cover what set_srt_control /
                     set_ras_control did, without the stateful queue.

  aeration_control   Aeration strategy + per-tank parameters:
                       mode ∈ {nh4_based, do_setpoint, intermittent, always_on}
                       control_params       mode-specific knobs (setpoints,
                                              duty_cycle, etc.)
                     This is what realtime_aeration_control did, with the
                     same control_params schema.

When both are supplied, the skill composes them sequentially:
  1. scenario.flow_multiplier / aeration_multiplier modify the input data
     (load_data.modify_input_data) into a new DataFrame ref.
  2. scenario.extra_params SRT / ras_ratio are pushed through the stateful
     srt_backflow_control queue (the realtime aeration sim is the only
     reader of that queue; the queue is reset in a `finally` block).
  3. The modified ref is fed to the realtime aeration simulation with the
     requested mode + control_params.

Division of labour:
  Program — runs baseline + intervention sims, computes delta, checks
            permit-limit violations (hard guardrail), validates allowed actions.
  LLM     — translates delta into operator-facing summary, proposes 1-3
            corrective actions from _ALLOWED_ACTIONS only.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from skill_layer.base import Recommendation, Skill, SkillResult

logger = logging.getLogger(__name__)

# Scenario inputs we accept and forward. Anything else is rejected with a
# warning so the LLM cannot smuggle in unknown modifications.
# v2 cleanup: aeration1_multiplier / aeration2_multiplier removed - they were
# in the v1 allow-list but modify_input_data had no implementation, so calls
# silently no-op'd. Per-tank aeration now goes through aeration_control.
_ALLOWED_SCENARIO_KEYS = {
    "flow_multiplier",
    "aeration_multiplier",
    "extra_params",       # forwarded to model parameter overrides (SRT, ras_ratio, ...)
}

# Aeration control modes - must match realtime_aeration_control_tool.
_ALLOWED_AERATION_MODES = {
    "nh4_based",
    "do_setpoint",
    "intermittent",
    "always_on",
}

# Constrained set of corrective actions the LLM may recommend.
_ALLOWED_ACTIONS = {
    "aeration_setpoint",
    "aeration_mode",
    "srt_days",
    "ras_ratio",
    "carbon_dosing",
    "monitor",
    "escalate",
}

# Keys in extra_params that are routed through the stateful srt_backflow_control
# path when running a composite scenario+aeration intervention.
_STATEFUL_EXTRA_PARAM_KEYS = {"SRT", "ras_ratio"}


class ControlSkill(Skill):
    name = "control"
    description = (
        "Apply a control intervention (continuous knobs and/or a specific aeration mode) "
        "and report its simulated effect with constrained corrective-action recommendations. "
        "Call for what-if scenarios (flow shocks, parameter changes) or aeration-strategy "
        "evaluation (DO setpoint, NH4-based, intermittent). MPC-style: one intervention at a "
        "time — use 'optimise' for multi-config search."
    )

    # public

    def run(self,
            scenario: Optional[Dict[str, Any]] = None,
            aeration_control: Optional[Dict[str, Any]] = None,
            baseline_data_ref: Optional[str] = None,
            simulation_duration: int = 40,
            escalate: bool = False,
            escalation: Optional[List[Dict[str, Any]]] = None,
            **_: Any) -> SkillResult:

        warnings: List[str] = []
        scenario = scenario or {}
        aeration_control = aeration_control or {}

        if not scenario and not aeration_control:
            return SkillResult(
                summary="control needs at least one of `scenario` or `aeration_control`.",
                warnings=[f"Allowed scenario keys: {sorted(_ALLOWED_SCENARIO_KEYS)}",
                          f"Allowed aeration modes: {sorted(_ALLOWED_AERATION_MODES)}"],
                confidence=0.0,
            )

        clean_scenario = self._validate_scenario(scenario, warnings) if scenario else {}
        if scenario and not clean_scenario:
            return SkillResult(
                summary="scenario rejected — no valid keys after filtering.",
                warnings=warnings + [f"Allowed keys: {sorted(_ALLOWED_SCENARIO_KEYS)}"],
                confidence=0.0,
            )

        clean_aeration = self._validate_aeration_control(aeration_control, warnings) \
                         if aeration_control else {}
        if aeration_control and not clean_aeration:
            return SkillResult(
                summary="aeration_control payload invalid.",
                warnings=warnings,
                confidence=0.0,
            )

        # Escalation ladder (opt-in): aeration-first, CUMULATIVE, stop at the
        # first rung that clears all permit violations. Rung parameters are
        # entirely caller-supplied — the skill owns only the order + stop rule.
        if escalate:
            return self._run_escalation_ladder(
                baseline_data_ref, simulation_duration,
                clean_scenario, clean_aeration, escalation or [], warnings)

        # Stage A - baseline (no intervention)
        baseline = self._run_baseline(baseline_data_ref, simulation_duration)
        if not baseline.get("simulation_successful"):
            return SkillResult(
                summary="Baseline simulation failed.",
                warnings=[baseline.get("error", "unknown error")],
                confidence=0.0,
            )

        # Stage B - intervention dispatch
        scen = self._run_intervention(baseline_data_ref, simulation_duration,
                                       clean_scenario, clean_aeration, warnings)
        if not scen.get("simulation_successful", scen.get("status") == "success"):
            return SkillResult(
                summary="Intervention simulation failed.",
                warnings=warnings + [scen.get("error", scen.get("message", "unknown error"))],
                confidence=0.0,
                evidence={"baseline_results_ref": baseline.get("results_ref")},
            )

        delta      = self._compute_delta(baseline, scen)
        violations = self._check_permit_violations(scen)
        analysis   = self._llm_analyze(clean_scenario, clean_aeration,
                                        baseline, scen, delta, violations)
        recs       = self._coerce_recommendations(analysis.get("recommendations", []), warnings)

        return self._build_result(clean_scenario, clean_aeration, baseline, scen,
                                   delta, violations, analysis, recs, warnings)

    # Escalation ladder: aeration-first, cumulative, stop at first compliant rung

    def _run_escalation_ladder(self, data_ref: Optional[str], duration: int,
                                base_scenario: Dict[str, Any],
                                base_aeration: Dict[str, Any],
                                escalation: List[Dict[str, Any]],
                                warnings: List[str]) -> SkillResult:
        """Run a priority ladder of interventions and STOP at the first rung that
        clears every permit violation.

        Rung 1 is the caller's proposed intervention — put the aeration fix here
        so aeration is always tried first. Each entry in `escalation` is one more
        rung, deep-merged CUMULATIVELY on top of the running intervention (rung 2
        = base + step1, rung 3 = base + step1 + step2, ...). A rung entry is
        {"scenario": {...}, "aeration_control": {...}, "label": "..."} — all
        optional; SRT / RAS live in scenario.extra_params. The skill supplies NO
        default magnitudes; every value comes from the caller.
        """
        baseline = self._run_baseline(data_ref, duration)
        if not baseline.get("simulation_successful"):
            return SkillResult(
                summary="Baseline simulation failed.",
                warnings=warnings + [baseline.get("error", "unknown error")],
                confidence=0.0,
            )

        # Build the ordered, cumulative rung list. Rung 1 = the proposed
        # intervention (labelled 'aeration' when it carries the aeration fix).
        base_label = "aeration" if base_aeration else ("scenario" if base_scenario else "rung1")
        rungs: List[Any] = [(base_label, dict(base_scenario), dict(base_aeration))]
        run_scn, run_aer = dict(base_scenario), dict(base_aeration)
        for i, step in enumerate(escalation, start=2):
            if not isinstance(step, dict):
                warnings.append(f"Escalation rung {i} ignored (not a dict).")
                continue
            step_scn = self._validate_scenario(step.get("scenario", {}) or {}, warnings)
            step_aer = (self._validate_aeration_control(step["aeration_control"], warnings)
                        if step.get("aeration_control") else {})
            run_scn = self._merge_scenario(run_scn, step_scn)
            if step_aer:
                run_aer = step_aer
            rungs.append((step.get("label") or f"rung{i}", dict(run_scn), dict(run_aer)))

        # Run rungs in order; stop at the first with zero permit violations.
        ladder: List[Dict[str, Any]] = []
        final = None
        resolved_at = None
        for idx, (label, scn, aer) in enumerate(rungs, start=1):
            if not scn and not aer:
                continue
            res = self._run_intervention(data_ref, duration, scn, aer, warnings)
            if not res.get("simulation_successful", res.get("status") == "success"):
                ladder.append({"rung": idx, "label": label, "status": "sim_failed",
                               "error": res.get("error", res.get("message", "unknown"))})
                continue
            viols = self._check_permit_violations(res)
            eq = self._extract_effluent_quality(res)
            ladder.append({
                "rung": idx, "label": label,
                "scenario": scn or None, "aeration_control": aer or None,
                "effluent": {k: eq.get(k) for k in
                             ("NH4_N_mg_L", "TN_mg_L", "COD_mg_L", "DO_mg_L")},
                "violations": viols, "compliant": not viols,
            })
            final = res
            if not viols:
                resolved_at = idx
                break

        if final is None:
            return SkillResult(
                summary="Escalation ladder: every rung failed to simulate.",
                warnings=warnings,
                evidence={"baseline_results_ref": baseline.get("results_ref"),
                          "ladder": ladder},
                confidence=0.0,
            )

        # Assemble the result around the stopping rung (or the last rung tried).
        final_scn = ladder[-1].get("scenario") or {}
        final_aer = ladder[-1].get("aeration_control") or {}
        delta      = self._compute_delta(baseline, final)
        violations = self._check_permit_violations(final)
        analysis   = self._llm_analyze(final_scn, final_aer, baseline, final,
                                        delta, violations)
        recs       = self._coerce_recommendations(analysis.get("recommendations", []), warnings)

        n_ok = sum(1 for r in ladder if r.get("status") != "sim_failed")
        if resolved_at == 1:
            head = (f"Escalation stopped at rung 1/{len(rungs)} "
                    f"('{ladder[0]['label']}') — the first-rung intervention alone "
                    f"restored compliance; no escalation was needed.")
        elif resolved_at is not None:
            head = (f"Escalation stopped at rung {resolved_at}/{len(rungs)} "
                    f"('{ladder[resolved_at - 1]['label']}') — compliance restored; "
                    f"rung(s) 1-{resolved_at - 1} alone were insufficient, later rungs "
                    f"not needed.")
        else:
            head = (f"Escalation tried {n_ok} rung(s); effluent still non-compliant — "
                    f"a stronger intervention is needed.")

        result = self._build_result(final_scn, final_aer, baseline, final,
                                     delta, violations, analysis, recs, warnings)
        result.summary = head + " " + (result.summary or "")
        result.evidence["ladder"] = ladder
        result.evidence["resolved_at_rung"] = resolved_at
        result.findings = [
            f"rung {r['rung']} ({r['label']}): NH4="
            f"{(r.get('effluent') or {}).get('NH4_N_mg_L')}, compliant={r.get('compliant')}"
            for r in ladder if r.get("status") != "sim_failed"
        ] + list(result.findings or [])
        return result

    @staticmethod
    def _merge_scenario(base: Dict[str, Any], add: Dict[str, Any]) -> Dict[str, Any]:
        """Deep-merge an escalation rung's scenario onto the running scenario:
        extra_params is merged key-by-key; every other key overwrites."""
        out = dict(base)
        for k, v in (add or {}).items():
            if k == "extra_params" and isinstance(v, dict):
                merged = dict(out.get("extra_params", {}) or {})
                merged.update(v)
                out["extra_params"] = merged
            else:
                out[k] = v
        return out

    def prompt_section(self) -> str:
        lines = ["", "=" * 60,
                 "SKILL: control  (Model-predictive control intervention)",
                 "=" * 60,
                 f"When to invoke: {self.description}",
                 "",
                 "What this skill DOES:",
                 "  1. Runs a BASELINE simulation under current settings.",
                 "  2. Applies your intervention(s) and runs an INTERVENTION simulation.",
                 "       • scenario          — continuous knobs (multipliers + extra_params)",
                 "       • aeration_control  — discrete aeration mode + per-tank setpoints",
                 "       • both together     — sequential: scenario first, then aeration mode",
                 "  3. Computes effluent delta and checks scenario result against permit limits.",
                 "  4. LLM translates delta into 1-3 corrective actions, constrained to a",
                 "     fixed action set (no smuggling unknown actions).",
                 "",
                 "  Notes on the API surface:",
                 "    • ONE intervention per call. Multi-config comparisons are a separate",
                 "      workflow (different skill); do not loop control yourself.",
                 "    • The two intervention types do not overlap: scenario adjusts model",
                 "      INPUTS (flow data, uniform aeration multiplier, kinetic parameter",
                 "      overrides); aeration_control replaces the airflow column with a",
                 "      computed control schedule from a controller (PID / intermittent).",
                 "    • For per-tank aeration tweaks use aeration_control.setpoints —",
                 "      scenario.aeration_multiplier is uniform across ALL aerobic tanks.",
                 "",
                 "Args:",
                 "  scenario             dict  optional; at least one of scenario/aeration_control",
                 "                              must be supplied.",
                 "  aeration_control     dict  optional; same.",
                 "  baseline_data_ref    str   optional; from load_data + anomaly_clean upstream.",
                 "                              If omitted, default plant data is loaded.",
                 "  simulation_duration  int   days, default 40. Do NOT go below 40 — system",
                 "                              needs 2-3 SRT cycles (~24-36 d) for steady state.",
                 "  escalate             bool  optional, default False. When True, run a",
                 "                              PRIORITY LADDER instead of a single intervention:",
                 "                              rung 1 = the proposed intervention (put the",
                 "                              aeration fix in aeration_control so aeration is",
                 "                              tried FIRST); each `escalation` entry adds one",
                 "                              more rung, CUMULATIVELY on top. Rungs run in order",
                 "                              and STOP at the first that clears every permit",
                 "                              violation — so SRT/RAS are only reached if aeration",
                 "                              alone cannot restore compliance.",
                 "  escalation           list  optional; ordered extra rungs used only when",
                 "                              escalate=True. Each item: {\"scenario\": {...},",
                 "                              \"aeration_control\": {...}, \"label\": \"...\"} — all",
                 "                              optional. Put SRT/RAS in scenario.extra_params. The",
                 "                              skill supplies NO default magnitudes; you set every",
                 "                              value. Typical order: [{ras_ratio bump}, {SRT bump}].",
                 "",
                 f"Allowed scenario keys: {sorted(_ALLOWED_SCENARIO_KEYS)}",
                 "  flow_multiplier        × baseline influent flow rate",
                 "  aeration_multiplier    × all aerobic tanks' airflow uniformly",
                 "  extra_params           kinetic / process parameter overrides; common keys:",
                 "                           SRT (sludge retention time, days)",
                 "                           ras_ratio (recycle activated sludge ratio)",
                 "                         Any other key in extra_params is passed to the model",
                 "                         parameter system; only known keys take effect.",
                 "",
                 f"Allowed aeration modes: {sorted(_ALLOWED_AERATION_MODES)}",
                 "  do_setpoint     PID drive to a DO setpoint per AE tank",
                 "  nh4_based       PID drive to an effluent NH4 setpoint",
                 "  intermittent    On/off cycling (duty_cycle + cycle_period)",
                 "  always_on       Fixed airflow multiplier (per-tank dict supported)",
                 "  control_params shape per mode:",
                 "    do_setpoint  / nh4_based  : {setpoint: number  OR  setpoints: {tank:val}}",
                 "    intermittent              : {duty_cycle: 0-1, cycle_period: hours}",
                 "    always_on                 : {multiplier: number  OR  multipliers: {tank:val}}",
                 "",
                 f"Allowed corrective actions returned in Recommendation.action:",
                 f"  {sorted(_ALLOWED_ACTIONS)}",
                 "  Each is a next-step INTENT, not a self-executing command — the caller",
                 "  decides how to act on it.",
                 "",
                 "Invocation examples:",
                 "  • User: 'what if inflow jumps 50%?'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"scenario\":{\"flow_multiplier\":1.5}}}",
                 "",
                 "  • User: 'simulate cutting aeration uniformly by 20%'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"scenario\":{\"aeration_multiplier\":0.8}}}",
                 "",
                 "  • User: 'predict effluent if we extend SRT to 15 days'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"scenario\":{\"extra_params\":{\"SRT\":15}}}}",
                 "",
                 "  • User: 'try DO setpoint = 2.0 mg/L in all aerobic tanks'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"aeration_control\":{\"mode\":\"do_setpoint\",",
                 "                            \"control_params\":{\"setpoint\":2.0}}}}",
                 "",
                 "  • User: 'try DO=1.8 in AE1, DO=2.2 in AE2'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"aeration_control\":{\"mode\":\"do_setpoint\",",
                 "                            \"control_params\":{",
                 "                              \"setpoints\":{\"AE1\":1.8,\"AE2\":2.2}}}}}",
                 "",
                 "  • User: 'try intermittent aeration, 60% duty, 6 h cycle'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"aeration_control\":{\"mode\":\"intermittent\",",
                 "                            \"control_params\":{",
                 "                              \"duty_cycle\":0.6,\"cycle_period\":6.0}}}}",
                 "",
                 "  • User: 'shock + control: 30% more flow AND DO setpoint = 2.5'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"scenario\":{\"flow_multiplier\":1.3},",
                 "        \"aeration_control\":{\"mode\":\"do_setpoint\",",
                 "                            \"control_params\":{\"setpoint\":2.5}}}}",
                 "",
                 "  • User: 'fix the effluent — try aeration first, escalate only if needed'",
                 "      {\"skill\":\"control\", \"args\":{",
                 "        \"escalate\":true,",
                 "        \"aeration_control\":{\"mode\":\"nh4_based\",",
                 "                            \"control_params\":{\"setpoint\":2.0}},",
                 "        \"escalation\":[",
                 "          {\"label\":\"+RAS\", \"scenario\":{\"extra_params\":{\"ras_ratio\":1.5}}}]}}",
                 "          {\"label\":\"+SRT\", \"scenario\":{\"extra_params\":{\"SRT\":18}}},",
                 "    → runs aeration only; if still non-compliant adds RAS, then SRT,",
                 "      stopping at the first rung that meets permit.",
                 "",
                 "Self-imposed constraints (will refuse with a warning):",
                 "  ✗ Both scenario and aeration_control empty / all keys rejected.",
                 "  ✗ simulation_duration < 40 — transient state would dominate; reject.",
                 "  ✗ Smuggling SRT / ras_ratio as top-level scenario keys — they belong",
                 "    inside extra_params; will be ignored if placed elsewhere.",
                 "  ✗ Recommendation.action is a suggestion, not auto-executed. The caller",
                 "    must route it to the appropriate downstream operation."]

        # Plant-specific guardrail thresholds from plant_config.yaml
        permits = (self.plant_config.permit_limits or {}) if self.plant_config else {}
        non_null = {k: v for k, v in permits.items() if v is not None}
        if non_null:
            lines += ["", "── Permit limits used for guardrail check ──"]
            for k, v in non_null.items():
                lines.append(f"  {k}: {v}")
        else:
            lines += ["",
                      "── Permit limits NOT defined in plant_config.yaml ──",
                      "    Falling back to defaults TN<15, COD<100 in the guardrail.",
                      "    Fill plant_config.yaml.permit_limits to get accurate warnings."]

        # Aeration mode guidance from plant_config (if present)
        ae_modes = ((self.plant_config.optimisation or {}).get("aeration_control_modes", {})
                    if self.plant_config else {})
        if ae_modes:
            lines += ["", "── Aeration mode guidance (from plant_config) ──"]
            for mode_name, info in ae_modes.items():
                if not isinstance(info, dict):
                    continue
                best_for = info.get("best_for", "")
                energy = info.get("energy_impact", "")
                lines.append(f"  {mode_name}: best_for={best_for}; {energy}")

        return "\n".join(lines)

    # Validation

    def _validate_scenario(self, scenario: Dict[str, Any],
                            warnings: List[str]) -> Dict[str, Any]:
        clean: Dict[str, Any] = {}
        for k, v in scenario.items():
            if k in _ALLOWED_SCENARIO_KEYS:
                clean[k] = v
            else:
                warnings.append(f"Ignored unknown scenario key: '{k}'")
        return clean

    def _validate_aeration_control(self, payload: Dict[str, Any],
                                     warnings: List[str]) -> Dict[str, Any]:
        mode = payload.get("mode")
        if mode not in _ALLOWED_AERATION_MODES:
            warnings.append(
                f"Invalid aeration_control.mode '{mode}'. "
                f"Allowed: {sorted(_ALLOWED_AERATION_MODES)}"
            )
            return {}
        return {
            "mode":           mode,
            "control_params": payload.get("control_params", {}) or {},
        }

    # Stage A: baseline

    def _run_baseline(self, data_ref: Optional[str],
                       duration: int) -> Dict[str, Any]:
        from tools.prediction import predict_result
        params: Dict[str, Any] = {"simulation_duration": duration}
        if data_ref:
            params["input_data"] = {"data_ref": data_ref}
        return predict_result(params)

    # Stage B: intervention dispatcher

    def _run_intervention(self, data_ref: Optional[str], duration: int,
                           scenario: Dict[str, Any], aeration: Dict[str, Any],
                           warnings: List[str]) -> Dict[str, Any]:
        if scenario and not aeration:
            return self._run_scenario(data_ref, duration, scenario)
        if aeration and not scenario:
            return self._run_aeration(data_ref, duration, aeration)
        return self._run_composite(data_ref, duration, scenario, aeration, warnings)

    def _run_scenario(self, data_ref: Optional[str], duration: int,
                       scenario: Dict[str, Any]) -> Dict[str, Any]:
        from tools.prediction import predict_result
        params: Dict[str, Any] = {"simulation_duration": duration}
        if data_ref:
            params["input_data"] = {"data_ref": data_ref}
        params.update(scenario)
        return predict_result(params)

    def _run_aeration(self, data_ref: Optional[str], duration: int,
                       aeration: Dict[str, Any]) -> Dict[str, Any]:
        from tools.realtime_aeration_tool import realtime_aeration_control_tool
        params: Dict[str, Any] = {
            "control_mode":        aeration["mode"],
            "control_params":      aeration["control_params"],
            "simulation_duration": duration,
        }
        if data_ref:
            params["input_data"] = {"data_ref": data_ref}
        return realtime_aeration_control_tool(params)

    def _run_composite(self, data_ref: Optional[str], duration: int,
                        scenario: Dict[str, Any], aeration: Dict[str, Any],
                        warnings: List[str]) -> Dict[str, Any]:
        """
        Composite intervention:
          1. Apply scenario's flow/aeration multipliers to the input DataFrame
             via load_data.modify_input_data → store modified ref.
          2. Push scenario.extra_params (SRT, ras_ratio) through srt_backflow_control's
             stateful overrides — picked up by realtime_aeration_control_tool then reset.
          3. Run realtime_aeration_control_tool with the modified input ref.
        """
        from tools.srt_backflow_control import (set_srt_control, set_ras_control,
                                                 reset_srt_backflow_control)
        from tools.realtime_aeration_tool import realtime_aeration_control_tool

        modified_ref = self._apply_multipliers_to_data(data_ref, duration, scenario, warnings)

        extra = scenario.get("extra_params", {}) or {}
        applied_stateful_keys: List[str] = []
        try:
            for key in _STATEFUL_EXTRA_PARAM_KEYS:
                if key in extra:
                    val = float(extra[key])
                    if key == "SRT":
                        set_srt_control({"srt_days": val})
                    elif key == "ras_ratio":
                        set_ras_control({"ras_ratio": val})
                    applied_stateful_keys.append(key)
            for key in extra:
                if key not in _STATEFUL_EXTRA_PARAM_KEYS:
                    warnings.append(
                        f"Composite mode: extra_params key '{key}' is not in the stateful "
                        "override set and may not be honored by realtime_aeration_control_tool."
                    )

            params: Dict[str, Any] = {
                "control_mode":        aeration["mode"],
                "control_params":      aeration["control_params"],
                "simulation_duration": duration,
            }
            if modified_ref:
                params["input_data"] = {"data_ref": modified_ref}
            result = realtime_aeration_control_tool(params)
        finally:
            if applied_stateful_keys:
                try:
                    reset_srt_backflow_control()
                except Exception as e:
                    warnings.append(f"reset_srt_backflow_control failed after composite: {e}")
                else:
                    warnings.append(
                        f"Composite mode applied stateful overrides {applied_stateful_keys}; "
                        "reset after the simulation."
                    )

        return result

    def _apply_multipliers_to_data(self, data_ref: Optional[str], duration: int,
                                     scenario: Dict[str, Any],
                                     warnings: List[str]) -> Optional[str]:
        """
        Apply scenario.flow_multiplier / aeration_multiplier to the input data
        and store a new DataFrame ref. Returns the new ref, or the original
        data_ref if no multipliers were present.
        """
        multipliers = {k: v for k, v in scenario.items()
                       if k.endswith("_multiplier") or k.endswith("_offset")}
        if not multipliers:
            return data_ref  # nothing to do; downstream tool can use original ref

        from data_manager import data_manager
        from tools.load_data import load_data, modify_input_data

        if not data_ref:
            load_result = load_data({"type": "wastewater",
                                      "simulation_duration": duration})
            if load_result.get("status") != "success":
                warnings.append(f"Composite: load_data failed: {load_result.get('message','')}")
                return None
            data_ref = load_result["input_data_ref"]

        df = data_manager.get_dataframe(data_ref)
        if df is None:
            warnings.append(f"Composite: data_ref '{data_ref}' not in data_manager.")
            return None

        modified = modify_input_data(df, multipliers)
        return data_manager.store_dataframe(
            modified, f"ControlSkill composite input (mults={multipliers})"
        )

    # Stage C: delta + permit guardrail

    def _compute_delta(self, base: Dict[str, Any],
                        scen: Dict[str, Any]) -> Dict[str, Any]:
        base_eq = base.get("results", {}).get("effluent_quality", {}) or {}
        # realtime_aeration_control_tool may return a different envelope; normalise.
        scen_eq = self._extract_effluent_quality(scen)
        delta: Dict[str, Any] = {}
        for key in ("NH4_N_mg_L", "TN_mg_L", "COD_mg_L", "N2O_mg_L", "DO_mg_L"):
            b = base_eq.get(key)
            s = scen_eq.get(key)
            if isinstance(b, (int, float)) and isinstance(s, (int, float)):
                delta[key] = {
                    "baseline": b,
                    "scenario": s,
                    "abs":      round(s - b, 4),
                    "pct":      round((s - b) / b * 100, 2) if b else None,
                }
        return delta

    @staticmethod
    def _extract_effluent_quality(result: Dict[str, Any]) -> Dict[str, Any]:
        """Both predict_result and realtime_aeration_control_tool expose
        results.effluent_quality, but in slightly different envelopes. Normalise."""
        eq = result.get("results", {}).get("effluent_quality") or {}
        if eq:
            return eq
        return result.get("effluent_quality", {}) or {}

    def _check_permit_violations(self, scen: Dict[str, Any]) -> List[Dict[str, Any]]:
        eq = self._extract_effluent_quality(scen)
        permits = (self.plant_config.permit_limits or {}) if self.plant_config else {}
        out: List[Dict[str, Any]] = []
        # permit_limits keys follow the `<canonical>_mgL` convention defined in
        # ww_model_config*.xlsx -> Sensors; the canonical effluent_* prefix maps
        # to the simulation-result field names exposed by predict_result.
        mapping = {
            "effluent_TN_mgL":  "TN_mg_L",
            "effluent_NH4_mgL": "NH4_N_mg_L",
            "effluent_COD_mgL": "COD_mg_L",
        }
        for permit_key, result_key in mapping.items():
            limit = permits.get(permit_key)
            value = eq.get(result_key)
            if limit is None or value is None:
                continue
            if value > limit:
                out.append({
                    "metric":     result_key,
                    "limit":      limit,
                    "value":      value,
                    "exceeds_by": round(value - limit, 3),
                })
        return out

    # Stage D: LLM narration + recommendations

    def _llm_analyze(self, scenario: Dict[str, Any], aeration: Dict[str, Any],
                      base: Dict[str, Any], scen: Dict[str, Any],
                      delta: Dict[str, Any],
                      violations: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.llm is None:
            return {"summary": "LLM not provided; skipping analysis.",
                    "recommendations": []}

        intervention = {}
        if scenario:
            intervention["scenario"] = scenario
        if aeration:
            intervention["aeration_control"] = aeration

        base_compliance = base.get("results", {}).get("compliance_check", {}) or {}
        scen_compliance = (scen.get("results", {}).get("compliance_check")
                           or scen.get("compliance_check", {}) or {})

        prompt = (
            "You are advising a wastewater plant operator. A model-predictive control "
            "intervention has been simulated. Translate the deltas into a brief "
            "operator-facing summary, then propose 1-3 corrective actions. Each action "
            "MUST use one of the allowed action names.\n\n"
            f"INTERVENTION (one or both): {json.dumps(intervention, default=str)}\n\n"
            f"EFFLUENT DELTA (baseline → scenario): {json.dumps(delta, default=str)}\n\n"
            f"PERMIT VIOLATIONS DETECTED IN SCENARIO: {json.dumps(violations, default=str)}\n\n"
            f"BASELINE COMPLIANCE : {json.dumps(base_compliance, default=str)}\n"
            f"SCENARIO COMPLIANCE : {json.dumps(scen_compliance, default=str)}\n\n"
            f"ALLOWED ACTIONS: {sorted(_ALLOWED_ACTIONS)}\n\n"
            "Return STRICT JSON, no prose:\n"
            "{\n"
            '  "summary": "1-2 sentence operator-facing summary",\n'
            '  "recommendations": [\n'
            '    {"action": "<from ALLOWED_ACTIONS>", "target_value": <number-or-string>,\n'
            '     "expected_effect": "...", "risk": "...", "confidence": 0.0-1.0}\n'
            "  ]\n"
            "}"
        )

        try:
            raw = self.llm.invoke(prompt).content
        except Exception as e:
            logger.warning(f"Control LLM call failed: {e}")
            return {"summary": f"LLM call failed: {e}", "recommendations": []}

        return self._parse_llm_json(raw)

    def _parse_llm_json(self, raw: str) -> Dict[str, Any]:
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return {"summary": "Could not parse LLM JSON", "recommendations": []}
        try:
            return json.loads(m.group(0))
        except Exception as e:
            logger.debug(f"Control LLM JSON parse error: {e}; raw={raw[:300]}")
            return {"summary": f"JSON parse error: {e}", "recommendations": []}

    def _coerce_recommendations(self, raw_recs: List[Any],
                                  warnings: List[str]) -> List[Recommendation]:
        out: List[Recommendation] = []
        for item in raw_recs or []:
            if not isinstance(item, dict):
                continue
            action = str(item.get("action", "")).strip()
            if action not in _ALLOWED_ACTIONS:
                warnings.append(f"LLM proposed disallowed action '{action}' — dropped")
                continue
            out.append(Recommendation(
                action          = action,
                target_value    = item.get("target_value"),
                expected_effect = str(item.get("expected_effect", "")),
                risk            = str(item.get("risk", "")),
                confidence      = float(item.get("confidence", 0.5)),
            ))
        return out

    # Stage E: result assembly

    def _build_result(self, scenario: Dict[str, Any], aeration: Dict[str, Any],
                       base: Dict[str, Any], scen: Dict[str, Any],
                       delta: Dict[str, Any],
                       violations: List[Dict[str, Any]],
                       analysis: Dict[str, Any],
                       recs: List[Recommendation],
                       warnings: List[str]) -> SkillResult:

        intervention_label = []
        if scenario:
            intervention_label.append(f"scenario={scenario}")
        if aeration:
            intervention_label.append(f"aeration_control={aeration}")

        summary = analysis.get("summary") or \
                  f"Simulated intervention ({'; '.join(intervention_label)}); see deltas."

        findings: List[str] = []
        for metric, d in delta.items():
            pct = f"{d['pct']:+.1f}%" if d.get("pct") is not None else "n/a"
            findings.append(f"{metric}: {d['baseline']} → {d['scenario']} ({pct})")

        for v in violations:
            warnings.append(
                f"Permit violation in scenario: {v['metric']}={v['value']} > limit {v['limit']} "
                f"(exceeds by {v['exceeds_by']})"
            )

        evidence = {
            "scenario":             scenario,
            "aeration_control":     aeration,
            "baseline_results_ref": base.get("results_ref"),
            "scenario_results_ref": scen.get("results_ref"),
            "delta":                delta,
            "violations":           violations,
        }

        confidence = recs[0].confidence if recs else (0.3 if violations else 0.6)
        return SkillResult(
            summary         = summary,
            findings        = findings,
            recommendations = recs,
            evidence        = evidence,
            confidence      = confidence,
            warnings        = warnings,
        )
