"""
tools/calibration.py

Numerical calibration of kinetic / KLa parameters against historical SCADA data.

Used by LocaliseSkill (Stage D) and also independently callable as an atomic
Worker tool.

Design:
  Program (this tool) — runs differential_evolution over a parameter family,
                        evaluates each candidate via a full prediction
                        simulation, compares simulated MEAN of the target
                        metric(s) against the measured mean from the historical
                        DataFrame, returns the best parameter set.
  LLM — not involved in this tool (the LLM lives in LocaliseSkill which decides
        which family to calibrate based on the fit assessment).

Fit method (v1) caveats explicitly returned in the result envelope:
  - Mean comparison only (not time-series alignment).
  - Does NOT validate transient / dynamic response.

Calibratable families (4):
  AOB_kinetics, NOB_kinetics, heterotroph, oxygen_transfer
Non-calibratable (caller should not pass):
  geometry (physical reactor volumes), inlet_loading (sensor measurements;
  if mistrusted, use diagnose verify_sensor route instead).

Persistence:
  Default in-memory (tuned params return in result but bundle is not mutated).
  `persist=True` writes to plant_config.yaml.kinetic_overrides; subsequent
  ModelBundle.get_params_with_overrides() calls pick them up automatically.

Parameter family membership and bounds are hardcoded based on the literature
defaults for the kinetic parameters defined in ww_model_config*.xlsx
(Kinetics + Tanks sheets). To customise per plant, extend plant_config or
xlsx — see [[project-xlsx-sensors-refactor]] memory note for the planned
move of these tables into xlsx as the single source of truth.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from data_manager import data_manager

logger = logging.getLogger(__name__)


# Compute modes (calibration effort / parallelism profiles)
# -----------------------------------------------------------------------------
# Each candidate parameter set evaluated by differential_evolution runs a full
# solve_ivp simulation whose RHS is pure Python (GIL-bound), so multi-core
# scaling needs PROCESSES, not threads. The `workers` field below is forwarded
# to scipy's differential_evolution; the parallel path rehydrates the plant
# config + input DataFrame inside each worker process (see _init_worker), which
# is required on macOS/Windows where multiprocessing uses the 'spawn' start
# method and child processes start with empty module-global singletons.
#
# workers semantics:  1  -> serial (no pool; works everywhere, lowest overhead)
#                    n>1 -> that many worker processes
#                    -1  -> all CPU cores (os.cpu_count())
#
# Modes are a user-facing convenience; `max_iterations`, `workers`, `popsize`,
# `polish`, `tol` can each be overridden explicitly and take precedence over the
# mode's preset.
_COMPUTE_MODES: Dict[str, Dict[str, Any]] = {
    # Quick look on an ordinary laptop: small budget, single core, loose tol.
    "fast": {
        "maxiter": 15, "popsize": 10, "tol": 1e-2, "polish": False, "workers": 1,
    },
    # Default - reproduces the historical single-core behaviour.
    "balanced": {
        "maxiter": 30, "popsize": 15, "tol": 1e-3, "polish": False, "workers": 1,
    },
    # Workstation / server: large budget, all cores, local polish at the end.
    "thorough": {
        "maxiter": 80, "popsize": 20, "tol": 1e-4, "polish": True, "workers": -1,
    },
}
_DEFAULT_MODE = "balanced"


def _resolve_compute_mode(params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Pick a base mode preset, then apply any explicit per-knob overrides.

    mode="auto" selects 'thorough' on a multi-core box (>=4 logical CPUs) and
    'balanced' otherwise. Unknown mode names fall back to the default with a log
    warning rather than erroring, so a typo never aborts a calibration run.
    """
    requested = str(params.get("mode") or _DEFAULT_MODE).lower()
    if requested == "auto":
        requested = "thorough" if (os.cpu_count() or 1) >= 4 else "balanced"
    if requested not in _COMPUTE_MODES:
        logger.warning(
            f"Unknown calibration mode '{requested}'; falling back to "
            f"'{_DEFAULT_MODE}'. Allowed: {sorted(_COMPUTE_MODES)} (+ 'auto')."
        )
        requested = _DEFAULT_MODE

    cfg = dict(_COMPUTE_MODES[requested])
    # Explicit overrides win over the mode preset.
    if params.get("max_iterations") is not None:
        cfg["maxiter"] = int(params["max_iterations"])
    if params.get("workers") is not None:
        cfg["workers"] = int(params["workers"])
    if params.get("popsize") is not None:
        cfg["popsize"] = int(params["popsize"])
    if params.get("polish") is not None:
        cfg["polish"] = bool(params["polish"])
    if params.get("tol") is not None:
        cfg["tol"] = float(params["tol"])
    return requested, cfg


def _effective_workers(workers: int) -> int:
    """Translate the `workers` knob into a concrete positive core count.
    -1 (or any value below 1 other than... ) means 'all cores'. Capped at the
    machine's logical CPU count so we never oversubscribe."""
    n_cpu = os.cpu_count() or 1
    if workers is None or workers == 1:
        return 1
    if workers < 1:            # -1 and friends -> all cores
        return n_cpu
    return min(int(workers), n_cpu)


# Family membership
# Parameter names match exactly the keys in bundle.default_params() output
# (which come from ww_model_config*.xlsx Kinetics sheet + Tanks.KLa_param_name).

_PARAM_FAMILY_MEMBERS: Dict[str, List[str]] = {
    "AOB_kinetics": [
        "uAOB",      # max growth rate (1/d) — the ONLY calibrated AOB param.
        # bAOB / YAOB / K_AOBNH / K_AOB1O / K_AOB2O are held FIXED (in
        # plant_config.yaml kinetic_overrides). Rationale: effluent NH4 + a 3-point
        # grab profile (~4 constraints) can't identify 6 params, and the O2-demand
        # knobs (YAOB, K_AOB1O/2O) are exactly what dragged AE2 DO down when tuned.
        # Fixing them keeps nitrification identifiable via uAOB alone and prevents
        # the DO regression. YAOB=0.15, bAOB=0.1, K_AOBNH=1.0, K_AOB1O=0.5,
        # K_AOB2O=2.0 (literature / model defaults).
    ],
    "NOB_kinetics": [
        "uNOB",
        "bNOB",
        "YNOB",
        "K_NOBO",
        "K_NOBNO2",
    ],
    # NO3 profile family: production (uNOB) + the direct NO3-removal lever
    # (etag2 = anoxic reduction factor NO3->NO2, rho10). Downstream NH/NO2 are
    # depleted so raising uNOB alone can't lift NO3 — the deficit is
    # denitrification, so etag2 is the real knob. Minimal 2-param set.
    "nitrate": [
        "uNOB",
        "etag2",
    ],
    # NO3 + NO2 joint family. With AOB (NH oxidation flux) and KLa fixed, the
    # NO2/NO3 pools are governed by NOB (NO2->NO3: uNOB + K_NOBNO2 affinity) and
    # the forward denitrification reductions etag2 (NO3->NO2) and etag3 (NO2->NO).
    # NO2 pins NOB speed (sim over-accumulates NO2 in the aerobic zone when NOB is
    # too slow); NO3 then balances NOB production vs etag2 removal. The profile
    # objective normalizes per variable (scale=max|sample|) so tiny NO2 (~0.1) and
    # NO3 (~5) weigh comparably. etag4/etag5 (NO->N2O->N2) are downstream of NO2 in
    # the one-way cascade -> non-identifiable here, left for the N2O stage.
    "nitrate_nitrite": [
        "uNOB",
        "K_NOBNO2",
        "etag2",
        "etag3",
    ],
    # nitrate_nitrite PLUS the heterotroph O2 half-saturation K_HO. K_HO is the
    # O2 switch shared by aerobic heterotroph growth AND the denitrification
    # inhibition term K_HO/(K_HO+S_O): raising it lets denitrification proceed at
    # high aerobic DO, silently consuming the NO2/NO3 just produced. nitrate_nitrite
    # alone can only SPLIT the oxidized-N pool (etag2/etag3) — it has no lever on
    # the pool's total LEVEL, so etag2/etag3 peg at their bounds trying to
    # compensate. Adding K_HO supplies that level lever, making the NO3+NO2 profile
    # fit jointly identifiable. WWTP B-only (WWTP A keeps plain nitrate_nitrite).
    "nitrate_nitrite_ho": [
        "uNOB",
        "K_NOBNO2",
        "etag2",
        "etag3",
        "K_HO",
    ],
    # N2O production kinetics — calibrated by TRAJECTORY match (target_trajectories),
    # not means: N2O is too dynamic for a time-mean to constrain. AOB pathways
    # (etaAOBNN/etaAOBND/K_AOBNDO/K_AOBNNNO) + heterotroph N2O (K_HN2O, etag5).
    # etag4 (NO->N2O) is left out: near-collinear with etag5 here and weakly
    # identifiable from aerobic-zone probes.
    # K_AOBNO2 (NO2 half-saturation of the AOB-ND pathway, appears ONLY in the
    # N2O production rate rho4): at the model default 0.2 the ND rate is
    # saturated in NO2 (mainstream NO2 ~1-6 mgN/L), which discards the diurnal
    # NO2 signal; letting it rise lets ND N2O follow the load cycle.
    # Bounded at 3 to stay in a mainstream-plausible range.
    "n2o": [
        "etaAOBNN",
        "etaAOBND",
        "K_AOBNDO",
        "K_AOBNNNO",
        "K_AOBNO2",
        "K_HN2O",
        "etag5",
    ],
    "heterotroph": [
        "uH",
        "bH",
        "YH",
        "K_HS",
        "K_HO",
    ],
    # KLa base values per AE tank - name comes from Tanks.KLa_param_name
    # (k_ae1, k_ae2 for this plant). For other plants the names depend on
    # what's declared in the xlsx; we read them from bundle.kla_param_names.
    "oxygen_transfer": "<bundle.kla_param_names>",  # resolved at runtime
}

# Literature-default bounds. (min, max) per param.
_PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    # AOB
    "uAOB":     (0.3, 1.5),
    "bAOB":     (0.04, 0.15),
    "YAOB":     (0.08, 0.22),
    "K_AOBNH":  (0.5, 2.0),
    "K_AOB1O":  (0.1, 1.0),
    "K_AOB2O":  (0.5, 4.0),
    # NOB
    "uNOB":     (0.3, 1.0),
    "bNOB":     (0.02, 0.10),
    "YNOB":     (0.04, 0.10),
    "K_NOBO":   (0.3, 2.0),
    "K_NOBNO2": (0.05, 0.5),
    # Denitrification (anoxic reduction factors). etag2 governs NO3->NO2 (rho10) —
    # the dominant NO3-consuming step. Lower etag2 => less NO3 denitrified => NO3
    # rises. Default 0.28. (plant can override the range via calibration_bounds.)
    "etag2":    (0.05, 0.6),
    # etag3 governs NO2->NO (rho11). Lower => less NO2 denitrified. Default 0.16.
    "etag3":    (0.05, 0.5),
    # N2O production kinetics (trajectory stage). etaAOBND lower bound = its model
    # default 0.0001 (plant may keep this AOB-denit pathway near-off) — don't force
    # it on at 0.05.
    "etaAOBNN":  (0.10, 1.20),
    "etaAOBND":  (0.0001, 0.60),
    "K_AOBNDO":  (0.10, 2.00),
    "K_AOBNNNO": (0.001, 0.05),
    "K_AOBNO2":  (0.2, 3.0),
    "K_HN2O":    (0.005, 0.30),
    "etag5":     (0.10, 0.70),
    # Heterotroph
    "uH":       (3.0, 10.0),
    "bH":       (0.2, 0.8),
    "YH":       (0.4, 0.7),
    "K_HS":     (10.0, 40.0),
    "K_HO":     (0.1, 4.0),
    # KLa - generous range; per-plant tuning depends on diffuser hardware
    "_kla_default_bounds": (1.0, 30.0),  # applied to whatever kla param names
}

# Default fit channel per family. The corresponding measured column hints are
# below; the user can override via target_metrics= arg.
_DEFAULT_TARGET_METRICS: Dict[str, List[str]] = {
    "AOB_kinetics":    ["NH4_N_mg_L"],
    "NOB_kinetics":    ["NO3_mg_L"],
    "heterotroph":     ["COD_mg_L"],
    "oxygen_transfer": ["avg_AE1_DO_mg_L", "avg_AE2_DO_mg_L"],
}

# Bridge from a simulation-result metric key to (Sensors.Measures, Sensors.Tank).
# At runtime we look up bundle.sensors with this spec, then try the matching
# sensor's canonical name (and raw_column as fallback) against df.columns.
# tank=None means "any tank" - typical for effluent metrics that come off the
# last clarifier; the first matching sensor row wins, so order in xlsx matters.
_METRIC_SENSOR_SPEC: Dict[str, Tuple[str, Optional[str]]] = {
    "NH4_N_mg_L":      ("NH4", None),
    "NO3_mg_L":        ("NO3", None),
    "NO2_mg_L":        ("NO2", None),
    "TN_mg_L":         ("TN",  None),
    "COD_mg_L":        ("COD", None),
    "avg_AE1_DO_mg_L": ("DO",  "AE1"),
    "avg_AE2_DO_mg_L": ("DO",  "AE2"),
}


def find_measured_column(df_columns, bundle, metric: str) -> Optional[str]:
    """Resolve a simulation-result metric to a DataFrame column via
    bundle.sensors. Tries each matching sensor's canonical name first, then
    its raw_column. Falls back to the metric name itself when no sensor
    declaration matches (legacy data with column names == result keys).

    Returns the exact column name in df_columns, or None if nothing matches.
    """
    cols_lower = {str(c).lower(): c for c in df_columns}

    # Per-tank metric of the form "MEASURE@TANK" (e.g. "NH4@DEAR", "NO3@PAX1").
    # Resolve generically via the sensor whose (Measures, Tank) matches — lets any
    # plant point a calibration target at a specific in-reactor probe instead of
    # the effluent. See _evaluate / _per_tank_sim_value for the simulated side.
    if "@" in metric:
        measure, tank = metric.split("@", 1)
        for sensor in (getattr(bundle, "sensors", []) or []):
            if not isinstance(sensor, dict):
                continue
            if sensor.get("measures") != measure or sensor.get("tank") != tank:
                continue
            for name in (sensor.get("canonical"), sensor.get("raw_column")):
                if name and str(name).lower() in cols_lower:
                    return cols_lower[str(name).lower()]
        return None

    spec = _METRIC_SENSOR_SPEC.get(metric)
    if spec is not None:
        measures, tank_filter = spec
        for sensor in (getattr(bundle, "sensors", []) or []):
            if not isinstance(sensor, dict):
                continue
            if sensor.get("measures") != measures:
                continue
            if tank_filter and sensor.get("tank") != tank_filter:
                continue
            for name in (sensor.get("canonical"), sensor.get("raw_column")):
                if name and str(name).lower() in cols_lower:
                    return cols_lower[str(name).lower()]

    # Fallback: literal metric name as a column (covers users whose data uses
    # the prediction-result keys verbatim).
    return cols_lower.get(metric.lower())

# Measured-quantity -> generated-model state-variable suffix, for per-tank
# ("MEASURE@TANK") metrics. The full results df has one column per solute per
# reactor named "S{tank}_{var}" (see tools.prediction.extract_key_results.col).
_STATE_VAR: Dict[str, str] = {
    "NH4": "NH", "NH4_N": "NH", "NH": "NH",
    "NO3": "NO3", "NO2": "NO2", "N2O": "N2O", "O": "O", "DO": "O",
}


def _per_tank_sim_value(results_df, measure: str, tank: str) -> Optional[float]:
    """Mean of the simulated per-reactor concentration for a MEASURE@TANK metric.
    Returns None if the results df or the expected state column is absent."""
    if results_df is None:
        return None
    var = _STATE_VAR.get(measure, measure)
    cname = "S" + tank + "_" + var
    if cname not in results_df.columns:
        return None
    series = pd.to_numeric(results_df[cname], errors="coerce").dropna()
    return float(series.mean()) if not series.empty else None


# Where the simulated metric lives in the prediction result envelope.
# Keys: target_metric -> ('effluent_quality' or 'process_performance')
_METRIC_RESULT_LOCATION: Dict[str, str] = {
    "NH4_N_mg_L":      "effluent_quality",
    "NO3_mg_L":        "effluent_quality",
    "NO2_mg_L":        "effluent_quality",
    "TN_mg_L":         "effluent_quality",
    "COD_mg_L":        "effluent_quality",
    "avg_AE1_DO_mg_L": "process_performance",
    "avg_AE2_DO_mg_L": "process_performance",
}


# Parallel-evaluation plumbing (process pool)
# -----------------------------------------------------------------------------
# differential_evolution(workers=N) ships each candidate vector to a worker
# process. On 'spawn' platforms (macOS/Windows) the worker starts with an empty
# data_manager and no active plant config — and we must NOT pre-build our own
# Pool and pass `workers=pool.map`, because scipy does not reliably evaluate the
# population inside an externally-supplied pool's initialized workers (observed:
# the workers run uninitialized, so every simulation fails). Instead we use
# scipy's own integer `workers` and have each worker LAZILY self-initialize on
# its first objective call: set the active plant config (cheap, from a path) and
# load the input DataFrame from a temp pickle written once by the parent. Only
# the small path strings travel through `args`; the DataFrame is read from disk
# once per worker process, not re-pickled per candidate.

_WORKER_READY: set = set()  # per-process: data_refs this worker has rehydrated


def _objective_parallel(x,
                        param_names: List[str],
                        data_ref: str,
                        duration: int,
                        target_metrics: List[str],
                        measured_means: Dict[str, float],
                        config_path: str,
                        df_path: str,
                        measured_profile: Optional[Dict[str, Any]] = None,
                        measured_trajectories: Optional[Dict[str, Any]] = None) -> float:
    """Top-level (picklable) objective for the multi-process path. Lazily
    rehydrates this worker's global state (active plant + input DataFrame) the
    first time it sees `data_ref`, then evaluates one candidate."""
    if data_ref not in _WORKER_READY:
        try:
            from skill_layer.plant_config_loader import set_active_plant
            set_active_plant(config_path)
        except Exception as e:  # pragma: no cover - worker-side diagnostics
            logger.error(f"[calib worker] set_active_plant failed: {e}")
        try:
            df = pd.read_pickle(df_path)
            data_manager._data_store[data_ref] = {
                "data": df, "description": "calibration worker input",
                "timestamp": 0,
            }
            # CRITICAL: a fresh worker's data_manager counter starts at 0, so the
            # first predict_result's store_dataframe(results) would mint 'df_1'
            # and clobber our injected input ref. Push the counter far past any
            # plausible injected ref so generated result-refs never collide.
            data_manager._counter = max(getattr(data_manager, "_counter", 0),
                                        10_000_000)
        except Exception as e:  # pragma: no cover
            logger.error(f"[calib worker] could not load df from {df_path}: {e}")
        _WORKER_READY.add(data_ref)

    from skill_layer.plant_config_loader import get_active_plant_config
    plant_cfg = get_active_plant_config()
    candidate = {p: float(v) for p, v in zip(param_names, x)}
    return _evaluate(candidate, plant_cfg, data_ref,
                     duration, target_metrics, measured_means, measured_profile,
                     measured_trajectories)


def _build_measured_profile(plant_cfg, target_profiles: List[str]) -> Dict[str, Any]:
    """Build {var: {reactors, values, scale}} from plant_cfg.calibration_sampling
    for the requested state variables. scale = max |value| per var so reactors
    weigh comparably (and we never divide by a near-zero reactor value).

    A reactor entry of null/None/NaN is SKIPPED for that variable — used to mask
    reactors the model structurally cannot match (e.g. NO3 in the post-anoxic
    PAX/REAR zone, which depends on denitrification, not NOB). The masked
    reactors simply don't contribute to that variable's objective term.

    Per-variable normalization can be disabled via calibration_sampling.normalize
    ({var: false}): such a var uses scale=1.0 (absolute residuals). Use when a
    var's values are near zero (e.g. NO2 ~0.1) and dividing by its tiny max would
    inflate its over-prediction error and let it dominate the objective."""
    import math
    samp = getattr(plant_cfg, "calibration_sampling", None) or {}
    order = samp.get("reactor_order") or []
    normalize_map = samp.get("normalize") or {}
    out: Dict[str, Any] = {}
    for var in target_profiles or []:
        vals = samp.get(var)
        if not vals or len(vals) != len(order):
            continue
        reactors: List[str] = []
        fvals: List[float] = []
        for r, v in zip(order, vals):
            if v is None:
                continue
            fv = float(v)
            if math.isnan(fv):
                continue
            reactors.append(r)
            fvals.append(fv)
        if not fvals:
            continue
        if normalize_map.get(var, True) is False:
            scale = 1.0  # absolute residuals — see docstring
        else:
            scale = max((abs(v) for v in fvals), default=0.0) or 1.0
        out[var] = {"reactors": reactors, "values": fvals, "scale": scale}
    return out


def _build_measured_trajectories(hist_df, bundle, metrics: List[str],
                                  warmup_days: float = 2.0,
                                  spike_cap: Any = None) -> Dict[str, Any]:
    """Build {metric: {measure, tank, values, valid, scale}} for per-point
    TRAJECTORY matching. metric is "MEASURE@TANK" (e.g. "N2O@AE1"); the measured
    column is resolved via bundle.sensors. Points are masked (excluded) when
    NaN/negative, above spike_cap (un-modelable sensor transients), or within the
    warm-up window (first warmup_days, so the integrator settles before scoring).
    scale = max|valid measured| per metric so multiple probes weigh comparably.

    spike_cap: scalar applied to all metrics, or {metric: cap} per metric, or None.
    """
    import numpy as np
    out: Dict[str, Any] = {}
    warmup_n = int(round(warmup_days * 96))   # 96 samples/day at 15-min
    for m in metrics or []:
        if "@" not in m:
            continue
        measure, tank = m.split("@", 1)
        col = find_measured_column(hist_df.columns, bundle, m)
        if col is None:
            continue
        vals = pd.to_numeric(hist_df[col], errors="coerce").values.astype(float)
        valid = np.isfinite(vals) & (vals >= 0.0)
        cap = spike_cap.get(m) if isinstance(spike_cap, dict) else spike_cap
        if cap is not None:
            valid &= (vals <= float(cap))
        if 0 < warmup_n < len(valid):
            valid[:warmup_n] = False
        if not valid.any():
            continue
        scale = float(np.max(np.abs(vals[valid]))) or 1.0
        out[m] = {"measure": measure, "tank": tank,
                  "values": vals, "valid": valid, "scale": scale}
    return out


# Main entry

def calibrate_kinetics(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calibrate one parameter family via differential_evolution against
    historical SCADA data.

    Args (params dict):
        historical_data_ref: str   required; DataFrame ref in data_manager
                                    that contains measured effluent columns.
        parameter_family:    str   required; one of AOB_kinetics, NOB_kinetics,
                                    heterotroph, oxygen_transfer.
        target_metrics:      list  optional; effluent / process metrics to fit.
                                    Defaults per family if omitted.
        simulation_duration: int   optional, default 40 days.
        mode:                str   optional, default "balanced". Compute profile:
                                    "fast"      laptop quick-look (15 iter, 1 core)
                                    "balanced"  historical default (30 iter, 1 core)
                                    "thorough"  workstation (80 iter, ALL cores,
                                                local polish)
                                    "auto"      thorough on >=4-core boxes, else
                                                balanced.
        workers:             int   optional; override the mode's parallelism.
                                    1 = serial, n = n processes, -1 = all cores.
                                    Multi-core uses processes (sim RHS is
                                    GIL-bound); state is rehydrated per worker.
        max_iterations:      int   optional; override the mode's maxiter.
        popsize:             int   optional; override DE population multiplier.
        polish:              bool  optional; override final L-BFGS-B polish.
        tol:                 float optional; override DE convergence tol.
        persist:             bool  optional, default False. If True, writes
                                    tuned values to plant_config.yaml under
                                    kinetic_overrides.
        seed:                int   optional; passed to differential_evolution.

    Returns: standard tool result envelope (see module docstring).
    """
    t0 = time.time()
    try:
        family = params.get("parameter_family")
        data_ref = params.get("historical_data_ref")
        duration = int(params.get("simulation_duration", 40))
        do_persist = bool(params.get("persist", False))
        seed = params.get("seed", 42)

        # Resolve the compute mode (effort + parallelism) and any overrides.
        mode_name, mode_cfg = _resolve_compute_mode(params)
        max_iter = int(mode_cfg["maxiter"])
        n_workers = _effective_workers(mode_cfg["workers"])

        if family not in _PARAM_FAMILY_MEMBERS:
            return _err(
                f"Unknown parameter_family '{family}'. "
                f"Allowed: {sorted(_PARAM_FAMILY_MEMBERS.keys())}"
            )
        if not data_ref:
            return _err("historical_data_ref is required.")

        plant_cfg, bundle = _get_active_plant_and_bundle()
        if plant_cfg is None:
            return _err("No active plant config. Call load_plant_config first.")

        hist_df = data_manager.get_dataframe(data_ref)
        if hist_df is None:
            return _err(f"historical_data_ref '{data_ref}' not in data_manager.")

        # Resolve which params belong to this family + their bounds
        param_names, bounds = _resolve_family(family, bundle)
        if not param_names:
            return _err(
                f"Family '{family}' resolved to an empty parameter list. "
                "Check plant model has the expected kinetic params."
            )

        # Apply per-plant / explicit bound overrides. This is where physical
        # constraints live — e.g. wwtp_a caps k_ae3/k_rear below k_ae1/k_ae2
        # via plant_config.calibration_bounds so a small zone's KLa can't exceed
        # the main aeration tanks. An explicit bounds_overrides arg wins over the
        # plant config, which wins over the generic literature bounds.
        bounds = _apply_bounds_overrides(param_names, bounds, plant_cfg, params)

        # Targets: spatial profile (grab samples) and/or scalar metrics.
        target_profiles = list(params.get("target_profiles") or [])
        measured_profile = _build_measured_profile(plant_cfg, target_profiles)
        if target_profiles and not measured_profile:
            return _err(
                f"target_profiles {target_profiles} requested but no matching "
                f"calibration_sampling profile found in plant config "
                f"(need reactor_order + per-var arrays of equal length)."
            )

        # Trajectory targets: per-point time-series match (e.g. N2O@AE1/AE3).
        target_trajectories = list(params.get("target_trajectories") or [])
        measured_trajectories = _build_measured_trajectories(
            hist_df, bundle, target_trajectories,
            warmup_days=float(params.get("trajectory_warmup_days", 2)),
            spike_cap=params.get("trajectory_spike_cap"),
        ) if target_trajectories else {}
        if target_trajectories and not measured_trajectories:
            return _err(
                f"target_trajectories {target_trajectories} requested but no "
                "measured column resolved via sensors (or all points masked)."
            )

        # Scalar metrics: skip when calibrating purely against a profile/trajectory.
        if (target_profiles or target_trajectories) and not params.get("target_metrics"):
            target_metrics: List[str] = []
            measured_means: Dict[str, float] = {}
        else:
            target_metrics = params.get("target_metrics") or _DEFAULT_TARGET_METRICS.get(family, [])
            measured_means = _extract_measured(hist_df, target_metrics, bundle)
            if not measured_means and not measured_profile and not measured_trajectories:
                return _err(
                    f"None of target_metrics {target_metrics} were found in the "
                    f"historical DataFrame columns: {list(hist_df.columns)[:20]}... "
                    f"Declare the measurement in ww_model_config*.xlsx → Sensors."
                )

        # Trajectory targets are carried to parallel workers through the
        # objective args (small numpy arrays, picklable), so multi-core works
        # for trajectory fits too.

        # Snapshot current parameter values (defaults + any prior overrides)
        current_params = bundle.get_params_with_overrides(plant_cfg)
        original_values = {p: float(current_params[p])
                            for p in param_names if p in current_params}
        if len(original_values) < len(param_names):
            missing = [p for p in param_names if p not in current_params]
            return _err(
                f"Some family params missing from bundle defaults: {missing}. "
                "Check xlsx Kinetics / Tanks sheets."
            )

        # Baseline objective (current state)
        baseline_obj = _evaluate(
            original_values, plant_cfg, data_ref,
            duration, target_metrics, measured_means, measured_profile,
            measured_trajectories,
        )

        # Optimisation
        from scipy.optimize import differential_evolution

        de_kwargs = dict(
            maxiter=max_iter, seed=seed, tol=float(mode_cfg["tol"]),
            popsize=int(mode_cfg["popsize"]), polish=bool(mode_cfg["polish"]),
            init="sobol",
        )

        eval_count = {"n": 0}
        df_path: Optional[str] = None
        try:
            if n_workers <= 1:
                # Serial path: simple closure, works on every platform, no IPC.
                def objective(x):
                    candidate = {p: float(v) for p, v in zip(param_names, x)}
                    eval_count["n"] += 1
                    return _evaluate(candidate, plant_cfg, data_ref,
                                     duration, target_metrics, measured_means,
                                     measured_profile, measured_trajectories)

                result = differential_evolution(objective, bounds, **de_kwargs)
            else:
                # Parallel path: scipy's own worker pool (workers=N). Each worker
                # lazily rehydrates from the active-plant yaml path + a temp
                # pickle of the input DataFrame (written once here). updating=
                # 'deferred' is required by scipy whenever workers != 1.
                import os
                import tempfile

                df_path = os.path.join(
                    tempfile.gettempdir(), f"_calib_{os.getpid()}_{data_ref}.pkl"
                )
                hist_df.to_pickle(df_path)
                result = differential_evolution(
                    _objective_parallel, bounds,
                    args=(param_names, data_ref, duration,
                          target_metrics, measured_means,
                          plant_cfg._source_path, df_path, measured_profile,
                          measured_trajectories),
                    workers=n_workers, updating="deferred",
                    **de_kwargs,
                )
                # popsize * ndim candidates per generation, over nit generations.
                eval_count["n"] = int(result.nfev)
        finally:
            if df_path is not None:
                try:
                    import os
                    os.remove(df_path)
                except OSError:
                    pass

        tuned_values = {p: float(v) for p, v in zip(param_names, result.x)}
        tuned_obj = float(result.fun)

        # Improvement gate
        improved = tuned_obj < baseline_obj
        if not improved:
            return {
                "status":             "error",
                "message":            "Calibration did not improve fit.",
                "parameter_family":   family,
                "target_metrics":     target_metrics,
                "objective_before":   baseline_obj,
                "objective_after":    tuned_obj,
                "original_params":    original_values,
                "tuned_params":       tuned_values,   # informational only
                "target_profiles":    target_profiles,
                "iterations":         int(result.nit),
                "evaluations":        eval_count["n"],
                "compute_mode":       mode_name,
                "workers_used":       n_workers,
                "fit_method":         ("trajectory" if measured_trajectories else
                                       "spatial_profile" if measured_profile else
                                       "mean_comparison"),
                "elapsed_seconds":    round(time.time() - t0, 1),
            }

        # Persist (optional)
        persisted = False
        persist_error: Optional[str] = None
        if do_persist:
            try:
                from skill_layer.plant_config_loader import persist_kinetic_overrides
                persist_kinetic_overrides(plant_cfg, tuned_values, family=family)
                persisted = True
            except Exception as e:
                persist_error = str(e)
                logger.warning(f"persist_kinetic_overrides failed: {e}")

        return {
            "status":             "success" if persist_error is None else "partial",
            "parameter_family":   family,
            "target_metrics":     target_metrics,
            "target_profiles":    target_profiles,
            "target_trajectories": target_trajectories,
            "measured_means":     measured_means,
            "tuned_params":       tuned_values,
            "original_params":    original_values,
            "objective_before":   baseline_obj,
            "objective_after":    tuned_obj,
            "improvement_pct":    round((baseline_obj - tuned_obj) / baseline_obj * 100, 2)
                                  if baseline_obj > 0 else None,
            "iterations":         int(result.nit),
            "evaluations":        eval_count["n"],
            "compute_mode":       mode_name,
            "workers_used":       n_workers,
            "elapsed_seconds":    round(time.time() - t0, 1),
            "fit_method":         ("trajectory" if measured_trajectories else
                                   "spatial_profile" if measured_profile else
                                   "mean_comparison"),
            "fit_method_caveats": [
                "Trajectory mode: simulated S{tank}_{var}(t) vs measured probe series "
                "POINT-BY-POINT (masked + per-metric normalized)."
                if measured_trajectories else
                "Profile mode: simulated per-reactor TIME-MEAN vs grab-sample value, "
                "normalized per variable by max|sample|." if measured_profile else
                "Compares simulated mean vs measured mean over the simulation window.",
                "Trajectory mode DOES score dynamic response."
                if measured_trajectories else
                "Does NOT validate dynamic response or transient accuracy.",
            ],
            "persisted":          persisted,
            "persist_error":      persist_error,
            "param_bounds_used":  {p: b for p, b in zip(param_names, bounds)},
        }

    except Exception as e:
        import traceback
        logger.error(f"calibrate_kinetics failed: {e}\n{traceback.format_exc()}")
        return _err(f"calibrate_kinetics exception: {e}", traceback=traceback.format_exc())


# Helpers

def _err(msg: str, **extra) -> Dict[str, Any]:
    return {"status": "error", "message": msg, **extra}


def _get_active_plant_and_bundle():
    from skill_layer.plant_config_loader import get_active_plant_config
    from skill_layer.model_registry import get_or_build_model

    plant_cfg = get_active_plant_config()
    if plant_cfg is None:
        return None, None
    bundle = get_or_build_model(plant_cfg)
    return plant_cfg, bundle


def _resolve_family(family: str, bundle) -> Tuple[List[str], List[Tuple[float, float]]]:
    """
    Return (param_names, bounds) for the requested family.
    oxygen_transfer is resolved at runtime from bundle.kla_param_names so each
    plant uses its own KLa param names (k_ae1, k_ae2, ...).
    """
    if family == "oxygen_transfer":
        names = list((getattr(bundle, "kla_param_names", {}) or {}).values())
        # Bounds RELATIVE to each plant's own default kla (0.1x .. 10x). A fixed
        # absolute range (e.g. 1..30) is wrong across plants: kla coefficient
        # magnitude depends on the airflow law and units (WWTP A ~0.001..0.25,
        # other plants O(1..10)). Relative bounds bracket the true value on every
        # plant. Falls back to the literature default range when a default is 0.
        defaults = bundle.default_params() if bundle is not None else {}
        lo_mult, hi_mult = 0.1, 10.0
        bounds = []
        for n in names:
            d = float(defaults.get(n, 0.0) or 0.0)
            bounds.append((d * lo_mult, d * hi_mult) if d > 0
                          else _PARAM_BOUNDS["_kla_default_bounds"])
        return names, bounds

    names = list(_PARAM_FAMILY_MEMBERS[family])
    bounds = [_PARAM_BOUNDS[n] for n in names if n in _PARAM_BOUNDS]
    # Defensive: drop any name without a registered bound
    names = [n for n in names if n in _PARAM_BOUNDS]
    return names, bounds


def _apply_bounds_overrides(param_names: List[str],
                            bounds: List[Tuple[float, float]],
                            plant_cfg,
                            params: Dict[str, Any]) -> List[Tuple[float, float]]:
    """Override per-param (lo, hi) bounds from plant_cfg.calibration_bounds and
    an optional bounds_overrides arg. Params not mentioned keep their resolved
    (literature / relative) bounds. Precedence: arg > plant_cfg > resolved."""
    overrides: Dict[str, Any] = {}
    cfg_bounds = getattr(plant_cfg, "calibration_bounds", None) or {}
    overrides.update(cfg_bounds)
    overrides.update(params.get("bounds_overrides") or {})
    if not overrides:
        return bounds

    out: List[Tuple[float, float]] = []
    for name, b in zip(param_names, bounds):
        ov = overrides.get(name)
        if ov is not None and len(ov) == 2:
            lo, hi = float(ov[0]), float(ov[1])
            if lo > hi:
                lo, hi = hi, lo
            out.append((lo, hi))
            logger.info(f"calibrate: bound override {name} -> ({lo}, {hi})")
        else:
            out.append(b)
    return out


def _extract_measured(df: pd.DataFrame,
                       target_metrics: List[str],
                       bundle) -> Dict[str, float]:
    """
    For each target metric, resolve the measured column via bundle.sensors
    (ww_model_config*.xlsx → Sensors) and compute its mean. Returns
    {metric → mean_value} for the metrics found.
    """
    out: Dict[str, float] = {}
    for metric in target_metrics:
        col = find_measured_column(df.columns, bundle, metric)
        if col is None:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if not series.empty:
            out[metric] = float(series.mean())
    return out


def _evaluate(candidate_params: Dict[str, float],
              plant_cfg,
              data_ref: str,
              duration: int,
              target_metrics: List[str],
              measured_means: Dict[str, float],
              measured_profile: Optional[Dict[str, Any]] = None,
              measured_trajectories: Optional[Dict[str, Any]] = None) -> float:
    """
    Run prediction with candidate kinetic overrides; return normalized
    sum-of-squares error. Three objective kinds (may combine):
      - scalar metrics:  simulated mean vs measured_means[metric]  (rel. error)
      - spatial profile: simulated per-reactor time-mean of S{reactor}_{var}
                         vs the grab-sample profile, normalized by each var's
                         own scale (so reactors weight comparably).
      - trajectory:      simulated S{tank}_{var}(t) vs the measured probe series
                         POINT-BY-POINT (masked + per-metric normalized). Used for
                         dynamic variables (N2O) a time-mean can't constrain.
    Failed sims get a large penalty so DE steers away from them.
    """
    from tools.prediction import predict_result

    # store_results=False: during DE we score a candidate and throw the frame
    # away, so predict_result hands the result table back in-memory ('results_df')
    # instead of copying it into data_manager. Avoids thousands of df.copy() calls
    # and the dead-frame pile-up that ballooned memory/disk.
    sim = predict_result({
        "input_data":          {"data_ref": data_ref},
        "simulation_duration": duration,
        "extra_params":        candidate_params,
        "store_results":       False,
    })

    if not sim.get("simulation_successful"):
        return 1e10  # heavy penalty for failed simulation

    eq = sim.get("results", {}).get("effluent_quality", {}) or {}
    pp = sim.get("results", {}).get("process_performance", {}) or {}
    # In-memory result frame (not stored); used by per-tank / profile / trajectory
    # objectives. Falls back to the stored ref for robustness if a caller ever
    # leaves store_results at its default.
    results_df = sim.get("results_df")
    if results_df is None and sim.get("results_ref"):
        results_df = data_manager.get_dataframe(sim.get("results_ref"))

    obj = 0.0
    n_terms = 0
    for m in target_metrics:
        if "@" in m:
            # Per-tank metric: read simulated mean of S{tank}_{var} from the full
            # state df, not the aggregated effluent/process dicts.
            measure, tank = m.split("@", 1)
            sim_val = _per_tank_sim_value(results_df, measure, tank)
        else:
            loc = _METRIC_RESULT_LOCATION.get(m, "effluent_quality")
            sim_val = (eq if loc == "effluent_quality" else pp).get(m)
        meas = measured_means.get(m)
        if not isinstance(sim_val, (int, float)) or meas is None or meas == 0:
            continue
        obj += ((sim_val - meas) / meas) ** 2
        n_terms += 1

    # Spatial-profile objective (grab samples along the reactor train).
    if measured_profile and results_df is not None:
        for var, prof in measured_profile.items():
            scale = prof.get("scale") or 1.0
            for reactor, mval in zip(prof["reactors"], prof["values"]):
                cname = "S" + reactor + "_" + var
                if cname not in results_df.columns:
                    continue
                series = pd.to_numeric(results_df[cname], errors="coerce").dropna()
                if series.empty:
                    continue
                obj += ((float(series.mean()) - mval) / scale) ** 2
                n_terms += 1

    # Trajectory objective (per-point time-series, e.g. N2O@AE1).
    if measured_trajectories and results_df is not None:
        import numpy as np
        for spec in measured_trajectories.values():
            var = _STATE_VAR.get(spec["measure"], spec["measure"])
            cname = "S" + spec["tank"] + "_" + var
            if cname not in results_df.columns:
                continue
            sim_series = pd.to_numeric(results_df[cname], errors="coerce").values
            mvals, valid, scale = spec["values"], spec["valid"], spec["scale"]
            n = min(len(sim_series), len(mvals))
            vm = valid[:n] & np.isfinite(sim_series[:n])
            if vm.any():
                diff = (sim_series[:n][vm] - mvals[:n][vm]) / scale
                obj += float(np.mean(diff ** 2))   # one term = this probe's mean SSE
                n_terms += 1

    if n_terms == 0:
        return 1e10  # nothing to fit -> treat as bad
    return obj
