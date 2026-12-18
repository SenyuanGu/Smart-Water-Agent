"""
Realtime Aeration Control Tool
================================
Provides four aeration control modes for the wastewater treatment agent:
  - nh4_based:    PID control driven by NH concentration inside each AE tank
  - do_setpoint:  PID control driven by aerobic zone DO concentration
  - intermittent: On/off cycling with configurable duty cycle and period
  - always_on:    Fixed aeration multiplier (baseline)

Uses the Skill Layer generated model (ModelBundle) as the simulation engine.
Column names follow the generated model convention: S{TankName}_{Var}.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import time
import sys
from pathlib import Path
from data_manager import data_manager

current_dir = Path(__file__).parent
parent_dir  = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from tools.load_data import load_data, validate_wastewater_data
from tools.srt_backflow_control import get_pending_overrides


# Default control parameters per mode
# Tank-name-agnostic schema:
# setpoint   (number)  : default setpoint applied to every AE tank
# setpoints  (dict)    : optional per-tank override {tank_name: value}
# multiplier (number)  : default airflow multiplier applied to every AE tank
# multipliers(dict)    : optional per-tank override

DEFAULT_CONTROL_PARAMS = {
    "nh4_based": {
        "setpoint": 5.0, "setpoints": {},
        "kp": 0.5, "ki": 0.1, "kd": 0.05,
        "max_integral": 10.0, "control_gain": 0.1, "control_interval": 0.25,
    },
    "do_setpoint": {
        "setpoint": 2.0, "setpoints": {},
        "kp": 2.0, "ki": 0.3, "kd": 0.15,
        "max_integral": 50.0, "control_gain": 0.1, "control_interval": 0.25,
    },
    "intermittent": {
        "on_multiplier": 1.0, "off_multiplier": 0.1,
        "duty_cycle": 0.5,    "cycle_period": 6.0,
    },
    "always_on": {
        "multiplier": 0.8, "multipliers": {},
    },
}


def _normalize_control_params(control_mode: str,
                              params: dict,
                              ae_tanks: list) -> dict:
    """
    Fill per-tank setpoint/multiplier dicts for tanks without explicit values.
    Returns a new dict.
    """
    p = dict(params)

    if control_mode in ("nh4_based", "do_setpoint"):
        sps = dict(p.get("setpoints", {}))
        default_sp = float(p.get("setpoint",
                                  DEFAULT_CONTROL_PARAMS[control_mode]["setpoint"]))
        for tank in ae_tanks:
            sps.setdefault(tank, default_sp)
        p["setpoints"] = sps

    elif control_mode == "always_on":
        mults = dict(p.get("multipliers", {}))
        default_mult = float(p.get("multiplier",
                                    DEFAULT_CONTROL_PARAMS["always_on"]["multiplier"]))
        for tank in ae_tanks:
            mults.setdefault(tank, default_mult)
        p["multipliers"] = mults

    return p


def _attach_ae_columns(results: pd.DataFrame,
                       schedules: dict,
                       ae_tanks: list,
                       n_out: int) -> None:
    """
    Write per-tank columns to `results` (mutates in place):
      - `AirFlow_{tank}`: primary per-tank multiplier column. energy_calculation
        and carbon_footprint use this to compute power for N AE tanks.
    """
    for tank in ae_tanks:
        sched = schedules[tank][:n_out]
        results[f'AirFlow_{tank}'] = sched


# Skill Layer helpers

def _get_bundle():
    """Load active plant ModelBundle. Returns None if Skill Layer is inactive."""
    try:
        from skill_layer.plant_config_loader import get_active_plant_config
        from skill_layer.model_registry import get_or_build_model
        cfg = get_active_plant_config()
        return get_or_build_model(cfg) if cfg else None
    except Exception as e:
        print(f"Skill Layer unavailable: {e}")
        return None


def _get_ae_tanks(bundle) -> list:
    """Return AE tank names from bundle. Uses ae_aeration_modes (populated from
    the xlsx Tanks sheet) so it works regardless of how reactors are named.
    Falls back to tank_types, then to substring matching."""
    modes = getattr(bundle, 'ae_aeration_modes', {}) or {}
    if modes:
        # Preserve REACTOR_NAMES ordering
        return [n for n in bundle.REACTOR_NAMES if n in modes]
    tt = getattr(bundle, 'tank_types', {}) or {}
    if tt:
        return [n for n in bundle.REACTOR_NAMES if tt.get(n) == 'AE']
    return [n for n in bundle.REACTOR_NAMES if 'AE' in n.upper()]


def _get_effluent_tank(bundle) -> str:
    """Return the clarifier (CL) tank name, fallback to last reactor."""
    tt = getattr(bundle, 'tank_types', {}) or {}
    for name in reversed(bundle.REACTOR_NAMES):
        is_cl = (tt.get(name) == 'CL') if tt else 'CL' in name.upper()
        if is_cl:
            return name
    return bundle.REACTOR_NAMES[-1]


def _col(tank: str, var: str) -> str:
    """Build column name: S{tank}_{var} or X{tank}_{var}."""
    sol = {'N2', 'N2O', 'NH', 'NH2OH', 'NO', 'NO2', 'NO3', 'O', 'S'}
    return ('S' if var in sol else 'X') + tank + '_' + var


# PID controller

class RealtimePIDController:
    """Real-time per-tank PID controller for aeration adjustment.

    Generalised to N AE tanks. Each tank carries its own setpoint, integral,
    and previous-error state. The dict-of-tanks API replaces the old fixed
    r2/r3 signature.
    """

    AE_MIN = 0.25
    AE_MAX = 1.3

    def __init__(self, setpoints: dict, kp, ki, kd,
                 max_integral, control_gain, control_type,
                 ae_min=None, ae_max=None):
        """
        Args:
            setpoints:    {tank_name: setpoint_value} for every controlled tank
            control_type: "nh4" (error = measured - setpoint) or
                          "do"  (error = setpoint - measured)
            ae_min/ae_max: airflow-multiplier bounds (override the class default
                          1.3 cap when the plant's blowers allow more headroom).
        """
        if not setpoints:
            raise ValueError("PID requires at least one setpoint")
        if ae_min is not None:
            self.AE_MIN = float(ae_min)
        if ae_max is not None:
            self.AE_MAX = float(ae_max)
        self.setpoints    = dict(setpoints)
        self.tanks        = list(setpoints.keys())
        self.kp           = kp
        self.ki           = ki
        self.kd           = kd
        self.max_integral = max_integral
        self.control_gain = control_gain
        self.control_type = control_type.lower()   # "nh4" or "do"

        self.prev_error     = {t: 0.0 for t in self.tanks}
        self.integral       = {t: 0.0 for t in self.tanks}
        self.last_ctrl_time = 0.0
        self.control_log    = []

    def update(self, values: dict, current_ae: dict, t: float = 0.0) -> dict:
        """Compute new aeration multipliers for each controlled tank.

        Args:
            values:     {tank: measured_value} latest reactor readings
            current_ae: {tank: current_multiplier}
            t:          current simulation time (h)

        Returns:
            {tank: new_multiplier} - only the tanks present in setpoints.
            Tanks with non-finite or wildly out-of-range readings keep
            their current multiplier.
        """
        dt = t - self.last_ctrl_time if self.last_ctrl_time > 0 else 0.25
        new_ae   = {}
        log_entry = {'t': t}

        for tank in self.tanks:
            val = values.get(tank, float('nan'))
            ae  = current_ae.get(tank, 1.0)
            sp  = self.setpoints[tank]
            log_entry[f'{tank}_val']       = val
            log_entry[f'{tank}_ae_before'] = ae

            if not np.isfinite(val) or abs(val) > 1000:
                new_ae[tank] = ae
                log_entry[f'{tank}_ae_after'] = ae
                continue

            if self.control_type == "nh4":
                e = val - sp
            else:  # do
                e = sp - val

            self.integral[tank] = float(np.clip(
                self.integral[tank] + e * dt,
                -self.max_integral, self.max_integral
            ))
            deriv  = self.kd * (e - self.prev_error[tank]) / dt if dt > 0 else 0.0
            output = self.kp * e + self.ki * self.integral[tank] + deriv
            new    = float(np.clip(ae + output * self.control_gain,
                                    self.AE_MIN, self.AE_MAX))
            new_ae[tank] = new
            log_entry[f'{tank}_ae_after'] = new
            self.prev_error[tank] = e

        self.control_log.append(log_entry)
        self.last_ctrl_time = t
        return new_ae


# Aeration schedule builder

def _build_aeration_schedule(n_steps: int,
                              dt_h: float,
                              control_mode: str,
                              control_params: dict,
                              bundle,
                              results_df_placeholder=None) -> Dict[str, np.ndarray]:
    """
    Build per-timestep aeration factor arrays for each AE tank.

    For PID modes (nh4_based / do_setpoint) the schedule is computed
    iteratively during the forward simulation pass that follows.
    This function handles the stateless modes only; PID schedules
    are returned as initial arrays that get updated in the simulation loop.

    Returns:
        {tank_name: np.ndarray of shape (n_steps,)}
    """
    ae_tanks    = _get_ae_tanks(bundle)
    multipliers = control_params.get("multipliers", {})  # per-tank (normalized)
    on_mult     = control_params.get("on_multiplier",  1.0)
    off_mult    = control_params.get("off_multiplier", 0.1)
    dc          = control_params.get("duty_cycle",     0.5)
    period      = control_params.get("cycle_period",   6.0)
    default_mult = control_params.get("multiplier", 0.8)

    schedules = {}
    for tank in ae_tanks:
        arr = np.ones(n_steps, dtype=float)
        if control_mode == "always_on":
            arr[:] = float(multipliers.get(tank, default_mult))
        elif control_mode == "intermittent":
            for step in range(n_steps):
                t_h     = step * dt_h
                pos     = (t_h % period) / period
                arr[step] = on_mult if pos < dc else off_mult
        # PID modes: start with default 1.0, updated during simulation
        schedules[tank] = arr

    return schedules


# Helpers to reach the generated model module

def _get_model_module(bundle):
    """Locate the dynamically-imported generated-model module so we can read
    DT_H, COLUMNS, ATOL_VEC, N_STATE. Returns None if missing."""
    name = f'_wwtp_model_{bundle.model_path.stem}'
    return sys.modules.get(name)


def _get_extra_overrides() -> Dict[str, Any]:
    """Pull any pending SRT/RAS overrides set by srt_backflow_control tool."""
    try:
        from tools.srt_backflow_control import get_pending_overrides
        return get_pending_overrides()
    except Exception:
        return {}


# Main simulation entry

def _run_controlled_simulation(input_data: pd.DataFrame,
                                bundle,
                                plant_cfg,
                                control_mode: str,
                                control_params: dict,
                                initial_state=None) -> pd.DataFrame:
    """
    Run a full simulation with real-time aeration control.

      - Stateless modes (always_on, intermittent): pre-build AirFlow_<tank>
        columns, single shot via bundle.run_simulation.
      - PID modes (nh4_based, do_setpoint): true closed-loop via segmented
        solve_ivp (see _run_closed_loop_pid). Each control interval the segment
        is integrated, the PID reads the segment-end reactor state, and the
        next segment runs with the updated AirFlow multiplier.
    """
    from tools.prediction import _adapt_input

    model_params = bundle.get_params_with_overrides(
        plant_cfg, extra_overrides=_get_extra_overrides()
    )
    ae_tanks     = _get_ae_tanks(bundle)
    norm_params  = _normalize_control_params(control_mode, control_params, ae_tanks)

    if control_mode in ("nh4_based", "do_setpoint"):
        return _run_closed_loop_pid(
            input_data, bundle, plant_cfg,
            control_mode, norm_params, model_params,
            initial_state=initial_state,
        )

    # Stateless modes ----------------------------------------------------------
    mod        = _get_model_module(bundle)
    dt_h       = float(getattr(mod, 'DT_H', 0.25)) if mod is not None else 0.25
    n_steps    = len(input_data)
    schedules  = _build_aeration_schedule(
        n_steps, dt_h, control_mode, norm_params, bundle
    )

    mod_input = input_data.copy()
    for tank in ae_tanks:
        col = f'AirFlow_{tank}'
        # Control output is a MULTIPLIER on the plant's actual airflow, not a bare
        # factor that replaces it. This keeps the written airflow in the model's
        # native scale — raw SCADA airflow (WWTP A, ~1000-2000) or normalized
        # duty factor (WWTP B, ~1) — so kla = k_ae*airflow stays physical. When
        # the input has no airflow column, fall back to a unit baseline.
        base = input_data[col].values if col in input_data.columns else 1.0
        mod_input[col] = schedules[tank] * base

    gen_input = _adapt_input(mod_input, bundle, plant_cfg)
    results   = bundle.run_simulation(input_data=gen_input, params=model_params,
                                      y0=initial_state)

    _attach_ae_columns(results, schedules, ae_tanks, len(results))

    if 'Inflow' not in results.columns and 'Inflow' in input_data.columns:
        results['Inflow'] = input_data['Inflow'].values[:len(results)]

    return results


# True closed-loop PID via segmented solve_ivp

def _run_closed_loop_pid(input_data: pd.DataFrame,
                          bundle,
                          plant_cfg,
                          control_mode: str,
                          control_params: dict,
                          model_params: dict,
                          initial_state=None) -> pd.DataFrame:
    """
    Segment the time horizon into chunks of length ctrl_steps. For each chunk:
      1. Patch AirFlow_<tank> columns with the current PID multiplier.
      2. Build a WastewaterSim over just this chunk and integrate.
      3. Read segment-final reactor state (DO of AE tanks for do_setpoint mode,
         NH of AE tanks for nh4_based mode), feed to PID.update().
      4. Use the new multiplier for the next chunk.
    Final-segment state is the y0 of the next segment, so concentrations evolve
    continuously across the seam.
    """
    from scipy.integrate import solve_ivp
    from tools.prediction import _adapt_input

    ae_tanks = _get_ae_tanks(bundle)
    if not ae_tanks:
        raise ValueError("Closed-loop PID requires at least one AE tank.")

    mod = _get_model_module(bundle)
    if mod is None:
        raise RuntimeError(
            f"Cannot locate generated-model module for bundle {bundle.plant_id}; "
            "the model must be loaded via skill_layer.model_registry first."
        )

    dt_h     = float(getattr(mod, 'DT_H', 0.25))
    N_R      = bundle.N_R
    N_V      = bundle.N_V
    COLUMNS  = list(mod.COLUMNS)
    ATOL_VEC = getattr(mod, 'ATOL_VEC', None)

    ctrl_type = 'nh4' if control_mode == 'nh4_based' else 'do'
    # control_params is already normalized by the caller; setpoints dict is
    # populated for every AE tank.
    setpoints = dict(control_params.get('setpoints', {}))
    if not setpoints:
        # Safety fallback if caller bypassed _normalize_control_params.
        default_sp = float(control_params.get(
            'setpoint',
            DEFAULT_CONTROL_PARAMS[control_mode]['setpoint']))
        setpoints = {t: default_sp for t in ae_tanks}

    pid = RealtimePIDController(
        setpoints    = setpoints,
        kp           = float(control_params.get('kp',            0.5 if ctrl_type == 'nh4' else 2.0)),
        ki           = float(control_params.get('ki',            0.1 if ctrl_type == 'nh4' else 0.3)),
        kd           = float(control_params.get('kd',           0.05 if ctrl_type == 'nh4' else 0.15)),
        max_integral = float(control_params.get('max_integral', 10.0 if ctrl_type == 'nh4' else 50.0)),
        control_gain = float(control_params.get('control_gain',  0.1)),
        control_type = ctrl_type,
        ae_min       = control_params.get('min_ae'),
        ae_max       = control_params.get('max_ae'),
    )

    ctrl_interval_h = float(control_params.get('control_interval', 0.25))
    ctrl_steps      = max(int(round(ctrl_interval_h / dt_h)), 1)

    ri_by_tank = {n: i for i, n in enumerate(bundle.REACTOR_NAMES) if n in ae_tanks}
    # Dynamic VAR_NAMES lookup; model order is no longer assumed fixed.
    var_to_track = 'NH' if ctrl_type == 'nh4' else 'O'
    try:
        var_idx = bundle.VAR_NAMES.index(var_to_track)
    except ValueError:
        raise RuntimeError(
            f"VAR '{var_to_track}' not in bundle.VAR_NAMES={bundle.VAR_NAMES}; "
            "cannot run PID control on this variable.")

    full_input = input_data.copy()
    for tank in ae_tanks:
        col = f'AirFlow_{tank}'
        if col not in full_input.columns:
            full_input[col] = 1.0
    # Baseline (plant-native) airflow per tank; the PID multiplier scales THIS,
    # so the written airflow stays in the model's scale (raw SCADA or duty
    # factor). Captured before the loop overwrites the columns.
    base_air = {tank: full_input[f'AirFlow_{tank}'].values.astype(float).copy()
                for tank in ae_tanks}

    N          = len(full_input)
    ae_history = {t: np.ones(N, dtype=float) for t in ae_tanks}
    current_ae = {t: 1.0 for t in ae_tanks}

    y            = (np.asarray(initial_state, dtype=float).copy()
                    if initial_state is not None else bundle.default_y0().copy())
    all_y_blocks = []
    all_t        = []
    seg_start    = 0
    seg_count    = 0

    print(f"PID closed-loop: {control_mode}, ctrl_interval={ctrl_interval_h}h "
          f"({ctrl_steps} steps), {N} total timesteps")

    while seg_start < N - 1:
        seg_end = min(seg_start + ctrl_steps, N - 1)
        n_pts   = seg_end - seg_start + 1
        if n_pts < 2:
            break

        for tank in ae_tanks:
            col_idx = full_input.columns.get_loc(f'AirFlow_{tank}')
            seg_air = current_ae[tank] * base_air[tank][seg_start:seg_end + 1]
            full_input.iloc[seg_start:seg_end + 1, col_idx] = seg_air
            ae_history[tank][seg_start:seg_end + 1] = current_ae[tank]

        seg_df = full_input.iloc[seg_start:seg_end + 1].reset_index(drop=True).copy()
        # Re-zero t for this segment. WastewaterSim uses _t0 = t[0] internally;
        # if seg_df.t starts at e.g. 96, solve_ivp called with t_span=(0, n-1)
        # would feed t-_t0 = -96 into inp interpolation and explode.
        if 't' in seg_df.columns:
            seg_df['t'] = np.arange(len(seg_df), dtype=float)
        gen_input = _adapt_input(seg_df, bundle, plant_cfg)

        sim    = bundle.WastewaterSim(model_params, gen_input)
        t_eval = np.arange(n_pts, dtype=float)
        # Guard: a per-state atol vector must match the state length, else
        # solve_ivp raises "atol has wrong shape". Fall back to a scalar when
        # the model's ATOL_VEC length doesn't match y (e.g. warm-start or a
        # differently-sized state vector). Prevents the intervention from
        # crashing regardless of how the tool is invoked.
        atol_use = (ATOL_VEC if (ATOL_VEC is not None
                                 and np.ndim(ATOL_VEC) == 1
                                 and len(ATOL_VEC) == len(y)) else 1e-6)
        sol    = solve_ivp(
            sim.rhs, (0.0, float(n_pts - 1)), y,
            method='BDF', rtol=1e-3,
            atol=atol_use,
            t_eval=t_eval, dense_output=False,
        )
        if not sol.success:
            print(f"  segment [{seg_start},{seg_end}] solver warning: {sol.message}")

        # Drop the first sample on non-initial segments to avoid duplicating the seam.
        keep_from = 0 if seg_count == 0 else 1
        all_y_blocks.append(sol.y[:N_R * N_V, keep_from:])
        all_t.append(seg_start + t_eval[keep_from:])

        # PID update from the final reactor state in this segment. The NH4 mode
        # reads NH inside each AE tank, not effluent NH.
        y = sol.y[:, -1]
        values = {
            tank: float(max(y[ri_by_tank[tank] * N_V + var_idx], 0.0))
            for tank in ae_tanks
        }
        new_ae = pid.update(values, current_ae, seg_end * dt_h)
        # PID returns only tanks present in its setpoints (= all AE tanks here).
        for tank, val in new_ae.items():
            current_ae[tank] = float(val)

        seg_start = seg_end
        seg_count += 1

    y_full = np.concatenate(all_y_blocks, axis=1)
    t_full = np.concatenate(all_t)
    results = pd.DataFrame(y_full.T, columns=COLUMNS, index=t_full)

    n_out = len(results)
    _attach_ae_columns(results, ae_history, ae_tanks, n_out)

    if 'Inflow' in input_data.columns and 'Inflow' not in results.columns:
        results['Inflow'] = input_data['Inflow'].values[:n_out]

    final_summary = ", ".join(f"{t}={current_ae[t]:.3f}" for t in ae_tanks)
    print(f"PID closed-loop done: {seg_count} segments, final ae[{final_summary}]")

    return results


# Result extraction

def _extract_results(results_df: pd.DataFrame,
                     bundle,
                     control_mode: str,
                     control_params: dict) -> Dict[str, Any]:
    """
    Extract effluent quality, compliance, control performance, and
    integrated energy from simulation results.
    Column names use the generated model format: S{Tank}_{Var}.
    """
    eff_tank = _get_effluent_tank(bundle)
    ae_tanks = _get_ae_tanks(bundle)

    days    = control_params.get('compliance_days', 3)
    last_n  = days * 24 * 4
    last_df = results_df.iloc[-last_n:] if len(results_df) >= last_n else results_df

    def safe_mean(df, tank, var, dec=2, default=0.0):
        c = _col(tank, var)
        return round(float(df[c].mean()), dec) if c in df.columns else default

    eff_nh4 = safe_mean(last_df, eff_tank, 'NH')
    eff_no2 = safe_mean(last_df, eff_tank, 'NO2')
    eff_no3 = safe_mean(last_df, eff_tank, 'NO3')
    eff_tn  = round(eff_nh4 + eff_no2 + eff_no3, 2)
    eff_cod = safe_mean(last_df, eff_tank, 'S', 1)
    eff_do  = safe_mean(last_df, eff_tank, 'O')

    tn_limit  = control_params.get('TN_limit',  15.0)
    cod_limit = control_params.get('COD_limit', 100.0)

    effluent_quality = {
        'NH4_N_mg_L': eff_nh4, 'TN_mg_L': eff_tn,
        'COD_mg_L': eff_cod,   'DO_mg_L': eff_do,
        'effluent_tank': eff_tank,
    }

    compliance_check = {
        'TN_compliant':      eff_tn  <= tn_limit,
        'COD_compliant':     eff_cod <= cod_limit,
        'overall_compliant': eff_tn  <= tn_limit and eff_cod <= cod_limit,
        'standards_used': {'TN_limit_mg_L': tn_limit, 'COD_limit_mg_L': cod_limit,
                           'compliance_days': days},
        'TN_details': {'avg_last_days_mg_L': eff_tn,
                       'margin_mg_L': round(tn_limit - eff_tn, 2),
                       'days_averaged': days},
    }

    # Aeration performance summary per AE tank
    control_performance = {}
    for tank in ae_tanks:
        col = f'AirFlow_{tank}'
        if col in results_df.columns:
            control_performance[f'final_ae_{tank}'] = round(float(results_df[col].iloc[-1]), 3)
            control_performance[f'avg_ae_{tank}']   = round(float(results_df[col].mean()),    3)
            control_performance[f'std_ae_{tank}']   = round(float(results_df[col].std()),     3)

    # Per-AE-tank DO average
    for tank in ae_tanks:
        c = _col(tank, 'O')
        if c in results_df.columns:
            control_performance[f'avg_{tank}_DO'] = round(float(results_df[c].mean()), 2)

    # Integrated energy analysis
    energy_analysis = {}
    try:
        from tools.energy_calculation import calculate_energy_consumption
        e_result = calculate_energy_consumption(results_df)
        if e_result['status'] == 'success':
            energy_analysis = e_result['energy_summary']
        else:
            energy_analysis = {'error': e_result.get('message', 'Energy calc failed')}
    except Exception as e:
        energy_analysis = {'error': str(e)}

    # Store results and return reference
    results_ref = data_manager.store_dataframe(
        results_df,
        f"Realtime aeration control - {control_mode}"
    )

    return {
        'effluent_quality':    effluent_quality,
        'compliance_check':    compliance_check,
        'control_performance': control_performance,
        'energy_analysis':     energy_analysis,
        'control_info':        {'control_mode': control_mode,
                                'control_params_used': control_params},
        'data_ref':            results_ref,
    }


# Public tool function

def realtime_aeration_control_tool(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Agent tool: run wastewater simulation with real-time aeration control.

    Args:
        params: {
            'control_mode':         'nh4_based' | 'do_setpoint' |
                                    'intermittent' | 'always_on'
            'simulation_duration':  int  (days, used when loading fresh data)
            'input_data':           {'data_ref': 'df_X'}  (optional)
            'control_params':       dict  (mode-specific overrides)
        }

    Returns:
        Standard result dict with effluent_quality, compliance_check,
        control_performance, energy_analysis, input_data_ref, results_ref.
    """
    try:
        control_mode        = params.get('control_mode', 'do_setpoint')
        simulation_duration = params.get('simulation_duration', 30)
        control_params      = {
            **DEFAULT_CONTROL_PARAMS.get(control_mode, {}),
            **params.get('control_params', {}),
        }

        valid_modes = ["nh4_based", "do_setpoint", "intermittent", "always_on"]
        if control_mode not in valid_modes:
            return {'status': 'error',
                    'message': f"Invalid control_mode '{control_mode}'. "
                               f"Choose from {valid_modes}"}

        print(f"Starting real-time {control_mode} control simulation...")

        # Load bundle
        bundle = _get_bundle()
        if bundle is None:
            return {'status': 'error',
                    'message': "No active plant config. Call load_plant_config first."}

        # Get plant config for _adapt_input
        from skill_layer.plant_config_loader import get_active_plant_config
        plant_cfg = get_active_plant_config()

        # Load input data
        original_input_ref = None
        if 'input_data' in params and isinstance(params['input_data'], dict):
            ref = params['input_data'].get('data_ref')
            if not ref:
                raise ValueError("input_data must contain 'data_ref'")
            input_data = data_manager.get_dataframe(ref)
            if input_data is None:
                raise ValueError(f"DataManager: ref not found: {ref}")
            original_input_ref = ref
            print(f"Using data from DataManager (ref: {ref})")
        else:
            print("No upstream data, loading fresh data...")
            dr = load_data({'type': 'wastewater',
                            'simulation_duration': simulation_duration})
            if dr['status'] != 'success':
                return {'status': 'error', 'message': dr['message']}
            original_input_ref = dr['input_data_ref']
            input_data = data_manager.get_dataframe(original_input_ref)
            if input_data is None:
                return {'status': 'error', 'message': 'DataManager: data not found'}

        validation = validate_wastewater_data(input_data)
        if not validation['is_valid'] and validation['errors']:
            raise ValueError(f"Data validation errors: {validation['errors']}")

        # Optional warm-start biomass state (e.g. from running the pre-event
        # history), so control windows don't start from an unestablished y0.
        # Accept it from params, or ride it in on the input DataFrame's .attrs
        # (so the LLM agent only needs to pass a data_ref, not a 150-dim vector).
        initial_state = params.get('initial_state')
        if initial_state is None and isinstance(getattr(input_data, "attrs", None), dict):
            initial_state = input_data.attrs.get('initial_state')
        if initial_state is not None:
            initial_state = np.asarray(initial_state, dtype=float)
            print(f"Warm-start: using provided initial_state (len {len(initial_state)})")

        # Run controlled simulation
        results_df  = _run_controlled_simulation(
            input_data, bundle, plant_cfg, control_mode, control_params,
            initial_state=initial_state,
        )

        # Extract results
        final_results = _extract_results(results_df, bundle, control_mode, control_params)
        print(f"Real-time {control_mode} control simulation completed.")

        return {
            'status':                 'success',
            'control_mode':           control_mode,
            'simulation_duration_days': simulation_duration,
            'data_points':            len(input_data),
            'results':                final_results,
            'input_data_ref':         original_input_ref,
            'results_ref':            final_results.get('data_ref'),
            'timestamp':              time.strftime('%Y-%m-%d %H:%M:%S'),
        }

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[realtime_aeration_control] FAILED: {e}\n{tb}")   # surface the line in logs
        return {
            'status':        'error',
            'message':       f"Realtime control failed: {e}",
            'error_details': tb,
            'timestamp':     time.strftime('%Y-%m-%d %H:%M:%S'),
        }
