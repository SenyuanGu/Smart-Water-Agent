"""
Energy consumption calculation for wastewater treatment system.
All reactor geometry and flow parameters come from ModelBundle.default_params()
(generated from ww_model_config*.xlsx). config.py is only used for ENERGY_PARAMS.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Union
import logging
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import ENERGY_PARAMS, FLOW_M3D_TO_M3S
from data_manager import data_manager

logger = logging.getLogger(__name__)


# Skill Layer: read parameters from ModelBundle

def _get_bundle():
    """Get the active plant's ModelBundle; return None on failure"""
    try:
        from skill_layer.plant_config_loader import get_active_plant_config
        from skill_layer.model_registry import get_or_build_model
        cfg = get_active_plant_config()
        if cfg is None:
            return None
        return get_or_build_model(cfg)
    except Exception as e:
        logger.debug(f"Skill Layer unavailable: {e}")
        return None


def _tank_volumes(bundle) -> Dict[str, float]:
    """Read each tank volume (m³) from default_params(); key format V_{TankName}"""
    p = bundle.default_params()
    return {name: float(p[f'V_{name}'])
            for name in bundle.REACTOR_NAMES
            if f'V_{name}' in p}


def _anoxic_volume_m3(bundle) -> float:
    """Total AX + AN tank volume (m³), used for mixing energy"""
    tt = getattr(bundle, 'tank_types', {}) or {}
    return sum(v for name, v in _tank_volumes(bundle).items()
               if tt.get(name) in ('AX', 'AN'))


def _total_volume_m3(bundle) -> float:
    """Total non-CL tank volume (m³), used for SRT/WAS calculation"""
    tt = getattr(bundle, 'tank_types', {}) or {}
    return sum(v for name, v in _tank_volumes(bundle).items()
               if tt.get(name) != 'CL')


def _ras_ratio(bundle) -> float:
    """Read ras_ratio from default_params()"""
    p = bundle.default_params()
    return float(p.get('ras_ratio', p.get('RAS_ratio', 1.0)))


def _srt(bundle) -> Optional[float]:
    """Read SRT (days) from default_params()"""
    p = bundle.default_params()
    v = p.get('SRT') or p.get('srt_val')
    return float(v) if v is not None else None


def _mlss_from_results(data_df: pd.DataFrame, bundle) -> Optional[float]:
    """Read MLSS (mg/L) from simulation results, preferring the last AE tank"""
    tt = getattr(bundle, 'tank_types', {}) or {}
    ae_tanks = [n for n in bundle.REACTOR_NAMES if tt.get(n) == 'AE']
    for tank in reversed(ae_tanks):
        cols = [f'X{tank}_{v}' for v in ['H', 'AOB', 'NOB', 'I']]
        avail = [c for c in cols if c in data_df.columns]
        if avail:
            return float(data_df[avail].sum(axis=1).mean())
    return None


# Mixing energy

def calculate_mixing_energy(duration_hours: float,
                             reactor_volumes: Dict[str, float]) -> Dict[str, float]:
    """Compute mixing energy for anoxic/anaerobic zones"""
    ep   = ENERGY_PARAMS
    v_m3 = reactor_volumes['Vanoxic'] / 1000
    kw   = ep['mixing_power_coefficient'] * v_m3 / 1000 * ep['mixing_time_fraction']
    return {
        'total_mixing_energy_kwh': round(kw * duration_hours, 2),
        'mixing_power_kw':         round(kw, 2),
        'anoxic_volume_m3':        round(v_m3, 1),
    }


# Pumping energy

def calculate_pump_energy(flow_data: pd.Series,
                           duration_hours: float,
                           ras_ratio: float,
                           srt_days: Optional[float] = None,
                           mlss_mg_l: Optional[float] = None,
                           total_volume_m3: Optional[float] = None) -> Dict[str, float]:
    """Compute pumping energy (influent + RAS + WAS). flow_data is in canonical units of m³/d."""
    ep  = ENERGY_PARAMS
    dt  = 0.25
    ras = pd.Series(ras_ratio, index=flow_data.index)
    ras_flow = flow_data * ras

    was_flow = pd.Series(0.0, index=flow_data.index)
    if srt_days and mlss_mg_l and total_volume_m3:
        was_m3d = (total_volume_m3 * mlss_mg_l / 1000) / (srt_days * 1.3)
        was_flow = pd.Series(was_m3d, index=flow_data.index)   # m³/d, canonical

    def energy(q_m3d):
        # Hydraulic power P[W] = rho*g*Q*H/eff with Q in m³/s -> convert from
        # canonical m³/d, then /1000 for W->kW. Single unit assumption (m³/d)
        # lives in config.FLOW_M3D_TO_M3S, shared with the carbon module.
        q_m3s = q_m3d * FLOW_M3D_TO_M3S
        kw = (ep['water_density_kg_m3'] * ep['gravity_m_s2'] * q_m3s
              * ep['pump_head_m'] / ep['pump_efficiency'] / 1000.0)
        return kw, float((kw * dt).sum())

    total_flow      = flow_data + ras_flow + was_flow
    pw_total, _     = energy(total_flow)
    _,  e_inflow    = energy(flow_data)
    _,  e_ras       = energy(ras_flow)
    _,  e_was       = energy(was_flow)

    return {
        'total_pump_energy_kwh': round(float((pw_total * dt).sum()), 2),
        'influent_energy_kwh':   round(e_inflow, 2),
        'ras_energy_kwh':        round(e_ras, 2),
        'was_energy_kwh':        round(e_was, 2),
        'pump_power_kw':         round(float(pw_total.mean()), 2),
        'avg_inflow_m3d':        round(float(flow_data.mean()), 1),
        'avg_ras_flow_m3d':      round(float(ras_flow.mean()), 1),
        'avg_was_flow_m3d':      round(float(was_flow.mean()), 1),
        'ras_ratio_used':        ras_ratio,
        'srt_days_used':         srt_days,
        'total_volume_m3_used':  total_volume_m3,
    }


# Main calculation function

def calculate_energy_consumption(input_data: Any = None) -> Dict[str, Any]:
    """
    Compute total wastewater treatment system energy (aeration + mixing + pumping).

    All geometry/flow parameters are read from ModelBundle.default_params() (from the xlsx).
    Aeration energy reads generated-model AirFlow_{tank} columns.

    Args:
        input_data: {'data_ref': 'df_X'} or pd.DataFrame
    """
    try:
        # Read data
        if input_data is None:
            raise ValueError("Input data required.")
        elif isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
        elif isinstance(input_data, dict):
            if 'data_ref' not in input_data:
                raise ValueError("input_data must contain 'data_ref'")
            df = data_manager.get_dataframe(input_data['data_ref'])
            if df is None:
                raise ValueError(f"DataManager ref not found: {input_data['data_ref']}")
        else:
            raise ValueError(f"Unsupported input type: {type(input_data)}")

        if df.empty:
            raise ValueError("Input data is empty")

        bundle = _get_bundle()
        if bundle is None:
            raise RuntimeError(
                "No active plant ModelBundle. Call load_plant_config first.")

        # Aeration energy consumption
        base_kw = ENERGY_PARAMS['aeration_base_power_kw']
        dt      = 0.25

        tt           = getattr(bundle, 'tank_types', {}) or {}
        ae_tanks     = [n for n in bundle.REACTOR_NAMES if tt.get(n) == 'AE']
        airflow_cols = {t: f'AirFlow_{t}' for t in ae_tanks
                        if f'AirFlow_{t}' in df.columns}

        if not airflow_cols:
            raise ValueError("No aeration columns found. Expected AirFlow_{tank}.")

        if airflow_cols:
            # Generated-model format: one AirFlow_{tank} column per AE tank
            powers = {t: base_kw * (df[c]) ** 3
                      for t, c in airflow_cols.items()}
            total_aer_pw  = sum(powers.values())
            per_tank_kwh  = {t: float((p * dt).sum()) for t, p in powers.items()}
            aer_cols_used = list(airflow_cols.values())

        total_aer_kwh  = float((total_aer_pw * dt).sum())
        duration_hours = len(df) * dt

        # Mixing energy consumption (volume read from bundle)
        anoxic_L = _anoxic_volume_m3(bundle) * 1000

        mixing = calculate_mixing_energy(duration_hours, {'Vanoxic': anoxic_L})

        # Pumping energy consumption. ras_ratio / SRT default to the bundle, BUT a
        # caller simulating a non-default scenario (e.g. the optimise skill sweeping
        # RAS / SRT) can pass overrides on the input dict so the RAS-pump and WAS
        # energy track THAT scenario instead of the bundle defaults — otherwise every
        # RAS/SRT candidate would be charged identical pumping energy.
        ras_override = srt_override = None
        if isinstance(input_data, dict):
            ras_override = input_data.get('ras_ratio')
            srt_override = input_data.get('srt_days', input_data.get('SRT'))
        ras  = float(ras_override) if ras_override is not None else _ras_ratio(bundle)
        srt  = float(srt_override) if srt_override is not None else _srt(bundle)
        vol  = _total_volume_m3(bundle)
        mlss = _mlss_from_results(df, bundle) or 3000.0

        if 'Inflow' not in df.columns:
            raise ValueError("Missing 'Inflow' column (canonical from "
                             "ww_model_config*.xlsx → Sensors)")

        pumps = calculate_pump_energy(
            df['Inflow'], duration_hours,
            ras_ratio=ras, srt_days=srt,
            mlss_mg_l=mlss, total_volume_m3=vol,
        )

        # Summary
        total = total_aer_kwh + mixing['total_mixing_energy_kwh'] + pumps['total_pump_energy_kwh']

        def pct(x): return round(x / total * 100, 1) if total > 0 else 0

        return {
            'status': 'success',
            'energy_summary': {
                'total_energy_kwh':      round(total, 2),
                'duration_hours':        round(duration_hours, 1),
                'energy_per_day_kwh':    round(total / (duration_hours / 24), 2),
                'aeration_energy_kwh':   round(total_aer_kwh, 2),
                'aeration_percent':      pct(total_aer_kwh),
                'aeration_energy_by_tank_kwh': {
                    tank: round(kwh, 2) for tank, kwh in per_tank_kwh.items()
                },
                'aeration_avg_power_kw': round(float(total_aer_pw.mean()), 2),
                'mixing_energy_kwh':     mixing['total_mixing_energy_kwh'],
                'mixing_percent':        pct(mixing['total_mixing_energy_kwh']),
                'mixing_power_kw':       mixing['mixing_power_kw'],
                'pump_energy_kwh':       pumps['total_pump_energy_kwh'],
                'pump_percent':          pct(pumps['total_pump_energy_kwh']),
                'pump_power_kw':         pumps['pump_power_kw'],
            },
            'detailed_breakdown': {'mixing_details': mixing, 'pump_details': pumps},
            'configuration': {
                'aeration_columns':  aer_cols_used,
                'geometry_source':   'ModelBundle (xlsx)',
                'ras_ratio_used':    ras,
                'srt_days_used':     srt,
                'total_volume_m3':   vol,
            },
            'message': (
                f"Energy: {total:.1f} kWh "
                f"(Aeration {pct(total_aer_kwh)}%, "
                f"Mixing {pct(mixing['total_mixing_energy_kwh'])}%, "
                f"Pumping {pct(pumps['total_pump_energy_kwh'])}%)"
            ),
        }

    except Exception as e:
        logger.error(f"Energy calculation failed: {e}")
        return {'status': 'error', 'error': str(e), 'message': str(e)}
