"""
Carbon Footprint Calculator for Wastewater Treatment
======================================================
Calculates Scope 1 (CH4, N2O direct emissions) and
Scope 2 (electricity indirect emissions).

N2O calculation: gas stripping via kla * liquid_N2O across all AE tanks.
Column names follow the generated model convention: S{TankName}_{Var}.
kla parameters are read from ModelBundle.default_params() (from xlsx Kinetics).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from tools.energy_calculation import calculate_energy_consumption
from config import FLOW_M3D_TO_L_PER_H
from data_manager import data_manager

# Emission factors (kg CO2-eq per unit)

EMISSION_FACTORS = {
    'CH4_GWP':                27,     # GWP100 (was 265 = N2O's value by mistake; CH4 ~28)
    'N2O_GWP':                273,    # GWP100 IPCC AR5 (AR6: ~273)
    'CH4_EF_kgCH4_per_kgCOD': 0.25,  # IPCC: Bo * 16/12
    'MCF':                    0.075,  # Methane Correction Factor (aerobic system)
    'electricity_kgCO2_per_kWh': 0.59,  # Australia grid average
}


# Skill Layer helpers

def _get_bundle():
    """Return active ModelBundle; raise if unavailable."""
    from skill_layer.plant_config_loader import get_active_plant_config
    from skill_layer.model_registry import get_or_build_model

    cfg = get_active_plant_config()
    if cfg is None:
        raise RuntimeError("No active plant configuration")

    bundle = get_or_build_model(cfg)
    if bundle is None:
        raise RuntimeError("Failed to build active ModelBundle")

    return bundle


def _get_ae_tanks(bundle) -> list:
    """Return AE tank names from bundle, read from authoritative TANK_TYPES."""
    if bundle is None:
        return []
    tt = getattr(bundle, 'tank_types', {}) or {}
    if tt:
        return [n for n in bundle.REACTOR_NAMES if tt.get(n) == 'AE']
    return [n for n in bundle.REACTOR_NAMES if 'AE' in n.upper()]


def _col(tank: str, var: str) -> str:
    """Build generated-model column name: S{tank}_{var} or X{tank}_{var}."""
    sol = {'N2', 'N2O', 'NH', 'NH2OH', 'NO', 'NO2', 'NO3', 'O', 'S'}
    return ('S' if var in sol else 'X') + tank + '_' + var


# N2O stripping calculation

def _kla_val_series(entry: dict, params: dict, df: pd.DataFrame):
    """Reproduce the model's kla_val [1/timestep] time series for one AE tank,
    from its AERATION_LAW entry. Returns None if the tank's mode can't be
    reconstructed from a results frame (e.g. do_ctrl needs the PI integral
    state, which is not exported) or a required input column is missing.

    Mirrors the mode-specific kla_val formulas inlined into the generated
    _rhs_core (ww_model_generator_excel.build_code). Keep in sync.
    """
    mode  = entry.get('mode')
    scale = float(entry.get('kla_scale', 0.25))
    if mode == 'airflow':
        col = entry['airflow_col']
        if col not in df.columns:
            return None
        k  = float(params.get(entry['kla_param'], 0.0))
        ae = df[col].values.astype(float)
        # kla_val = alpha * (k * kla_scale) * airflow ** n_exp
        return entry.get('alpha', 1.0) * k * scale * (ae ** entry.get('n_exp', 0.5))
    if mode == 'fixed':
        k = float(params.get(entry['kla_param'], 0.0))
        return np.full(len(df), k * scale)
    if mode == 'dynamic':
        col = entry['col']
        if col not in df.columns:
            return None
        v = np.clip(df[col].values.astype(float), 0.0, float(entry.get('clip_max', 50.0)))
        return v * scale
    if mode == 'sote':
        col = entry['airflow_col']
        if col not in df.columns:
            return None
        SOsat = float(params.get('SOsat', 9.28))
        q     = df[col].values.astype(float)
        return (float(entry['K_const']) / SOsat) * q * scale
    # do_ctrl or unknown -> not reconstructable post-hoc
    return None


def _calculate_n2o_stripping(df: pd.DataFrame) -> float:
    """
    Calculate N2O emissions via gas stripping across all AE tanks, reproducing
    the model's ODE stripping term EXACTLY so the reported mass matches what the
    simulation actually stripped:

        N2O_emitted[gN] = sum_t sum_tank  kla_val * c_N2O_kla * (S_N2O - SN2Oequi) * V_m3

    kla_val [1/timestep], c_N2O_kla, SN2Oequi and V_{tank} [m3] all come from the
    generated model (bundle.aeration_law / default_params), NOT a re-derived
    heuristic. kla_val is built by _kla_val_series from the same formula inlined
    into _rhs_core, plus the AE coupling terms.
    """
    try:
        bundle = _get_bundle()

        ae_tanks = _get_ae_tanks(bundle)
        if not ae_tanks:
            raise ValueError("No aerobic tanks found in active model")

        law       = getattr(bundle, 'aeration_law', {}) or {}
        couplings = getattr(bundle, 'aeration_couplings', []) or []
        if not law:
            raise ValueError("Model has no AERATION_LAW metadata")

        params    = bundle.default_params()
        c_N2O_kla = float(params.get('c_N2O_kla', 1.0))
        SN2Oequi  = float(params.get('SN2Oequi', 0.0))

        # kla_val [1/timestep] per AE tank, reproduced from the model's law.
        kla = {}
        for tank in ae_tanks:
            entry = law.get(tank)
            if not entry:
                continue
            series = _kla_val_series(entry, params, df)
            if series is not None:
                kla[tank] = series

        # Coupling: kla_val_target += coef_ts * min(prod(members), cap)
        for cpl in couplings:
            tgt = cpl['target']
            if tgt not in kla:
                continue
            member_cols = cpl['members']
            if any(c not in df.columns for c in member_cols):
                continue
            prod = np.ones(len(df))
            for c in member_cols:
                prod = prod * df[c].values.astype(float)
            kla[tgt] = kla[tgt] + float(cpl['coef_ts']) * np.minimum(prod, float(cpl['cap']))

        total_gN = 0.0
        missing_kla = []
        missing_n2o = []

        for tank in ae_tanks:
            n2o_col = _col(tank, 'N2O')

            if tank not in kla:
                missing_kla.append(tank)
                continue

            if n2o_col not in df.columns:
                missing_n2o.append(n2o_col)
                continue

            volume_key = f'V_{tank}'
            if volume_key not in params:
                raise ValueError(
                    f"Missing required reactor volume: {volume_key}"
                )

            V_m3 = float(params[volume_key])
            if not np.isfinite(V_m3) or V_m3 <= 0:
                raise ValueError(
                    f"Invalid reactor volume {volume_key}: {V_m3}"
                )

            S_N2O = np.maximum(
                df[n2o_col].to_numpy(dtype=float),
                0.0
            )

            driving_force = np.maximum(
                S_N2O - SN2Oequi,
                0.0
            )

            strip = (
                kla[tank]
                * c_N2O_kla
                * driving_force
                * V_m3
            )
            total_gN += float(strip.sum())

        if missing_kla:
            raise ValueError(
                f"Cannot reconstruct kla for aerobic tanks: {missing_kla}"
            )

        if missing_n2o:
            raise ValueError(
                f"Missing required N2O columns: {missing_n2o}"
            )

        return total_gN / 1000.0 * (44.0 / 28.0)
    except Exception as e:
        raise RuntimeError(
            f"N2O stripping calculation failed: {e}"
        ) from e


def _calculate_ch4_ipcc(df: pd.DataFrame) -> float:
    """
    Calculate CH4 emissions using the IPCC method.
    CH4 = TOW * EF * MCF
    where TOW = total organic load (kg COD), EF = emission factor, MCF = correction factor.

    Inlet COD comes from bundle.default_params()['SSinlet'] (from xlsx Inlet sheet).
    """
    try:
        bundle = _get_bundle()
        params = bundle.default_params()
        if 'SSinlet' not in params:
            raise ValueError("Missing required parameter: SSinlet")

        inlet_cod = float(params['SSinlet'])

        if not np.isfinite(inlet_cod) or inlet_cod < 0:
            raise ValueError(f"Invalid SSinlet value: {inlet_cod}")

        # Canonical 'Inflow' in this pipeline is m3/DAY (xlsx InflowRate L/s x86.4;
        # prediction adapts to InflowRate_m3d). Convert m3/d -> L/h via the shared
        # config constant (single source of truth, also used by the energy tool).
        # (The old x3600 assumed m3/s and inflated CH4 — and thus total GHG —
        # by 86.4x, which also made GHG look frozen across configs since CH4 is
        # flow-driven and the influent is identical for every candidate.)
        flow_L_h  = df['Inflow'] * FLOW_M3D_TO_L_PER_H   # m3/d -> L/h
        tow_kg    = (inlet_cod * flow_L_h * 0.25 / 1e6).sum()   # kg COD total

        return tow_kg * EMISSION_FACTORS['CH4_EF_kgCH4_per_kgCOD'] * EMISSION_FACTORS['MCF']

    except Exception as e:
        raise RuntimeError(
            f"CH4 calculation failed: {e}"
        ) from e


# Main function

def calculate_carbon_footprint(input_data: Any = None) -> Dict[str, Any]:
    """
    Calculate carbon footprint from wastewater treatment simulation results.

    Args:
        input_data: pd.DataFrame or {'data_ref': 'df_X'}
            Required columns:
              - S{AETank}_N2O: liquid N2O in aerobic reactors
              - AirFlow_{AETank}: aeration factors
              - Inflow: influent flow rate (m³/d); canonical from xlsx Sensors

    Returns:
        Dict with Scope 1 (N2O + CH4) and Scope 2 (electricity) breakdown.
    """
    try:
        # Load data
        if input_data is None:
            return {'status': 'error', 'message': 'No input data provided'}
        elif isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
            print("Using DataFrame directly")
        elif isinstance(input_data, dict):
            if 'data_ref' not in input_data:
                raise ValueError("input_data must contain 'data_ref'")
            df = data_manager.get_dataframe(input_data['data_ref'])
            if df is None:
                raise ValueError(f"DataManager ref not found: {input_data['data_ref']}")
            print(f"Using data from DataManager (ref: {input_data['data_ref']})")
        else:
            raise ValueError(f"Unsupported input type: {type(input_data)}")

        if df.empty:
            raise ValueError("Input data is empty")

        # Validate: need at least the canonical influent-flow column + an N2O column
        if 'Inflow' not in df.columns:
            raise ValueError("Missing required column: Inflow (canonical from "
                             "ww_model_config*.xlsx → Sensors)")

        bundle   = _get_bundle()
        ae_tanks = _get_ae_tanks(bundle)
        n2o_cols = ([_col(t, 'N2O') for t in ae_tanks]
                    if ae_tanks else ['S2N2O', 'S3N2O'])
        missing_n2o_cols = [c for c in n2o_cols if c not in df.columns]

        if missing_n2o_cols:
            raise ValueError(
                f"Missing required N2O columns: {missing_n2o_cols}"
            )

        # Scope 1: N2O (gas stripping)
        scope1_n2o_kg = _calculate_n2o_stripping(df)

        # Scope 1: CH4 (IPCC method)
        scope1_ch4_kg = _calculate_ch4_ipcc(df)

        # Scope 2: electricity
        # Preferred: caller supplies the already-computed plant electricity total
        # (the optimise skill computes it on the INPUT side — which has the AirFlow
        # columns and the scenario ras_ratio/SRT — then passes it here). This avoids
        # re-deriving energy from a results frame that has no AirFlow columns (that
        # path silently returned scope2=0, so GHG carried no electricity at all).
        caller_kwh = input_data.get('electricity_kwh') if isinstance(input_data, dict) else None
        if caller_kwh is not None:
            scope2_kwh = float(caller_kwh)
            print(f"Using caller-supplied electricity: {scope2_kwh:.1f} kWh")
        elif 'energy_kwh' in df.columns:
            scope2_kwh = float(df['energy_kwh'].sum())
            print("Using energy_kwh column from DataFrame")
        else:
            try:
                e_result = calculate_energy_consumption(input_data)
                if e_result.get('status') != 'success':
                    raise RuntimeError(
                        f"Energy calculation failed: {e_result.get('message', 'unknown error')}"
                    )

                scope2_kwh = float(
                    e_result['energy_summary']['total_energy_kwh']
                )

                if not np.isfinite(scope2_kwh) or scope2_kwh < 0:
                    raise ValueError(f"Invalid electricity consumption: {scope2_kwh}")



            except Exception as e:
                raise RuntimeError(
                    f"Energy calculation failed: {e}"
                ) from e
            
        # CO2-equivalent totals
        n2o_co2eq   = scope1_n2o_kg * EMISSION_FACTORS['N2O_GWP']
        ch4_co2eq   = scope1_ch4_kg * EMISSION_FACTORS['CH4_GWP']
        scope1_co2eq = n2o_co2eq + ch4_co2eq
        scope2_co2eq = scope2_kwh * EMISSION_FACTORS['electricity_kgCO2_per_kWh']
        total_co2eq  = scope1_co2eq + scope2_co2eq

        def pct(x): return round(x / total_co2eq * 100, 1) if total_co2eq > 0 else 0

        return {
            'status': 'success',
            'carbon_footprint_summary': {
                'total_co2_equivalent_kg':     round(total_co2eq, 2),
                'total_co2_equivalent_tonnes': round(total_co2eq / 1000, 3),

                'scope1_total_kg_co2eq':  round(scope1_co2eq, 2),
                'scope1_percent':         pct(scope1_co2eq),

                'scope1_n2o_kg':          round(scope1_n2o_kg, 3),
                'scope1_n2o_kg_co2eq':    round(n2o_co2eq, 2),
                'scope1_n2o_percent':     pct(n2o_co2eq),
                'n2o_method':             'Gas stripping: kla_N2O * S_N2O * V * dt per AE tank',

                'scope1_ch4_kg':          round(scope1_ch4_kg, 3),
                'scope1_ch4_kg_co2eq':    round(ch4_co2eq, 2),
                'scope1_ch4_percent':     pct(ch4_co2eq),
                'ch4_method':             'IPCC: TOW * EF * MCF',

                'scope2_total_kg_co2eq':  round(scope2_co2eq, 2),
                'scope2_percent':         pct(scope2_co2eq),
                'scope2_energy_kwh':      round(scope2_kwh, 2),
            },
            'emission_factors_used': {
                'CH4_GWP_100yr':           EMISSION_FACTORS['CH4_GWP'],
                'N2O_GWP_100yr':           EMISSION_FACTORS['N2O_GWP'],
                'CH4_EF_kgCH4_per_kgCOD': EMISSION_FACTORS['CH4_EF_kgCH4_per_kgCOD'],
                'MCF':                     EMISSION_FACTORS['MCF'],
                'electricity_kg_co2_per_kwh': EMISSION_FACTORS['electricity_kgCO2_per_kWh'],
                'source': 'IPCC AR6 GWP; IPCC 2006 CH4; kla-based N2O stripping',
            },
            'ae_tanks_used': ae_tanks or ['legacy R2/R3'],
            'message': (
                f"Carbon footprint: {total_co2eq/1000:.2f} t CO2-eq  "
                f"(Scope1 {pct(scope1_co2eq)}%  Scope2 {pct(scope2_co2eq)}%)"
            ),
        }

    except Exception as e:
        import traceback
        return {
            'status':    'error',
            'message':   f"Carbon footprint calculation failed: {e}",
            'traceback': traceback.format_exc(),
        }
