"""
N2O Source Analysis Tool
Analyzes N2O production pathways from wastewater treatment simulation results.

Column name format: S{TankName}_{Var} / X{TankName}_{Var} (generated model format)
Kinetic parameters are read from ModelBundle.default_params() (from the xlsx Kinetics sheet).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
import logging
import traceback
from data_manager import data_manager

logger = logging.getLogger(__name__)

# Default kinetic parameters (fallback when ModelBundle is unavailable)
_DEFAULTS = {
    'uAOB': 0.8364, 'YAOB': 0.15,
    'etaAOBND': 0.2126, 'etaAOBNN': 0.5266,
    'K_AOBNDO': 0.5,   'K_AOBIO': 0.8,
    'K_AOBNO2': 0.2,   'K_AOBNH2OH': 0.1,  'K_AOBNNNO': 0.008,
    'uH': 5.77,
    'etag3': 0.0139,   'etag4': 0.3355,     'etag5': 0.1542,
    'K_HS': 20,        'K_HNO2': 0.2,       'K_HI3NO': 0.5,
    'K_HO': 1.77,      'K_HNH': 0.02,       'K_HNO': 0.05,
    'K_HI4NO': 0.3,    'K_HS5': 40,         'K_HN2O': 0.05,
    'K_HI5NO': 0.075,
}


# Skill Layer helpers

def _get_bundle():
    try:
        from skill_layer.plant_config_loader import get_active_plant_config
        from skill_layer.model_registry import get_or_build_model
        cfg = get_active_plant_config()
        return get_or_build_model(cfg) if cfg else None
    except Exception:
        return None


def _get_kinetic_params() -> Dict[str, float]:
    """
    Read kinetic parameters from ModelBundle.default_params() (from the xlsx Kinetics sheet).
    Only keys present in _DEFAULTS are taken; others are ignored. Falls back to _DEFAULTS.
    """
    bundle = _get_bundle()
    if bundle is None:
        return _DEFAULTS.copy()
    merged = _DEFAULTS.copy()
    merged.update({k: v for k, v in bundle.default_params().items()
                   if k in _DEFAULTS})
    return merged


def _get_ae_tanks() -> List[str]:
    """Get the list of AE tank names from the ModelBundle"""
    bundle = _get_bundle()
    if bundle is None:
        return []
    tt = getattr(bundle, 'tank_types', {}) or {}
    if tt:
        return [n for n in bundle.REACTOR_NAMES if tt.get(n) == 'AE']
    return [n for n in bundle.REACTOR_NAMES if 'AE' in n.upper()]


# Column-name helpers

_SOL = {'N2', 'N2O', 'NH', 'NH2OH', 'NO', 'NO2', 'NO3', 'O', 'S'}

def _col(tank: str, var: str) -> str:
    return ('S' if var in _SOL else 'X') + tank + '_' + var


# State extraction

def _extract_states(results_df: pd.DataFrame,
                    ae_tanks: List[str],
                    time_index: int = -1) -> Dict[str, Dict]:
    """Extract the state of each AE tank from simulation results"""
    row = results_df.iloc[time_index]
    defaults = {
        'N2O': 0.05, 'O': 2.0,  'NH': 6.0,   'NH2OH': 0.05,
        'NO': 0.01,  'NO2': 0.4, 'NO3': 3.0,  'S': 15.0,
        'AOB': 70.0, 'H': 2500.0, 'I': 500.0, 'NOB': 30.0,
    }
    states = {}
    for tank in ae_tanks:
        state = {}
        for var in list(_SOL) + ['AOB', 'H', 'I', 'NOB']:
            c = _col(tank, var)
            if c in row.index:
                v = row[c]
                state[var] = float(v.item() if hasattr(v, 'item') else v)
            else:
                state[var] = defaults.get(var, 0.0)
        states[tank] = state
    return states


# N2O production-rate calculation

def _rates(state: Dict, p: Dict) -> Dict[str, float]:
    """Compute the N2O production rate of each pathway for a single reactor"""
    N2O   = max(0, state.get('N2O',   0.05))
    NH    = max(0, state.get('NH',    8.0))
    NH2OH = max(0, state.get('NH2OH', 0.05))
    NO    = max(0, state.get('NO',    0.01))
    NO2   = max(0, state.get('NO2',   0.4))
    O     = max(0, state.get('O',     2.0))
    S     = max(0, state.get('S',     15.0))
    AOB   = max(0, state.get('AOB',   70.0))
    H     = max(0, state.get('H',     2500.0))

    denom    = (p['K_AOBNDO']
                + (1 - 2*(p['K_AOBNDO']/p['K_AOBIO'])**0.5)*O
                + O**2/p['K_AOBIO'])
    FO       = O / max(1e-6, denom)

    aob_den  = (p['uAOB']*p['etaAOBND']/p['YAOB']
                * (NO2/(p['K_AOBNO2']+NO2))
                * (NH2OH/(p['K_AOBNH2OH']+NH2OH))
                * FO * AOB * 2)

    aob_nit  = (p['uAOB']*p['etaAOBNN']/p['YAOB']
                * (NO/(p['K_AOBNNNO']+NO))
                * (NH2OH/(p['K_AOBNH2OH']+NH2OH))
                * AOB * 4)

    het_no2  = (p['uH']*p['etag3']*0.1
                * (S/(p['K_HS']+S))
                * (NO2/(p['K_HNO2']+NO2))
                * (p['K_HI3NO']/(p['K_HI3NO']+NO))
                * (p['K_HO']/(p['K_HO']+O))
                * (NH/(p['K_HNH']+NH)) * H)

    het_no   = (p['uH']*p['etag4']*0.2
                * (S/(p['K_HS']+S))
                * (NO/(p['K_HNO']+NO+NO**2/p['K_HI4NO']))
                * (p['K_HO']/(p['K_HO']+O))
                * (NH/(p['K_HNH']+NH)) * H)

    cons     = (p['uH']*p['etag5']
                * (S/(p['K_HS5']+S))
                * (N2O/(p['K_HN2O']+N2O))
                * (p['K_HO']/(p['K_HO']+O))
                * (p['K_HI5NO']/(p['K_HI5NO']+NO))
                * (NH/(p['K_HNH']+NH)) * H)

    net = aob_den + aob_nit + het_no2 + het_no - cons
    return {
        'AOB_denitrification': max(0.0, float(aob_den)),
        'AOB_nitritation':     max(0.0, float(aob_nit)),
        'hetero_from_NO2':     max(0.0, float(het_no2)),
        'hetero_from_NO':      max(0.0, float(het_no)),
        'N2O_consumption':     max(0.0, float(cons)),
        'net_N2O_production':  float(net),
    }


# Analyzer

class N2OSourceAnalyzer:

    def __init__(self, simulation_results: pd.DataFrame,
                 ae_tanks: Optional[List[str]] = None):
        self.results  = simulation_results
        self.ae_tanks = ae_tanks or _get_ae_tanks() or self._detect_tanks()

    def _detect_tanks(self) -> List[str]:
        """Detect AE tank names from column names (fallback)"""
        tanks = []
        for col in self.results.columns:
            if col.startswith('S') and '_N2O' in col:
                tank = col[1:col.index('_N2O')]
                if tank not in tanks:
                    tanks.append(tank)
        return tanks or ['R2', 'R3']  # Final fallback

    def identify_dominant_pathway(self) -> Dict[str, Any]:
        params = _get_kinetic_params()
        states = _extract_states(self.results, self.ae_tanks)
        if not states:
            return {'error': 'No reactor states extracted'}

        totals = {k: 0.0 for k in
                  ['AOB_denitrification', 'AOB_nitritation',
                   'hetero_from_NO2', 'hetero_from_NO']}
        n2o_cons    = 0.0
        per_tank    = {}

        for tank, state in states.items():
            r = _rates(state, params)
            per_tank[tank] = r
            for k in totals:
                totals[k] += r[k]
            n2o_cons += r['N2O_consumption']

        total_prod = sum(max(0, v) for v in totals.values())
        if total_prod == 0:
            return {
                'dominant_pathway':     'None',
                'contribution_percent': 0,
                'pathway_contributions': {k: 0.0 for k in totals},
                'production_rates':     totals,
                'n2o_consumption_rate': n2o_cons,
                'per_tank_rates':       per_tank,
            }

        contribs = {k: max(0, v)/total_prod*100 for k, v in totals.items()}
        dominant = max(contribs, key=contribs.get)

        return {
            'dominant_pathway':       dominant,
            'contribution_percent':   round(contribs[dominant], 1),
            'pathway_contributions':  {k: round(v, 2) for k, v in contribs.items()},
            'production_rates':       {k: round(v, 6) for k, v in totals.items()},
            'n2o_consumption_rate':   round(n2o_cons, 6),
            'net_n2o_production':     round(total_prod - n2o_cons, 6),
            'per_tank_rates':         per_tank,
            'analysis_summary':       self._summary(totals, contribs, n2o_cons),
        }

    def _summary(self, rates, contribs, cons) -> str:
        total = sum(max(0, v) for v in rates.values())
        lines = [
            f"Total N2O production: {total:.6f} mg/L/d",
            f"N2O consumption:      {cons:.6f} mg/L/d",
            f"Net N2O production:   {total-cons:.6f} mg/L/d",
            "", "Pathway contributions:",
        ]
        for k, pct in sorted(contribs.items(), key=lambda x: -x[1]):
            if pct > 1:
                lines.append(f"  {k}: {pct:.1f}%")
        return "\n".join(lines)


# Main entry point

def analyze_n2o_sources(input_data: Any = None) -> Dict[str, Any]:
    """Main N2O source analysis function"""
    debug = []
    try:
        debug.append("Starting N2O analysis...")

        if input_data is None:
            return {'status': 'error', 'message': 'No input data provided'}
        elif isinstance(input_data, pd.DataFrame):
            sim = input_data.copy()
            debug.append("Using DataFrame directly")
        elif isinstance(input_data, dict):
            if 'data_ref' not in input_data:
                raise ValueError("input_data must contain 'data_ref'")
            sim = data_manager.get_dataframe(input_data['data_ref'])
            if sim is None:
                raise ValueError(f"DataManager ref not found: {input_data['data_ref']}")
            debug.append(f"Using DataManager ref: {input_data['data_ref']}")
            print(f"[OK] Using data from DataManager (ref: {input_data['data_ref']})")
        else:
            raise ValueError(f"Unsupported type: {type(input_data)}")

        if sim.empty:
            return {'status': 'error', 'message': 'Simulation results empty'}

        ae_tanks = _get_ae_tanks()
        debug.append(f"AE tanks: {ae_tanks}")

        analyzer        = N2OSourceAnalyzer(sim, ae_tanks or None)
        pathway_analysis = analyzer.identify_dominant_pathway()

        if 'error' in pathway_analysis:
            return {'status': 'error', 'message': pathway_analysis['error'],
                    'debug_info': debug}

        # N2O concentration in each AE tank (last timestep)
        n2o_levels = {}
        for tank in analyzer.ae_tanks:
            c = _col(tank, 'N2O')
            if c in sim.columns:
                n2o_levels[tank] = round(float(sim[c].iloc[-1]), 6)
            else:
                n2o_levels[tank] = 0.05

        avg_n2o = float(np.mean(list(n2o_levels.values()))) if n2o_levels else 0.05
        n2o_levels['average_n2o'] = round(avg_n2o, 6)
        risk = 'High' if avg_n2o > 0.1 else 'Moderate' if avg_n2o > 0.05 else 'Low'

        return {
            'status':           'success',
            'pathway_analysis': pathway_analysis,
            'current_n2o_levels': n2o_levels,
            'environmental_impact': {
                'n2o_concentration_mg_L':  avg_n2o,
                'co2_equivalent_impact':   avg_n2o * 300,
                'environmental_risk_level': risk,
            },
            'analysis_recommendations': [
                f"Primary N2O pathway: {pathway_analysis.get('dominant_pathway')}",
                f"Average N2O: {avg_n2o:.6f} mg/L (Risk: {risk})",
            ],
            'data_quality': {
                'simulation_duration_hours': len(sim) * 0.25,
                'ae_tanks_analyzed':         analyzer.ae_tanks,
            },
            'debug_info': debug,
        }

    except Exception as e:
        return {
            'status':     'error',
            'message':    f'N2O analysis failed: {e}',
            'traceback':  traceback.format_exc(),
            'debug_info': debug,
        }