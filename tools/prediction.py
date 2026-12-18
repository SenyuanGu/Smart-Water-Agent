import pandas as pd
import time
import logging
from typing import Dict, Any
import sys
from pathlib import Path
from data_manager import data_manager

logger = logging.getLogger(__name__)

current_dir = Path(__file__).parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from tools.load_data import load_data, modify_input_data, validate_wastewater_data


# Skill Layer loading

def _load_model_bundle():
    """
    Load the active plant's generated model from the Skill Layer.
    If no plant configuration is active, raise RuntimeError asking the user to call load_plant_config first.

    Returns:
        (bundle, plant_cfg)
    """
    from skill_layer.plant_config_loader import get_active_plant_config
    from skill_layer.model_registry import get_or_build_model

    plant_cfg = get_active_plant_config()
    if plant_cfg is None:
        raise RuntimeError(
            "No active plant config. "
            "Call load_plant_config tool first to activate a plant before running prediction."
        )

    bundle = get_or_build_model(plant_cfg)
    print(f"[OK] Loaded model: plant={plant_cfg.plant_id}, "
          f"{bundle.N_R} reactors x {bundle.N_V} vars = {bundle.N_R * bundle.N_V} ODEs")
    return bundle, plant_cfg


# Input data adaptation

def _adapt_input(input_data: pd.DataFrame,
                 bundle,
                 plant_cfg) -> pd.DataFrame:
    """
    Adapt raw input data to the format expected by the generated model.

    Core logic:
      1. bundle.required_input_cols tells which columns the generated model needs
         (already extracted from the generated model source in model_registry._bundle_from_module)
      2. plant_cfg.input_column_mapping gives the raw column name -> expected column name mapping
         (from the input_column_mapping section of plant_config.yaml)
      3. Rename/fill column by column to build the generated model's input DataFrame

    Supported aeration modes (recorded in bundle.ae_aeration_modes):
      airflow   → requires an AirFlow_{tank} column; value is an aeration factor (0-2, dimensionless)
      dynamic   → requires a KLa_{tank} column; value is KLa (1/h)
      fixed     → no input column required
      do_ctrl   → no input column required

    If required_input_cols is empty (parsing of the generated model source failed),
    fall back to inferring columns from the aeration mode names.
    """
    # mapping: {expected column name: raw column name}, from yaml
    mapping = plant_cfg.input_column_mapping if plant_cfg else {}

    gen = pd.DataFrame()

    # t column (required)
    t_src = mapping.get('t', 't')
    gen['t'] = (input_data[t_src].values if t_src in input_data.columns
                else range(len(input_data)))

    # Columns to adapt (excluding t)
    required = [c for c in bundle.required_input_cols if c != 't']

    if not required:
        # required_input_cols parsing failed; fall back to ae_aeration_modes inference
        logger.warning("required_input_cols empty, falling back to ae_aeration_modes inference")
        for tank, mode in bundle.ae_aeration_modes.items():
            if mode == 'airflow':
                required.append(f'AirFlow_{tank}')
            elif mode == 'dynamic':
                required.append(f'KLa_{tank}')

    missing_cols  = []
    unmapped_cols = []

    for expected_col in required:
        # First check the yaml mapping
        src_col = mapping.get(expected_col)

        if src_col and src_col in input_data.columns:
            gen[expected_col] = input_data[src_col].values

        elif expected_col in input_data.columns:
            # The raw data already has this column (raw and expected names match)
            gen[expected_col] = input_data[expected_col].values

        else:
            # No mapping or raw column was found
            missing_cols.append(expected_col)
            unmapped_cols.append(expected_col)
            # Fill with defaults (1.0 for airflow, 0.2 for KLa)
            default = 0.2 if expected_col.startswith('KLa_') else 1.0
            gen[expected_col] = default
            logger.warning(
                f"Column '{expected_col}' not found in input data or mapping. "
                f"Using default={default}. "
                f"Add to plant_config.yaml input_column_mapping to fix this."
            )

    if missing_cols:
        print(f"[WARN]  Missing input columns (using defaults): {missing_cols}")
        print(f"   Fix: add to plant_config.yaml → input_column_mapping")
    else:
        print(f"[OK] Input adapted: {list(gen.columns)}")

    return gen


# Result extraction

def extract_key_results(results_df: pd.DataFrame,
                        bundle,
                        params: Dict = None) -> Dict:
    """
    Extract key metrics from the generated model's simulation results.

    Column name format: S{ReactorName}_{Var} (soluble) / X{ReactorName}_{Var} (particulate)
    Effluent is read from the CL tank; DO/biomass from the AE tanks.
    """
    if params is None:
        params = {}

    SOL = {'N2', 'N2O', 'NH', 'NH2OH', 'NO', 'NO2', 'NO3', 'O', 'S'}

    def col(tank, var):
        return ('S' if var in SOL else 'X') + tank + '_' + var

    def safe_mean(df, tank, var, decimals=4, default=0.0):
        c = col(tank, var)
        return round(float(df[c].mean()), decimals) if c in df.columns else default

    reactor_names = bundle.REACTOR_NAMES
    tank_types    = getattr(bundle, 'tank_types', {}) or {}

    # Helper: tank-type classifier - prefer authoritative tank_types, fall
    # back to substring matching for legacy bundles without TANK_TYPES.
    def is_type(name, typ):
        if tank_types:
            return tank_types.get(name) == typ
        return typ in name.upper()

    # Effluent tank: last tank whose name contains CL, otherwise the last reactor
    effluent_tank = reactor_names[-1]
    for name in reversed(reactor_names):
        if is_type(name, 'CL') and col(name, 'NH') in results_df.columns:
            effluent_tank = name
            break

    # Aerobic tanks
    ae_tanks = [n for n in reactor_names
                if is_type(n, 'AE') and col(n, 'O') in results_df.columns]
    if not ae_tanks:
        ae_tanks = [reactor_names[-2]] if len(reactor_names) >= 2 else [reactor_names[-1]]

    # Time window (last N days)
    compliance_days = params.get('compliance_days', 3)
    last_n  = compliance_days * 24 * 4
    last_df = results_df.iloc[-last_n:] if len(results_df) >= last_n else results_df

    # Effluent quality
    eff_nh4 = safe_mean(last_df, effluent_tank, 'NH',  2)
    eff_no2 = safe_mean(last_df, effluent_tank, 'NO2', 2)
    eff_no3 = safe_mean(last_df, effluent_tank, 'NO3', 2)
    eff_tn  = round(eff_nh4 + eff_no2 + eff_no3, 2)
    eff_cod = safe_mean(last_df, effluent_tank, 'S',   1)
    eff_n2o = safe_mean(last_df, effluent_tank, 'N2O', 4)
    eff_do  = safe_mean(last_df, effluent_tank, 'O',   2)

    effluent_quality = {
        'NH4_N_mg_L':    eff_nh4,
        'NO2_mg_L':      eff_no2,
        'NO3_mg_L':      eff_no3,
        'TN_mg_L':       eff_tn,
        'COD_mg_L':      eff_cod,
        'DO_mg_L':       eff_do,
        'N2O_mg_L':      eff_n2o,
        'effluent_tank': effluent_tank,
    }

    # Process performance
    process_performance = {'aerobic_tanks': ae_tanks}
    for ae in ae_tanks:
        process_performance[f'avg_{ae}_DO_mg_L'] = safe_mean(results_df, ae, 'O', 2)
    last_ae = ae_tanks[-1]
    process_performance['AOB_biomass_mg_L'] = safe_mean(results_df, last_ae, 'AOB', 1)
    process_performance['NOB_biomass_mg_L'] = safe_mean(results_df, last_ae, 'NOB', 1)
    process_performance['Het_biomass_mg_L'] = safe_mean(results_df, last_ae, 'H',   1)

    # Compliance check
    tn_limit  = params.get('TN_limit', 15.0)
    cod_limit = params.get('COD_limit', 100.0)
    nh4_limit = params.get('NH4_limit', 5.0)
    compliance_check = {
        'TN_compliant':      eff_tn  <= tn_limit,
        'COD_compliant':     eff_cod <= cod_limit,
        'NH4_compliant':     eff_nh4 <= nh4_limit,
        'overall_compliant': (eff_tn  <= tn_limit
                              and eff_cod <= cod_limit
                              and eff_nh4 <= nh4_limit),
        'standards_used': {
            'TN_limit_mg_L':  tn_limit,
            'COD_limit_mg_L': cod_limit,
            'NH4_limit_mg_L': nh4_limit,
            'compliance_days': compliance_days,
        },
        'TN_details': {
            'avg_last_days_mg_L': eff_tn,
            'margin_mg_L':        round(tn_limit - eff_tn, 2),
            'days_averaged':      compliance_days,
        },
    }

    result = {
        'effluent_quality':    effluent_quality,
        'process_performance': process_performance,
        'compliance_check':    compliance_check,
        'model_info': {
            'n_reactors':    bundle.N_R,
            'reactor_names': bundle.REACTOR_NAMES,
            'effluent_tank': effluent_tank,
            'aerobic_tanks': ae_tanks,
        },
    }

    if params.get('include_time_series', False):
        tn_series = sum(
            results_df[col(effluent_tank, v)]
            for v in ['NH', 'NO2', 'NO3']
            if col(effluent_tank, v) in results_df.columns
        )
        result['time_series_stats'] = {
            'NH4_min': round(float(results_df[col(effluent_tank, 'NH')].min()), 2),
            'NH4_max': round(float(results_df[col(effluent_tank, 'NH')].max()), 2),
            'TN_min':  round(float(tn_series.min()), 2),
            'TN_max':  round(float(tn_series.max()), 2),
        }

    if params.get('include_stability_analysis', False):
        stable = results_df.iloc[int(len(results_df) * 0.8):]
        nh_col = col(effluent_tank, 'NH')
        if nh_col in stable.columns:
            mean_nh = float(stable[nh_col].mean())
            std_nh  = float(stable[nh_col].std())
            result['stability_analysis'] = {
                'NH4_cv_percent': round(std_nh / mean_nh * 100, 2) if mean_nh > 0 else 0,
                'is_stable':      (std_nh / mean_nh < 0.05) if mean_nh > 0 else True,
            }

    return result


# Main entry point

def predict_result(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run a wastewater treatment simulation prediction.

    Workflow:
      1. Load the generated model from the Skill Layer (call load_plant_config first)
      2. Load input data from DataManager or a file
      3. Adapt input column names -> run the generated model
      4. Extract effluent quality, compliance status and process performance
      5. Store results in DataManager and return a reference

    Args:
        params: {
            'input_data':                  {'data_ref': 'df_1'}
            'simulation_duration':         40
            'compliance_days':             3
            'TN_limit':                    15.0
            'COD_limit':                   100.0
            'include_time_series':         False
            'include_stability_analysis':  False
            'extra_params':                {}   # Temporary model parameter overrides
        }
    """
    try:
        print("Starting prediction...")


        # Load the generated model
        bundle, plant_cfg = _load_model_bundle()

        # Load input data
        if 'input_data' in params and isinstance(params['input_data'], dict):
            ref_key = params['input_data'].get('data_ref')
            if not ref_key:
                raise ValueError("input_data dict must contain 'data_ref'")
            input_data = data_manager.get_dataframe(ref_key)
            if input_data is None:
                raise ValueError(f"DataManager: ref not found: {ref_key}")
            print(f"[OK] Using data from DataManager (ref: {ref_key})")
            original_input_ref = ref_key
            metadata = {'source_type': 'from_data_manager', 'rows': len(input_data),
                        'columns': list(input_data.columns), 'input_data_ref': ref_key}
        else:
            data_result = load_data({
                'type': 'wastewater',
                'simulation_duration': params.get('simulation_duration', 40),
                **({'path': params['data_path']} if 'data_path' in params else {}),
            })
            if data_result['status'] != 'success':
                raise RuntimeError(f"Data loading failed: {data_result['message']}")
            original_input_ref = data_result['input_data_ref']
            input_data = data_manager.get_dataframe(original_input_ref)
            if input_data is None:
                raise RuntimeError(f"DataManager: ref not found: {original_input_ref}")
            print(f"[OK] Loaded data (ref: {original_input_ref})")
            metadata = data_result['metadata']

        # Data validation
        validation = validate_wastewater_data(input_data)
        if not validation['is_valid'] and validation['errors']:
            raise RuntimeError(f"Data validation errors: {validation['errors']}")

        # Optional data modification
        if any(k for k in params if k.endswith('_multiplier') or k.endswith('_offset')):
            input_data = modify_input_data(input_data, params)
            print("[OK] Applied data modifications")

        # Adapt input format using plant_config.yaml input_column_mapping
        gen_input = _adapt_input(input_data, bundle, plant_cfg)

        # Merge model parameters
        model_params = bundle.get_params_with_overrides(
            plant_cfg,
            extra_overrides=params.get('extra_params'),
        )

        # Run simulation
        print(f"Running generated model "
              f"({bundle.N_R} reactors, {len(gen_input)} timesteps)...")
        # No disk I/O / plotting per call: results are stored in data_manager
        # below and returned as a ref. Saving xlsx + 13 plots on every
        # predict_result dominates calibration's DE loop (sub-second solve vs
        # multi-second I/O). save=plot=False is a kwarg added to the generated
        # run_simulation; guard with try/except for older cached models.
        try:
            results = bundle.run_simulation(
                input_data=gen_input, params=model_params,
                save=False, plot=False, verbose=False,
            )
        except TypeError:
            # Legacy cached model without save/plot kwargs
            results = bundle.run_simulation(input_data=gen_input, params=model_params)

        # Extract results
        final_results = extract_key_results(results, bundle, params)

        # Store in DataManager. The calibration DE loop calls predict_result
        # thousands of times and only needs the result frame transiently to score
        # one candidate; store_dataframe copies the whole table each time, so
        # store_results=False lets the caller take the frame in-memory instead
        # (no copy, no ref to track/free). Normal agent calls keep storing.
        store_results = params.get('store_results', True)
        if store_results:
            results_ref = data_manager.store_dataframe(
                results,
                f"Prediction: {plant_cfg.plant_id}, {len(input_data)} pts"
            )
            results_inmem = None
        else:
            results_ref = None
            results_inmem = results
        print("[OK] Prediction completed")

        return {
            'simulation_successful':    True,
            'simulation_duration_days': len(input_data) / (24 * 4),
            'data_points':              len(input_data),
            'data_validation':          validation,
            'results':                  final_results,
            'input_data_ref':           original_input_ref,
            'results_ref':              results_ref,
            'results_df':               results_inmem,
            'result_type':              'detailed_simulation',
            'metadata':                 metadata,
            'timestamp':                time.strftime('%Y-%m-%d %H:%M:%S'),
            'model_info': {
                'plant_id':      plant_cfg.plant_id,
                'n_reactors':    bundle.N_R,
                'reactor_names': bundle.REACTOR_NAMES,
            },
        }

    except Exception as e:
        import traceback
        print(f"[FAIL] Prediction failed: {e}")
        return {
            'simulation_successful': False,
            'error':     str(e),
            'traceback': traceback.format_exc(),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        }


# Verification entry point

if __name__ == '__main__':
    import sys as _sys
    yaml_path = _sys.argv[1] if len(_sys.argv) > 1 else 'plant_config.yaml'
    xlsx_path = _sys.argv[2] if len(_sys.argv) > 2 else 'wwtp_b_model/ww_model_config_wwtp_b.xlsx'

    from skill_layer.plant_config_loader import set_active_plant
    from skill_layer.model_registry import get_or_build_model

    print(f"Activating plant: {yaml_path}")
    plant_cfg = set_active_plant(yaml_path)
    bundle    = get_or_build_model(plant_cfg, xlsx_path=xlsx_path)
    print(f"Model ready: {bundle.N_R} reactors x {bundle.N_V} vars")
    print()

    result = predict_result({'simulation_duration': 5, 'compliance_days': 1})
    if result['simulation_successful']:
        eq = result['results']['effluent_quality']
        cc = result['results']['compliance_check']
        print(f"NH4={eq['NH4_N_mg_L']} TN={eq['TN_mg_L']} COD={eq['COD_mg_L']}")
        print(f"Compliant: {cc['overall_compliant']}")
    else:
        print(f"Failed: {result['error']}")
