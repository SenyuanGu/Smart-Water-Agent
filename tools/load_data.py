# tools/load_data.py
import pandas as pd
import numpy as np
from typing import Dict, Any, Union, Optional
import logging
from pathlib import Path
from datetime import datetime, timedelta
import sys
from data_manager import data_manager

# Add parent directory to the path so config can be imported
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

# Default SCADA file path (fallback only; true inlet concentrations are in the xlsx Inlet sheet,
# exposed to tools by the Skill Layer through bundle.default_params())
try:
    from config import FILE_PATHS
except ImportError:
    FILE_PATHS = {'input_data': 'data/input.xlsx'}

logger = logging.getLogger(__name__)


def _apply_canonical_rename(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw SCADA columns to the canonical names declared in the active
    plant's ww_model_config*.xlsx → Sensors sheet.

    Best-effort: only columns that match the bundle's reverse mapping are
    renamed; everything else passes through. Silently no-ops when no plant
    is active or the bundle has no sensor entries (e.g. legacy xlsx without
    a Sensors sheet).
    """
    try:
        from skill_layer.plant_config_loader import get_active_plant_config
        from skill_layer.model_registry import get_or_build_model
        cfg = get_active_plant_config()
        if cfg is None:
            return df
        bundle = get_or_build_model(cfg)
    except Exception as e:
        logger.debug(f"Canonical rename skipped (no active bundle): {e}")
        return df

    mapping = getattr(bundle, "measurement_column_mapping", {}) or {}
    if not mapping:
        return df
    # canonical -> raw  becomes  raw -> canonical
    inverse = {raw: canon for canon, raw in mapping.items() if raw}

    # Guard: never rename a raw column that's also a model-input source
    # (right-hand side of plant_config.input_column_mapping). Doing so would
    # break prediction._adapt_input which reads those columns by their raw
    # name. The user can resolve the overlap by editing the Sensors sheet.
    reserved = set((cfg.input_column_mapping or {}).values())
    skipped = {raw: canon for raw, canon in inverse.items() if raw in reserved}
    if skipped:
        logger.debug(f"Canonical rename skipped (reserved as model inputs): {skipped}")
    inverse = {raw: canon for raw, canon in inverse.items() if raw not in reserved}

    applicable = {raw: canon for raw, canon in inverse.items() if raw in df.columns}
    if applicable:
        df = df.rename(columns=applicable)
        logger.info(f"Canonical rename applied: {applicable}")
    return df


def load_data(source: Union[str, Dict[str, Any], None] = None) -> Dict[str, Any]:
    """
    Load sensor or equipment data from various sources
    
    Args:
        source: Data source (file path, dict config, or None for default wastewater data)
    
    Returns:
        Dict with 'data', 'metadata', 'status', 'message'
    """
    try:
        # NEW: Check if source is already processed data from another tool
        if isinstance(source, dict) and 'data' in source:
            if isinstance(source['data'], pd.DataFrame):
                logger.info("Using pre-processed data from previous tool")
                return {
                    'data': source['data'],
                    'metadata': {
                        'source_type': 'pre-processed',
                        'rows': len(source['data']),
                        'columns': list(source['data'].columns),
                        'load_time': datetime.now().isoformat()
                    },
                    'status': 'success',
                    'message': f"Using pre-processed data with {len(source['data'])} records"
                }
        # Parse input parameters
        if isinstance(source, dict):
            data_type = source.get('type', 'wastewater')
            path = source.get('path')
            simulation_days = source.get('simulation_duration')
        elif isinstance(source, str):
            if source.endswith('.csv'):
                data_type = 'csv'
                path = source
            elif source.endswith(('.xlsx', '.xls')):
                data_type = 'excel' 
                path = source
            else:
                data_type = 'wastewater'  # Default to wastewater treatment data
                path = None
        else:
            data_type = 'wastewater'  # Load wastewater treatment data by default
            path = None
            simulation_days = None
        
        # Load data
        if data_type == 'csv':
            df = pd.read_csv(path)
        elif data_type == 'excel':
            df = pd.read_excel(path)
        elif data_type == 'wastewater':
            # Load real wastewater treatment system data
            df = load_wastewater_data(path, simulation_days)
        else:  # mock data
            df = _generate_mock_data()

        # Normalise SCADA column names to the canonical names declared in
        # ww_model_config*.xlsx -> Sensors. Downstream skills (diagnose, etc.)
        # see canonical names only; no per-skill column-name guessing.
        df = _apply_canonical_rename(df)

        # Ensure there is a timestamp column for sensor data
        if 'timestamp' not in df.columns and data_type in ['mock', 'csv']:
            df['timestamp'] = pd.date_range(
                start=datetime.now() - timedelta(hours=len(df)),
                periods=len(df),
                freq='h'
            )
        
        # Convert timestamp to datetime if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        logger.info(f"Successfully loaded {len(df)} records from {data_type} source")

        # Store data in data_manager and return reference
        data_ref = data_manager.store_dataframe(
            df,
            f"Loaded {data_type} data - {len(df)} records"
        )
        
        return {
            'input_data_ref': data_ref,  # Only return reference
            'metadata': {
                'source_type': data_type,
                'rows': len(df),
                'columns': list(df.columns),
                'load_time': datetime.now().isoformat(),
                'data_path': path if path else 'default'
            },
            'status': 'success',
            'message': f"Loaded {len(df)} records successfully from {data_type} source"
        }
        
    except Exception as e:
        logger.error(f"Data loading failed: {str(e)}")
        return {
            'data': None,
            'metadata': {'error': str(e)},
            'status': 'error',
            'message': f"Failed to load data: {str(e)}"
        }

def load_wastewater_data(file_path: Optional[str] = None, 
                        simulation_days: Optional[int] = None) -> pd.DataFrame:
    """
    Load wastewater treatment system data
    
    Args:
        file_path: path to the data file; if None, the default path from config is used
        simulation_days: number of simulation days; if given, the data is truncated accordingly
    
    Returns:
        pd.DataFrame: wastewater treatment system input data
    """
    try:
        # Use the specified path or the default path
        if file_path is None:
            file_path = FILE_PATHS['input_data']
        
        # Check whether the file exists
        if not Path(file_path).exists():
            logger.warning(f"Wastewater data file not found at {file_path}, generating mock data")
            return _generate_wastewater_mock_data(simulation_days)
        
        # Read the Excel file
        df = pd.read_excel(file_path)
        
        # If simulation days are specified, truncate the data accordingly
        if simulation_days:
            max_step = simulation_days * 24 * 4
            df = df[df['t'] <= max_step].copy()

        # Derive the model's flow input column. The generated model expects
        # InflowRate_m3d (m3/d); SCADA reports InflowRate in L/s. _adapt_input
        # only RENAMES (no unit conversion), so the m3/d column must exist here.
        # Safe + generic: only synthesised when InflowRate exists and the target
        # is absent (matches the driver-script convention InflowRate*86.4).
        if 'InflowRate' in df.columns and 'InflowRate_m3d' not in df.columns:
            df['InflowRate_m3d'] = pd.to_numeric(df['InflowRate'], errors='coerce') * 86.4
            logger.info("Derived InflowRate_m3d = InflowRate * 86.4 (L/s -> m3/d)")

        logger.info(f"Loaded wastewater data: {len(df)} records from {file_path}")
        
        # Validate required columns
        required_columns = ['t', 'Inflow']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            logger.warning(f"Missing columns in wastewater data: {missing_columns}")
        
        return df
        
    except Exception as e:
        logger.error(f"Failed to load wastewater data: {str(e)}")
        logger.info("Generating mock wastewater data as fallback")
        return _generate_wastewater_mock_data(simulation_days)

def _generate_wastewater_mock_data(simulation_days: Optional[int] = 30) -> pd.DataFrame:
    """
    Generate simulated wastewater treatment system data.

    Aeration column names follow the active ModelBundle: one column
    `AirFlow_{tank}` per AE tank (needed by airflow/dynamic modes). If no plant is active,
    fall back to a single generic `AirFlow_AE1` column so the function still works.

    Args:
        simulation_days: number of simulation days
    """
    if simulation_days is None:
        simulation_days = 30

    # One data point every 15 minutes; the time series uses a 0.25 h step
    time_hours = np.arange(0, simulation_days * 24, 0.25)
    n = len(time_hours)

    # Baseline flow (m3/d) adapted to the generated model InflowRate_m3d mapping.
    # The historical value was 80000 (commented as L/h); after unit conversion to m3/d, HRT would be far below
    # the reactor retention-time requirement and the ODE would diverge. Use a reasonable value for ~2000 m3 reactor volume and ~6 h HRT.
    # Use a fixed seed so mock data is reproducible and avoids different divergence points each run.
    rng = np.random.default_rng(0)
    base_flow = 5000
    daily_pattern = np.sin(2 * np.pi * time_hours / 24) * 0.3 + 1
    inflow_rate = base_flow * daily_pattern * (1 + rng.normal(0, 0.1, n))

    # Aeration factor mode (dimensionless, ~0.1-1.4)
    aeration_pattern = 0.8 + 0.4 * np.sin(2 * np.pi * time_hours / 24 + np.pi/4)

    def _airflow_series():
        s = aeration_pattern * (1 + rng.normal(0, 0.05, n))
        return np.maximum(s, 0.1)

    data = {'t': time_hours, 'Inflow': inflow_rate}

    # Prefer reading AE tank columns from the active ModelBundle
    ae_tanks = []
    try:
        from skill_layer.plant_config_loader import get_active_plant_config
        from skill_layer.model_registry import get_or_build_model
        cfg = get_active_plant_config()
        if cfg is not None:
            bundle = get_or_build_model(cfg)
            tt = getattr(bundle, 'tank_types', {}) or {}
            ae_tanks = ([n for n in bundle.REACTOR_NAMES if tt.get(n) == 'AE']
                        if tt else
                        list((getattr(bundle, 'ae_aeration_modes', {}) or {}).keys()))
    except Exception as e:
        logger.debug(f"No active bundle for mock data: {e}")

    if ae_tanks:
        for tank in ae_tanks:
            data[f'AirFlow_{tank}'] = _airflow_series()
    else:
        # No active plant: fall back to a generic column
        data['AirFlow_AE1'] = _airflow_series()

    df = pd.DataFrame(data)
    logger.info(f"Generated mock wastewater data: {n} records, "
                f"AE columns={[c for c in df.columns if c.startswith('AirFlow_')]}")
    return df

def _generate_mock_data(days: int = 30) -> pd.DataFrame:
    """Generate simulated sensor data"""
    # Generate time series
    timestamps = pd.date_range(
        start=datetime.now() - timedelta(days=days),
        end=datetime.now(),
        freq='h'
    )
    
    n_points = len(timestamps)
    
    # Generate sensor data
    data = {
        'timestamp': timestamps,
        'ph_level': np.random.normal(7.2, 0.3, n_points),
        'dissolved_oxygen': np.random.normal(4.5, 0.8, n_points),
        'temperature': np.random.normal(22, 2, n_points),
        'turbidity': np.random.lognormal(1, 0.5, n_points),
        'flow_rate': np.random.normal(100, 10, n_points),
        'cod_level': np.random.normal(150, 30, n_points)
    }
    
    df = pd.DataFrame(data)
    
    # Add a small number of anomalies
    anomaly_indices = np.random.choice(n_points, size=int(0.05 * n_points), replace=False)
    df.loc[anomaly_indices, 'ph_level'] += np.random.normal(0, 2, len(anomaly_indices))
    
    return df

def modify_input_data(input_data: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """
    Modify input data according to parameters.
    Supports:
      - flow_multiplier: scale Inflow (canonical flow column) overall
      - aeration_multiplier: scale all aeration columns (AirFlow_*, KLa_*) overall
      - {column}_multiplier / {column}_offset: generic per-column adjustment
    """
    logger.info(f"MODIFICATION: {params}")
    modified_data = input_data.copy()

    # Flow multiplier
    if 'flow_multiplier' in params and 'Inflow' in modified_data.columns:
        modified_data['Inflow'] *= params['flow_multiplier']
        logger.info(f"Applied flow multiplier: {params['flow_multiplier']}")

    # Aeration multiplier - applied to all aeration columns
    if 'aeration_multiplier' in params:
        aer_cols = [c for c in modified_data.columns
                    if c.startswith(('AirFlow_', 'KLa_'))]
        for col in aer_cols:
            modified_data[col] *= params['aeration_multiplier']
        logger.info(f"Applied aeration multiplier {params['aeration_multiplier']} "
                    f"to columns: {aer_cols}")

    # Generic per-column adjustment
    for column in modified_data.columns:
        if f'{column}_multiplier' in params:
            modified_data[column] *= params[f'{column}_multiplier']
            logger.info(f"Applied {column} multiplier: {params[f'{column}_multiplier']}")
        elif f'{column}_offset' in params:
            modified_data[column] += params[f'{column}_offset']
            logger.info(f"Applied {column} offset: {params[f'{column}_offset']}")

    return modified_data

def validate_wastewater_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate the completeness and plausibility of wastewater treatment data.

    Only 't' and 'Inflow' are required. Aeration column names are determined by the generated model
    (AirFlow_{tank} or KLa_{tank}); model-specific column validation is done in
    prediction._adapt_input, so only generic range checks are done here.
    """
    validation_result = {
        'is_valid': True,
        'warnings': [],
        'errors': [],
        'statistics': {}
    }

    try:
        # Generic required columns. Only 't' is universal; the flow/aeration
        # input columns are plant-specific (raw SCADA names vary per plant) and
        # are validated against the model's required_input_cols in
        # prediction._adapt_input. Don't hardcode a raw flow column name like
        # 'Inflow' here — it breaks multi-plant onboarding (e.g. WWTP A uses
        # 'InflowRate' / 'InflowRate_m3d').
        required_columns = ['t']
        missing_columns = [c for c in required_columns if c not in df.columns]
        if missing_columns:
            validation_result['errors'].append(
                f"Missing required columns: {missing_columns}")
            validation_result['is_valid'] = False
        if not any(str(c).lower().startswith("inflow") for c in df.columns):
            validation_result['warnings'].append(
                "No inflow-like column found; _adapt_input will fall back to "
                "defaults if the model's flow input column is unmapped.")

        if 'Inflow' in df.columns:
            flow_stats = {
                'min':  df['Inflow'].min(),
                'max':  df['Inflow'].max(),
                'mean': df['Inflow'].mean(),
            }
            validation_result['statistics']['Inflow'] = flow_stats
            if flow_stats['min'] < 0:
                validation_result['errors'].append("Negative flow rate detected")
                validation_result['is_valid'] = False
            elif flow_stats['min'] < 1000:
                validation_result['warnings'].append("Very low flow rates detected")

        # Run range checks for all aeration columns (AirFlow_*, KLa_*)
        aer_cols = [c for c in df.columns
                    if c.startswith(('AirFlow_', 'KLa_'))]
        for col in aer_cols:
            stats = {
                'min':  float(df[col].min()),
                'max':  float(df[col].max()),
                'mean': float(df[col].mean()),
            }
            validation_result['statistics'][col] = stats
            if stats['min'] < 0:
                validation_result['errors'].append(
                    f"Negative aeration values in {col}")
                validation_result['is_valid'] = False

        # Time-series continuity
        if 't' in df.columns:
            time_diff = df['t'].diff().dropna()
            if len(time_diff) and not np.allclose(time_diff, time_diff.iloc[0], rtol=0.1):
                validation_result['warnings'].append("Irregular time intervals detected")

        # Missing values
        missing_data = df.isnull().sum()
        if missing_data.any():
            validation_result['warnings'].append(
                f"Missing data points: {missing_data[missing_data > 0].to_dict()}")

    except Exception as e:
        validation_result['errors'].append(f"Validation failed: {str(e)}")
        validation_result['is_valid'] = False

    return validation_result

# Test function
def main():
    """Test data loading"""
    print("Testing load_data.py functionality...")
    
    # Test 1: load default wastewater treatment data
    print("\n1. Loading default wastewater data...")
    result1 = load_data({'type': 'wastewater'})
    print(f"Status: {result1['status']}")
    print(f"Message: {result1['message']}")
    if result1['data'] is not None:
        print(f"Data shape: {result1['data'].shape}")
        print(f"Columns: {result1['data'].columns.tolist()}")
    
    # Test 2: load data for the specified number of days
    print("\n2. Loading 3-day wastewater data...")
    result2 = load_data({'type': 'wastewater', 'simulation_duration': 3})
    print(f"Status: {result2['status']}")
    if result2['data'] is not None:
        print(f"Data shape: {result2['data'].shape}")
    
    # Test 3: validate data
    if result2['data'] is not None:
        print("\n3. Validating data...")
        validation = validate_wastewater_data(result2['data'])
        print(f"Valid: {validation['is_valid']}")
        print(f"Warnings: {len(validation['warnings'])}")
        print(f"Errors: {len(validation['errors'])}")
    
    # Test 4: data modification
    if result2['data'] is not None:
        print("\n4. Testing data modification...")
        modified = modify_input_data(result2['data'], {
            'flow_multiplier': 1.2,
            'aeration_multiplier': 0.8
        })
        print(f"Original flow mean: {result2['data']['Inflow'].mean():.1f}")
        print(f"Modified flow mean: {modified['Inflow'].mean():.1f}")

if __name__ == "__main__":
    main()
