"""
skill_layer/model_registry.py

Generates, caches and loads ODE models per plant configuration.
Calls ww_model_generator_excel.py to generate model code, imports it dynamically and returns a ModelBundle.

All model parameters (kinetics, geometry, SRT, RAS, etc.) come from the xlsx;
PlantConfig is only used for input_column_mapping and no longer provides parameter overrides.

Caching strategy:
  plant_id + xlsx_hash → generated .py file
  The same xlsx is not regenerated; the cached file is imported directly.
"""

import sys
import os
import importlib.util
import logging
import hashlib
import re
import ast as _ast
import inspect
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_CACHE_DIR = Path("skill_layer/_model_cache")
_memory_cache: Dict[str, "ModelBundle"] = {}


# ModelBundle

@dataclass
class ModelBundle:
    """
    Wraps a generated and loaded plant model.
    All parameters come from the xlsx; does not depend on PlantConfig.
    """
    plant_id:   str
    xlsx_hash:  str
    model_path: Path

    # Core interfaces imported from the generated model
    WastewaterSim:  type
    default_params: Any       # callable: () -> dict
    default_y0:     Any       # callable: () -> np.ndarray
    run_simulation: Any       # callable
    N_R:            int
    N_V:            int
    REACTOR_NAMES:  list
    VAR_NAMES:      list

    # Input columns required by the generated model (excluding t)
    # For example: ['AirFlow_AE1', 'AirFlow_AE2', 'AirFlow_AE3']
    # Extracted from generated model source by _bundle_from_module
    required_input_cols: list = field(default_factory=list)

    # Aeration mode for each AE tank {'AE1': 'airflow', 'AE2': 'fixed', ...}
    ae_aeration_modes: dict = field(default_factory=dict)

    # Tank type for each tank {'R1': 'AX', 'R2': 'AE', ...}, from the generated model TANK_TYPES
    # Read by downstream tools instead of fragile substring matching such as 'AE' in name.upper().
    tank_types: dict = field(default_factory=dict)

    # {AE tank name -> kla param key in default_params()}. Tools use it to look up kla
    # instead of guessing naming conventions such as 'k_<tank>'.
    kla_param_names: dict = field(default_factory=dict)

    # Aeration law per AE tank + coupling terms, from the generated model
    # AERATION_LAW / AERATION_COUPLINGS. Lets post-processing tools reproduce
    # kla_val [1/timestep] exactly (e.g. carbon_footprint N2O stripping) instead
    # of re-deriving a divergent heuristic. Empty for legacy models predating
    # the metadata (tools then fall back with a warning).
    aeration_law: dict = field(default_factory=dict)
    aeration_couplings: list = field(default_factory=list)

    # Sensor / measurement specs from the Sensors sheet of ww_model_config*.xlsx.
    # Each entry: {canonical, tank, measures, raw_column, scada_tag}.
    # Source of truth for canonical column naming used by diagnose and other
    # downstream skills (load_data renames raw_column -> canonical at ingest).
    sensors: list = field(default_factory=list)

    # Derived: {canonical -> raw_column}. Used by load_data.rename(columns=...)
    # to normalise SCADA exports at ingest. Built once at bundle construction;
    # entries with an empty raw_column are skipped.
    measurement_column_mapping: dict = field(default_factory=dict)

    # Derived: {canonical -> scada_tag}. Used by diagnose to look up the
    # SCADA tag for a canonical column and match it against
    # plant_config.diagnose.sensor_fault_patterns. Entries with empty
    # scada_tag are skipped.
    scada_tag_map: dict = field(default_factory=dict)

    def get_params(self, extra_overrides: Optional[Dict] = None) -> Dict:
        """
        Get model parameters.
        Base values come from the xlsx Kinetics sheet (default_params());
        extra_overrides are temporary overrides from the caller (e.g. the parameter_modification tool).

        Args:
            extra_overrides: temporary parameter overrides (highest priority)

        Returns:
            merged parameter dict
        """
        params = self.default_params()
        if extra_overrides:
            params.update(extra_overrides)
            logger.debug(f"Applied {len(extra_overrides)} extra overrides")
        return params

    def get_params_with_overrides(self, plant_cfg=None,
                                   extra_overrides=None) -> Dict:
        """
        Merged parameter dict, applied in priority order:
            defaults (xlsx) → kinetic_overrides (yaml, set by calibrate_kinetics)
                            → extra_overrides (caller, highest)

        Use this from any code path that should honour calibrated kinetic
        parameters (predict_result already does; realtime_aeration_control_tool
        was updated to use this instead of get_params).

        plant_cfg is now meaningful — it carries kinetic_overrides. Passing
        plant_cfg=None silently skips the calibration overrides (legacy
        behaviour, no warning).
        """
        params = self.default_params()
        if plant_cfg is not None:
            ko = getattr(plant_cfg, "kinetic_overrides", None) or {}
            if ko:
                params.update(ko)
                logger.debug(f"Applied {len(ko)} kinetic_overrides from plant_cfg")
        if extra_overrides:
            params.update(extra_overrides)
            logger.debug(f"Applied {len(extra_overrides)} extra overrides")
        return params


# Cache path

def _xlsx_hash(xlsx_path: str) -> str:
    """Compute a hash of the xlsx file content, used as the cache key"""
    with open(xlsx_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


def _make_cache_path(plant_id: str, xlsx_hash: str) -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = plant_id.replace('-', '_').replace(' ', '_')
    return _CACHE_DIR / f"model_{safe_id}_{xlsx_hash}.py"


# Generate and load model

def _resolve_path(declared: Optional[str], filename: str) -> Optional[Path]:
    """
    Resolve a path: try declared (from yaml) first, then search common locations.
    Return the existing Path or None.
    """
    if declared:
        p = Path(declared)
        if p.exists():
            return p
        # Relative paths are resolved against the current working directory
        p2 = Path.cwd() / declared
        if p2.exists():
            return p2

    # Search common locations
    candidates = [
        Path(filename),
        Path("..") / filename,
        Path(__file__).parent.parent / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _find_generator(plant_cfg=None) -> Path:
    declared = None
    if plant_cfg and plant_cfg.model_config:
        declared = plant_cfg.model_config.get('generator_path')

    p = _resolve_path(declared, "ww_model_generator_excel.py")
    if p is None:
        raise FileNotFoundError(
            "ww_model_generator_excel.py not found. "
            "Set model_config.generator_path in plant_config.yaml."
        )
    return p


def _find_xlsx(xlsx_path: Optional[str], plant_cfg=None) -> str:
    # Explicit arguments take priority
    if xlsx_path:
        p = Path(xlsx_path)
        if not p.exists():
            raise FileNotFoundError(f"xlsx not found: {xlsx_path}")
        return str(p)

    # Read from plant_cfg.model_config
    declared = None
    if plant_cfg and plant_cfg.model_config:
        declared = plant_cfg.model_config.get('xlsx_path')

    p = _resolve_path(declared, "wwtp_b_model/ww_model_config_wwtp_b.xlsx")
    if p is None:
        raise FileNotFoundError(
            "model config xlsx not found. "
            "Set model_config.xlsx_path in plant_config.yaml."
        )
    return str(p)


def _generate_model_file(xlsx_path: str, output_path: Path,
                          plant_cfg=None) -> None:
    gen_path = _find_generator(plant_cfg)
    spec   = importlib.util.spec_from_file_location("ww_model_generator_excel", gen_path)
    gen    = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    logger.info(f"Generating model from: {xlsx_path}")
    cfg_tuple = gen.read_config(xlsx_path)
    # read_config evolved: 8-tuple (legacy) -> 9-tuple (added sensors) -> 10-tuple
    # (added y0_per_tank). Pad with defaults to stay compatible with older
    # generator versions that may still be cached on disk.
    pad = [[], {}]  # sensors=[], y0_per_tank={}
    cfg_tuple = tuple(list(cfg_tuple) + pad[len(cfg_tuple) - 8:])
    (tanks, recycles, couplings, inlet_vars, y0_vars,
     flow, kin, out_cfg, sensors, y0_per_tank) = cfg_tuple
    logger.info(f"  Tanks: {[t['name'] for t in tanks]}, couplings: {len(couplings)}, "
                f"sensors: {len(sensors)}, per_tank_y0: {bool(y0_per_tank)}")

    code = gen.build_code(tanks, recycles, couplings, inlet_vars, y0_vars,
                          flow, kin, out_cfg, sensors, y0_per_tank)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(code)
    logger.info(f"Model written: {output_path}")


def _load_module(model_path: Path) -> Any:
    module_name = f"_wwtp_model_{model_path.stem}"
    if module_name in sys.modules:
        del sys.modules[module_name]
    spec   = importlib.util.spec_from_file_location(module_name, model_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        del sys.modules[module_name]
        raise RuntimeError(f"Failed to load model {model_path}: {e}") from e
    return module


def _extract_required_cols(module: Any) -> Tuple[List[str], Dict[str, str]]:
    """
    Extract from the generated model's WastewaterSim.__init__ source:
      required_input_cols: list of input column names the generated model needs
      ae_aeration_modes:   aeration mode of each AE tank
    """
    required_input_cols = []
    ae_aeration_modes   = {}

    try:
        src = inspect.getsource(module.WastewaterSim.__init__)
        m = re.search(r'in_cols\s*=\s*(\[[^\]]*\])', src)
        if m:
            required_input_cols = _ast.literal_eval(m.group(1))

        for col in required_input_cols:
            if col.startswith('AirFlow_'):
                ae_aeration_modes[col[len('AirFlow_'):]] = 'airflow'
            elif col.startswith('KLa_'):
                ae_aeration_modes[col[len('KLa_'):]] = 'dynamic'

        # fixed/do_ctrl tanks are not in required_input_cols; mark the remaining AE tanks
        tank_types = dict(getattr(module, "TANK_TYPES", {}) or {})
        for name in module.REACTOR_NAMES:
            is_ae = (tank_types.get(name) == 'AE') if tank_types \
                    else 'AE' in name.upper()
            if is_ae and name not in ae_aeration_modes:
                ae_aeration_modes[name] = 'fixed_or_do_ctrl'

    except Exception as e:
        logger.debug(f"Could not extract required_input_cols: {e}")

    return required_input_cols, ae_aeration_modes


def _bundle_from_module(plant_id: str, xlsx_hash: str,
                         model_path: Path, module: Any) -> ModelBundle:
    required_attrs = [
        "WastewaterSim", "default_params", "default_y0",
        "run_simulation", "N_R", "N_V", "REACTOR_NAMES", "VAR_NAMES"
    ]
    missing = [a for a in required_attrs if not hasattr(module, a)]
    if missing:
        raise RuntimeError(f"Generated model missing: {missing}")

    required_input_cols, ae_aeration_modes = _extract_required_cols(module)
    tank_types       = dict(getattr(module, "TANK_TYPES", {}) or {})
    kla_param_names  = dict(getattr(module, "KLA_PARAM_NAMES", {}) or {})
    aeration_law     = dict(getattr(module, "AERATION_LAW", {}) or {})
    aeration_couplings = list(getattr(module, "AERATION_COUPLINGS", []) or [])

    sensors = list(getattr(module, "SENSORS", []) or [])
    measurement_column_mapping: Dict[str, str] = {}
    scada_tag_map:              Dict[str, str] = {}
    for s in sensors:
        if not isinstance(s, dict):
            continue
        canonical = str(s.get("canonical", "") or "").strip()
        if not canonical:
            continue
        raw = str(s.get("raw_column", "") or "").strip()
        if raw:
            measurement_column_mapping[canonical] = raw
        tag = str(s.get("scada_tag", "") or "").strip()
        if tag:
            scada_tag_map[canonical] = tag

    return ModelBundle(
        plant_id                    = plant_id,
        xlsx_hash                   = xlsx_hash,
        model_path                  = model_path,
        WastewaterSim               = module.WastewaterSim,
        default_params              = module.default_params,
        default_y0                  = module.default_y0,
        run_simulation              = module.run_simulation,
        N_R                         = module.N_R,
        N_V                         = module.N_V,
        REACTOR_NAMES               = list(module.REACTOR_NAMES),
        VAR_NAMES                   = list(module.VAR_NAMES),
        required_input_cols         = required_input_cols,
        ae_aeration_modes           = ae_aeration_modes,
        tank_types                  = tank_types,
        kla_param_names             = kla_param_names,
        aeration_law                = aeration_law,
        aeration_couplings          = aeration_couplings,
        sensors                     = sensors,
        measurement_column_mapping  = measurement_column_mapping,
        scada_tag_map               = scada_tag_map,
    )


# Public API

def get_or_build_model(plant_config: Any,
                        xlsx_path: Optional[str] = None,
                        force_rebuild: bool = False) -> ModelBundle:
    """
    Get (or build) the ModelBundle for the given plant.

    Cache key: plant_id + hash of the xlsx file content
    The same xlsx is not regenerated; switching plants only requires switching plant_config.

    Args:
        plant_config: PlantConfig object (only plant_id is used)
        xlsx_path:    path to ww_model_config*.xlsx; searched automatically if None
        force_rebuild: force regeneration
    """
    plant_id  = plant_config.plant_id
    xlsx_path = _find_xlsx(xlsx_path, plant_config)
    xhash     = _xlsx_hash(xlsx_path)
    cache_key = f"{plant_id}__{xhash}"

    # In-memory cache
    if not force_rebuild and cache_key in _memory_cache:
        logger.debug(f"Memory cache hit: {cache_key}")
        return _memory_cache[cache_key]

    # File cache
    model_path = _make_cache_path(plant_id, xhash)
    if not force_rebuild and model_path.exists():
        logger.info(f"File cache hit: {model_path.name}")
        try:
            module = _load_module(model_path)
            bundle = _bundle_from_module(plant_id, xhash, model_path, module)
            _memory_cache[cache_key] = bundle
            return bundle
        except Exception as e:
            logger.warning(f"Cached model load failed ({e}), rebuilding...")

    # Generate a new model
    _generate_model_file(xlsx_path, model_path, plant_config)
    module = _load_module(model_path)
    bundle = _bundle_from_module(plant_id, xhash, model_path, module)
    _memory_cache[cache_key] = bundle

    logger.info(
        f"Model built: {plant_id} (xlsx_hash={xhash}, "
        f"{bundle.N_R} reactors x {bundle.N_V} vars, "
        f"required_cols={bundle.required_input_cols})"
    )
    return bundle


def invalidate_cache(plant_id: Optional[str] = None) -> int:
    removed = 0
    keys = [k for k in _memory_cache if plant_id is None or k.startswith(f"{plant_id}__")]
    for k in keys:
        del _memory_cache[k]
        removed += 1
    if _CACHE_DIR.exists():
        for f in _CACHE_DIR.glob("*.py"):
            if plant_id is None or f"model_{plant_id.replace('-','_')}" in f.name:
                f.unlink()
                removed += 1
    return removed


def list_cached_models() -> List[str]:
    if not _CACHE_DIR.exists():
        return []
    return [f.stem for f in _CACHE_DIR.glob("*.py")]


def get_model_info(bundle: ModelBundle) -> Dict[str, Any]:
    return {
        "plant_id":            bundle.plant_id,
        "xlsx_hash":           bundle.xlsx_hash,
        "model_file":          bundle.model_path.name,
        "n_reactors":          bundle.N_R,
        "n_variables":         bundle.N_V,
        "n_odes":              bundle.N_R * bundle.N_V,
        "reactor_names":       bundle.REACTOR_NAMES,
        "required_input_cols": bundle.required_input_cols,
        "ae_aeration_modes":   bundle.ae_aeration_modes,
        "default_params_keys": list(bundle.default_params().keys()),
    }


# Verification entry point

if __name__ == '__main__':
    import sys as _sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    yaml_path = _sys.argv[1] if len(_sys.argv) > 1 else "plant_config.yaml"
    xlsx_path = _sys.argv[2] if len(_sys.argv) > 2 else None

    from skill_layer.plant_config_loader import load_plant_config
    plant_cfg = load_plant_config(yaml_path)
    print(f"Plant: {plant_cfg.plant_name}")

    if xlsx_path is None:
        print("No xlsx — skipping model generation.")
        print(f"Cached: {list_cached_models()}")
        _sys.exit(0)

    bundle = get_or_build_model(plant_cfg, xlsx_path=xlsx_path)
    info   = get_model_info(bundle)
    print(f"Reactors : {info['n_reactors']} {info['reactor_names']}")
    print(f"ODEs     : {info['n_odes']}")
    print(f"Req cols : {info['required_input_cols']}")
    print(f"AE modes : {info['ae_aeration_modes']}")
    print(f"Params   : {info['default_params_keys']}")

    # Test cache
    bundle2 = get_or_build_model(plant_cfg, xlsx_path=xlsx_path)
    assert bundle2.xlsx_hash == bundle.xlsx_hash
    print("Cache hit [OK]")