"""
skill_layer/plant_config_loader.py

Reads plant_config.yaml and provides a PlantConfig object.

PlantConfig only contains information not available in the xlsx:
  - input_column_mapping: SCADA column name → generated-model expected column name
  - permit_limits:        discharge permit limits
  - risk_register:        operational risk register

Reactor geometry, kinetic parameters, SRT, RAS, etc. are all read from ModelBundle.default_params()
and are not duplicated here.
"""

import yaml
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


# PlantConfig

@dataclass
class PlantConfig:
    """
    Plant configuration object; stores only information the xlsx cannot provide.
    """
    plant_id:   str
    plant_name: str
    location:   str = ""

    # SCADA column name -> generated-model expected column name
    # For example: {'AirFlow_AE1': 'AirFlow_AE1', 'AirFlow_AE2': 'AirFlow_AE2'}
    input_column_mapping: Dict[str, str] = field(default_factory=dict)

    # Model generator config: paths for xlsx and generator
    # For example: {'xlsx_path': 'ww_model_config*.xlsx', 'generator_path': 'ww_model_generator_excel.py'}
    model_config: Dict[str, str] = field(default_factory=dict)

    # Discharge permit limits (mg/L); None means undefined
    permit_limits: Dict[str, Any] = field(default_factory=dict)

    # Operational risk register
    risk_register: List[Dict[str, str]] = field(default_factory=list)

    # Diagnose skill knowledge: sensor fault patterns, violation flags, debug checklists
    diagnose: Dict[str, Any] = field(default_factory=dict)

    # Optimisation skill knowledge: aeration modes, SRT/RAS guidance, energy/carbon strategy
    optimisation: Dict[str, Any] = field(default_factory=dict)

    # Calibrated kinetic parameter overrides (written by tools/calibration.py with
    # persist=True). Read by ModelBundle.get_params_with_overrides so every
    # subsequent simulation honours the tuned values without code changes.
    kinetic_overrides: Dict[str, float] = field(default_factory=dict)

    # Per-plant calibration search bounds: {param_name: [lo, hi]}. Overrides the
    # generic literature bounds in tools/calibration.py for this plant. Home for
    # plant-specific PHYSICAL constraints — e.g. KLa ordering where the rear /
    # last-zone re-aeration (k_ae3, k_rear) must stay below the main aeration
    # tanks (k_ae1, k_ae2). Without this the flat relative bounds let a small
    # zone's KLa blow past the main blowers, which is non-physical.
    calibration_bounds: Dict[str, List[float]] = field(default_factory=dict)

    # Ordered, PLANT-SPECIFIC calibration workflow. Each stage is calibrated and
    # persisted before the next begins, so later stages see earlier tuned params.
    # Format: [{"stage": "DO", "families": ["oxygen_transfer"]}, ...].
    # WWTP A's order is DO -> Nitrogen -> N2O; other plants may differ, so this
    # is config, not hardcoded. Empty -> localise falls back to LLM single-round
    # family selection.
    calibration_plan: List[Dict[str, Any]] = field(default_factory=list)

    # Grab-sample spatial profiles for calibration targets, keyed by model state
    # variable (NH, NO2, NO3, ...). Format:
    #   {"reactor_order": [...], "NH": [...], "NO3": [...], ...}
    # one value per reactor, aligned to reactor_order. The Nitrogen calibration
    # matches the simulated per-reactor time-mean of S{reactor}_{var} to these.
    calibration_sampling: Dict[str, Any] = field(default_factory=dict)

    # Source yaml path - set by load_plant_config; used by persist_kinetic_overrides.
    # Leading underscore signals "internal bookkeeping, not part of plant data".
    _source_path: Optional[str] = None

    def summary(self) -> str:
        lines = [f"Plant: {self.plant_name} (id={self.plant_id})"]
        if self.location:
            lines.append(f"Location: {self.location}")
        if self.input_column_mapping:
            lines.append(f"Input mapping: {self.input_column_mapping}")
        non_null = {k: v for k, v in self.permit_limits.items() if v is not None}
        lines.append(f"Permit limits: {non_null if non_null else 'not yet defined'}")
        if self.risk_register:
            lines.append(f"Known risks: {[r.get('risk','') for r in self.risk_register]}")
        return "\n".join(lines)


# Loading functions

def load_plant_config(config_path: str) -> PlantConfig:
    """
    Load a plant configuration from a YAML file.

    Args:
        config_path: path to plant_config.yaml

    Returns:
        PlantConfig object
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Plant config not found: {config_path}")

    with open(path, encoding='utf-8') as f:
        raw = yaml.safe_load(f)

    if not raw:
        raise ValueError(f"Empty YAML: {config_path}")

    plant_id = raw.get('id')
    if not plant_id:
        raise ValueError("Plant config must have an 'id' field")

    cfg = PlantConfig(
        plant_id              = plant_id,
        plant_name            = raw.get('name', plant_id),
        location              = raw.get('location', ''),
        input_column_mapping  = raw.get('input_column_mapping', {}),
        model_config          = raw.get('model_config', {}),
        permit_limits         = raw.get('permit_limits', {}),
        risk_register         = raw.get('risk_register', []),
        diagnose              = raw.get('diagnose', {}),
        optimisation          = raw.get('optimisation', {}),
        kinetic_overrides     = raw.get('kinetic_overrides') or {},
        calibration_bounds    = raw.get('calibration_bounds') or {},
        calibration_plan      = raw.get('calibration_plan') or [],
        calibration_sampling  = raw.get('calibration_sampling') or {},
        _source_path          = str(path.resolve()),
    )

    logger.info(f"Loaded plant config: {plant_id} ({cfg.plant_name})")
    return cfg


# Persistence of calibrated parameters

def persist_kinetic_overrides(plant_cfg: PlantConfig,
                                new_values: Dict[str, float],
                                family: Optional[str] = None) -> None:
    """
    Merge `new_values` into plant_cfg.kinetic_overrides (in-memory) AND write
    the merged map back to the source yaml file's `kinetic_overrides:` section.

    Implementation note (v1): performs a surgical line-based replacement of
    just the `kinetic_overrides:` block; preserves comments and formatting in
    the rest of the yaml. If the block doesn't exist yet, it's appended at EOF.

    Limitations:
      - Existing comments INSIDE the kinetic_overrides block are lost.
      - Existing values are overwritten when keys collide (this is intentional —
        the new calibration result takes precedence).

    Raises:
      FileNotFoundError if plant_cfg._source_path is missing or the file is gone.
    """
    if not plant_cfg._source_path:
        raise FileNotFoundError(
            "PlantConfig has no _source_path; load_plant_config must be called first "
            "(or the config was registered manually without a source file)."
        )
    yaml_path = Path(plant_cfg._source_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Source yaml no longer exists: {yaml_path}")

    # Merge in memory first (caller can observe even if write fails)
    merged = dict(plant_cfg.kinetic_overrides)
    merged.update({str(k): float(v) for k, v in new_values.items()})
    plant_cfg.kinetic_overrides = merged

    # Build the new block text. Block-level timestamp identifies the last
    # write; per-key family attribution would be wrong on partial updates so
    # we don't store it inline (v1 trade-off).
    from datetime import datetime
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    last_op = f"{family} calibration" if family else "calibration"
    block_lines: List[str] = []
    if merged:
        block_lines.append(f"kinetic_overrides:    # last write: {last_op} on {stamp}")
        for k, v in merged.items():
            block_lines.append(f"  {k}: {v}")
    else:
        block_lines = [f"kinetic_overrides: {{}}    # cleared on {stamp}"]

    # Read source, splice in the new block (preserving the rest of the file)
    src = yaml_path.read_text(encoding="utf-8")
    new_src = _splice_top_level_block(src, key="kinetic_overrides",
                                       new_block_lines=block_lines)
    yaml_path.write_text(new_src, encoding="utf-8")
    logger.info(f"Persisted {len(new_values)} kinetic override(s) to {yaml_path}")


def _splice_top_level_block(text: str, key: str,
                              new_block_lines: List[str]) -> str:
    """
    Replace (or append) a top-level yaml block keyed by `key` with the given
    lines. Top-level = column 0, no leading indent.

    Heuristic: a block starts at the line "key:" (any inline content allowed
    after) and extends until the next top-level key or EOF. Comment lines and
    blank lines within the block are considered part of it.
    """
    lines = text.splitlines(keepends=True)
    start_idx: Optional[int] = None
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if line and not line.startswith((" ", "\t")) and stripped.startswith(f"{key}:"):
            start_idx = i
            break

    new_block_text = "\n".join(new_block_lines) + "\n"

    if start_idx is None:
        # Append at end with separating blank line if needed
        sep = "" if (not lines or lines[-1].endswith("\n")) else "\n"
        tail = "\n" if (lines and lines[-1].strip()) else ""
        return text + sep + tail + new_block_text

    # Find end of block: next top-level non-comment line
    end_idx = len(lines)
    for j in range(start_idx + 1, len(lines)):
        line = lines[j]
        stripped = line.lstrip()
        if not line.startswith((" ", "\t")) and stripped and not stripped.startswith("#"):
            end_idx = j
            break

    head = "".join(lines[:start_idx])
    tail = "".join(lines[end_idx:])
    return head + new_block_text + tail


# Global active_config singleton

_active_config: Optional[PlantConfig] = None
_config_registry: Dict[str, PlantConfig] = {}
_lock = threading.Lock()


def set_active_plant(config_path: str) -> PlantConfig:
    """Load and activate a plant configuration"""
    global _active_config
    cfg = load_plant_config(config_path)
    with _lock:
        _config_registry[cfg.plant_id] = cfg
        _active_config = cfg
    logger.info(f"Active plant: {cfg.plant_id}")
    return cfg


def get_active_plant_config() -> Optional[PlantConfig]:
    """Get the active plant configuration; return None if none is active"""
    return _active_config


def register_plant_config(cfg: PlantConfig) -> None:
    """Manually register a PlantConfig (for testing)"""
    global _active_config
    with _lock:
        _config_registry[cfg.plant_id] = cfg
        if _active_config is None:
            _active_config = cfg


def list_registered_plants() -> List[str]:
    return list(_config_registry.keys())


def clear_active_plant() -> None:
    global _active_config
    _active_config = None


# Validation

def validate_plant_config(cfg: PlantConfig) -> Dict[str, Any]:
    warnings, errors = [], []

    if not cfg.plant_id:
        errors.append("Missing plant_id")
    if not cfg.input_column_mapping:
        warnings.append(
            "input_column_mapping is empty — _adapt_input will use default column names. "
            "Add SCADA tag mappings to plant_config.yaml."
        )
    null_limits = [k for k, v in cfg.permit_limits.items() if v is None]
    if null_limits:
        warnings.append(f"Permit limits not yet defined (TODO): {null_limits}")

    return {
        'valid':    len(errors) == 0,
        'errors':   errors,
        'warnings': warnings,
        'plant_id': cfg.plant_id,
        'mapping_count': len(cfg.input_column_mapping),
    }


# Verification entry point

if __name__ == '__main__':
    import sys
    yaml_path = sys.argv[1] if len(sys.argv) > 1 else 'plant_config.yaml'

    print(f"Loading: {yaml_path}")
    cfg = load_plant_config(yaml_path)
    print(cfg.summary())
    print()

    result = validate_plant_config(cfg)
    print(f"Validation: {'PASSED' if result['valid'] else 'FAILED'}")
    for w in result['warnings']:
        print(f"  WARN: {w}")
    for e in result['errors']:
        print(f"  ERROR: {e}")

    set_active_plant(yaml_path)
    print(f"\nActive plant: {get_active_plant_config().plant_id} [OK]")
