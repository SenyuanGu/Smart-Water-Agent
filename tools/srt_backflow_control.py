"""
SRT and Backflow (RAS) Control Tool
=====================================
Adjusts Sludge Retention Time (SRT) and Return Activated Sludge (RAS) ratio.
Values are stored as extra_overrides for the active ModelBundle; the next
prediction / realtime_aeration_control call picks them up via
`bundle.get_params(extra_overrides=...)`.

After calling set_srt_control or set_ras_control, run prediction or
realtime_aeration_control to assess the impact of the new settings.
"""

import sys
from pathlib import Path
from typing import Dict, Any
import logging

current_dir = Path(__file__).parent
parent_dir  = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

logger = logging.getLogger(__name__)


# Operational limits

LIMITS = {
    'SRT_min': 3,    'SRT_max': 30,
    'RAS_min': 0.5,  'RAS_max': 5.0,
}

# In-memory overrides forwarded to bundle.get_params() as extra_overrides.
# Format: {'SRT': 12.0, 'ras_ratio': 1.5}
_pending_overrides: Dict[str, float] = {}


# Skill Layer helpers

def _bundle_baseline(key: str):
    """
    Read the baseline (xlsx-derived) value of an SRT/RAS-style param from the
    active ModelBundle's default_params(). Returns None when no plant is active.
    """
    try:
        from skill_layer.plant_config_loader import get_active_plant_config
        from skill_layer.model_registry import get_or_build_model
        cfg = get_active_plant_config()
        if cfg is None:
            return None
        bundle = get_or_build_model(cfg)
        v = bundle.default_params().get(key)
        return float(v) if v is not None else None
    except Exception:
        return None


def _apply_to_bundle(key: str, value: float) -> bool:
    """
    Store a parameter override that will be picked up by
    bundle.get_params(extra_overrides=_pending_overrides) on the next
    prediction call.  Returns True if Skill Layer is active.
    """
    global _pending_overrides
    try:
        from skill_layer.plant_config_loader import get_active_plant_config
        if get_active_plant_config() is None:
            return False
        _pending_overrides[key] = value
        logger.debug(f"Queued Skill Layer override: {key}={value}")
        return True
    except Exception:
        return False


def get_pending_overrides() -> Dict[str, float]:
    """
    Return pending parameter overrides for use in prediction/aeration tools.
    Call this from predict_result / realtime_aeration_control_tool to inject
    current SRT and RAS settings into the model.
    """
    return _pending_overrides.copy()


def clear_pending_overrides() -> None:
    """Clear all pending overrides (e.g. after reset)."""
    global _pending_overrides
    _pending_overrides = {}


# Validation

def _validate(param: str, value: float) -> Dict[str, Any]:
    """Validate value against operational limits. Returns clamped value."""
    lo   = LIMITS[f'{param}_min']
    hi   = LIMITS[f'{param}_max']
    span = hi - lo
    result = {'valid': True, 'value': value, 'warnings': [], 'errors': []}

    if value < lo:
        result['errors'].append(f"{param} {value} below minimum {lo}")
        result['valid'] = False
        result['value'] = lo
    elif value > hi:
        result['errors'].append(f"{param} {value} above maximum {hi}")
        result['valid'] = False
        result['value'] = hi

    if value < lo + 0.1 * span:
        result['warnings'].append(f"{param} {value} is near the lower limit")
    elif value > hi - 0.1 * span:
        result['warnings'].append(f"{param} {value} is near the upper limit")

    return result


# SRT control

def set_srt_control(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Set Sludge Retention Time (SRT) in days.

    Args:
        params: {'srt_days': float}

    Returns:
        Operation result dict.
    """
    srt_days = params.get('srt_days')
    if srt_days is None:
        return {'status': 'error', 'message': 'Missing required parameter: srt_days'}

    v = _validate('SRT', float(srt_days))
    new_val = v['value']

    # Baseline (xlsx-derived) value for context in the response
    old_val = _bundle_baseline('SRT')

    skill_active = _apply_to_bundle('SRT', new_val)

    return {
        'status':      'success',
        'parameter':   'SRT',
        'old_value':   old_val,
        'new_value':   new_val,
        'unit':        'days',
        'validation':  v,
        'skill_layer': skill_active,
        'message':     (f"SRT updated to {new_val} days"
                        + (" (Skill Layer active)" if skill_active else " (no active plant)")),
        'next_action': 'Run prediction or realtime_aeration_control to assess impact.',
    }


# RAS control

def set_ras_control(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Set Return Activated Sludge (RAS) ratio.

    Args:
        params: {'ras_ratio': float}

    Returns:
        Operation result dict.
    """
    ras_ratio = params.get('ras_ratio')
    if ras_ratio is None:
        return {'status': 'error', 'message': 'Missing required parameter: ras_ratio'}

    v = _validate('RAS', float(ras_ratio))
    new_val = v['value']

    old_val = _bundle_baseline('ras_ratio')

    skill_active = _apply_to_bundle('ras_ratio', new_val)

    return {
        'status':      'success',
        'parameter':   'RAS_ratio',
        'old_value':   old_val,
        'new_value':   new_val,
        'unit':        'ratio',
        'validation':  v,
        'skill_layer': skill_active,
        'message':     (f"RAS ratio updated to {new_val}"
                        + (" (Skill Layer active)" if skill_active else " (no active plant)")),
        'next_action': 'Run prediction or realtime_aeration_control to assess impact.',
    }


# Status and reset

def get_srt_backflow_status(params: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Return baseline (xlsx-derived) SRT/RAS values plus any pending Skill Layer
    overrides. The effective value for the next simulation is
    `pending_overrides[key]` if present, else the bundle baseline.
    """
    current = {
        'SRT_days':  _bundle_baseline('SRT'),
        'RAS_ratio': _bundle_baseline('ras_ratio'),
    }
    if _pending_overrides:
        current['pending_overrides'] = _pending_overrides.copy()

    return {
        'status':     'success',
        'current':    current,
        'limits':     LIMITS,
        'descriptions': {
            'SRT_days':  'Sludge Retention Time — controls biological solids age',
            'RAS_ratio': 'Return Activated Sludge ratio — secondary clarifier return',
        },
    }


def reset_srt_backflow_control(params: Dict[str, Any] = None) -> Dict[str, Any]:
    """Clear pending Skill Layer overrides; values revert to xlsx baselines."""
    defaults = {'SRT': _bundle_baseline('SRT'),
                'ras_ratio': _bundle_baseline('ras_ratio')}
    clear_pending_overrides()

    return {
        'status':     'success',
        'message':    'SRT and RAS reset to defaults',
        'new_values': defaults,
        'next_action': 'Run prediction to see baseline system performance.',
    }


# Quick test

if __name__ == '__main__':
    print("=== set_srt_control ===")
    print(set_srt_control({'srt_days': 12}))

    print("\n=== set_ras_control ===")
    print(set_ras_control({'ras_ratio': 1.5}))

    print("\n=== get_srt_backflow_status ===")
    print(get_srt_backflow_status())

    print("\n=== reset_srt_backflow_control ===")
    print(reset_srt_backflow_control())
