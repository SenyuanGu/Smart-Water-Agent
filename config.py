"""
Minimal runtime config.

Everything that is plant-specific (kinetics, geometry, inlet, SRT, RAS, kla,
operational params, initial conditions, solver settings) now lives in
`ww_model_config*.xlsx` and is loaded through the Skill Layer
(`skill_layer/model_registry.py`).

What stays here:
  - `ENERGY_PARAMS`: engineering constants for the energy-consumption tool
    (pump efficiency, head, mixing power coefficient). These are not water-
    plant biology and are intentionally separate from the xlsx.
  - `FILE_PATHS`: default location for raw SCADA input data.
"""

import os
from pathlib import Path

# Canonical flow-rate unit for the tools pipeline.
# The 'Inflow' column produced by the data pipeline is ALWAYS m3/day
# (raw SCADA InflowRate [L/s] x 86.4). Every tool that consumes flow (energy,
# carbon, ...) MUST convert FROM this canonical unit via the helpers below
# rather than baking in its own assumption — that is exactly how the energy
# (assumed m3/h) and carbon (m3/d) modules drifted apart. Keep the assumption
# in ONE place so they can never disagree again.
CANONICAL_FLOW_UNIT = 'm3/d'
_SECONDS_PER_DAY     = 86400.0
FLOW_M3D_TO_M3S      = 1.0 / _SECONDS_PER_DAY   # m3/d -> m3/s (hydraulic power)
FLOW_M3D_TO_L_PER_H  = 1000.0 / 24.0            # m3/d -> L/h  (mass loads)

# Energy-calculation engineering constants
ENERGY_PARAMS = {
    'aeration_base_power_kw':   30.0,   # base power per aerator at factor=1
    'mixing_power_coefficient':  5.0,   # W per m3 anoxic volume
    'mixing_time_fraction':      1.0,   # fraction of time mixing is active (0-1)
    'pump_efficiency':           0.75,
    'pump_head_m':               5.0,
    'water_density_kg_m3':       1000,
    'gravity_m_s2':              9.81,
}

# Default SCADA data file path (override via plant_config, env var, or arg)
_PROJECT_ROOT = Path(__file__).parent
FILE_PATHS = {
    'input_data':  os.getenv(
        "WWTP_INPUT_DATA",
        str(_PROJECT_ROOT / "data" / "wwtp_b_scada.xlsx"),
    ),
    'output_file': 'simulation_results.xlsx',
}
