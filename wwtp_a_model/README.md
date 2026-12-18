# WWTP A 12-reactor model

Configuration for the 12-reactor example plant **WWTP A**
(AN1 → AN2 → AX1 → AX2 → SWING → AE1 → AE2 → AE3 → DEAR → PAX1 → PAX2 → REAR,
13 state variables per reactor, 156 ODEs, multi-pathway N₂O).

> All geometry, recycle flows, influent concentrations, initial states and
> kinetic values in this folder are **illustrative**. They describe a generic
> plant of this layout, not a real facility.

## Files

| File | Description |
|---|---|
| `build_config.py` | Writes topology / geometry / kinetics / influent / initial values into the 8 configuration sheets |
| `ww_model_config_wwtp_a.xlsx` | Generated plant configuration (output of `build_config.py`) |
| `wastewater_model_wwtp_a.pseudo.md` | Pseudocode of the generated model (source not included) |

Generated at runtime (git-ignored): `wastewater_model_wwtp_a.py` (model code
from the generator).

## Regenerating (requires the generator source, not included)

```bash
conda activate wwtp
cd wwtp_a_model
python build_config.py                                          # configuration xlsx
python ../ww_model_generator_excel.py ww_model_config_wwtp_a.xlsx wastewater_model_wwtp_a.py
```

Normally this is not needed: `skill_layer/model_registry.py` generates and
caches the model automatically from the xlsx referenced in
`plant_config_wwtp_a.yaml`.

> When several generated models are loaded dynamically, Numba `cache=True` can
> raise `ModuleNotFoundError` due to module-name clashes. Run `rm -rf __pycache__`
> if that happens.

## Input data columns

`InflowRate_m3d`, `AirFlow_AE1/AE2/AE3`, `AirFlow_REAR`.
SCADA `InflowRate` is in L/s; the model expects **m³/d = L/s × 86.4** (the run
scripts add this column). Airflow is used in its raw unit (Nm³/h) with a linear
KLa law (`KLa = k_ae · airflow`); `AirFlow_REAR` = reaeration cell airflow.

## Generator features used by this model

1. **Pathway-specific substrate half-saturation** `K_HS2/K_HS3/K_HS4` (rho10/11/12),
   falling back to `K_HS` when not given.
2. **`LOOP` recycle type**: a true recirculation loop. The recycle flow is added
   to the forward flow over the `to..from` range and the `from` concentration is
   injected at `to` (mass conserving), unlike the two-way mixing of `MLR`.
3. **Explicit WAS location** `Flow.was_tank`: WAS is withdrawn from that tank and
   downstream tank flows are reduced by Q_was. If not set, the implicit wasting
   ("SRT achieved via RAS thickening") is used.

## Process conventions

- **Internal recycle DEAR → AX1** is withdrawn after DEAR (DEAR carries the full
  flow `Q_feed + Q_rec`); generator `type=LOOP`.
- **WAS from PAX1** (post-anoxic cell 1); generator `was_tank=PAX1`.
