# ww_model_generator_excel (pseudocode)

The source code of the model generator is not included in this repository.
This file describes what it does. The generator reads one plant description
workbook (`ww_model_config*.xlsx`) and writes a Python model module
(`wastewater_model_*.py`; see `wwtp_a_model/` and `wwtp_b_model/`).

Usage of the real tool: `python ww_model_generator_excel.py <config.xlsx> <model.py>`

## Input workbook

| Sheet | Content |
|---|---|
| Tanks | reactors in flow order: name, type (AN/AX/AE/CL), L/W/D, aeration law of AE tanks |
| Recycles | from, to, type (MLR exchange / LOOP recirculation), flow (fixed m3/d or ratio x Q_in) |
| Coupling | optional extra KLa when several aerators run together |
| Inlet | influent concentration and initial value per state variable (optionally per tank) |
| Flow | time step, Q_in / RAS / WAS modes, SRT, optional WAS tank |
| Kinetics | kinetic, stoichiometric and oxygen-transfer parameters |
| Output | ODE solver and tolerance |
| Sensors | canonical measurement names, tank, raw SCADA column, tag, fit method |

State variables per reactor (13):
`N2, N2O, NH, NH2OH, NO, NO2, NO3, O, S` (soluble) and `AOB, H, I, NOB` (particulate).

## Algorithm

```
GENERATE(config.xlsx, model.py):
    plant <- read all sheets

    # time / unit conversion: model time unit = one data step
    rate_scale <- dt / 1 day          # 1/d  -> 1/step
    kla_scale  <- dt / 1 hour         # 1/h  -> 1/step
    flow_scale <- m3/d -> L/step

    # flows
    Q_in  <- data column (dynamic) or constant
    Q_ras <- ras_ratio * Q_in  (or constant / data column)
    Q_was <- V_reactive / SRT  (or constant / data column)

    # aeration, per AE tank
    KLa <- k_ae * airflow^n           (airflow law, default)
           | constant | measured KLa | SOTE law | PI control on DO
    KLa_target += coupling terms

    # recycles
    MLR : exchange flux Q*(C_from - C_to) between two tanks
    LOOP: add Q to the forward flow of tanks to+1..from, inject C_from at 'to'

    # hydraulics
    tank 1 receives influent + RAS (RAS solids thickened by sludgeR)
    each next tank receives the outflow of the previous one
    clarifier (CL) = side settler, solubles only, no reactions
    optional WAS tank: tanks downstream carry Q_feed - Q_was

    write model.py containing:
        constants (reactors, tank types, sensors, output column names)
        rhs(y, inputs, params)      = biokinetics + hydraulics + aeration + recycles
        default_params()            = Kinetics sheet + tank volumes
        default_y0()                = Inlet sheet initial values
        run_simulation(data, y0, params)
```

Structural choices (topology, aeration law, recycle wiring) are fixed in the
generated code. All calibratable values (kinetics, `k_ae*`, SRT, RAS ratio,
recycle ratios) are runtime parameters, so calibrated values in the plant yaml
(`kinetic_overrides`) take effect without regenerating the model.

## How the rest of the code uses it

`skill_layer/model_registry.py` calls the generator on first use, caches the
model under `skill_layer/_model_cache/` (keyed by plant id + xlsx hash) and
merges parameters as: xlsx defaults < yaml `kinetic_overrides` < caller
overrides. The run scripts in this repository therefore need the generator
source (`ww_model_generator_excel.py`) in this folder to run.
