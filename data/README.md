# Input data (format samples only)

One file per plant, each with **one day of fake values** (96 rows, 15-min
cadence). The files only show the expected column layout and units; they are
not measurements from any plant. Replace them with your own SCADA data in the
same layout to run the scripts (the run scripts expect longer records, e.g.
12-40 days, or at least 31 days for the diagnose/control case).

Column names equal the model input names (plant yaml `input_column_mapping`)
and the raw columns of the xlsx `Sensors` sheet, so no renaming is needed.
The scripts add the step index `t` and convert `InflowRate` from L/s to m3/d
(x 86.4).

## `wwtp_a_scada.xlsx` (WWTP A, 12 reactors)

| Column | Unit | Meaning |
|---|---|---|
| `Datetime` | - | timestamp |
| `InflowRate` | L/s | influent flow |
| `AirFlow_AE1`, `AirFlow_AE2`, `AirFlow_AE3` | Nm3/h | airflow to the aerobic cells |
| `AirFlow_REAR` | Nm3/h | airflow to the reaeration cell |
| `DO_AE1`, `DO_AE2`, `DO_AE3` | mg/L | DO probes in the aerobic cells |
| `NH4_DEAR` | mg-N/L | NH4 analyser after the aerobic zone (DEAR) |
| `NO3_PAX1` | mg-N/L | NO3 analyser in the post-anoxic zone (PAX1) |
| `N2O_AE1`, `N2O_AE3` | mg-N/L | dissolved N2O probes in AE1 / AE3 |

## `wwtp_b_scada.xlsx` (WWTP B, 4 reactors)

| Column | Unit | Meaning |
|---|---|---|
| `Datetime` | - | timestamp |
| `InflowRate` | L/s | influent flow |
| `AirFlow_AE1`, `AirFlow_AE2` | 0-1 | blower ON duty fraction (1 = on for the whole step) |
| `DO_AE2` | mg/L | DO probe in AE2 |
| `Effluent_NH4`, `Effluent_NO3` | mg-N/L | effluent analysers |
| `N2O_AE2` | mg-N/L | dissolved N2O probe in AE2 |
