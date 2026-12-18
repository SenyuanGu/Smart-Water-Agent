"""
build_config.py - generate the ww_model configuration xlsx for the WWTP A 12-reactor plant
==========================================================================================
Writes the topology / geometry / kinetics / influent / initial values of the
12-reactor WWTP A layout into the 8 configuration sheets read by the generator
(ww_model_generator_excel.py), output to this directory:

    ww_model_config_wwtp_a.xlsx

ww_model_generator_excel.py then reads it to generate the model code.

NOTE: all geometry, flows, influent concentrations, initial states and kinetic
values below are ILLUSTRATIVE. They describe a generic plant of this layout and
do not correspond to any real facility.
"""

import numpy as np
import pandas as pd

OUT_XLSX = "ww_model_config_wwtp_a.xlsx"

# ── Reactor order (series flow direction = row order; RAS returns from the last reactor to the first) ──────────
# AN1 -> AN2 -> AX1 -> AX2 -> SWING -> AE1 -> AE2 -> AE3 -> DEAR -> PAX1 -> PAX2 -> REAR
REACTOR_NAMES = ["AN1", "AN2", "AX1", "AX2", "SWING",
                 "AE1", "AE2", "AE3", "DEAR", "PAX1", "PAX2", "REAR"]

# Geometry (L, W, D) [m] - illustrative dimensions
GEOM = {
    "AN1":   (12.0, 10.5, 5.8),
    "AN2":   (12.0, 10.5, 5.8),
    "AX1":   (24.0, 10.5, 5.8),
    "AX2":   (24.0, 10.5, 5.8),
    "SWING": (14.0, 10.5, 5.8),
    "AE1":   (20.0, 10.5, 5.8),
    "AE2":   (34.0, 7.0,  5.8),
    "AE3":   (34.0, 7.0,  5.8),
    "DEAR":  (24.0, 7.0,  5.8),
    "PAX1":  (48.0, 3.2,  5.8),
    "PAX2":  (24.0, 3.2,  5.8),
    "REAR":  (34.0, 3.2,  5.8),
}

# Reactor type (AN/AX/AE/CL)
#   AN1/AN2  -> AN (anaerobic)
#   AX1/AX2  -> AX (anoxic)
#   SWING    -> AX (swing zone, unaerated, modelled as anoxic)
#   AE1-3    -> AE (aerobic, airflow mode, exp=1.0 linear)
#   DEAR     -> AX (degassing zone, unaerated)
#   PAX1/PAX2-> AX (post-anoxic; WAS is withdrawn from PAX1)
#   REAR     -> AE (reaeration, airflow mode, exp=1.0 linear)
TYPE = {
    "AN1": "AN", "AN2": "AN", "AX1": "AX", "AX2": "AX", "SWING": "AX",
    "AE1": "AE", "AE2": "AE", "AE3": "AE", "DEAR": "AX",
    "PAX1": "AX", "PAX2": "AX", "REAR": "AE",
}

# AE tank aeration config: (klaParam, klaDefault, airflowExp)
#   KLa = k * airflow^exp, airflow in Nm3/h -> k has units 1/h per (Nm3/h)^exp
AE_AER = {
    "AE1":  ("k_ae1",  0.006, 1.0),
    "AE2":  ("k_ae2",  0.006, 1.0),
    "AE3":  ("k_ae3",  0.004, 1.0),
    "REAR": ("k_rear", 0.05,  1.0),
}

VAR_NAMES = ["N2", "N2O", "NH", "NH2OH", "NO", "NO2", "NO3",
             "O", "S", "AOB", "H", "I", "NOB"]
PREFIX = {v: ("S" if v in {"N2", "N2O", "NH", "NH2OH", "NO", "NO2",
                            "NO3", "O", "S"} else "X") for v in VAR_NAMES}

# Influent concentrations [mg/L or mg-N/L] - illustrative, in VAR_NAMES order
INLET_CONC = {
    "N2": 0.0, "N2O": 0.0, "NH": 45.0, "NH2OH": 0.0, "NO": 0.0,
    "NO2": 0.1, "NO3": 0.2, "O": 0.0, "S": 250.0,
    "AOB": 0.3, "H": 50.0, "I": 80.0, "NOB": 0.2,
}

# Initial values y0 per tank - generic 12x13 matrix (one row per reactor, VAR_NAMES order).
# Rough steady-state-like profile; the run scripts spin the model up before use.
#        N2    N2O    NH    NH2OH NO      NO2   NO3  O     S      AOB   H    I    NOB
_AN  = [20.0, 0.002, 22.0, 0.0,  0.001,  0.02, 0.05, 0.0,  100.0, 15.0, 450, 500, 8.0]
_AX  = [38.0, 0.010, 4.5,  0.01, 0.003,  0.06, 2.0,  0.0,  12.0,  16.0, 480, 510, 8.5]
_AE1 = [40.0, 0.010, 2.5,  0.05, 0.0001, 0.10, 3.0,  1.8,  4.0,   16.0, 480, 510, 8.5]
_AE2 = [40.0, 0.015, 1.0,  0.10, 0.0001, 0.08, 4.5,  1.5,  2.0,   16.0, 480, 510, 8.5]
_AE3 = [40.0, 0.012, 0.3,  0.15, 0.0001, 0.05, 5.0,  1.2,  1.5,   16.0, 480, 510, 8.5]
_PST = [40.0, 0.010, 0.2,  0.10, 0.0005, 0.05, 4.5,  0.05, 2.0,   15.0, 450, 490, 8.0]
_RE  = [40.0, 0.010, 0.1,  0.10, 0.0001, 0.05, 4.5,  1.0,  2.0,   15.0, 450, 490, 8.0]
Y0 = np.array([_AN, _AN, _AX, _AX, _AX, _AE1, _AE2, _AE3, _PST, _PST, _PST, _RE], dtype=float)
assert Y0.shape == (12, 13)

# Kinetic parameters - illustrative literature-range values (NOT calibrated).
#   Given explicitly because they differ from the generator defaults:
#     K_HO, K_NOBO, K_AOBNH, K_AOBHAONO, K_AOBNH2OH, K_HS5
KINETICS = {
    # Growth/decay rates [1/d]
    "uAOB": 2.0, "bAOB": 0.1,
    "uNOB": 1.8, "bNOB": 0.05,
    "uH": 6.0, "bH": 0.4,
    # Yields & stoichiometry
    "YAOB": 0.15, "YNOB": 0.057, "YH": 0.6, "etaY": 0.9,
    "fXI": 0.08, "iNSS": 0.03, "iNXB": 0.07, "iNXI": 0.07,
    # AOB half-saturation/inhibition
    "K_AOB1O": 0.5, "K_AOB2O": 0.1,
    "K_AOBHAONO": 0.0005, "K_AOBNO2": 0.2, "K_AOBNH2OH": 0.01,
    "K_AOBIO": 0.8, "K_AOBNDO": 0.5, "K_AOBNNNO": 0.01, "K_AOBNH": 0.5,
    # NOB half-saturation
    "K_NOBO": 0.05, "K_NOBNH": 0.02, "K_NOBNO2": 0.06,
    # Heterotroph half-saturation/inhibition
    "K_HNH": 0.02, "K_HI3NO": 0.5, "K_HI4NO": 0.3, "K_HI5NO": 0.075,
    "K_HN2O": 0.05, "K_HNO": 0.05, "K_HNO2": 0.2, "K_HNO3": 0.2,
    "K_HO": 0.2,
    # Heterotroph substrate half-saturation (per pathway):
    #   rho9=K_HS, rho10=K_HS2, rho11=K_HS3, rho12=K_HS4, rho13=K_HS5
    "K_HS": 20.0, "K_HS2": 20.0, "K_HS3": 10.0, "K_HS4": 5.0, "K_HS5": 20.0,
    # Correction factors
    "etaAOBND": 0.001, "etaAOBNN": 0.5,
    "etag2": 0.25, "etag3": 0.15, "etag4": 0.35, "etag5": 0.35,
    # Physical
    "SOsat": 8.0, "SN2Oequi": 0.0001695,
    "c_N2O_kla": (1.84 / 1.98) ** 0.5,
    # Aeration mass-transfer coefficients [1/h] (AE tanks; Kinetics takes precedence over the Tanks sheet)
    "k_ae1": 0.006, "k_ae2": 0.006, "k_ae3": 0.004, "k_rear": 0.05,
}

# Internal recycle: DEAR -> AX1, 115000 m3/d (illustrative)
# type=LOOP -> a true recirculation loop: the recycle flow is added to the forward flow through AX1..DEAR
# (rather than MLR two-way mixing).
RECYCLES = [
    {"from": "DEAR", "to": "AX1", "type": "LOOP", "flow": 115000.0, "mode": "fixed"},
]

# Sensor mapping (canonical name -> raw SCADA column)
SENSORS = [
    {"canonical": "DO_AE1",  "tank": "AE1", "measures": "DO",  "raw_column": "DO_AE1",     "scada_tag": ""},
    {"canonical": "DO_AE2",  "tank": "AE2", "measures": "DO",  "raw_column": "DO_AE2",     "scada_tag": ""},
    {"canonical": "DO_AE3",  "tank": "AE3", "measures": "DO",  "raw_column": "DO_AE3",     "scada_tag": ""},
    {"canonical": "N2O_AE1", "tank": "AE1", "measures": "N2O", "raw_column": "N2O_AE1", "scada_tag": ""},
    {"canonical": "N2O_AE3", "tank": "AE3", "measures": "N2O", "raw_column": "N2O_AE3", "scada_tag": ""},
    {"canonical": "NH4_DEAR", "tank": "DEAR", "measures": "NH4", "raw_column": "NH4_DEAR", "scada_tag": ""},
    {"canonical": "NO3_PAX1", "tank": "PAX1", "measures": "NO3", "raw_column": "NO3_PAX1", "scada_tag": ""},
]

SRT_DAYS = 12.0


def build_tanks_df():
    rows = []
    for name in REACTOR_NAMES:
        L, W, D = GEOM[name]
        t = TYPE[name]
        row = {
            "Name": name, "Type\n(AN/AX/AE/CL)": t,
            "L (m)": L, "W (m)": W, "D (m)": D,
        }
        if t == "AE":
            klaParam, klaDef, exp = AE_AER[name]
            row.update({
                "Aeration Mode": "airflow", "KLa Param Name": klaParam,
                "KLa Default (1/h)": klaDef, "DO Setpoint (mg/L)": 2.0,
                "KLa Column Name": "", "Airflow Exp": exp, "Alpha Factor": 1.0,
                "SOTE": "", "QAir Col": "", "Kp": "", "Ki": "",
                "U Min": "", "U Max": "",
            })
        rows.append(row)
    cols = ["Name", "Type\n(AN/AX/AE/CL)", "L (m)", "W (m)", "D (m)",
            "Aeration Mode", "KLa Param Name", "KLa Default (1/h)",
            "DO Setpoint (mg/L)", "KLa Column Name", "Airflow Exp",
            "Alpha Factor", "SOTE", "QAir Col", "Kp", "Ki", "U Min", "U Max"]
    return pd.DataFrame(rows).reindex(columns=cols)


def build_recycles_df():
    rows = [{
        "From Tank": r["from"], "To Tank": r["to"],
        "Type\n(MLR/BYP)": r["type"], "Flow (m³/d)": r["flow"],
        "Mode (fixed/ratio)": r["mode"],
    } for r in RECYCLES]
    return pd.DataFrame(rows)


def build_coupling_df():
    # No aerator coordination
    return pd.DataFrame(columns=["Target Tank", "Members (comma-sep)",
                                 "Coef (1/h)", "Cap"])


def build_inlet_df():
    rows = []
    for vi, v in enumerate(VAR_NAMES):
        row = {
            "Variable": v, "Prefix": PREFIX[v],
            "Inlet Conc\n(mg/L or mg-N/L)": INLET_CONC[v],
            "Initial y0\n(same unit)": Y0[0, vi],  # legacy fallback = AN1
        }
        for ti, name in enumerate(REACTOR_NAMES):
            row[f"y0_{name}"] = Y0[ti, vi]
        rows.append(row)
    return pd.DataFrame(rows)


def build_flow_df():
    rows = [
        ("dt_value", 15), ("dt_unit", "min"),
        ("qin_mode", "dynamic"), ("qin_value", 3000),
        ("qin_col", "InflowRate_m3d"),
        ("qras_mode", "ratio"), ("ras_ratio", 1.0), ("ras_fixed", 3000),
        ("qras_col", "RAS_m3d"),
        ("srt_mode", "srt"), ("srt_val", SRT_DAYS),
        ("qwas_val", 100), ("qwas_col", "WAS_m3d"),
        ("was_tank", "PAX1"),   # WAS withdrawn from post-anoxic cell 1 (explicit wasting)
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value"])


def build_kinetics_df():
    rows = [(k, v) for k, v in KINETICS.items()]
    return pd.DataFrame(rows, columns=["Parameter", "Value"])


def build_output_df():
    rows = [("method", "BDF"), ("rtol", "1e-3"),
            ("output_dir", "simulation_output_wwtp_a")]
    return pd.DataFrame(rows, columns=["Parameter", "Value"])


def build_sensors_df():
    rows = [{
        "Canonical Name": s["canonical"], "Tank": s["tank"],
        "Measures": s["measures"], "Raw Column": s["raw_column"],
        "SCADA Tag": s["scada_tag"],
    } for s in SENSORS]
    return pd.DataFrame(rows)


def main():
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        build_tanks_df().to_excel(xw, sheet_name="Tanks", index=False)
        build_recycles_df().to_excel(xw, sheet_name="Recycles", index=False)
        build_coupling_df().to_excel(xw, sheet_name="Coupling", index=False)
        build_inlet_df().to_excel(xw, sheet_name="Inlet", index=False)
        build_flow_df().to_excel(xw, sheet_name="Flow", index=False)
        build_kinetics_df().to_excel(xw, sheet_name="Kinetics", index=False)
        build_output_df().to_excel(xw, sheet_name="Output", index=False)
        build_sensors_df().to_excel(xw, sheet_name="Sensors", index=False)
    print(f"Wrote {OUT_XLSX}")
    print(f"  Tanks   : {len(REACTOR_NAMES)} ({' -> '.join(REACTOR_NAMES)})")
    print(f"  Recycles: {len(RECYCLES)}")
    print(f"  Sensors : {len(SENSORS)}")
    print(f"  Kinetics: {len(KINETICS)} params")


if __name__ == "__main__":
    main()
