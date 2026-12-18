"""
run_agent_localise_wwtp_b.py — let the wwtp multi-agent run the WWTP B localisation by itself
====================================================================================
Does not call the localise skill directly; instead a natural-language query is handed to the wwtp_multi_agent app
(planner → worker → skill_exec → reporter), and the agent autonomously runs load_data → anomaly_clean
→ localise (calibrate+persist). The default active plant is plant_config.yaml (WWTP B).

Data preparation (the only preprocessing): take the first DAYS days of
data/wwtp_b_scada.xlsx, add a step index t and convert the flow to m3/d:
    InflowRate[L/s] * 86.4  -> Inflow   (model input InflowRate_m3d <- Inflow)
    AirFlow_AE1/AE2         -> model inputs (blower duty 0-1)
    DO_AE2, Effluent_NH4, Effluent_NO3, N2O_AE2 -> measurements (Sensors raw columns)

The agent's load_data uses the Sensors Raw->Canonical table to rename Effluent_NH4->effluent_NH4 etc.
automatically; DO_AE2 maps to AE2 (so localise only gets avg_AE2_DO_mg_L; DO_AE1 has no column and is skipped).

Usage:
  python run_agent_localise_wwtp_b.py           # 20-day window (default)
  python run_agent_localise_wwtp_b.py 41         # custom number of days
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).parent
RAW_XLSX = HERE / "data" / "wwtp_b_scada.xlsx"
SHAPED_XLSX = HERE / "wwtp_b_scada_shaped.xlsx"
LpS_TO_M3D = 86.4
STEPS_PER_DAY = 96  # 15-min cadence


def shape_scada(days: int) -> Path:
    raw = pd.read_excel(RAW_XLSX)
    n = min(days * STEPS_PER_DAY, (len(raw) // STEPS_PER_DAY) * STEPS_PER_DAY)
    seg = raw.iloc[:n].reset_index(drop=True)

    def num(col):
        return pd.to_numeric(seg[col], errors="coerce").ffill().bfill().to_numpy()

    shaped = pd.DataFrame({
        "t":            np.arange(n, dtype=float),
        # model inputs (raw names expected by plant_config.input_column_mapping)
        "Inflow":       num("InflowRate") * LpS_TO_M3D,
        "AirFlow_AE1":  num("AirFlow_AE1"),
        "AirFlow_AE2":  num("AirFlow_AE2"),
        # measured (raw names expected by ww_model_config*.xlsx Sensors)
        "DO_AE2":       num("DO_AE2"),
        "Effluent_NH4": num("Effluent_NH4"),
        "Effluent_NO3": num("Effluent_NO3"),
        "N2O_AE2":      num("N2O_AE2"),
    })
    shaped.to_excel(SHAPED_XLSX, index=False)
    print(f"[prep] shaped {n} rows (~{n/STEPS_PER_DAY:.0f} d) -> {SHAPED_XLSX}")
    print(f"[prep] columns: {list(shaped.columns)}")
    return SHAPED_XLSX


def main():
    load_dotenv()
    days = next((int(a) for a in sys.argv[1:] if a.isdigit()), 20)
    scada_path = shape_scada(days)

    # Import the agent AFTER prep so nothing about the shaping leaks into it.
    from wwtp_multi_agent import app, save_report_markdown

    query = (
        "Onboard and calibrate the WWTP B plant (the active plant_config.yaml, "
        "id plant_multi_basin_bnr) against historical SCADA. "
        f"Load the SCADA file at {scada_path.resolve()} keeping {days} days, "
        "clean it with anomaly_clean, then run the localise skill with "
        "calibrate=true, persist_calibrated=true and calibration_workers=8 so the tuned kinetic "
        f"parameters are saved. Use simulation_duration={days}. "
        "Report the model fit before vs after calibration for DO, NH4 and NO3."
    )

    init_state = {
        "query": query,
        "plan": "",
        "actions": [],
        "last_result": None,
        "report": None,
        "loops": 0,
        "decision": "CALL_WORKER",
        "asked_docs_done": False,
        "doc_evidence": None,
    }

    print("[RUN] Starting wwtp multi-agent workflow (WWTP B localise)...")
    print(f"[RUN] query:\n{query}\n")
    final_state = app.invoke(init_state)

    print("\n==== REPORT ====\n")
    print(final_state.get("report"))

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        md_path = save_report_markdown(final_state.get("report"))
        print(f"\nReport saved to: {md_path}")
    except Exception as e:
        print(f"[WARN] could not save report md: {e}")

    print("\n==== EXECUTION RECORDS ====")
    for a in (final_state.get("actions") or []):
        ok = a.get("result", {}).get("tool_success")
        print(f"  Step {a['step']}: {a['tool']}  args={a['args']}  success={ok}")


if __name__ == "__main__":
    main()
