"""
run_agent_localise_wwtp_a.py — let the wwtp multi-agent build and calibrate
the WWTP A model itself (planner -> worker -> skill_exec -> reporter).

The localise skill is NOT called directly. A natural-language query is handed to
wwtp_multi_agent.app; the agent loads the plant config (which builds the model
from the generator), loads the SCADA file, cleans it with anomaly_clean, then
runs the localise skill with calibrate=true / persist_calibrated=true. The
staged DO -> Nitrogen -> N2O plan comes from plant_config_wwtp_a.yaml.

Data prep (the only preprocessing): take the first DAYS days of
data/wwtp_a_scada.xlsx, add a step index t and
add InflowRate_m3d = InflowRate[L/s] * 86.4 (the model wants m3/d and
_adapt_input only renames). Written to wwtp_a_scada_shaped.xlsx.

Usage:
  python run_agent_localise_wwtp_a.py        # 12-day window (default)
  python run_agent_localise_wwtp_a.py 15     # custom number of days
"""
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
YAML = HERE / "plant_config_wwtp_a.yaml"
RAW_XLSX = HERE / "data" / "wwtp_a_scada.xlsx"
SHAPED_XLSX = HERE / "wwtp_a_scada_shaped.xlsx"
LpS_TO_M3D = 86.4
STEPS_PER_DAY = 96  # 15-min cadence

# Pin the agent to WWTP A before importing it; otherwise the worker and
# skill executor default to plant_config.yaml (WWTP B).
os.environ["WWTP_PLANT_CONFIG"] = str(YAML)


def shape_scada(days: int) -> Path:
    raw = pd.read_excel(RAW_XLSX)
    n = min(days * STEPS_PER_DAY, len(raw))
    seg = raw.iloc[:n].reset_index(drop=True).copy()
    seg.insert(0, "t", range(n))
    seg["InflowRate_m3d"] = pd.to_numeric(seg["InflowRate"], errors="coerce") * LpS_TO_M3D
    seg.to_excel(SHAPED_XLSX, index=False)
    print(f"[prep] shaped {n} rows (~{n / STEPS_PER_DAY:.1f} d) -> {SHAPED_XLSX}")
    return SHAPED_XLSX


def main():
    os.chdir(HERE)
    load_dotenv(HERE / ".env")
    sys.path.insert(0, str(HERE))
    days = next((int(a) for a in sys.argv[1:] if a.isdigit()), 12)
    scada_path = shape_scada(days)

    from wwtp_multi_agent import app, save_report_markdown

    query = (
        "Onboard and calibrate the WWTP A plant. First call load_plant_config "
        f"with config_path={YAML} to activate the plant and build its model from "
        "the generator. Then load the SCADA file at "
        f"{scada_path} keeping {days} days, clean it with anomaly_clean, and run "
        "the localise skill on the cleaned data with calibrate=true and "
        "persist_calibrated=true, following the plant's staged calibration_plan "
        f"(DO -> Nitrogen -> N2O). Use simulation_duration={days}. "
        "Report the model fit before vs after calibration for DO, the NH4/NO3/NO2 "
        "spatial profile and N2O."
    )

    init_state = {
        "query": query, "plan": "", "actions": [], "last_result": None,
        "report": None, "loops": 0, "decision": "CALL_WORKER",
        "asked_docs_done": False, "doc_evidence": None,
    }

    print("[RUN] Starting wwtp multi-agent workflow (WWTP A localise)...")
    print(f"[RUN] query:\n{query}\n")
    final_state = app.invoke(init_state)

    print("\n==== REPORT ====\n")
    print(final_state.get("report"))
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
