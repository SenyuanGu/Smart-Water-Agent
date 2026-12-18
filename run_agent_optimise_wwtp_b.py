"""
run_agent_optimise_wwtp_b.py — let the wwtp multi-agent run the WWTP B "comprehensive optimisation" by itself
==================================================================================
Same approach as run_agent_localise_wwtp_b.py: does not call the optimise skill directly; instead
a natural-language query is handed to the wwtp_multi_agent app (planner → worker → skill_exec →
reporter), and the agent autonomously runs load_data → anomaly_clean → optimise (comprehensive optimisation). The default active
plant is plant_config.yaml (WWTP B, id plant_multi_basin_bnr), already calibrated.

"Comprehensive optimisation" = systematic / comprehensive optimisation across ALL control levers
(aeration / RAS / SRT): subject to effluent compliance (NH4/TN), search for operating configurations that reduce both energy use and
greenhouse-gas (mainly N2O) emissions, returning a Pareto front + one recommended configuration. The optimise skill
requires simulation_duration >= 40 days (2-3 SRT cycles to reach steady state); the available data covers ~41 days, which is enough.

Data preparation is identical to the localise script (see the column mapping in run_agent_localise_wwtp_b.py):
data/wwtp_b_scada.xlsx is reshaped into a clean xlsx that the agent's load_data can read directly.

Usage:
  python run_agent_optimise_wwtp_b.py                 # 40-day window (default)
  python run_agent_optimise_wwtp_b.py 41              # custom number of days (>=40)
  python run_agent_optimise_wwtp_b.py 40 energy       # objective: energy | ghg | balanced
  python run_agent_optimise_wwtp_b.py --out=2optimisation   # save results to a different folder

Outputs (report.md + an xlsx for every DataFrame + _manifest.csv) all go into the same timestamped
run directory:  <OUT_ROOT>/wwtp_b_optimise_<YYYYmmdd-HHMMSS>/
OUT_ROOT defaults to agentv5/output_data and can be overridden with --out=PATH or the environment variable
WWTP_B_OPTIMISE_OUT (relative paths are resolved against this script's directory).
"""
import os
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
OUT_ROOT_DEFAULT = "output_data"


def resolve_out_root() -> Path:
    """Where the timestamped run folder goes: --out=PATH > env var > output_data/."""
    cli = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")), None)
    root = cli or os.getenv("WWTP_B_OPTIMISE_OUT") or OUT_ROOT_DEFAULT
    p = Path(root).expanduser()
    return p if p.is_absolute() else (HERE / p)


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
    # positional: [days] [objective]
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    days = int(nums[0]) if nums else 40
    if days < 40:
        print(f"[WARN] optimise needs >=40 d for steady state; bumping {days} -> 40")
        days = 40
    objective = next((a.lower() for a in sys.argv[1:]
                      if a.lower() in ("energy", "ghg", "balanced")), "balanced")

    # One timestamped folder per run; report + all xlsx exports land in it.
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = resolve_out_root() / f"wwtp_b_optimise_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RUN] output dir: {out_dir}")

    scada_path = shape_scada(days)

    # Import the agent AFTER prep so nothing about the shaping leaks into it.
    from wwtp_multi_agent import app, save_report_markdown

    query = (
        "Perform a SYSTEMATIC, OVERALL optimisation of the WWTP B plant (the active "
        "plant_config.yaml, id plant_multi_basin_bnr, already calibrated) across ALL "
        "control levers — aeration, RAS and SRT. "
        f"First load the SCADA file at {scada_path.resolve()} keeping {days} days and "
        "clean it with anomaly_clean, then run the optimise skill on the cleaned data "
        "with dimensions=[aeration, ras, srt] and simulation_duration=" + str(days) + " "
        f"and objective={objective}. The goal is to minimise energy consumption and "
        "greenhouse-gas emissions (N2O-dominated) while keeping effluent TN compliant "
        "with the discharge permit. NOTE: WWTP B's licence is TN-based — effluent NH4 "
        "speciation is NOT a permit constraint here, so do NOT treat NH4 as a compliance "
        "limit or flag high NH4 as non-compliance; judge compliance on TN (and COD). "
        "Report the Pareto front (energy vs GHG vs compliance), the single recommended "
        "configuration versus the current baseline, and the quantified energy / emission "
        "reductions."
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

    print("[RUN] Starting wwtp multi-agent workflow (WWTP B overall optimise)...")
    print(f"[RUN] objective={objective}  days={days}")
    print(f"[RUN] query:\n{query}\n")
    final_state = app.invoke(init_state)

    print("\n==== REPORT ====\n")
    print(final_state.get("report"))

    try:
        md_path = save_report_markdown(final_state.get("report"), out_dir=str(out_dir))
        print(f"\nReport saved to: {md_path}")
    except Exception as e:
        print(f"[WARN] could not save report md: {e}")

    print("\n==== EXECUTION RECORDS ====")
    for a in (final_state.get("actions") or []):
        ok = a.get("result", {}).get("tool_success")
        print(f"  Step {a['step']}: {a['tool']}  args={a['args']}  success={ok}")

    # ---- Export ALL DataFrames held in data_manager to Excel ----------------------
    # User asked for every data table. This is SAFE for an optimise run: unlike
    # calibration (differential_evolution mints thousands of candidate frames), optimise
    # only mints one frame per baseline/aeration/RAS/SRT candidate (~dozens), so dumping
    # the whole store is bounded. A generous backstop cap still guards against surprises.
    from data_manager import data_manager

    all_refs = data_manager.get_all_refs() or {}
    print(f"\n==== EXPORTING DATAFRAMES ==== ({len(all_refs)} refs in data_manager)")

    EXPORT_CAP = 500  # backstop only; an optimise run should be well under this
    manifest = []
    exported = 0
    for data_id, summary in all_refs.items():
        if exported >= EXPORT_CAP:
            print(f"[WARN] export cap {EXPORT_CAP} reached; skipping "
                  f"{len(all_refs) - exported} more refs.")
            break
        df = data_manager.get_dataframe(data_id)
        if df is None:
            continue
        desc = str((summary or {}).get("description", "")).replace(" ", "_")[:40]
        fp = out_dir / f"{data_id}_{desc}.xlsx"
        df.to_excel(fp, index=True)
        exported += 1
        manifest.append({"data_id": data_id, "file": fp.name,
                         "shape": str((summary or {}).get("shape")),
                         "description": (summary or {}).get("description", "")})
        print(f"Exported: {fp.name}  shape={(summary or {}).get('shape')}")

    # A manifest so the many df_N files are navigable.
    if manifest:
        mpath = out_dir / "_manifest.csv"
        pd.DataFrame(manifest).to_csv(mpath, index=False)
        print(f"Manifest: {mpath}")
    print(f"\nExported {exported} dataframe(s) to: {out_dir}")


if __name__ == "__main__":
    main()
