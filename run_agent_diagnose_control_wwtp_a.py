"""
run_agent_diagnose_control_wwtp_a.py — drive the full LLM wwtp multi-agent to run a
DIAGNOSE -> PROPOSE -> CONTROL case on WWTP A over a standalone 8-day
segment (days 24-31) sliced out of the SCADA record (idx 2208:2976, needs >= 31 days), NOT the
whole record. The window holds ~5 days of normal operation (days 24-28)
leading into the single sustained wet-weather event of the synthetic data set
(days 29-30, peak flow ~2.3x the mean) plus a recovery day.

Case design (synthetic "explosion"): the skill_layer wwtp_a ModelBundle uses
a CONSTANT influent concentration vector (_inlet_conc: NH=45, S=250) and reads
only flow from the data. We LEAVE those concentrations constant on purpose: at
the storm flow peaks, constant conc x ~2.2x flow makes the influent mass load
spike ~2.2x, deliberately pushing effluent NH4 (>5 mgN/L permit) AND COD into an
excursion — the "explosion" the case is built around. The agent diagnoses the
cause and then knocks it back down with ammonia-based aeration control (airflow
up to ~2x baseline).

(An OPTIONAL patch_flow_driven_cod() is kept below but NOT applied — it would
restore realistic wet-weather COD dilution S = S0*min(1, Qmean/flow) and remove
the COD explosion. Re-enable it only if you want the physically-diluted version.)

Pipeline: warm-start biomass with a short (~2-day) pre-window spin-up integrated
from the data just before the segment, register the segment [a:b] (flow+airflow)
in data_manager, then app.invoke() the agent with a query telling it to diagnose
then run aeration_control (mode=nh4_based) on that ref. The control skill runs
baseline vs intervention internally and reports the NH delta.
"""
import os, sys, argparse
from pathlib import Path
import numpy as np, pandas as pd
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")
sys.path.insert(0, str(BASE))
# Pin the agent to WWTP A — otherwise simple_agent._activate_skill_layer /
# wwtp_multi_agent skill_executor default to plant_config.yaml (WWTP B, 4-reactor)
# and the whole run executes on the wrong model. Must be set before importing them.
os.environ["WWTP_PLANT_CONFIG"] = str(BASE / "plant_config_wwtp_a.yaml")

DATA = BASE / "data" / "wwtp_a_scada.xlsx"
QMEAN_LS = 150.0                      # global mean flow of the synthetic series (L/s)
QMEAN_M3D = QMEAN_LS * 86.4          # -> m3/d, dilution reference

# Days 24-31 sliced from the SCADA record: ~5 days of NORMAL operation
# (days 24-28) leading into the single sustained wet-weather event (days 29-30)
# plus a recovery day. With influent conc held constant the storm drives an
# effluent NH4 + COD excursion that the agent
# diagnoses, proposes a fix for, then brings back into compliance. The pre-storm
# days give the diagnose step a clean baseline. PRESPIN = ~2 days before the
# segment used only to warm-start biomass.
PRESPIN = 192                        # 2 days @ 15-min, biomass spin-up before the segment
RECENT = (2208, 2976)


def clean(raw):
    for c, thr in {"InflowRate": 10.0, "AirFlow_AE1": 1.0, "AirFlow_AE2": 1.0,
                   "AirFlow_AE3": 1.0, "AirFlow_REAR": 1.0}.items():
        bad = raw[c] < thr; raw.loc[bad, c] = np.nan
        raw[c] = raw[c].interpolate(limit_direction="both")
    return raw


def patch_flow_driven_cod(bundle):
    """Patch the bundle's model-module WastewaterSim so influent COD is
    flow-driven (mass-load-conserving dilution). Returns a describe string."""
    from tools.realtime_aeration_tool import _get_model_module
    mod = _get_model_module(bundle)
    if mod is None:
        raise RuntimeError("could not locate generated-model module (build model first)")
    S_idx = list(mod.VAR_NAMES).index("S")
    Sim = mod.WastewaterSim
    if getattr(Sim, "_cod_flow_patched", False):
        return f"already patched (S_idx={S_idx})"
    orig_rhs = Sim.rhs

    def rhs_flow_cod(self, t, y):
        i = max(0, min(int((t - self._t0) / self._dt), self._N))
        frac = (t - self._t0) / self._dt - i
        flow = self._inputs[i][0] + frac * (self._inputs[i + 1][0] - self._inputs[i][0])
        S0 = 250.0
        self._inlet_conc[S_idx] = S0 * min(1.0, QMEAN_M3D / max(flow, 1e-6))
        return orig_rhs(self, t, y)

    Sim.rhs = rhs_flow_cod
    Sim._cod_flow_patched = True
    return f"patched WastewaterSim.rhs (flow-driven COD, S_idx={S_idx}, Qmean={QMEAN_M3D:.0f} m3/d)"


def warm_y0(bundle, plant_cfg, mod, model_params, raw, a0, a):
    """Run a short pre-segment spin-up [a0:a] from default_y0 and return the full
    final state vector — the established-biomass warm start for the segment."""
    from tools.prediction import _adapt_input
    from scipy.integrate import solve_ivp
    pre = build_event_df(raw, a0, a)
    gen = _adapt_input(pre, bundle, plant_cfg)
    sim = mod.WastewaterSim(model_params, gen)
    n = len(gen)
    sol = solve_ivp(sim.rhs, (0.0, float(n - 1)), mod.default_y0(),
                    method="BDF", rtol=1e-3, atol=mod.ATOL_VEC,
                    t_eval=[float(n - 1)])
    return sol.y[:, -1]


def build_event_df(raw, a, b):
    """Model-input columns for one event window (t 0-based, flow in m3/d)."""
    sub = raw.iloc[a:b].reset_index(drop=True)
    return pd.DataFrame({
        "t": np.arange(len(sub), dtype=float),
        "InflowRate_m3d": pd.to_numeric(sub["InflowRate"], errors="coerce").values * 86.4,
        "AirFlow_AE1": pd.to_numeric(sub["AirFlow_AE1"], errors="coerce").values,
        "AirFlow_AE2": pd.to_numeric(sub["AirFlow_AE2"], errors="coerce").values,
        "AirFlow_AE3": pd.to_numeric(sub["AirFlow_AE3"], errors="coerce").values,
        "AirFlow_REAR": pd.to_numeric(sub["AirFlow_REAR"], errors="coerce").values,
        "NH4_DEAR": pd.to_numeric(sub["NH4_DEAR"], errors="coerce").values,   # ref only
    })


def main():
    # 1. activate plant + build model, then patch (flow-driven COD dilution)
    from skill_layer.plant_config_loader import set_active_plant
    from skill_layer.model_registry import get_or_build_model
    plant_cfg = set_active_plant(str(BASE / "plant_config_wwtp_a.yaml"))
    bundle = get_or_build_model(plant_cfg)
    # Influent NH (45) and COD (250) LEFT AT CONSTANT MEANS (patch NOT applied) so
    # the storm-flow peaks drive the effluent NH4 + COD explosion. To restore
    # realistic wet-weather dilution instead, uncomment the patch line below.
    # print("[patch]", patch_flow_driven_cod(bundle))
    print("[conc] influent held constant: NH=45, COD S=250 (mass load rides the flow)")

    from tools.realtime_aeration_tool import _get_model_module
    mod = _get_model_module(bundle)

    # 2. register the standalone storm segment, warm-started with a short
    #    (~PRESPIN-step) biomass spin-up integrated from just before it.
    from data_manager import data_manager
    model_params = bundle.get_params_with_overrides(plant_cfg, extra_overrides={})
    raw = clean(pd.read_excel(DATA)); raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    a, b = RECENT
    a0 = max(0, a - PRESPIN)
    y0 = warm_y0(bundle, plant_cfg, mod, model_params, raw, a0, a)
    df = build_event_df(raw, a, b)
    df.attrs["initial_state"] = list(map(float, y0))
    ref = data_manager.store_dataframe(
        df, "WWTP A days 24-31 segment (5 normal days + day 29-30 storm; effluent NH4/COD excursion)")
    d0, d1 = str(raw["Datetime"].iloc[a])[:10], str(raw["Datetime"].iloc[b - 1])[:10]
    print(f"[data] segment idx{a}-{b} ({len(df)} steps, {len(df)*15/60/24:.1f}d, {d0}->{d1}, "
          f"flow {df['InflowRate_m3d'].min()/86.4:.0f}-{df['InflowRate_m3d'].max()/86.4:.0f} L/s, "
          f"warm-y0 from {a-a0}-step pre-spin idx{a0}-{a}) -> {ref}")

    # 3. drive the LLM agent: DIAGNOSE the recent ammonia excursions, then CONTROL
    import wwtp_multi_agent as agent
    query = (
        f"During this operating period the WWTP A plant hit repeated wet-weather "
        f"flow peaks and its effluent AMMONIA (>5 mgN/L permit) and COD spiked; its "
        f"15-min SCADA for the window is in DataManager ref '{ref}'. "
        f"(1) DIAGNOSE the root cause of the effluent excursion from this data. "
        f"(2) Based on the diagnosis, PROPOSE and APPLY a remediation to bring the "
        f"effluent ammonia back within the 5 mgN/L permit, choosing the approach "
        f"and its parameters yourself. "
        f"(3) Report: the diagnosed root cause, the proposed method and why, "
        f"effluent ammonia and COD before vs after, and whether compliance is "
        f"restored. The plant config is already active; do not reload it."
    )
    init_state = {"query": query, "plan": "", "actions": [], "last_result": None,
                  "report": None, "loops": 0, "decision": "CALL_WORKER",
                  "asked_docs_done": False, "doc_evidence": None}
    print(f"\n{'='*70}\n[AGENT] diagnose + control on recent period  ref {ref}\n{'='*70}")
    final = agent.app.invoke(init_state)
    print("\n==== REPORT ====\n")
    print(final.get("report"))
    for act in final.get("actions", []):
        print(f"  step {act.get('step')}: {act.get('tool')} args={str(act.get('args'))[:160]}")
    from wwtp_multi_agent import save_report_markdown
    try:
        print("\nsaved report ->", save_report_markdown(final.get("report") or ""))
    except Exception as e:
        print("save_report_markdown failed:", e)

    # ---- persist EVERYTHING the agent produced ------------------------------
    # data_manager is in-memory only, so dump every stored DataFrame (df_1 input,
    # baseline + controlled sim results with per-tank NH/DO/airflow, etc.) plus
    # the report and step trace into one timestamped folder.
    import json, time as _time
    stamp = _time.strftime("%Y%m%d-%H%M%S")
    dump_dir = BASE / "outputs" / "diagnose_control" / f"agent_run_{stamp}"
    dump_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for data_id, info in list(data_manager._data_store.items()):
        d = info.get("data")
        if not hasattr(d, "to_csv"):
            continue
        d.to_csv(dump_dir / f"{data_id}.csv", index=True)
        manifest.append({"data_id": data_id, "file": f"{data_id}.csv",
                         "description": info.get("description", ""),
                         "shape": list(getattr(d, "shape", ())),
                         "columns": list(d.columns)[:60]})
    (dump_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (dump_dir / "report.md").write_text(final.get("report") or "")
    (dump_dir / "actions.json").write_text(json.dumps(final.get("actions", []),
                                                       indent=2, default=str))
    (dump_dir / "query.txt").write_text(query)
    print(f"\n[dump] {len(manifest)} dataframes + report + actions -> {dump_dir}")
    for m in manifest:
        print(f"   {m['data_id']:6s} {tuple(m['shape'])}  {m['description'][:64]}")


if __name__ == "__main__":
    main()
