# WWTP multi-agent (LangGraph + mechanistic model)

LLM multi-agent framework for wastewater treatment plants. A LangGraph
planner/worker (`wwtp_multi_agent.py`) drives a tool-calling agent
(`simple_agent.py`) whose tools run a mechanistic ASM-type model generated from
an Excel plant description. Four skills sit on top of the tools:
**diagnose**, **localise** (calibration), **optimise** and **control**.

> **Data and plant notice.** This public version contains **no real plant
> data**. The two example plants are anonymised as **WWTP A** (12-reactor
> layout) and **WWTP B** (4-reactor layout). The files in `data/` are **one-day
> format samples with fake values**, and all tank
> dimensions, recycle flows, influent concentrations, initial states, SCADA
> tags, grab-sample profiles and kinetic / calibrated parameters in the yaml
> and xlsx files are **illustrative values**. They are chosen to be physically
> plausible, but results obtained with them do not
> describe any real facility. To use the framework on a real plant, replace the
> files in `data/`, the `ww_model_config*.xlsx` descriptions and the plant yaml.
>
> **Model source not included.** The model generator and the generated model
> code are replaced by pseudocode (`ww_model_generator_excel.pseudo.md`,
> `wwtp_a_model/` and `wwtp_b_model/`). The skills, tools and run scripts call
> the generator through `skill_layer/model_registry.py`, so they only run when
> `ww_model_generator_excel.py` is placed in this folder.

All paths in this folder are relative. Run every script from this folder
(`code/`) as the working directory.

## Layout

```
config.py                    energy constants, flow-unit helpers, default input file
data_manager.py              in-memory data store shared by the tools
simple_agent.py              LangChain tool-calling agent + paper-qa RAG (ask_doc)
wwtp_multi_agent.py          LangGraph planner / worker / report graph
ww_model_generator_excel.pseudo.md  model generator (pseudocode; source not included)
plant_config.yaml            WWTP B plant (4 reactors, id plant_multi_basin_bnr)
plant_config_wwtp_a.yaml     WWTP A plant (12 reactors, id plant_wwtp_a)
wwtp_a_model/                WWTP A model description (build_config.py -> xlsx) + model pseudocode
wwtp_b_model/                WWTP B model description (ww_model_config_wwtp_b.xlsx) + model pseudocode
skill_layer/                 plant-config loader, model registry/cache, skills
tools/                       load/clean data, prediction, calibration, energy,
                             carbon footprint, N2O source analysis, aeration/SRT control
data/                        one-day format samples (fake values) + column description
docs/                        RAG reference books (not included, see docs/README.md)
```

Generated at runtime (git-ignored): `skill_layer/_model_cache/` (compiled
models, keyed by xlsx hash), `docs_cache/`, `outputs/`, `output_data/`,
`*_scada_shaped.xlsx`, `wwtp_a_model/calibrated_overrides.json`.

## Data

`data/` holds one file per plant with one day of **fake values** (96 rows,
15-min cadence, flows in L/s); column meanings and units are listed in
`data/README.md`. Replace them with real SCADA exports in the same layout.

| File | Plant | Used by |
|---|---|---|
| `data/wwtp_a_scada.xlsx` | WWTP A | `run_agent_localise_wwtp_a.py`, `run_agent_diagnose_control_wwtp_a.py` |
| `data/wwtp_b_scada.xlsx` | WWTP B | `run_agent_localise_wwtp_b.py`, `run_agent_optimise_wwtp_b.py`, `config.py` default |

## Setup

```bash
conda create -n wwtp python=3.12
conda activate wwtp
pip install -r requirements.txt
```

Credentials are read from environment variables (a local, uncommitted `.env`
file is also picked up via python-dotenv):

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | yes (agent runs) | LLM + paper-qa embeddings |
| `WWTP_DOCS_DIR` | no | RAG corpus folder (default `./docs`) |
| `WWTP_DOCS_CACHE` | no | paper-qa index cache (default `./docs_cache`) |
| `WWTP_PLANT_CONFIG` | no | active plant yaml (default `plant_config.yaml`) |
| `WWTP_INPUT_DATA` | no | default SCADA file (default `data/wwtp_b_scada.xlsx`) |
| `WWTP_B_OPTIMISE_OUT` | no | output root for `run_agent_optimise_wwtp_b.py` |

## Running

Full agent (needs `OPENAI_API_KEY`):

```bash
python run_agent_localise_wwtp_b.py     # WWTP B: diagnose -> localise + calibrate (persist)
python run_agent_optimise_wwtp_b.py     # WWTP B: energy / N2O optimisation scan
python run_agent_localise_wwtp_a.py     # WWTP A: staged DO -> Nitrogen -> N2O calibration
python run_agent_diagnose_control_wwtp_a.py
                                         # WWTP A: diagnose a wet-weather NH4/COD excursion in a
                                         # days 24-31 segment, then propose + apply aeration control;
                                         # all DataFrames + report -> outputs/diagnose_control/agent_run_<ts>/
python wwtp_multi_agent.py               # edit the "query" in __main__ for a custom task
```

Regenerate a model by hand (requires the generator source):

```bash
python ww_model_generator_excel.py wwtp_b_model/ww_model_config_wwtp_b.xlsx wastewater_model_wwtp_b.py
```

Calibration with `persist=True` writes tuned kinetics to
`kinetic_overrides` in the active plant yaml.
