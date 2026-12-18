# wwtp_multi_agent.py
# Fixed version with proper tool execution

from __future__ import annotations
from typing import TypedDict, List, Dict, Any, Optional, Literal
import json
import json5
import regex
import re
import os
import asyncio
import ast
from datetime import datetime
from pathlib import Path

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Import your Worker
from simple_agent import SimpleWastewaterAgent

from dotenv import load_dotenv
load_dotenv()


# =========================
# 2) Shared State
# =========================
class WWTPState(TypedDict):
    query: str
    plan: str
    actions: List[Dict[str, Any]]        # [{step, tool, args, result}]
    last_result: Optional[Dict[str, Any]]
    decision: Literal["CALL_WORKER", "FINALIZE"]
    loops: int
    report: Optional[str]
    asked_docs_done: bool                # Whether ask_doc is completed
    doc_evidence: Optional[str]          # ask_doc summary (for Analysis reference)

# =========================
# 3) Initialize: Worker + LLM (lazy - built on first use, not at import)
# =========================
_worker: Optional[SimpleWastewaterAgent] = None
_llm: Optional[ChatOpenAI] = None

WORKER_MODEL_NAME = "gpt-5.5"
PLANNER_MODEL_NAME = "gpt-5.5"


def get_worker() -> SimpleWastewaterAgent:
    global _worker
    if _worker is None:
        _worker = SimpleWastewaterAgent(model_name=WORKER_MODEL_NAME)
    return _worker


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        # gpt-5.x models only accept the default temperature (1); temperature=0
        # raises UnsupportedParamsError. Use 1 for those, 0 otherwise.
        _temp = 1 if PLANNER_MODEL_NAME.startswith("gpt-5") else 0
        _llm = ChatOpenAI(model=PLANNER_MODEL_NAME, temperature=_temp)
    return _llm

# =========================
# 4) Analysis/Planner Node (Fixed)
# =========================
analysis_system = """You are the Planning/Analysis Agent for a wastewater treatment plant operations LLM.
Your job: read the user query, decide the next atomic action(s) to execute, and
emit exactly ONE JSON decision per turn.

=========================================================================
ROUTING — 4 priorities, apply in order
=========================================================================

PRIORITY 1 — INTENT MAPS TO A SKILL → call the skill.
The skill's detailed prompt section (args, examples, self-imposed constraints)
is appended below by the skill_injector at runtime; consult those sections for
how to call each skill.

  control   Apply ONE control intervention (continuous knobs +/or aeration mode
            + per-tank setpoints), simulate, return delta + permit guardrail +
            constrained corrective recommendations.
  optimise  Multi-config search across aeration / RAS / SRT dimensions with
            judgment-based assessment + greedy + Pareto front. For "best X".
  diagnose  Detect SCADA anomalies, rank root causes, recommend a constrained
            next-step action. For "what's wrong".
  localise  Stand up + assess + (optionally) calibrate a model against
            historical SCADA. Entry point when onboarding a new plant.

PRIORITY 2 — USER EXPLICITLY ASKS FOR AN ATOMIC OP → call the tool directly.
Cheaper than a skill when no delta / recommendation / search is needed.

  prediction                       atomic forward simulation (no delta, no LLM)
  realtime_aeration_control        atomic aeration-mode simulation (no narration)
  set_srt_control / set_ras_control  PERSISTENT operating parameter override
                                      (commits to live operation, NOT what-if)
  calibrate_kinetics               atomic kinetic family calibration via
                                      differential_evolution
  calculate_energy_consumption     post-sim energy analysis on a results_ref
  calculate_carbon_footprint       post-sim GHG analysis on a results_ref
  analyze_n2o_sources              post-sim N2O pathway analysis on a results_ref
  load_data / anomaly_clean        data ingestion + cleaning
  ask_doc                          domain literature retrieval
  load_plant_config / get_active_config   plant context management

PRIORITY 3 — SKILL NEEDS A LOW-LEVEL CAPABILITY.
That is handled INSIDE the skill; do not plan those internal steps.

PRIORITY 4 — NO SKILL FITS AND THE TASK NEEDS MULTI-TOOL COMPOSITION.
Fall back to a tool plan (chain atomic tools yourself).

=========================================================================
INTENT → SKILL / TOOL ROUTING TABLE
=========================================================================

User intent pattern                                          → Route to
"what if X happens" / "predict the effect of Y"              → control skill
"what is the BEST X" / "minimise energy / GHG"               → optimise skill
"why is X bad" / "diagnose this anomaly" / "what's wrong"    → diagnose skill
"calibrate / new plant / sim doesn't match reality"          → localise skill
"show raw effluent under X" (no delta needed)                → prediction tool
"raw sim with aeration mode X" (no narration)                → realtime_aeration_control tool
"permanently change SRT/RAS in live operation"               → set_srt_control / set_ras_control tool
"compute energy / carbon / N2O on this sim result"           → calculate_* / analyze_n2o_sources tool

Choose ONE route per batch. Do not mix skill and tool actions in next_actions.

=========================================================================
DATA REFERENCE RULES
=========================================================================

Tools and skills return refs to DataFrames in data_manager. Two ref types:
  input_data_ref — what went IN (cleaned SCADA / scenario input)
  results_ref    — what came OUT (simulation output)

Usage:
  • simulation tools / control / localise          need input_data_ref
  • analysis tools (calculate_* / analyze_n2o_sources) need results_ref

Example chain (read each "→" as "the previous step's result contains"):
  load_data                                             → {{"input_data_ref": "df_1"}}
  anomaly_clean({{"data_ref": "df_1"}})                  → {{"input_data_ref": "df_2"}}
  prediction({{"input_data": {{"data_ref": "df_2"}}}})    → {{"input_data_ref": "df_2",
                                                           "results_ref":    "df_3"}}
  calculate_energy_consumption({{"data_ref": "df_3"}})  ← results_ref (output side)
  control({{"baseline_data_ref": "df_2", ...}})          ← input_data_ref (input side)

Common mistakes to avoid (each one silently breaks a downstream call):

  ✗ Passing a simulation's results_ref into ANOTHER simulation as input.
       prediction → {{"results_ref": "df_3"}}
       control({{"baseline_data_ref": "df_3"}})   WRONG — df_3 is output
       control({{"baseline_data_ref": "df_2"}})   correct (df_2 is input)

  ✗ Passing the input ref to analysis tools.
       calculate_energy_consumption({{"data_ref": "df_2"}})   WRONG — df_2 is input
       calculate_energy_consumption({{"data_ref": "df_3"}})   correct

  ✗ Placeholder values like "df_X", "<from_previous>", "<use prior ref>", "".
       Always copy the EXACT string from the prior tool/skill result.

  ✗ Looking up old key names ("data_ref" at top level, "detailed_results_ref",
       "cleaned_data_ref"). The schema split into input_data_ref + results_ref;
       legacy keys no longer appear.

=========================================================================
WORKFLOW NOTES
=========================================================================

• Domain literature (ask_doc) is handled AUTOMATICALLY by the orchestrator —
  but NOT first. It fires AFTER your first diagnostic skill (e.g. diagnose)
  returns, querying the docs with the concrete findings (root cause / symptoms),
  which retrieves far more useful guidance than the raw user query would. So:
  route to the diagnosing skill FIRST; do not plan ask_doc yourself.

• Onboarding a NEW plant (high-frequency workflow) — run these as SEPARATE,
  sequential steps; do NOT pass a file path straight to localise (it needs a
  loaded data ref, not a path):
       load_plant_config({{"config_path": "<plant_yaml>"}})
    → load_data({{"path": "<absolute SCADA file path>",
                 "simulation_duration": <days to keep, e.g. 12>}})
         # MUST pass the real file `path`; without it load_data returns MOCK data
         # that has no measured columns and calibration will fail.
    → anomaly_clean({{"data_ref": "<input_data_ref from load_data>"}})
    → localise({{"historical_data_ref": "<cleaned ref from anomaly_clean>",
                "simulation_duration": <same days>,
                "calibrate": true, "persist_calibrated": true}})
    → plant is now ready for control / optimise / diagnose.

• simulation_duration: ≥ 40 days for any analysis call. Shorter windows show
  transient state, not steady state (~24–36 d needed for 2–3 SRT cycles).
  Skills enforce this internally; for direct tool calls you must set it.

• Setting an operating parameter (set_srt_control / set_ras_control) only
  changes the override queue — it does NOT show you the effect. Follow with a
  simulation (or use the control skill, which combines the two).

• A skill/tool already run SUCCESSFULLY with the SAME args has completed — its
  outcome (SUCCESS + summary + recommended_actions) is in RECENT EXECUTION
  RESULTS. Data refs are immutable, so re-issuing the identical call returns the
  identical result; don't re-run it just to "confirm". This is NOT a signal to
  stop early: keep executing the DISTINCT next steps the request needs — a
  DIFFERENT skill, or the same skill with DIFFERENT args / a different data_ref,
  are NOT repeats and SHOULD proceed (e.g. after diagnose recommends
  tune_aeration, run control to actually simulate the fix). FINALIZE only once
  the requested steps are genuinely done — not before.

=========================================================================
OUTPUT JSON FORMAT
=========================================================================

Emit exactly ONE JSON decision per turn:

  Skill route:
    {{"decision":"CALL_WORKER","route":"skill","plan":"...",
      "next_actions":[{{"skill":"<name>","args":{{...}}}}]}}

  Tool route:
    {{"decision":"CALL_WORKER","route":"tool","plan":"...",
      "next_actions":[{{"tool":"<name>","args":{{...}}}}]}}

  Finalize:
    {{"decision":"FINALIZE","plan":"...", "reason":"..."}}

Choose ONE route per batch. Do not mix skill and tool actions in the same
next_actions list.
"""

analysis_prompt = ChatPromptTemplate.from_messages([
    ("system", analysis_system),
    MessagesPlaceholder("history"),
    ("human",
     "User question: {query}\n"
     "\n"
     "Reference literature points: {doc_evidence}\n"
     "\n"
     "=== RECENT EXECUTION RESULTS ===\n"
     "{latest_results}\n"
     "\n"
     "=== LATEST DATA REFERENCE ===\n"
     "{data_ref_hint}\n"
     "\n"
     "All executed actions: {actions}\n"
     "\n"
     "Output exactly ONE JSON decision per the system prompt's format.")
])

# Tools that return data references use one of these keys at the top level
# (or sometimes nested under 'results'). Lookup order matters and depends on
# which SIDE the *consuming* tool needs (see DATA REFERENCE RULES above):
# • analysis tools (calculate_* / analyze_n2o_sources) consume the OUTPUT
# side -> prefer results_ref.
# • simulation tools (prediction / realtime_aeration_control) consume the
# INPUT side -> prefer input_data_ref, or we'd feed one sim's output into
# the next sim as input (the documented anti-pattern).
_REF_KEYS_OUTPUT_FIRST = ('results_ref', 'data_ref', 'input_data_ref')
_REF_KEYS_INPUT_FIRST = ('input_data_ref', 'data_ref', 'results_ref')

# Tools whose auto-resolved data_ref must come from the INPUT side. Anything
# not listed defaults to output-first (correct for analysis + display/hints).
_INPUT_SIDE_TOOLS = frozenset({
    'prediction',
    'realtime_aeration_control',
})


def _extract_any_data_ref(result: Dict[str, Any], prefer: str = 'output') -> Optional[str]:
    """Best-effort lookup of a df_N reference produced by any tool.

    Handles the schema split introduced when the toolset moved to
    data_manager:
      - load_data / anomaly_clean         → input_data_ref
      - prediction / realtime_aeration    → input_data_ref + results_ref
      - some older shapes nested data_ref under 'results'.

    ``prefer`` selects the lookup order: 'output' (default) ranks results_ref
    first; 'input' ranks input_data_ref first so simulation/control tools get
    the scenario input, not a prior sim's output.
    """
    if not isinstance(result, dict):
        return None
    keys = _REF_KEYS_INPUT_FIRST if prefer == 'input' else _REF_KEYS_OUTPUT_FIRST
    for key in keys:
        v = result.get(key)
        if v and v not in ('', 'None', None):
            return v
    nested = result.get('results')
    if isinstance(nested, dict):
        for key in keys:
            v = nested.get(key)
            if v and v not in ('', 'None', None):
                return v
    return None


def extract_json(text: str):
    """
    Safely extract JSON from text as much as possible.
    - First, try to extract JSON inside markdown code blocks.
    - Then, try recursive matching of {...}.
    - Finally, perform a loose cleanup and parse with json5.
    """

    # Prefer matching markdown format ```json ... ```
    md_match = regex.findall(r"```json\s*(\{(?:[^{}]|(?R))*\})\s*```", text, regex.DOTALL)
    if md_match:
        for m in md_match:
            try:
                return json5.loads(m)
            except Exception:
                continue

    # Try recursive matching of all {...} blocks
    matches = regex.findall(r"\{(?:[^{}]|(?R))*\}", text, regex.DOTALL)
    for m in matches:
        try:
            return json5.loads(m)
        except Exception:
            continue

    # Loose fallback: simple replacement of common formatting issues
    cleaned = (
        text.replace("True", "true")
            .replace("False", "false")
            .replace("None", "null")
    )
    try:
        return json5.loads(cleaned)
    except Exception:
        return None


def _result_succeeded(result: Dict[str, Any]) -> Optional[bool]:
    """Tri-state success read that understands BOTH return-shape conventions:
      • tools:  status='success'/'error'  OR  simulation_successful=True/False
      • skills: tool_success=True/False  (SkillResult has no status field)
    Returns True/False when known, else None (no signal)."""
    if not isinstance(result, dict):
        return None
    if result.get("tool_success") is True or result.get("status") == "success" \
            or result.get("simulation_successful") is True:
        return True
    if result.get("tool_success") is False or result.get("status") == "error" \
            or result.get("simulation_successful") is False:
        return False
    return None


def _summarize_action_result(tool_name: str, result: Any) -> str:
    """One-line, Planner-facing summary of an executed action.

    Critical fix: skills return a SkillResult (asdict → summary / findings /
    recommendations / tool_success) with NO status / data_ref / simulation_successful,
    so the old summary printed 'status=unknown' for every skill — the Planner never
    saw a completion signal and re-issued the same skill until the loop cap. We now
    surface tool_success, the skill's summary, and its recommended actions.
    """
    if not isinstance(result, dict):
        return f"- {tool_name}: {str(result)[:120]}"

    ok = _result_succeeded(result)
    state_word = "SUCCESS" if ok is True else ("FAILED" if ok is False else "done")
    line = f"- {tool_name}: {state_word}"

    if ok is False:
        err = result.get("error") or result.get("message") or ""
        if err:
            line += f" ({str(err)[:100]})"

    ref = _extract_any_data_ref(result)
    if ref:
        line += f", data_ref='{ref}'"

    summ = result.get("summary")
    if summ:
        line += f" — {str(summ)[:220]}"

    recs = result.get("recommendations")
    if isinstance(recs, list) and recs:
        acts = [str(r.get("action", "")) for r in recs[:5] if isinstance(r, dict)]
        acts = [a for a in acts if a]
        if acts:
            line += f"  recommended_actions={acts}"

    return line


def _action_identity(action: Dict[str, Any]) -> str:
    """Canonical name for an action whether it's a skill or a tool.
    Skill actions are stored post-execution as tool='skill::<name>', so a
    proposed {'skill':'diagnose'} must map to the same name to be comparable."""
    if action.get("skill"):
        return f"skill::{action['skill']}"
    return action.get("tool", "")


def _action_signature(action: Dict[str, Any]) -> str:
    """(name + sorted args) signature used to detect exact repeats."""
    try:
        argstr = json.dumps(action.get("args", {}) or {}, sort_keys=True, default=str)
    except Exception:
        argstr = str(action.get("args", {}))
    return f"{_action_identity(action)}|{argstr}"


def _first_skill_result(state: WWTPState) -> Optional[Dict[str, Any]]:
    """Most recent skill (skill::*) result that actually produced diagnostic
    content. A skill can return tool_success=True yet be an empty guard message
    (e.g. diagnose called without a usable data_ref) — that must NOT trigger the
    post-diagnose ask_doc, or the literature gets queried with a non-diagnosis."""
    for a in reversed(state.get("actions", [])):
        if str(a.get("tool", "")).startswith("skill::"):
            res = a.get("result", {})
            if (isinstance(res, dict) and _result_succeeded(res) is True
                    and (res.get("findings") or res.get("recommendations"))):
                return res
    return None


def _build_doc_question(orig_query: str, skill_result: Dict[str, Any]) -> str:
    """Turn a diagnostic skill's concrete findings into a TARGETED literature
    query. Querying the docs with the raw, vague operator question yields little;
    querying with the diagnosed causal chain + findings retrieves real guidance."""
    ev = skill_result.get("evidence", {}) or {}
    chain = ev.get("root_cause_chain")
    summary = skill_result.get("summary", "")
    findings = skill_result.get("findings", []) or []
    parts: List[str] = []
    if chain:
        parts.append(f"Diagnosed causal chain: {chain}")
    elif summary:
        parts.append(f"Diagnosis: {summary}")
    if findings:
        parts.append("Key findings: " + "; ".join(str(f) for f in findings[:4]))
    context = " ".join(parts) or orig_query
    return (
        "In municipal wastewater (activated-sludge BNR) treatment, given this diagnosis — "
        f"{context} — what are the established operating responses and best practices to "
        "correct it and prevent recurrence (aerobic DO / aeration control, SRT, RAS, "
        "feed-forward on load)? Explain the mechanisms and cite typical setpoint ranges."
    )


def analysis_node(state: WWTPState) -> WWTPState:
    # Domain literature is queried AFTER the first diagnostic skill returns, using
    # its concrete findings (diagnose-first, then docs). Querying the raw, vague
    # operator query first retrieved almost nothing ("insufficient information").
    if not state.get("asked_docs_done", False):
        diag_result = _first_skill_result(state)
        if diag_result is not None:
            doc_q = _build_doc_question(state["query"], diag_result)
            state["plan"] = "Diagnosis in hand — query the literature with the concrete findings."
            state["decision"] = "CALL_WORKER"
            state["last_result"] = {
                "next_actions": [{"tool": "ask_doc", "args": {"question": doc_q}}],
                "analysis_raw": "post-diagnose ask_doc (findings-derived query)"
            }
            state["loops"] = state.get("loops", 0) + 1
            return state
        # else: no skill has produced findings yet → fall through and let the
        # Planner route to the diagnosing skill FIRST.


    # Skill Layer: dynamically inject plant context
    try:
        from skill_layer.skill_injector import build_skill_context
        skill_context = build_skill_context()
    except Exception:
        skill_context = ""

    # Create empty history for MessagesPlaceholder
    history = []

    # ===== [NEW] NEW: Extract latest execution results for LLM =====
    latest_results_summary = "No previous executions yet."
    all_actions = state.get("actions", [])
    
    if all_actions:
        # Get the most recent executed actions
        recent_actions = all_actions[-min(3, len(all_actions)):]  # Last 3 actions
        
        results_lines = []
        for action in recent_actions:
            tool_name = action.get("tool", "unknown")
            result = action.get("result", {})
            results_lines.append(_summarize_action_result(tool_name, result))

        latest_results_summary = "\n".join(results_lines)

    # Find most recent data_ref usable by analysis tools
    latest_data_ref = None
    for action in reversed(all_actions):
        ref = _extract_any_data_ref(action.get("result", {}))
        if ref:
            latest_data_ref = ref
            break
    
    data_ref_hint = f"Latest available data_ref: '{latest_data_ref}'" if latest_data_ref else "No data_ref available yet"
    
    # ===== Modified prompt call (uses dynamic prompt with skill context) =====
    # Rebuild the prompt with a dynamic system message (including skill context)
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder as _MP
    # Escape any literal { } in the injected skill context - it contains
    # JSON example snippets like {"setpoint": 2.0} which LangChain's
    # f-string-style formatter would otherwise treat as template variables.
    _safe_skill_context = (skill_context or "").replace("{", "{{").replace("}", "}}")
    _effective_system = analysis_system + ("\n\n" + _safe_skill_context if _safe_skill_context else "")
    _dynamic_prompt = ChatPromptTemplate.from_messages([
        ("system", _effective_system),
        _MP("history"),
        ("human",
         "User question: {query}\n\n"
         "Reference literature points: {doc_evidence}\n\n"
         "=== RECENT EXECUTION RESULTS ===\n{latest_results}\n\n"
         "=== LATEST DATA REFERENCE ===\n{data_ref_hint}\n\n"
         "All executed actions: {actions}\n\n"
         "Output exactly ONE JSON decision per the system prompt's format.")
    ])
    # Diagnose-first gate: until a diagnostic skill has run, ask_doc is disabled
    # and the Planner MUST route to a skill. High-salience note in the human turn
    # (the system-prompt note alone wasn't enough — the Planner still picked
    # ask_doc first).
    _pre_skill = (not state.get("asked_docs_done", False)) and _first_skill_result(state) is None
    _gate_note = (
        "IMPORTANT: No skill has run yet, and ask_doc is DISABLED until one has. "
        "Your next_actions MUST route to the SKILL matching the user's intent — diagnose "
        "for 'what's wrong / root cause', optimise for 'minimise energy/GHG / best config', "
        "control for a what-if or corrective change, localise for onboarding a new plant. "
        "Do NOT propose ask_doc — the orchestrator queries the literature automatically "
        "AFTER the first skill returns, using its concrete findings.\n\n"
    ) if _pre_skill else ""

    msg = _dynamic_prompt.format_messages(
        history=history,
        query=_gate_note + state["query"],
        doc_evidence=state.get("doc_evidence") or "None",
        latest_results=latest_results_summary,  # [NEW] NEW
        data_ref_hint=data_ref_hint,  # [NEW] NEW
        actions=str(state.get("actions", [])) or "[]",
    )

    out = get_llm().invoke(msg).content

    j = extract_json(out)
    if j is None:
        j = {"decision": "FINALIZE", "plan": "JSON parsing failed", "next_actions": []}

    # Enhanced ID auto-linking logic
    cleaned_actions = []
    for action in j.get("next_actions", []):
        args = action.get("args", {})
        
        # Define the tools that require data_ref
        data_dependent_tools = [
            "analyze_n2o_sources", 
            "calculate_carbon_footprint", 
            "calculate_energy_consumption"
        ]
        
        if action.get("tool") in data_dependent_tools:
            # If the planner didn't supply input_data or it's blank
            if "input_data" not in args or not args["input_data"] or not args["input_data"].get("data_ref"):
                all_actions_so_far = state.get("actions", [])
                found_ref = None
                for prev_act in reversed(all_actions_so_far):
                    found_ref = _extract_any_data_ref(prev_act.get("result", {}))
                    if found_ref:
                        break

                if found_ref:
                    action["args"]["input_data"] = {"data_ref": found_ref}
                    print(f"[LINK] auto-bind: tool {action['tool']} -> data_ref {found_ref}")

        cleaned_actions.append(action)

    # Diagnose-first guard: the Planner sometimes plans ask_doc as its very first
    # action. Querying the docs before any diagnosis uses only the vague user
    # query and retrieves almost nothing. Suppress a premature ask_doc until at
    # least one diagnostic skill has run — the orchestrator then auto-queries the
    # docs with the concrete findings (see analysis_node bootstrap).
    if not state.get("asked_docs_done", False) and _first_skill_result(state) is None:
        kept_na = [a for a in cleaned_actions if a.get("tool") != "ask_doc"]
        if len(kept_na) < len(cleaned_actions):
            print("[GUARD] suppressed premature ask_doc — routing to a diagnostic skill first")
        cleaned_actions = kept_na

    # Repeat guard
    # Drop any proposed action that EXACTLY repeats (same name + same args) an
    # action that already executed successfully. This is the deterministic
    # backstop for the loop where the Planner re-issued an identical skill
    # because it could not tell the prior call had completed. Distinct args
    # (e.g. a different DO setpoint) are NOT repeats and pass through.
    decision = j.get("decision", "FINALIZE")
    if cleaned_actions:
        done_sigs = {
            _action_signature(a)
            for a in state.get("actions", [])
            if _result_succeeded(a.get("result", {})) is True
        }
        kept, dropped = [], []
        for action in cleaned_actions:
            if _action_signature(action) in done_sigs:
                dropped.append(_action_identity(action))
            else:
                kept.append(action)
        if dropped:
            print(f"[GUARD] dropping already-completed repeat action(s): {dropped}")
        if not kept:
            # Planner only proposed repeats -> nothing new to do -> finalize so the
            # graph routes to the reporter instead of spinning to the loop cap.
            decision = "FINALIZE"
            j["plan"] = ((j.get("plan", "") or "")
                         + " | guard: all proposed actions already completed; finalizing.").strip()
            print("[GUARD] all proposed actions were repeats — forcing FINALIZE.")
        cleaned_actions = kept

    state["plan"] = j.get("plan", "")
    state["decision"] = decision
    state["last_result"] = {
        "next_actions": cleaned_actions,
        "analysis_raw": out
    }
    state["loops"] = state.get("loops", 0) + 1
    return state


# =========================
# 5) FIXED Worker Node
# =========================
def worker_node(state: WWTPState) -> WWTPState:
    print(f"[TOOL] Worker node executing with {len(state.get('last_result', {}).get('next_actions', []))} actions...")
    
    next_actions = (state.get("last_result") or {}).get("next_actions", [])
    tool_map = {t.name: t for t in get_worker().tools}
    executed: List[Dict[str, Any]] = []

    # ===== NEW: Helper function to resolve placeholders =====
        # Check if this tool needs a data_ref
    def resolve_data_ref_placeholder(args: Dict[str, Any], all_executed: List[Dict[str, Any]],
                                     tool_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Intelligently resolve data_ref placeholders by looking at:
        1. Already executed actions in this batch (executed list)
        2. Previously executed actions in state (state['actions'])

        Resolution respects the consuming tool's side: simulation tools
        (_INPUT_SIDE_TOOLS) get the prior step's input_data_ref, not its
        results_ref, so a sim's output is never fed into the next sim as input.
        """
        if not isinstance(args, dict):
            return args

        prefer = 'input' if tool_name in _INPUT_SIDE_TOOLS else 'output'
        
        # Check if this tool needs a data_ref
        if 'input_data' in args and isinstance(args['input_data'], dict):
            data_ref = args['input_data'].get('data_ref', '')
            
            # Detect placeholder patterns (case-insensitive)
            data_ref_str = str(data_ref).upper()  # Convert to uppercase for case-insensitive matching
            
            placeholder_patterns = [
                'USE EXACT',
                'PLACEHOLDER',
                'FROM THE PREVIOUS',
                'FROM THE BASELINE',
                'FROM THE STEP',
                '<REF_',
                'DF_X',
                '<USE',              # Matches '<use data_ref...'
                'USE DATA_REF',      # Matches any 'use data_ref' variation
                'DATA_REF FROM',     # Matches 'data_ref from...'
                'RESULT>',           # Ends with 'result>'
            ]
            
            # Check if it looks like a placeholder
            is_placeholder = any(pattern in data_ref_str for pattern in placeholder_patterns)
            
            # Also check for angle brackets (often used in placeholders)
            if '<' in str(data_ref) and '>' in str(data_ref):
                is_placeholder = True
            
            # Check if empty or None
            is_empty = not data_ref or data_ref in ['', 'None', None]
            
            if is_placeholder or is_empty:
                print(f"    [SCAN] Detected placeholder/missing data_ref: {data_ref}")

                # Strategy 1: current batch
                found_ref = None
                for exec_record in reversed(all_executed):
                    ref = _extract_any_data_ref(exec_record.get('result', {}), prefer=prefer)
                    if ref:
                        found_ref = ref
                        print(f"    [OK] Found data_ref in current batch: {found_ref}")
                        break

                # Strategy 2: previous state actions
                if not found_ref:
                    for prev_action in reversed(state.get('actions', [])):
                        ref = _extract_any_data_ref(prev_action.get('result', {}), prefer=prefer)
                        if ref:
                            found_ref = ref
                            print(f"    [OK] Found data_ref in previous actions: {found_ref}")
                            break
                
                # Replace placeholder with found reference
                if found_ref:
                    args = args.copy()  # Don't modify original
                    args['input_data'] = args['input_data'].copy()
                    args['input_data']['data_ref'] = found_ref
                    print(f"    [REPLACE] Replaced placeholder with: {found_ref}")
                else:
                    print(f"    [WARN]  Could not find valid data_ref to replace placeholder")
        
        return args
    # ===== END NEW =====

    for i, action in enumerate(next_actions):
        tool_name = action.get("tool")
        args = action.get("args", {})
        
        # ===== NEW: Resolve placeholders before execution =====
        args = resolve_data_ref_placeholder(args, executed, tool_name=tool_name)
        # ===== END NEW =====
        
        print(f"  Executing tool {i+1}/{len(next_actions)}: {tool_name} with args {args}")
        
        if tool_name in tool_map:
            try:
                tool_obj = tool_map[tool_name]
                
                # Check if it's an async tool
                if hasattr(tool_obj, 'coroutine') and tool_obj.coroutine:
                    # Run async tool
                    try:
                        loop = asyncio.get_event_loop()
                        if loop.is_running():
                            # We're in an async context, but need to handle this differently
                            import nest_asyncio
                            nest_asyncio.apply()
                            res = loop.run_until_complete(tool_obj.ainvoke(args))
                        else:
                            res = asyncio.run(tool_obj.ainvoke(args))
                    except Exception as async_error:
                        print(f"    Async execution failed, trying sync: {async_error}")
                        res = tool_obj.invoke(args)
                else:
                    # Run sync tool
                    res = tool_obj.invoke(args)
                    
                # Handle ask_doc results specially
                if tool_name == "ask_doc" and not state.get("asked_docs_done", False):
                    state["doc_evidence"] = str(res)[:500] + "..." if len(str(res)) > 500 else str(res)
                    state["asked_docs_done"] = True
                    
                # Add success indicator (handles two return-shape conventions:
                # most tools use status='success'/'error'; prediction uses
                # simulation_successful=True/False)
                if isinstance(res, dict):
                    status = res.get('status')
                    sim_ok = res.get('simulation_successful')
                    if status == 'error' or sim_ok is False:
                        res['tool_success'] = False
                    elif status == 'success' or sim_ok is True:
                        res['tool_success'] = True
                    else:
                        res['tool_success'] = True  # no status field - assume OK
                else:
                    res = {'result': res, 'tool_success': True}
                    
                print(f"    [OK] Tool {tool_name} executed successfully")
                    
            except Exception as e:
                print(f"    [FAIL] Tool {tool_name} failed: {str(e)}")
                res = {
                    "error": str(e),
                    "tool_success": False,
                    "tool_name": tool_name,
                    "args_used": args
                }
        else:
            print(f"    [FAIL] Unknown tool: {tool_name}")
            res = {
                "error": f"unknown tool {tool_name}",
                "tool_success": False,
                "available_tools": list(tool_map.keys())
            }

        # Record execution
        executed.append({
            'step': len(state.get('actions', [])) + i + 1,
            'tool': tool_name,
            'args': args,
            'result': res
        })

    # Update state with executed actions
    if 'actions' not in state:
        state['actions'] = []
    state['actions'].extend(executed)
    
    # Update last result for next analysis
    state['last_result'] = {
        'executed_actions': executed,
        'total_actions': len(executed),
        'successful_actions': sum(1 for a in executed if a['result'].get('tool_success', False))
    }
    
    print(f"[TOOL] Worker completed: {len(executed)} actions executed")
    return state


# =========================
# 5b) Skill Executor Node (priority-1 route)
# =========================
def skill_executor_node(state: WWTPState) -> WWTPState:
    """
    Execute skill-route actions. Each action: {"skill": "<name>", "args": {...}}.
    Skills internally orchestrate tools — we do not unpack their work here.
    """
    from dataclasses import asdict
    from skill_layer.plant_config_loader import get_active_plant_config, set_active_plant
    from skill_layer.model_registry import get_or_build_model
    from skill_layer.registry import build_skill

    next_actions = (state.get("last_result") or {}).get("next_actions", [])
    print(f"[SKILL] Skill executor: {len(next_actions)} skill action(s)")

    plant_cfg = get_active_plant_config()
    if plant_cfg is None:
        # A skill may run BEFORE any tool (e.g. diagnose-first ordering), so the
        # worker's _activate_skill_layer may not have run yet and no plant is
        # active → skills would see plant_config=None (no permit_limits, no
        # diagnose knowledge → "No anomalies"). Activate the project plant here.
        try:
            plant_cfg = set_active_plant(os.environ.get(
                "WWTP_PLANT_CONFIG", str(Path(__file__).parent / "plant_config.yaml")))
            print(f"[SKILL] Activated plant config: {plant_cfg.plant_id}")
        except Exception as e:
            print(f"[SKILL] Could not activate plant config ({e}); skill will see plant_config=None")
    bundle    = None
    if plant_cfg is not None:
        try:
            bundle = get_or_build_model(plant_cfg)
        except Exception as e:
            print(f"[SKILL] Could not load model bundle ({e}); skill will see bundle=None")

    llm      = get_llm()
    executed: List[Dict[str, Any]] = []

    for i, action in enumerate(next_actions):
        skill_name = action.get("skill")
        args       = action.get("args", {}) or {}
        if not skill_name:
            print(f"  [SKIP] action {i+1} missing 'skill' name")
            continue

        print(f"  Running skill {i+1}/{len(next_actions)}: {skill_name}  args={args}")
        # Build the skill FIRST and in its own try: build_skill raises KeyError for
        # a genuinely unknown skill, but a KeyError raised INSIDE skill.run() must
        # surface as a real error — not be mislabelled 'unknown skill' (that bug
        # made an internal KeyError('aeration') read as "unknown skill 'optimise'").
        skill = None
        try:
            skill = build_skill(skill_name, plant_cfg, bundle, llm)
        except KeyError as e:
            print(f"    [FAIL] unknown skill '{skill_name}': {e}")
            res_dict = {"error": f"unknown skill {skill_name}: {e}", "tool_success": False}

        if skill is not None:
            try:
                result = skill.run(**args)
                res_dict = asdict(result)
                res_dict["tool_success"] = True
                print(f"    [OK] {skill_name}: {result.summary}")
            except Exception as e:
                print(f"    [FAIL] skill '{skill_name}' raised: {e}")
                res_dict = {"error": str(e), "tool_success": False,
                            "skill_name": skill_name, "args_used": args}

        executed.append({
            "step":   len(state.get("actions", [])) + i + 1,
            "tool":   f"skill::{skill_name}",
            "args":   args,
            "result": res_dict,
        })

    if "actions" not in state:
        state["actions"] = []
    state["actions"].extend(executed)
    state["last_result"] = {
        "executed_actions":    executed,
        "total_actions":       len(executed),
        "successful_actions":  sum(1 for a in executed if a["result"].get("tool_success")),
    }
    print(f"[SKILL] Completed: {len(executed)} skill(s)")
    return state


# =========================
# 6) Reporter Node (Generate Report, with history)
# =========================
reporter_system = """You are a senior wastewater treatment engineer. 
Write a **comprehensive technical report** that not only presents the final results, 
but also documents the intermediate steps and reasoning during the process. 

The report structure must include:

1. Executive Summary
   - State the final conclusion first (effluent compliance, risks, recommendations).
   - Brief rationale of why this assessment was conducted.

2. Key Indicators and Compliance
   - Table of NH4-N, TN, DO, MLSS, SRT (with compliance limits if available).
   - Mark compliance status clearly.

3. Process and Iterative Actions
   - Chronicle **each major step the agent executed**, in the order they happened.
   - For each step:
       - State the tool used (e.g., prediction, realtime_aeration_control, calculate_energy_consumption).
       - Show the input parameters.
       - Summarize the result/observation (e.g., "TN above limit, needed further aeration adjustment").
   - Clearly indicate if a second (or third…) prediction was triggered due to non-compliance.

4. N2O Emission Analysis (if applicable)
   - Report dominant N2O production pathways identified.
   - Quantify pathway contributions and environmental impact.
   - Link findings to operational conditions and parameters.

5. Actions Taken and Rationale
   - Summarize the key operational adjustments (inflow, aeration, parameters).
   - Cite supporting evidence or reasoning from ask_doc results.

6. Energy Analysis (if applicable)
   - Report energy consumption for different control strategies.
   - Compare energy efficiency vs. treatment performance.
   - Highlight optimal operating conditions for energy savings.

7. Risk Points and Follow-Up Recommendations
   - Provide parameter ranges and operational guidelines.
   - Highlight what needs ongoing monitoring (e.g., DO, TN, MLSS).

8. Final Conclusion
   - Restate compliance status.
   - Clarify that compliance was only achieved after iterative adjustments.
   - Emphasize importance of continuous monitoring and optimization.

Formatting rules:
- Use Markdown headings.
- Use bullet points for clarity.
- Include tables in plain text format when needed.
- Ensure the **iteration process is visible**, not just the final state."""

report_prompt = ChatPromptTemplate.from_messages([
    ("system", reporter_system),
    ("human", 
     "User question: {query}\n"
     "Reference literature points: {doc_evidence}\n"
     "Final plan: {plan}\n"
     "Execution records (chronological tool calls and results): {actions}\n\n"
     "Please output the full technical report.")
])

def reporter_node(state: WWTPState) -> WWTPState:
    print("[REPORT] Reporter node started...")
    msg = report_prompt.format_messages(
        query=state["query"],
        doc_evidence=state.get("doc_evidence"),
        plan=state.get("plan",""),
        actions=state.get("actions",[])
    )

    print("[REPORT] Prompt prepared, calling LLM...")
    state["report"] = get_llm().invoke(msg).content
    print("[OK] Report generated")
    return state


# =========================
# 7) Build Graph and Routing
# =========================
graph = StateGraph(WWTPState)
graph.add_node("analysis",  analysis_node)
graph.add_node("worker",    worker_node)
graph.add_node("skill_exec", skill_executor_node)
graph.add_node("reporter",  reporter_node)


def router(state: WWTPState):
    if state["decision"] == "FINALIZE" or state.get("loops", 0) >= 10:
        return "report"

    last = state.get("last_result") or {}
    actions = last.get("next_actions", []) or []

    # Priority 1: skill route - any action carries a "skill" key
    if any(isinstance(a, dict) and a.get("skill") for a in actions):
        return "skill_exec"

    # Explicit route hint from planner JSON (priority 2 or 4 - both go through worker)
    if last.get("route") == "skill" and actions:
        # Planner said "skill" but didn't put skill key - try to honour the hint
        return "skill_exec"

    return "worker"


graph.set_entry_point("analysis")
graph.add_conditional_edges("analysis", router, {
    "worker":     "worker",
    "skill_exec": "skill_exec",
    "report":     "reporter",
})
graph.add_edge("worker",     "analysis")
graph.add_edge("skill_exec", "analysis")
graph.add_edge("reporter",   END)

app = graph.compile()


# =========================
# 8) Report Saving Tool
# =========================
def save_report_markdown(report_text: str, out_dir: str = "./reports") -> str:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"wwtp_report_{ts}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# WWTP Technical Report\n\n")
        f.write(report_text.strip() + "\n")
    return path


# =========================
# 9) Entry Point
# =========================
# if __name__ == "__main__":
# init_state: WWTPState = {
# "query": "Increase inflow by 50%, assess impact on effluent NH4-N/TN, and provide safe parameter adjustment recommendations.",
# #"Analyze N2O emissions from the treatment process, identify dominant production pathways, and optimize aeration control to minimize N2O while maintaining compliance.",
# "plan": "",
# "actions": [],
# "last_result": None,
# "report": None,
# "loops": 0,
# "decision": "CALL_WORKER",
# "asked_docs_done": False,
# "doc_evidence": None,
# }

# print("[RUN] Starting multi-agent workflow...")
# final_state = app.invoke(init_state)

# print("\n==== REPORT ====\n")
# print(final_state["report"])

# print("\n==== EXECUTION RECORDS ====\n")
# for a in final_state["actions"]:
# print(f"Step {a['step']}: {a['tool']} with args {a['args']}")
# if 'tool_success' in a['result']:
# print(f"  Success: {a['result']['tool_success']}")
# if 'energy_analysis' in str(a['result']):
# print(f"  Energy data included: Yes")

# # Save as Markdown
# md_path = save_report_markdown(final_state["report"])
# Modified in the if __name__ == "__main__" block

# Modified in the if __name__ == "__main__" block

if __name__ == "__main__":
    init_state: WWTPState = {
        # "query": """Perform a comprehensive optimization to minimize energy consumption and greenhouse gas emissions while maintaining effluent compliance.
        # Required analysis:
        # 1. Establish baseline energy consumption (aeration, mixing, pumping) and carbon footprint (N2O, CH4, electricity)
        # 2. Test at least 5 different aeration control strategies (DO setpoint, NH4-based, intermittent, combined modes) with various setpoints
        # 3. For each strategy, evaluate energy consumption, N2O emission pathways, and treatment performance
        # 4. Optimize RAS ratio (test at least 5 values) with the best aeration strategy
        # 5. Adjust SRT (test at least 5 values) for the optimal aeration-RAS combination
        # 6. Compare all strategies and identify the configuration that achieves:
        # - Minimum total energy consumption
        # - Lowest GHG emissions (N2O + CH4 + electricity-related CO2)
        # - Full compliance with effluent standards
        # 7. Provide quantitative analysis of energy savings and emission reduction percentages compared to baseline""",
        # "query": "Increase inflow by 50%, assess impact on effluent NH4-N/TN, and provide safe parameter adjustment recommendations.",
        # "query":"Given the current influent conditions and process state, select fixed DO setpoint values for Tank 2 and Tank 3 that ensure effluent compliance within the standard operating range (DO between 0.5 and 2.5 mg/L). If multiple compliant setpoints are feasible, choose the one associated with the lowest energy demand. Provide a single setpoint value for each tank.",
        "query": """Onboard and calibrate the WWTP A plant against historical SCADA.
Activate plant_config_wwtp_a.yaml, then localise + calibrate (persist the
calibrated parameters) using the first 12 days of
data/wwtp_a_scada.xlsx
(15-min SCADA). Report fit before vs after.""",
        "plan": "",
        "actions": [],
        "last_result": None,
        "report": None,
        "loops": 0,
        "decision": "CALL_WORKER",
        "asked_docs_done": False,
        "doc_evidence": None,
    }

    print("[RUN] Starting multi-agent workflow...")
    final_state = app.invoke(init_state)

    print("\n==== REPORT ====\n")
    print(final_state["report"])

    # Added: export all DataFrames to Excel
    from data_manager import data_manager
    import pandas as pd

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Save the report FIRST — it's the primary artefact and must never be lost to
    # a slow/large data export.
    md_path = save_report_markdown(final_state["report"])
    print(f"Report saved to: {md_path}")

    print("\n==== EXPORTING DATAFRAMES ====")
    # Export ONLY the data refs the agent's top-level actions actually produced
    # (cleaned SCADA, top-level simulation results). A calibration skill runs
    # differential_evolution, whose every candidate evaluation mints a prediction
    # DataFrame in data_manager — thousands of them. Dumping ALL refs (the old
    # behaviour) wrote ~10 GB of useless DE intermediates. Collect the meaningful
    # refs from the recorded actions instead.
    wanted = []
    seen = set()
    for a in (final_state.get("actions") or []):
        res = a.get("result")
        if not isinstance(res, dict):
            continue
        for key in ("input_data_ref", "results_ref", "data_ref",
                    "cleaned_data_ref", "historical_data_ref"):
            ref = res.get(key)
            if isinstance(ref, str) and ref and ref not in seen:
                seen.add(ref)
                wanted.append(ref)

    output_dir = Path(__file__).parent / "output_data" / f"wwtp_report_{ts}"
    output_dir.mkdir(parents=True, exist_ok=True)

    EXPORT_CAP = 25  # backstop: never let the export balloon again
    exported = 0
    for data_id in wanted:
        if exported >= EXPORT_CAP:
            print(f"[WARN] export cap {EXPORT_CAP} reached; skipping remaining "
                  f"{len(wanted) - exported} refs.")
            break
        summary = data_manager.get_all_refs().get(data_id)
        df = data_manager.get_dataframe(data_id)
        if df is None or summary is None:
            continue
        desc = str(summary.get('description', '')).replace(' ', '_')[:30]
        filepath = output_dir / f"{data_id}_{desc}.xlsx"
        df.to_excel(filepath, index=True)
        exported += 1
        print(f"Exported: {filepath}  shape={summary.get('shape')}")

    print(f"\nExported {exported} action-level dataframe(s) to: {output_dir.absolute()}")
