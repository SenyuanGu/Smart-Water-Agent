import logging
import os
import pickle
from typing import List, Dict, Any, Optional, Literal, Tuple
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
import asyncio
import pandas as pd

from langchain_openai import ChatOpenAI
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from paperqa import Docs
from paperqa import Settings
import yaml

import hashlib


from tools.load_data import load_data
from tools.anomaly_clean import anomaly_clean
from tools.prediction import predict_result
from tools.energy_calculation import calculate_energy_consumption
from tools.realtime_aeration_tool import realtime_aeration_control_tool
from tools.n2o_source_analysis import analyze_n2o_sources
from tools.srt_backflow_control import (set_srt_control, set_ras_control)
from tools.carbon_footprint import calculate_carbon_footprint
from tools.calibration import calibrate_kinetics


# Pydantic schemas for LangChain tools
class PredictionInput(BaseModel):
    simulation_duration: Optional[int] = Field(None, description="Simulation duration in days")
    input_data: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Optional upstream data reference. Format: {'data_ref': 'df_X'}. "
            "Pass the input_data_ref from load_data or anomaly_clean to reuse "
            "cleaned data; if omitted, prediction loads fresh data."
        )
    )
    flow_multiplier: Optional[float] = Field(None, description="Flow multiplier (0.1-3.0)")
    aeration_multiplier: Optional[float] = Field(None, description="Aeration multiplier (0.1-5.0)")
    include_time_series: Optional[bool] = Field(False, description="Include time series analysis")
    include_stability_analysis: Optional[bool] = Field(False, description="Include stability analysis")

class AskDocInput(BaseModel):
    question: str = Field(..., description="Question to query the knowledge base")

class LoadDataInput(BaseModel):
    data_type: Optional[str] = Field("wastewater", description="Data type: wastewater, csv, excel")
    simulation_duration: Optional[int] = Field(None, description="Number of days of data to keep (first N days). Pass this to window the SCADA file, e.g. 12.")
    path: Optional[str] = Field(None, description="Absolute path to the SCADA/data file to load (.xlsx/.csv). REQUIRED when loading a real plant file; if omitted, mock data is generated.")
    file_path: Optional[str] = Field(None, description="Alias for `path` — absolute path to the SCADA/data file. Either `path` or `file_path` works.")

class AnomalyCleanInput(BaseModel):
    data_ref: Optional[str] = Field(
        None,
        description=(
            "Data reference ID from data_manager. "
            "Pass the string value of input_data_ref returned by load_data "
            "(e.g. 'df_1'). If None, tool will generate test data."
        )
    )

class EnergyCalculationInput(BaseModel):
    input_data: Dict[str, Any] = Field(
        None,
        description=(
            "Input data containing data_ref. Format: {'data_ref': 'df_X'}. "
            "Pass the results_ref string from prediction or "
            "realtime_aeration_control output."
        )
    )

class N2OAnalysisInput(BaseModel):
    input_data: Dict[str, Any] = Field(
        None,
        description=(
            "Input data containing data_ref. Format: {'data_ref': 'df_X'}. "
            "Pass the results_ref from a simulation tool; the referenced "
            "DataFrame must include N2O concentration columns "
            "(S{tank}_N2O) for AE tanks."
        )
    )

class RealtimeAerationControlInput(BaseModel):
    control_mode: Literal["nh4_based", "do_setpoint", "intermittent", "always_on"] = Field(
        "do_setpoint", 
        description="Control mode: 'nh4_based' for ammonia backoff control, 'do_setpoint' for dissolved oxygen setpoint control, 'intermittent' for on/off cycling, 'always_on' for constant aeration"
    )
    
    simulation_duration: Optional[int] = Field(
        30, 
        description="Simulation duration in days (30-60)"
    )
    
    input_data: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Input data containing data_ref from previous tools (load_data, anomaly_clean, prediction). "
            "Format: {'data_ref': 'df_X'}. "
            "If not provided, tool will load fresh data automatically."
        )
    )
    
    # PID Control Parameters (for nh4_based and do_setpoint modes)
    # Setpoint can be given as a single default applied to every AE tank, or as
    # a per-tank dict keyed by reactor name (e.g., {'AE1': 2.0, 'AE2': 2.5}).
    setpoint: Optional[float] = Field(
        None,
        description=(
            "Default setpoint applied to every AE tank "
            "(NH4 mg/L for nh4_based, DO mg/L for do_setpoint)."
        )
    )
    setpoints: Optional[Dict[str, float]] = Field(
        None,
        description=(
            "Optional per-tank setpoint overrides keyed by AE tank name, "
            "e.g. {'AE1': 2.0, 'AE2': 2.5}. Use this for plants with 3+ AE "
            "tanks or when tanks need different setpoints."
        )
    )

    kp: Optional[float] = Field(None, description="PID proportional gain (0.1-10.0)")
    ki: Optional[float] = Field(None, description="PID integral gain (0.01-1.0)")
    kd: Optional[float] = Field(None, description="PID derivative gain (0.01-1.0)")
    control_gain: Optional[float] = Field(None, description="Control output gain (0.01-1.0)")
    control_interval: Optional[float] = Field(None, description="Control interval in hours (0.1-2.0)")
    max_integral: Optional[float] = Field(None, description="PID anti-windup limit (1.0-100.0)")

    # Intermittent Control Parameters
    duty_cycle: Optional[float] = Field(None, description="Duty cycle for intermittent mode (0.1-0.9)")
    cycle_period: Optional[float] = Field(None, description="Cycle period in hours (1.0-24.0)")
    on_multiplier: Optional[float] = Field(None, description="Aeration multiplier during 'on' period (0.1-2.0)")
    off_multiplier: Optional[float] = Field(None, description="Aeration multiplier during 'off' period (0.01-0.5)")

    # Always-on Control Parameters
    # Either a single default multiplier applied to every AE tank, or a
    # per-tank dict for fine-grained control (works for any number of AE tanks).
    multiplier: Optional[float] = Field(
        None,
        description="Default fixed aeration multiplier applied to every AE tank (0.1-2.0)."
    )
    multipliers: Optional[Dict[str, float]] = Field(
        None,
        description=(
            "Optional per-tank multiplier overrides keyed by AE tank name, "
            "e.g. {'AE1': 1.0, 'AE2': 0.8}."
        )
    )

    # Additional Parameters
    predict_params: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional prediction parameters"
    )

class SRTControlInput(BaseModel):
    srt_days: float = Field(..., description="Sludge Retention Time in days (3-30)")

class RASControlInput(BaseModel):
    ras_ratio: float = Field(..., description="Return Activated Sludge ratio (0.1-4.0)")

class CarbonFootprintInput(BaseModel):
    input_data: Dict[str, Any] = Field(
        None,
        description=(
            "Input data containing data_ref. Format: {'data_ref': 'df_X'}. "
            "Pass the results_ref from a simulation tool. The referenced "
            "DataFrame must contain reactor-state columns (e.g. S{tank}_N2O); "
            "InflowRate is also required for CH4 IPCC calculation."
        )
    )

class CalibrationInput(BaseModel):
    historical_data_ref: str = Field(
        ...,
        description="DataFrame ref in data_manager containing measured effluent columns "
                    "(NH4_eff / NO3_eff / COD_eff / DO_AE1 etc.) over the historical window."
    )
    parameter_family: str = Field(
        ...,
        description="Which kinetic family to calibrate. One of: "
                    "AOB_kinetics, NOB_kinetics, heterotroph, oxygen_transfer."
    )
    target_metrics: Optional[List[str]] = Field(
        None,
        description="Optional list of metric names to fit. Defaults to the family's "
                    "characteristic metric (AOB→NH4_N_mg_L, NOB→NO3_mg_L, "
                    "heterotroph→COD_mg_L, oxygen_transfer→avg_AE*_DO_mg_L)."
    )
    simulation_duration: int = Field(
        40,
        description="Simulation length in days (default 40). Each calibration iteration "
                    "runs one full simulation."
    )
    max_iterations: int = Field(
        30,
        description="differential_evolution maxiter (default 30 → roughly 30 sim evaluations)."
    )
    persist: bool = Field(
        False,
        description="If True, write tuned values to plant_config.yaml.kinetic_overrides. "
                    "If False (default), tuned values are returned only in-memory."
    )

class LoadPlantConfigInput(BaseModel):
    config_path: str = Field(
        ...,
        description="Path to plant_config.yaml file"
    )
    xlsx_path: Optional[str] = Field(
        None,
        description="Path to ww_model_config*.xlsx (optional, auto-searched if not provided)"
    )

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


_DEFAULT_DOCS_CACHE_DIR = Path(__file__).parent / "docs_cache"


def _resolve_docs_cache_dir(explicit: Optional[str]) -> Path:
    """Resolution order: explicit arg > WWTP_DOCS_CACHE env var > project-anchored default."""
    if explicit:
        return Path(explicit)
    env_path = os.getenv("WWTP_DOCS_CACHE")
    if env_path:
        return Path(env_path)
    return _DEFAULT_DOCS_CACHE_DIR


class SimpleWastewaterAgent:
    def __init__(self,
                 docs_cache_dir: Optional[str] = None,
                 model_name: str = "gpt-5.5"):
        load_dotenv()

        self.llm = ChatOpenAI(model=model_name, temperature=0.1)
        self.docs_cache_dir = _resolve_docs_cache_dir(docs_cache_dir)
        self.docs_cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.plant_config = self._load_plant_config()
        self.docs = None
        self._docs_settings = None  # paperqa Settings, built lazily alongside docs

        # Skill Layer: activate plant configuration
        self._activate_skill_layer()
        
        # Build LangChain tools and agent
        self.tools = self._build_langchain_tools()
        self.agent_executor = self._create_agent()
        
        logger.info(f"Agent initialized with {len(self.tools)} tools")

    @staticmethod
    def _hash_inputs(model_name: str, paths: List[str]) -> str:
        h = hashlib.sha256()
        h.update(model_name.encode("utf-8"))
        for p in paths:
            try:
                stat = os.stat(p)
                h.update(p.encode("utf-8"))
                h.update(str(int(stat.st_mtime)).encode("utf-8"))  # Track modification time
                h.update(str(int(stat.st_size)).encode("utf-8"))   # Track file size
            except FileNotFoundError:
                h.update((p + ":missing").encode("utf-8"))
        return h.hexdigest()[:16]

    def _initialize_rag(self) -> Docs:  # Removed async def; now a regular function
        """Initialize RAG system with robust caching & missing-file reporting."""
        # Doc corpus location: WWTP_DOCS_DIR env override, else ./docs inside
        # this project (see docs/README.md for the expected files).
        docs_dir = Path(os.getenv("WWTP_DOCS_DIR")
                        or (Path(__file__).resolve().parent / "docs"))
        doc_files = [
            "WastewaterEngineeringTreatmentandResourceRecovery.pdf",
            "BiologicalWastewaterTreatmentPrinciplesModellingAndDesign.md",
            "EnvironmentalBiotechnologyPrinciplesAndApplications.md",
            "A-BProcessesTowardsEnergySelf-sufficientMunicipalWastewaterTreatment.md",
            "SewageTreatmentPlantsEconomicEvaluationoflnnovativeTechnologiesforEnergyEfficiency.md",
            "PathwaystoWaterSectorDecarbonizationCarbonCaptureandUtilization.md",
            "BiologicalWastewaterTreatment.pdf",
            "WaterAndWastewaterEngineeringDesignPrinciplesAndPractice.pdf",
        ]
        pdf_paths = [str(docs_dir / f) for f in doc_files]

        # Warning: missing files
        missing = [p for p in pdf_paths if not os.path.exists(p)]
        if missing:
            logger.warning("RAG documents missing:\n  " + "\n  ".join(missing))

    

        # Cache name includes model and file hashes to avoid accidental reuse
        cache_key = self._hash_inputs(getattr(self.llm, "model_name", "model"), pdf_paths)
        cache_name = f"paperqa_docs_{len(pdf_paths)}_{cache_key}.pkl"
        cache_path = self.docs_cache_dir / cache_name

        # paperqa 5.x: `settings` is per-call on add()/query(), not a Docs ctor arg
        settings = Settings()
        # Keep paperqa retrieval, summary, and answer LLMs aligned with the agent model (default is gpt-4o)
        pqa_model = getattr(self.llm, "model_name", None) or "gpt-5.5"
        settings.llm = pqa_model
        settings.summary_llm = pqa_model
        # paperqa's Settings.temperature defaults to 0.0; gpt-5.x models reject
        # temperature=0 (only the default temperature=1 is supported), which made
        # RAG init fail. Set it explicitly for those models. (Embedding stays the
        # default text-embedding-3-small — do NOT point it at a chat model.)
        if str(pqa_model).startswith("gpt-5"):
            settings.temperature = 1.0
        settings.answer.answer_max_sources = 10  # Show at most 10 sources in the final answer
        settings.answer.evidence_k = 10  # Return the 10 most relevant document snippets during retrieval
        self._docs_settings = settings

        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    docs = pickle.load(f)
                logger.info(f"RAG system loaded from cache: {cache_path}")
                return docs
            except Exception as e:
                logger.warning(f"Failed to load cache ({cache_path}): {e}; rebuilding…")

        try:
            logger.info("Building new RAG document system…")
            docs = Docs()

            added = 0
            for p in pdf_paths:
                if os.path.exists(p):
                    docs.add(p, settings=settings)
                    logger.info(f"Added document: {os.path.basename(p)}")
                    added += 1

            if added == 0:
                raise FileNotFoundError("No documents available for RAG after filtering/missing.")

            with open(cache_path, "wb") as f:
                pickle.dump(docs, f)
            logger.info(f"RAG system built and cached: {cache_path}")
            return docs

        except Exception as e:
            logger.error(f"Failed to initialize RAG system: {e}")
            # Fallback: return an empty Docs object (with warning)
            docs = Docs()
            return docs

    def ask_doc(self, question: str) -> str:
        """Query documents via paperqa.Docs; always return a readable string + optional sources."""
        try:
            if self.docs is None:
                self.docs = self._initialize_rag()

            result = self.docs.query(question, settings=self._docs_settings)

            # Main text (as stable as possible)
            text = getattr(result, "formatted_answer", None) \
                or getattr(result, "answer", None) \
                or str(result)

            # Sources (best effort; ignore failures)
            refs = []
            try:
                contexts = getattr(result, "contexts", []) or []
                for ctx in contexts:
                    md = getattr(ctx, "metadata", {}) or {}
                    title = md.get("title") or md.get("source") or getattr(ctx, "docname", "document")
                    page = md.get("page", getattr(ctx, "page", None))
                    if page is not None:
                        refs.append(f"- {title} (p.{int(page) + 1})")
                    else:
                        refs.append(f"- {title}")
            except Exception:
                pass

            if refs:
                text = f"{text}\n\nSources:\n" + "\n".join(refs)

            return text

        except Exception as e:
            logger.error(f"Document query failed: {e}")
            return f"[RAG] Document query error: {e}"


    def _build_langchain_tools(self) -> List[StructuredTool]:
        """Build LangChain tools list (with async ask_doc + safety clamps)"""

        # Safety range constants
        FLOW_MIN, FLOW_MAX = 0.1, 3.0
        AER_MIN, AER_MAX = 0.1, 5.0

        def _clip(v: Optional[float], lo: float, hi: float) -> Optional[float]:
            if v is None:
                return None
            try:
                v = float(v)
            except Exception:
                return None
            return min(max(v, lo), hi)

        # Tool wrapper functions with safe input clamping
        def _load_data_tool(
            data_type: str = "wastewater",
            simulation_duration: Optional[int] = None,
            path: Optional[str] = None,
            file_path: Optional[str] = None,
        ):
            params = {"type": data_type}
            if simulation_duration is not None:
                params["simulation_duration"] = simulation_duration
            # Accept `file_path` as an alias for `path` (the planner LLM tends to
            # emit file_path); a real path here is what stops load_data from
            # falling back to mock data.
            resolved_path = path or file_path
            if resolved_path:
                params["path"] = resolved_path
            return load_data(params)

        def _prediction_tool(
            simulation_duration: Optional[int] = None,
            input_data: Optional[Dict[str, Any]] = None,
            flow_multiplier: Optional[float] = None,
            aeration_multiplier: Optional[float] = None,
            include_time_series: bool = False,
            include_stability_analysis: bool = False,
        ):
            params: Dict[str, Any] = {}
            if simulation_duration is not None:
                params["simulation_duration"] = simulation_duration
            if input_data is not None:
                params["input_data"] = input_data

            # Safety clamp on multipliers
            fm = _clip(flow_multiplier, FLOW_MIN, FLOW_MAX)
            am = _clip(aeration_multiplier, AER_MIN, AER_MAX)
            if fm is not None:
                params["flow_multiplier"] = fm
            if am is not None:
                params["aeration_multiplier"] = am

            params["include_time_series"] = include_time_series
            params["include_stability_analysis"] = include_stability_analysis
            return predict_result(params)

        def _anomaly_clean_tool(data_ref: Optional[str] = None):
            """Clean anomalies and outliers from wastewater data"""
            if data_ref:
                return anomaly_clean({'data_ref': data_ref})
            else:
                return anomaly_clean()

        def _realtime_aeration_control_tool(
            control_mode: str = "do_setpoint",
            simulation_duration: Optional[int] = None,
            input_data: Optional[Dict[str, Any]] = None,
            # PID - default + per-tank overrides
            setpoint: Optional[float] = None,
            setpoints: Optional[Dict[str, float]] = None,
            kp: Optional[float] = None,
            ki: Optional[float] = None,
            kd: Optional[float] = None,
            control_gain: Optional[float] = None,
            control_interval: Optional[float] = None,
            max_integral: Optional[float] = None,
            # Intermittent
            duty_cycle: Optional[float] = None,
            cycle_period: Optional[float] = None,
            on_multiplier: Optional[float] = None,
            off_multiplier: Optional[float] = None,
            # Always-on - default + per-tank overrides
            multiplier: Optional[float] = None,
            multipliers: Optional[Dict[str, float]] = None,
            predict_params: Optional[Dict[str, Any]] = None,
        ):
            params: Dict[str, Any] = {
                'control_mode': control_mode,
                'simulation_duration': simulation_duration or 30,
            }
            if input_data is not None:
                params['input_data'] = input_data

            control_params: Dict[str, Any] = {}

            # PID
            if setpoint  is not None: control_params['setpoint']  = setpoint
            if setpoints is not None: control_params['setpoints'] = setpoints
            if kp is not None: control_params['kp'] = kp
            if ki is not None: control_params['ki'] = ki
            if kd is not None: control_params['kd'] = kd
            if control_gain     is not None: control_params['control_gain']     = control_gain
            if control_interval is not None: control_params['control_interval'] = control_interval
            if max_integral     is not None: control_params['max_integral']     = max_integral

            # Intermittent
            if duty_cycle      is not None: control_params['duty_cycle']      = duty_cycle
            if cycle_period    is not None: control_params['cycle_period']    = cycle_period
            if on_multiplier   is not None: control_params['on_multiplier']   = on_multiplier
            if off_multiplier  is not None: control_params['off_multiplier']  = off_multiplier

            # Always-on
            if multiplier  is not None: control_params['multiplier']  = multiplier
            if multipliers is not None: control_params['multipliers'] = multipliers

            if control_params:
                params['control_params'] = control_params
            if predict_params:
                params['predict_params'] = predict_params

            return realtime_aeration_control_tool(params)

        # Async ask_doc tool (key fix)
        def _ask_doc_tool(question: str):
            return self.ask_doc(question)
        
        def _energy_calculation_tool(input_data: Optional[Dict] = None):
            """
            Fixed energy calculation tool that properly handles different input formats
            """
            try:
                # Handle different input formats
                if input_data is None:
                    # Use default test data
                    return calculate_energy_consumption(None)
                
                elif isinstance(input_data, dict):
                    # Check for special mode parameter (legacy support)
                    if 'mode' in input_data:
                        mode = input_data.get('mode')
                        if mode == 'all':
                            # This seems to be a request for comprehensive analysis
                            # but without proper data, fall back to default
                            return calculate_energy_consumption(None)
                        else:
                            # Remove the mode parameter and pass the rest
                            data_copy = {k: v for k, v in input_data.items() if k != 'mode'}
                            if data_copy:
                                return calculate_energy_consumption(data_copy)
                            else:
                                return calculate_energy_consumption(None)
                    else:
                        # Normal data input
                        return calculate_energy_consumption(input_data)
                
                elif isinstance(input_data, pd.DataFrame):
                    return calculate_energy_consumption(input_data)
                
                else:
                    return {
                        'status': 'error',
                        'message': f'Unsupported input data type: {type(input_data)}',
                        'input_received': str(input_data)
                    }
                    
            except Exception as e:
                return {
                    'status': 'error',
                    'message': f'Energy calculation tool error: {str(e)}',
                    'input_received': str(input_data)
                }
        
        def _n2o_analysis_tool(input_data: Optional[Dict] = None):
            """N2O source analysis tool wrapper"""
            return analyze_n2o_sources(input_data)
        
        def _srt_control_tool(srt_days: float):
            """SRT control tool wrapper"""
            return set_srt_control({'srt_days': srt_days})

        def _ras_control_tool(ras_ratio: float):
            """RAS control tool wrapper"""
            return set_ras_control({'ras_ratio': ras_ratio})
        
        def _carbon_footprint_tool(input_data: Optional[Dict] = None):
            """Carbon footprint calculation tool wrapper"""
            return calculate_carbon_footprint(input_data)

        def _calibration_tool(historical_data_ref: str,
                               parameter_family: str,
                               target_metrics: Optional[List[str]] = None,
                               simulation_duration: int = 40,
                               max_iterations: int = 30,
                               persist: bool = False):
            """Calibrate a kinetic parameter family via differential_evolution."""
            return calibrate_kinetics({
                "historical_data_ref": historical_data_ref,
                "parameter_family":    parameter_family,
                "target_metrics":      target_metrics,
                "simulation_duration": simulation_duration,
                "max_iterations":      max_iterations,
                "persist":             persist,
            })

        def _load_plant_config_tool(config_path: str,
                                     xlsx_path: Optional[str] = None):
            """Load and activate a plant configuration"""
            try:
                from skill_layer.plant_config_loader import set_active_plant
                from skill_layer.model_registry import get_or_build_model, invalidate_cache
                cfg = set_active_plant(config_path)
                # Pre-build the model (triggers generation or cache loading)
                bundle = get_or_build_model(cfg, xlsx_path=xlsx_path)
                return {
                    'status': 'success',
                    'plant_id': cfg.plant_id,
                    'plant_name': cfg.plant_name,
                    'model_info': {
                        'n_reactors':          bundle.N_R,
                        'reactor_names':       bundle.REACTOR_NAMES,
                        'tank_types':          bundle.tank_types,
                        'required_input_cols': bundle.required_input_cols,
                        'ae_aeration_modes':   bundle.ae_aeration_modes,
                        'kla_param_names':     bundle.kla_param_names,
                    },
                    'message': (f"Plant '{cfg.plant_id}' activated. "
                                f"Model: {bundle.N_R} reactors x {bundle.N_V} vars.")
                }
            except Exception as e:
                return {'status': 'error', 'message': str(e)}

        def _get_active_config_tool():
            """Get summary of currently active plant configuration"""
            try:
                from skill_layer.skill_injector import build_skill_context
                from skill_layer.plant_config_loader import get_active_plant_config
                cfg = get_active_plant_config()
                if cfg is None:
                    return {'status': 'error', 'message': 'No active plant config. Call load_plant_config first.'}
                ctx = build_skill_context()
                return {'status': 'success', 'plant_id': cfg.plant_id, 'summary': ctx}
            except Exception as e:
                return {'status': 'error', 'message': str(e)}
        
        tools: List[StructuredTool] = [
            StructuredTool.from_function(
                name="load_data",
                description="Load sensor or equipment data. Supports wastewater treatment data, CSV, or Excel files",
                func=_load_data_tool,
                args_schema=LoadDataInput,
            ),
            StructuredTool.from_function(
                name="prediction",
                description=(
                    "Run the wastewater treatment prediction model. Outputs effluent quality, removal rates, and "
                    "compliance check. Supports multiple parameter adjustments (with safety clamps)."
                ),
                func=_prediction_tool,
                args_schema=PredictionInput,
            ),
            StructuredTool.from_function(
                name="anomaly_clean",
                description="Detect and clean anomalies/outliers in wastewater treatment data",
                func=_anomaly_clean_tool,
                args_schema=AnomalyCleanInput,
            ),
            StructuredTool.from_function(
                name="ask_doc",
                description="Query wastewater technical documents and knowledge base for best-practice guidance",
                func=_ask_doc_tool,  # Use the synchronous function
                args_schema=AskDocInput,
            ),
            StructuredTool.from_function(
                name="calculate_energy_consumption",
                description=(
                    "Calculate total wastewater treatment energy consumption in three components: "
                    "1) Aeration energy - cubic power law per AE tank, reads AirFlow_{tank} columns. "
                    "Base power 30 kW per aerator at factor=1. "
                    "2) Mixing energy - mechanical mixing of AN/AX (anaerobic/anoxic) zones only. "
                    "Anoxic volume is read from bundle.default_params()['V_{tank}']. "
                    "3) Pumping energy - influent + RAS + WAS pumping using ras_ratio and SRT from xlsx. "
                    "Returns a detailed breakdown: total/aeration/mixing/pumping kWh and percentages. "
                    "REQUIRES an active plant (load_plant_config). "
                    "Provide the data_ref of a simulation result: "
                    "{'input_data': {'data_ref': 'df_X'}}. "
                    "Best paired with realtime_aeration_control results."
                ),
                func=_energy_calculation_tool,
                args_schema=EnergyCalculationInput,
            ),
            StructuredTool.from_function(
                name="realtime_aeration_control",
                description=(
                    "Advanced real-time aeration control with multiple control strategies. "
                    "Modes: 'nh4_based' (ammonia feedback control), 'do_setpoint' (dissolved oxygen setpoint control), "
                    "'intermittent' (on/off cycling), 'always_on' (constant aeration). "
                    "Supports PID control with tunable parameters. "
                    "Provides detailed control performance analysis and compliance checking. "
                    "Use this for sophisticated aeration optimization that requires real-time feedback control."
                ),
                func=_realtime_aeration_control_tool,
                args_schema=RealtimeAerationControlInput,
            ),
            StructuredTool.from_function(
                name="analyze_n2o_sources",
                description=(
                    "Analyze N2O emission sources and production pathways from wastewater treatment simulation results. "
                    "Identifies dominant biochemical pathways (AOB denitrification, AOB nitritation, heterotrophic denitrification) "
                    "contributing to N2O production. Requires detailed simulation results DataFrame with reactor state variables. "
                    "Use this AFTER running prediction tool to understand N2O emission patterns and sources."
                ),
                func=_n2o_analysis_tool,
                args_schema=N2OAnalysisInput,
            ),
            StructuredTool.from_function(
                name="set_srt_control",
                description="Adjust Sludge Retention Time (SRT) to optimize biological treatment performance. Use this to control biomass age and treatment efficiency.",
                func=_srt_control_tool,
                args_schema=SRTControlInput,
            ),
            StructuredTool.from_function(
                name="set_ras_control", 
                description="Adjust Return Activated Sludge (RAS) ratio to balance solids and hydraulic loading. Use this to optimize clarifier performance and system stability.",
                func=_ras_control_tool,
                args_schema=RASControlInput,
            ),
            StructuredTool.from_function(
                name="calibrate_kinetics",
                description=(
                    "Numerically calibrate one kinetic parameter family against historical "
                    "SCADA effluent data using differential_evolution. Fits simulated mean "
                    "vs measured mean (mean_comparison method; no time-series alignment). "
                    "Calibratable families: AOB_kinetics, NOB_kinetics, heterotroph, "
                    "oxygen_transfer. Tuned values returned in result; set persist=True to "
                    "additionally write them to plant_config.yaml.kinetic_overrides. "
                    "Returns status=error if calibration does not improve fit over baseline."
                ),
                func=_calibration_tool,
                args_schema=CalibrationInput,
            ),
            StructuredTool.from_function(
                name="calculate_carbon_footprint",
                description=(
                    "Calculate carbon footprint (Scope 1 + Scope 2 emissions) for wastewater treatment. "
                    "Scope 1: N2O emissions from aerobic reactors (kla-based stripping) + CH4 emissions (IPCC method). "
                    "Scope 2: Electricity consumption emissions. "
                    "Use AFTER running realtime_aeration_control or prediction to analyze environmental impact. "
                    "Input must include {'data_ref': 'df_X'} pointing to a simulation "
                    "result DataFrame (use results_ref from prediction / "
                    "realtime_aeration_control)."
                ),
                func=_carbon_footprint_tool,
                args_schema=CarbonFootprintInput,
            ),
            StructuredTool.from_function(
                name="load_plant_config",
                description=(
                    "Load and activate a plant configuration from a YAML file. "
                    "Call this to switch to a different plant (different xlsx model, SCADA mapping, permit limits). "
                    "After calling this, all subsequent prediction/energy/n2o tools will use the new plant's model. "
                    "Args: config_path (str) — path to plant_config.yaml; "
                    "xlsx_path (str, optional) — path to ww_model_config*.xlsx."
                ),
                func=_load_plant_config_tool,
                args_schema=LoadPlantConfigInput,
            ),
            StructuredTool.from_function(
                name="get_active_config",
                description=(
                    "Get a summary of the currently active plant configuration and model. "
                    "Shows plant ID, reactor structure, required input columns, aeration modes, "
                    "permit limits, and known risks. Use to verify which plant is currently active."
                ),
                func=_get_active_config_tool,
            ),
        ]

        return tools

    # Default plant config; override with WWTP_PLANT_CONFIG env var so a driver
    # (e.g. a WWTP A session) can pin the active plant instead of the WWTP B
    # default. Without this, _activate_skill_layer would silently reset the
    # active plant to plant_config.yaml (WWTP B) and run the wrong model.
    _PLANT_CONFIG_PATH = Path(os.environ.get(
        "WWTP_PLANT_CONFIG", str(Path(__file__).parent / "plant_config.yaml")))

    def _load_plant_config(self) -> Dict[str, Any]:
        """Load plant configuration from the project-local plant_config.yaml."""
        try:
            if self._PLANT_CONFIG_PATH.exists():
                with open(self._PLANT_CONFIG_PATH, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f)
            return {}
        except Exception as e:
            logger.error(f"Failed to load plant configuration: {e}")
            return {}

    def _activate_skill_layer(self) -> None:
        """Activate Skill Layer (set active plant + build/load the model)."""
        try:
            from skill_layer.plant_config_loader import set_active_plant
            if self._PLANT_CONFIG_PATH.exists():
                set_active_plant(str(self._PLANT_CONFIG_PATH))
                logger.info(f"Skill Layer activated: {self._PLANT_CONFIG_PATH}")
            else:
                logger.warning(
                    f"plant_config.yaml not found at {self._PLANT_CONFIG_PATH}, "
                    "Skill Layer inactive")
        except Exception as e:
            logger.warning(f"Skill Layer activation failed: {e}")

    def _format_plant_background(self) -> str:
        """Format plant background info from Skill Layer (falls back to yaml dict)"""
        # Prefer retrieving from the Skill Layer
        try:
            from skill_layer.skill_injector import build_skill_context
            ctx = build_skill_context()
            if ctx:
                return ctx
        except Exception:
            pass

        # Fallback: legacy yaml dict format
        if not self.plant_config:
            return "Plant configuration not available."

        background = []
        background.append(f"Plant: {self.plant_config.get('name', 'Multi-basin BNR WWTP')}")
        if 'input_column_mapping' in self.plant_config:
            background.append(f"Input mapping: {self.plant_config['input_column_mapping']}")
        if 'permit_limits' in self.plant_config:
            non_null = {k: v for k, v in self.plant_config['permit_limits'].items() if v}
            if non_null:
                background.append(f"Permit limits: {non_null}")
        return "\n".join(background)

    def _create_agent(self) -> AgentExecutor:
        """Create LangChain Agent"""
        print(">>> DEBUG LLM MODEL:", getattr(self.llm, "model_name", None))
        plant_background = self._format_plant_background()
        
        system_message = f"""You are a senior wastewater treatment plant operator and expert consultant with deep technical knowledge.

        PLANT INFORMATION:
        {plant_background}

        OPERATIONAL APPROACH:
        1. Data: load_data → anomaly_clean (if needed)
        2. Baseline simulation: prediction (supports flow_multiplier / aeration_multiplier
           safety-clamped overrides built into the tool)
        3. Aeration control: realtime_aeration_control with one of 4 modes
           - nh4_based, do_setpoint, intermittent, always_on
        4. SRT / RAS control: set_srt_control / set_ras_control (changes are picked
           up by the next prediction or realtime_aeration_control call)
        5. Energy: calculate_energy_consumption (or read energy_analysis embedded
           in realtime_aeration_control results)
        6. Carbon footprint: calculate_carbon_footprint (Scope 1 N2O+CH4 + Scope 2 electricity)
        7. N2O attribution: analyze_n2o_sources on simulation results
        8. Always check compliance vs discharge standards after any change

        N2O ANALYSIS WORKFLOW:
        - First run prediction or realtime_aeration_control to get simulation results
        - Then use analyze_n2o_sources with the results_ref from the simulation tool

        AERATION CONTROL - IMPORTANT:
        - realtime_aeration_control is the ONLY tool for aeration adjustments
        - Supports 4 control modes with comprehensive parameter tuning
        - Use appropriate mode based on control objective

        SAFETY PROTOCOLS:
        - Keep parameter changes within safe operational ranges
        - Monitor DO levels to prevent over-aeration or oxygen depletion
        - Ensure SRT and MLSS remain within target ranges
        - Check compliance after any operational changes"""

        # Escape curly braces in system message
        system_message = system_message.replace("{", "{{").replace("}", "}}")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        agent = create_tool_calling_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=10,
            return_intermediate_steps=True
        )

    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process query - fully relies on LangChain Agent"""
        start_time = datetime.now()
        
        try:
            logger.info(f"Processing query: {query}")
            
            result = await self.agent_executor.ainvoke({"input": query})
            
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            
            return {
                "query": query,
                "timestamp": start_time.isoformat(),
                "processing_time": round(processing_time, 2),
                "result": result.get("output", ""),
                "intermediate_steps": result.get("intermediate_steps", []),
                "tools_used": self._extract_tools_used(result.get("intermediate_steps", [])),
                "success": True
            }
            
        except Exception as e:
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds()
            
            logger.error(f"Query processing failed: {e}")
            return {
                "query": query,
                "timestamp": start_time.isoformat(),
                "processing_time": round(processing_time, 2),
                "error": str(e),
                "success": False
            }

    def _extract_tools_used(self, intermediate_steps: List) -> List[str]:
        """Extract names of tools used"""
        tools_used = []
        for step in intermediate_steps:
            if hasattr(step[0], 'tool') and step[0].tool:
                tools_used.append(step[0].tool)
        return list(set(tools_used))  # Remove duplicates

    async def chat(self, query: str):
        """Simple chat interface"""
        result = await self.process_query(query)
        
        if result["success"]:
            print(f"\nAgent Response:")
            print("-" * 50)
            print(result["result"])
            
            if result["tools_used"]:
                print(f"\nTools Used: {', '.join(result['tools_used'])}")
            
            print(f"Processing Time: {result['processing_time']}s")
        else:
            print(f"Error: {result['error']}")

    def get_available_tools(self) -> List[Dict[str, str]]:
        """Get info about available tools"""
        return [
            {
                "name": tool.name,
                "description": tool.description
            }
            for tool in self.tools
        ]


async def main():
    """Main function - demo for simplified Agent usage"""
    try:
        print("Initializing Simple Wastewater Treatment Agent...")
        
        agent = SimpleWastewaterAgent()
        
        print(f"Agent ready with {len(agent.tools)} tools available:")
        for tool_info in agent.get_available_tools():
            print(f"  - {tool_info['name']}: {tool_info['description']}")
        
        print("\n" + "="*80)
        print("TESTING AGENT QUERIES")
        print("="*80)
        
        # Test queries
        test_queries = [
            # "Increase inflow by 25% and predict the impact on effluent quality",
            # "What are the current system parametersu",
            # "How to optimize aeration system to reduce NH4-N concentrationu",
            "Check data quality and run a one-day prediction",
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n--- Test {i}: {query} ---")
            await agent.chat(query)
            print()
        
        print("\n" + "="*80)
        print("INTERACTIVE MODE (type 'quit' to exit)")
        print("="*80)
        
        # Interactive mode
        while True:
            try:
                user_input = input("\nYour query: ").strip()
                if user_input.lower() in ['quit', 'exit']:
                    break
                
                if user_input:
                    await agent.chat(user_input)
                    
            except KeyboardInterrupt:
                break
        
        print("Agent session ended.")
        
    except Exception as e:
        logger.error(f"System execution failed: {e}")
        print(f"System execution failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())
