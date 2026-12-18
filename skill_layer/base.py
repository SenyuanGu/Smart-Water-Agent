"""
skill_layer/base.py

Abstract base class and uniform output schema for plant skills.

Each concrete skill implements:
  - run(**kwargs) -> SkillResult: program-led workflow with scoped LLM use
  - prompt_section() -> str:      knowledge block injected into Planner prompt
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Recommendation:
    """A structured action proposal from a skill. Action must be from a known set."""
    action: str
    target_value: Any
    expected_effect: str
    risk: str = ""
    confidence: float = 1.0


@dataclass
class SkillResult:
    """Uniform output schema for all skills — Planner consumes this directly."""
    summary: str
    findings: List[str] = field(default_factory=list)
    recommendations: List[Recommendation] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    warnings: List[str] = field(default_factory=list)


class Skill(ABC):
    """
    Abstract base for plant skills.

    Subclasses MUST set:
      - name        (str, lowercase identifier, e.g. "diagnose")
      - description (str, one-line, used in Planner prompt)

    Construction takes the active PlantConfig, ModelBundle, and (optional) LLM.
    Skills may ignore any of these if not needed. Skills that need an LLM but
    receive None should raise in run() rather than lazily creating one — keeps
    module-load side-effects out of skill_layer.
    """

    name: str = ""
    description: str = ""

    def __init__(self, plant_config: Any, model_bundle: Optional[Any] = None,
                 llm: Optional[Any] = None):
        self.plant_config = plant_config
        self.model_bundle = model_bundle
        self.llm = llm

    @abstractmethod
    def run(self, **kwargs: Any) -> SkillResult:
        ...

    @abstractmethod
    def prompt_section(self) -> str:
        ...
