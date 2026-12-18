"""
skill_layer/registry.py

Auto-discover Skill subclasses inside skill_layer/skills/ and expose them by name.

Drop a new file in skill_layer/skills/ that defines a Skill subclass with a
non-empty `name` class attribute — it is picked up automatically on first call.

Usage:
    from skill_layer.registry import build_skills
    skills = build_skills(plant_config, model_bundle)
    result = skills["diagnose"].run(scada_window="last_7d")
"""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
from typing import Any, Dict, List, Optional, Type

from skill_layer.base import Skill

logger = logging.getLogger(__name__)

_skill_classes: Optional[Dict[str, Type[Skill]]] = None


def _discover() -> Dict[str, Type[Skill]]:
    from skill_layer import skills as skills_pkg

    registry: Dict[str, Type[Skill]] = {}
    for mod_info in pkgutil.iter_modules(skills_pkg.__path__):
        mod_name = f"skill_layer.skills.{mod_info.name}"
        try:
            module = importlib.import_module(mod_name)
        except Exception as e:
            logger.warning(f"Skipping skill module {mod_name}: {e}")
            continue

        for _, obj in inspect.getmembers(module, inspect.isclass):
            # Skip the abstract base, re-imports from other modules, and unnamed skills
            if obj is Skill or not issubclass(obj, Skill):
                continue
            if obj.__module__ != mod_name:
                continue
            if not obj.name:
                logger.warning(f"Skill class {obj.__name__} has empty 'name' — skipping")
                continue
            if obj.name in registry:
                logger.warning(
                    f"Duplicate skill name '{obj.name}' from {obj.__name__} — "
                    f"keeping first ({registry[obj.name].__name__})"
                )
                continue
            registry[obj.name] = obj

    return registry


def get_skill_classes() -> Dict[str, Type[Skill]]:
    global _skill_classes
    if _skill_classes is None:
        _skill_classes = _discover()
        logger.info(f"Registered skills: {sorted(_skill_classes.keys())}")
    return _skill_classes


def list_skills() -> List[str]:
    return sorted(get_skill_classes().keys())


def build_skills(plant_config: Any, model_bundle: Optional[Any] = None,
                 llm: Optional[Any] = None) -> Dict[str, Skill]:
    """Instantiate every registered skill bound to the given plant context."""
    return {
        name: cls(plant_config, model_bundle, llm)
        for name, cls in get_skill_classes().items()
    }


def build_skill(name: str, plant_config: Any, model_bundle: Optional[Any] = None,
                llm: Optional[Any] = None) -> Skill:
    classes = get_skill_classes()
    if name not in classes:
        raise KeyError(f"Unknown skill '{name}'. Registered: {sorted(classes)}")
    return classes[name](plant_config, model_bundle, llm)


def invalidate_cache() -> None:
    """Force re-discovery on next call. Useful in tests and when adding skills at runtime."""
    global _skill_classes
    _skill_classes = None
