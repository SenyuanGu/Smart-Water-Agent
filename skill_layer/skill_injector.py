"""
skill_layer/skill_injector.py

Build the plant-specific knowledge block injected into the Planning Agent's
system prompt.

Each registered skill contributes its own section via Skill.prompt_section().
This file owns only the framing and ordering — concrete content lives with
each skill.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def build_skill_context(plant_cfg: Optional[Any] = None,
                        bundle: Optional[Any] = None) -> str:
    """
    Compose the full skill-context string for prompt injection.

    Resolution order:
      - plant_cfg: explicit arg > active_plant singleton > "" (skill layer off)
      - bundle:    explicit arg > built from plant_cfg via get_or_build_model

    Returns "" if no plant config is active, letting the agent run without
    skill-layer context.
    """
    if plant_cfg is None or bundle is None:
        try:
            from skill_layer.plant_config_loader import get_active_plant_config
            from skill_layer.model_registry import get_or_build_model
            if plant_cfg is None:
                plant_cfg = get_active_plant_config()
            if plant_cfg is None:
                return ""
            if bundle is None:
                bundle = get_or_build_model(plant_cfg)
        except Exception as e:
            logger.debug(f"Skill injector: could not auto-load context ({e})")
            return ""

    from skill_layer.registry import build_skills
    skills = build_skills(plant_cfg, bundle)
    if not skills:
        return ""

    lines = [
        "",
        "╔" + "═" * 58 + "╗",
        "║   PLANT-SPECIFIC SKILL CONTEXT  (Skill Layer)        ║",
        "╚" + "═" * 58 + "╝",
    ]

    for name, skill in skills.items():
        try:
            section = skill.prompt_section()
        except Exception as e:
            logger.warning(f"Skill '{name}' prompt_section() failed: {e}")
            continue
        if section:
            lines.append(section)

    lines += ["", "═" * 60]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    yaml_path = sys.argv[1] if len(sys.argv) > 1 else "plant_config.yaml"
    from skill_layer.plant_config_loader import load_plant_config
    plant_cfg = load_plant_config(yaml_path)
    print(build_skill_context(plant_cfg, bundle=None) or "(empty — no skills or no plant config)")
