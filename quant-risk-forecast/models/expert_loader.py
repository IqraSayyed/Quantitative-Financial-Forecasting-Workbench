"""
ExpertLoader for Module 5: Model Integration Layer.

Provides a unified API to load and retrieve ready-to-use TimesFM LoRA expert models.

Usage::

    from models.expert_loader import expert_loader

    bull_expert = expert_loader.get("bull")
    bear_expert = expert_loader.get("bear")
    crisis_expert = expert_loader.get("crisis")
    general_expert = expert_loader.get("general")
"""

import logging
from typing import Any, Dict, Callable

from models.model_manager import ModelManager

logger = logging.getLogger("quant_risk.models.loader")


class ExpertLoader:
    """
    Unified Expert Loader providing an easy get(expert_name) interface.
    """

    def __init__(self, manager: ModelManager = None):
        self.manager = manager or ModelManager()
        self._dispatch: Dict[str, Callable[[], Any]] = {
            "base": self.manager.load_base_model,
            "general": self.manager.load_general_model,
            "bull": self.manager.load_bull_model,
            "bear": self.manager.load_bear_model,
            "crisis": self.manager.load_crisis_model,
        }

    def get(self, expert_name: str) -> Any:
        """
        Retrieve a ready-to-use expert model by name.

        Args:
            expert_name: One of 'general', 'bull', 'bear', 'crisis', or 'base'.

        Returns:
            The loaded expert model attached with its LoRA adapter.
        """
        name_clean = expert_name.strip().lower()
        if name_clean not in self._dispatch:
            valid_keys = list(self._dispatch.keys())
            raise ValueError(
                f"Unknown expert name '{expert_name}'. Valid options are: {valid_keys}"
            )
        
        logger.info(f"ExpertLoader requesting expert: '{name_clean}'")
        return self._dispatch[name_clean]()


# Pre-instantiated singleton helper
expert_loader = ExpertLoader()
