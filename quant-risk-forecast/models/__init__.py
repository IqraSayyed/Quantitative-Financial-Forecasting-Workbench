"""
Models package for Quant Risk Forecast.

Exposes ModelManager, ExpertLoader, ModelCache, and config constants.
"""

from models.config import (
    BASE_MODEL_PATH,
    GENERAL_ADAPTER_PATH,
    BULL_ADAPTER_PATH,
    BEAR_ADAPTER_PATH,
    CRISIS_ADAPTER_PATH,
    DEVICE,
)
from models.cache import cache, ModelCache
from models.model_manager import ModelManager
from models.expert_loader import expert_loader, ExpertLoader
from models.router import MoERouter, MoEInferenceEngine, RoutingDecision, ForecastResult

__all__ = [
    "BASE_MODEL_PATH",
    "GENERAL_ADAPTER_PATH",
    "BULL_ADAPTER_PATH",
    "BEAR_ADAPTER_PATH",
    "CRISIS_ADAPTER_PATH",
    "DEVICE",
    "cache",
    "ModelCache",
    "ModelManager",
    "expert_loader",
    "ExpertLoader",
    "MoERouter",
    "MoEInferenceEngine",
    "RoutingDecision",
    "ForecastResult",
]
