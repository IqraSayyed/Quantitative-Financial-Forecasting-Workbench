"""
ModelManager for Module 5: Model Integration Layer (Real TimesFM + LoRA Experts).

Initializes Google TimesFM 2.5 PyTorch foundation model, attaches the 4 trained
Hugging Face PEFT LoRA expert adapters (General, Bull, Bear, Crisis), compiles
the forecasting configuration, and provides fast runtime adapter switching.
"""

import os
import logging
from typing import Any, Dict, List, Optional, Union
import numpy as np
import torch
import torch.nn as nn
from peft import PeftModel
from timesfm import ForecastConfig
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

from models import config
from models.cache import cache

logger = logging.getLogger("quant_risk.models.manager")


class ExpertAdapterWrapper:
    """
    Callable wrapper for an individual expert adapter attached to the shared TimesFM model.
    Maintains backwards compatibility with existing test scripts and expert loaders.
    """

    def __init__(self, manager: "ModelManager", adapter_name: str, adapter_path: str, device: str):
        self.manager = manager
        self.adapter_name = adapter_name
        self.adapter_path = adapter_path
        self.device = device

    def __call__(self, x: Any) -> torch.Tensor:
        """PyTorch-like invocation."""
        return self.forecast(x)

    def forecast(self, context: Any, horizon: int = 20) -> torch.Tensor:
        """Generate a 20-day horizon forecast tensor using this expert adapter."""
        forecast_np = self.manager.forecast(context, adapter_name=self.adapter_name, horizon=horizon)
        return torch.tensor(forecast_np, dtype=torch.float32, device=self.device)


class ModelManager:
    """
    Manager for loading Google TimesFM 2.5 base model and LoRA expert adapters.
    Maintains a single base model instance with dynamic PEFT adapter switching.
    """

    def __init__(self, device: str = config.DEVICE):
        self.device = device
        self.tfm: Optional[TimesFM_2p5_200M_torch] = None
        self._compiled: bool = False
        self._loaded_adapters: Dict[str, str] = {}

    def _init_tfm(self) -> TimesFM_2p5_200M_torch:
        """
        Initializes or retrieves the cached TimesFM 2.5 model instance with all adapters attached.
        """
        cached_tfm = cache.get("tfm_engine")
        if cached_tfm is not None:
            self.tfm = cached_tfm
            return self.tfm

        logger.info(f"Loading Base TimesFM 2.5 from {config.BASE_MODEL_NAME_OR_PATH} ...")
        tfm = TimesFM_2p5_200M_torch.from_pretrained(
            config.BASE_MODEL_NAME_OR_PATH,
            torch_compile=False
        )

        # Move underlying model to target device
        if self.device != "cpu" and torch.cuda.is_available():
            tfm.model = tfm.model.to(self.device)

        # Attach LoRA adapters via Hugging Face PEFT
        adapter_definitions = [
            ("general", config.GENERAL_ADAPTER_PATH),
            ("bull", config.BULL_ADAPTER_PATH),
            ("bear", config.BEAR_ADAPTER_PATH),
            ("crisis", config.CRISIS_ADAPTER_PATH),
        ]

        primary_loaded = False
        for name, path in adapter_definitions:
            if not os.path.exists(path):
                logger.warning(f"Adapter path '{path}' does not exist. Skipping '{name}'.")
                continue

            try:
                if not primary_loaded:
                    logger.info(f"Attaching primary PEFT LoRA adapter '{name}' from {path} ...")
                    tfm.model = PeftModel.from_pretrained(tfm.model, path, adapter_name=name)
                    primary_loaded = True
                else:
                    logger.info(f"Attaching secondary PEFT LoRA adapter '{name}' from {path} ...")
                    tfm.model.load_adapter(path, adapter_name=name)

                self._loaded_adapters[name] = path
            except Exception as exc:
                logger.error(f"Failed to load adapter '{name}' from {path}: {exc}")
                raise RuntimeError(
                    f"Required LoRA adapter '{name}' failed to load: {exc}"
                ) from exc

        if not primary_loaded:
            raise FileNotFoundError(
                f"No LoRA adapters could be loaded from {config.LOCAL_ADAPTERS_DIR}. "
                "Ensure adapters are placed in adapters/."
            )

        # Compile forecasting configuration (512 max context, 20 max horizon)
        logger.info("Compiling TimesFM ForecastConfig (max_context=512, max_horizon=20) ...")
        tfm.compile(ForecastConfig(max_context=512, max_horizon=20))
        self._compiled = True

        self.tfm = tfm
        cache.set("tfm_engine", tfm)
        logger.info(f"TimesFM 2.5 Model initialized with adapters: {list(self._loaded_adapters.keys())}")
        return self.tfm

    def get_loaded_adapters(self) -> List[str]:
        """Return list of successfully loaded adapter names."""
        if self.tfm is None:
            self._init_tfm()
        return list(self._loaded_adapters.keys())

    def forecast(
        self,
        context: Union[List[float], np.ndarray, torch.Tensor],
        adapter_name: str = "general",
        horizon: int = 20,
    ) -> np.ndarray:
        """
        Runs real TimesFM inference using the specified LoRA expert adapter.

        Args:
            context: 1D or 2D historical sequence (120-day returns or context).
            adapter_name: Adapter name ('general', 'bull', 'bear', 'crisis').
            horizon: Forecasting horizon in days (default 20).

        Returns:
            np.ndarray: Predicted 20-step return trajectory of shape (batch_size, horizon).
        """
        if self.tfm is None:
            self._init_tfm()

        # Format context to 1D numpy array
        if isinstance(context, torch.Tensor):
            context = context.detach().cpu().numpy()
        if isinstance(context, list):
            context = np.array(context, dtype=np.float32)

        # Handle shapes
        if context.ndim == 2:
            if context.shape[0] == 1:
                context_1d = context[0]
            else:
                # Multiple batches: take first sequence or iterate
                context_1d = context[0]
        else:
            context_1d = context

        # Ensure correct lookback length (take last 120 days if longer)
        if len(context_1d) > 120:
            context_1d = context_1d[-120:]
        elif len(context_1d) < 120:
            context_1d = np.pad(context_1d, (120 - len(context_1d), 0), mode="edge")

        # Activate target adapter
        adapter_key = adapter_name.lower().strip()
        if adapter_key not in self._loaded_adapters:
            logger.warning(f"Adapter '{adapter_key}' not found in loaded adapters. Falling back to 'general'.")
            adapter_key = "general"

        self.tfm.model.set_adapter(adapter_key)

        # Run TimesFM forecast
        point_forecast, _ = self.tfm.forecast(inputs=[context_1d], horizon=horizon)
        return point_forecast

    def get_expert_wrapper(self, adapter_name: str) -> ExpertAdapterWrapper:
        """Returns a callable wrapper for a specific adapter."""
        if not hasattr(self, "_wrappers"):
            self._wrappers: Dict[str, ExpertAdapterWrapper] = {}
        key = adapter_name.lower()
        if key not in self._wrappers:
            if self.tfm is None:
                self._init_tfm()
            adapter_path = self._loaded_adapters.get(key, config.LOCAL_ADAPTERS_DIR)
            self._wrappers[key] = ExpertAdapterWrapper(self, key, adapter_path, self.device)
        return self._wrappers[key]

    def load_base_model(self) -> Any:
        """Backwards compatibility: returns the underlying TimesFM model."""
        return self._init_tfm()

    def load_general_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("general")

    def load_bull_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("bull")

    def load_bear_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("bear")

    def load_crisis_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("crisis")
