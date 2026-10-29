"""
ModelManager for Module 5: Model Integration Layer (Google TimesFM 2.5 200M).

Canonical Production Architecture:
- Base Google TimesFM 2.5 200M PyTorch foundation model is the primary point forecasting engine.
- LoRA adapters and MoE routing are decoupled from production inference.
- Thread-safe single-instance model caching.
- Strict input/output validation, unit tracking (daily simple returns), and price compounding utilities.
- Optional research adapter support for offline experimentation.
"""

import os
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from timesfm import ForecastConfig
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

from models import config
from models.cache import cache

logger = logging.getLogger("quant_risk.models.manager")


class ExpertAdapterWrapper:
    """
    Research wrapper for an individual expert adapter attached to the shared TimesFM model.
    Maintains backwards compatibility for research benchmarking and offline evaluation.
    """

    def __init__(self, manager: "ModelManager", adapter_name: str, adapter_path: str, device: str):
        self.manager = manager
        self.adapter_name = adapter_name
        self.adapter_path = adapter_path
        self.device = device

    def __call__(self, x: Any) -> torch.Tensor:
        """PyTorch-like invocation."""
        return self.forecast(x)

    def forecast(self, context: Any, horizon: int = config.DEFAULT_FORECAST_HORIZON) -> torch.Tensor:
        """Generate a forward forecast tensor using this expert adapter."""
        forecast_np = self.manager.forecast(
            context,
            adapter_name=self.adapter_name,
            horizon=horizon,
            use_adapter=True,
        )
        return torch.tensor(forecast_np, dtype=torch.float32, device=self.device)


class ModelManager:
    """
    Manager for loading Google TimesFM 2.5 base model and performing production inference.
    
    Production Invariants:
    1. Base TimesFM 2.5 model is used directly without LoRA adapters or MoE routing.
    2. Zero mock fallbacks or hardcoded multipliers are permitted.
    3. Thread-safe single-instance caching prevents redundant GPU/CPU allocations.
    4. Inputs and outputs are strictly validated in decimal daily return units.
    """

    _init_lock = threading.Lock()

    def __init__(
        self,
        device: str = config.DEVICE,
        load_adapters: bool = config.LOAD_LORA_ADAPTERS_IN_PRODUCTION,
    ):
        self.device = device
        self.load_adapters = load_adapters
        self.tfm: Optional[TimesFM_2p5_200M_torch] = None
        self._compiled: bool = False
        self._loaded_adapters: Dict[str, str] = {}
        self._wrappers: Dict[str, ExpertAdapterWrapper] = {}

    def _init_tfm(self) -> TimesFM_2p5_200M_torch:
        """
        Initializes or retrieves the cached TimesFM 2.5 model instance.
        Thread-safe singleton initialization.
        """
        cache_key = "tfm_base" if not self.load_adapters else "tfm_with_adapters"
        cached_tfm = cache.get(cache_key)
        if cached_tfm is not None:
            self.tfm = cached_tfm
            return self.tfm

        with self._init_lock:
            # Re-check under lock
            cached_tfm = cache.get(cache_key)
            if cached_tfm is not None:
                self.tfm = cached_tfm
                return self.tfm

            logger.info(
                f"Initializing Base TimesFM 2.5 from {config.BASE_MODEL_NAME_OR_PATH} "
                f"on device '{self.device}' (load_adapters={self.load_adapters}) ..."
            )

            try:
                tfm = TimesFM_2p5_200M_torch.from_pretrained(
                    config.BASE_MODEL_NAME_OR_PATH,
                    torch_compile=False,
                )
            except Exception as exc:
                logger.error(f"Failed to load Base TimesFM 2.5 from {config.BASE_MODEL_NAME_OR_PATH}: {exc}")
                raise RuntimeError(
                    f"TimesFM base model could not be initialized from {config.BASE_MODEL_NAME_OR_PATH}: {exc}"
                ) from exc

            # Move underlying model to target device
            if self.device != "cpu" and torch.cuda.is_available():
                tfm.model = tfm.model.to(self.device)

            # Optional: attach LoRA adapters strictly for research mode
            if self.load_adapters:
                self._attach_research_adapters(tfm)

            # Compile forecasting configuration
            logger.info(
                f"Compiling TimesFM ForecastConfig (max_context={config.MAX_CONTEXT_LENGTH}, "
                f"max_horizon={config.MAX_FORECAST_HORIZON}) ..."
            )
            tfm.compile(ForecastConfig(
                max_context=config.MAX_CONTEXT_LENGTH,
                max_horizon=config.MAX_FORECAST_HORIZON,
            ))
            self._compiled = True

            self.tfm = tfm
            cache.set(cache_key, tfm)
            logger.info(f"TimesFM 2.5 successfully initialized and cached under '{cache_key}'.")
            return self.tfm

    def _attach_research_adapters(self, tfm: TimesFM_2p5_200M_torch) -> None:
        """Attach research LoRA adapters via Hugging Face PEFT if available."""
        from peft import PeftModel

        adapter_definitions = [
            ("general", config.GENERAL_ADAPTER_PATH),
            ("bull", config.BULL_ADAPTER_PATH),
            ("bear", config.BEAR_ADAPTER_PATH),
            ("crisis", config.CRISIS_ADAPTER_PATH),
        ]

        primary_loaded = False
        for name, path in adapter_definitions:
            if not os.path.exists(path):
                logger.warning(f"Research adapter path '{path}' does not exist. Skipping '{name}'.")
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
                logger.warning(f"Failed to load research adapter '{name}' from {path}: {exc}")

        if primary_loaded:
            logger.info(f"Loaded research adapters: {list(self._loaded_adapters.keys())}")
        else:
            logger.warning("No research adapters were attached. Operating as pure base model.")

    def validate_context(self, context: Union[List[float], np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Validates historical context sequence:
        - Ensures 1D or 2D array.
        - Validates all values are finite (no NaNs, no infinities).
        - Enforces minimum context length.
        - Trims or pads to standard context length.
        """
        if context is None:
            raise ValueError("Context cannot be None.")

        # Convert to numpy array
        if isinstance(context, torch.Tensor):
            arr = context.detach().cpu().numpy()
        elif isinstance(context, list):
            arr = np.array(context, dtype=np.float32)
        elif isinstance(context, np.ndarray):
            arr = context.astype(np.float32)
        else:
            raise TypeError(f"Unsupported context type: {type(context)}. Expected list, np.ndarray, or torch.Tensor.")

        if arr.size == 0:
            raise ValueError("Context is empty. At least one historical observation is required.")

        # Ensure 1D
        if arr.ndim == 2:
            if arr.shape[0] == 1:
                arr = arr[0]
            elif arr.shape[1] == 1:
                arr = arr.flatten()
            else:
                # If 2D batch, handle in forecast
                pass
        elif arr.ndim > 2:
            raise ValueError(f"Context cannot have more than 2 dimensions, got shape {arr.shape}.")

        if not np.all(np.isfinite(arr)):
            nan_count = int(np.isnan(arr).sum())
            inf_count = int(np.isinf(arr).sum())
            raise ValueError(
                f"Context contains non-finite values (NaNs: {nan_count}, Infs: {inf_count}). "
                "Inputs must be clean, finite financial returns."
            )

        return arr

    def forecast(
        self,
        context: Union[List[float], np.ndarray, torch.Tensor],
        horizon: int = config.DEFAULT_FORECAST_HORIZON,
        adapter_name: Optional[str] = None,
        use_adapter: bool = False,
        shrinkage: Optional[float] = None,
    ) -> np.ndarray:
        """
        Generates genuine point forecast from Google TimesFM 2.5 200M.

        Args:
            context: Historical sequence of daily decimal simple returns r_t = (P_t - P_{t-1})/P_{t-1}.
                     Expected length: 120 trading days (minimum 32, max 512).
            horizon: Forward forecasting horizon in trading days (default 20, max 128).
            adapter_name: Optional research adapter name (e.g. 'general', 'bull', 'bear', 'crisis').
            use_adapter: If True, uses the specified adapter (research mode). Default is False (Base TimesFM).
            shrinkage: Optional shrinkage factor (e.g., config.SHRINKAGE_ALPHA = 0.1) to dampen return variance.

        Returns:
            np.ndarray: Predicted forward daily decimal simple returns of shape (horizon,) or (batch, horizon).
        """
        # Validate horizon
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError(f"Horizon must be a positive integer, got {horizon}.")
        if horizon > config.MAX_FORECAST_HORIZON:
            raise ValueError(
                f"Requested horizon {horizon} exceeds maximum supported horizon {config.MAX_FORECAST_HORIZON}."
            )

        # Validate context
        raw_arr = self.validate_context(context)

        # Handle batch vs single sequence
        is_single = raw_arr.ndim == 1
        if is_single:
            sequences = [raw_arr]
        else:
            sequences = [raw_arr[i] for i in range(raw_arr.shape[0])]

        # Process each sequence to context window bounds
        processed_inputs = []
        for seq in sequences:
            if len(seq) < config.MIN_CONTEXT_LENGTH:
                raise ValueError(
                    f"Context length {len(seq)} is below minimum required length {config.MIN_CONTEXT_LENGTH}."
                )
            if len(seq) > config.MAX_CONTEXT_LENGTH:
                seq = seq[-config.MAX_CONTEXT_LENGTH:]
            elif len(seq) < config.DEFAULT_CONTEXT_LENGTH:
                # Pad earlier history with edge value up to default context length
                pad_width = config.DEFAULT_CONTEXT_LENGTH - len(seq)
                seq = np.pad(seq, (pad_width, 0), mode="edge")
            elif len(seq) > config.DEFAULT_CONTEXT_LENGTH and len(seq) < config.MAX_CONTEXT_LENGTH:
                # Use standard 120 lookback if longer, preserving most recent observations
                seq = seq[-config.DEFAULT_CONTEXT_LENGTH:]
            processed_inputs.append(seq.astype(np.float32))

        # Ensure model is initialized
        if self.tfm is None:
            self._init_tfm()

        # Handle adapter switching if research mode requested
        if use_adapter and adapter_name:
            if not self._loaded_adapters:
                # Try attaching adapters if not yet loaded
                self._attach_research_adapters(self.tfm)

            adapter_key = adapter_name.lower().strip()
            if adapter_key in self._loaded_adapters and hasattr(self.tfm.model, "set_adapter"):
                self.tfm.model.set_adapter(adapter_key)
            else:
                logger.warning(
                    f"Adapter '{adapter_key}' not available. Using base model or primary adapter."
                )
        else:
            # Production: disable adapter if PEFT model is present
            if hasattr(self.tfm.model, "disable_adapter"):
                try:
                    self.tfm.model.disable_adapter()
                except Exception:
                    pass

        # Execute genuine TimesFM forecast
        try:
            point_forecast, _ = self.tfm.forecast(inputs=processed_inputs, horizon=horizon)
        except Exception as exc:
            logger.error(f"TimesFM model inference failed: {exc}")
            raise RuntimeError(f"TimesFM forecast execution failed: {exc}") from exc

        # Validate forecast output
        if not np.all(np.isfinite(point_forecast)):
            raise RuntimeError("TimesFM produced non-finite values (NaN/Inf) in output forecast.")

        # Apply optional validation-tuned shrinkage (variance dampener)
        if shrinkage is not None:
            if not (0.0 <= shrinkage <= 1.0):
                raise ValueError(f"Shrinkage factor must be in [0.0, 1.0], got {shrinkage}.")
            point_forecast = point_forecast * shrinkage

        # Align output shape
        if is_single:
            return point_forecast[0]
        return point_forecast

    # -----------------------------------------------------------------------
    # Unit Transformations and Compounding Utilities
    # -----------------------------------------------------------------------

    @staticmethod
    def compounded_return(returns: np.ndarray) -> float:
        """
        Computes multi-step cumulative compounded return from daily simple returns:
        R_{cum} = prod_{i=1}^h (1 + r_i) - 1
        """
        arr = np.asarray(returns, dtype=np.float64)
        return float(np.prod(1.0 + arr) - 1.0)

    @staticmethod
    def returns_to_price_path(last_price: float, returns: np.ndarray) -> np.ndarray:
        """
        Compounds daily simple return predictions into an absolute price trajectory:
        P_t = P_0 * prod_{i=1}^t (1 + r_i)

        Args:
            last_price: Current closing price P_0 > 0.
            returns: Array of daily decimal simple returns [r_1, r_2, ..., r_h].

        Returns:
            np.ndarray: Projected price path of length h.
        """
        if last_price <= 0:
            raise ValueError(f"Last price must be strictly positive, got {last_price}.")
        arr = np.asarray(returns, dtype=np.float64)
        growth_factors = np.cumprod(1.0 + arr)
        return last_price * growth_factors

    @staticmethod
    def apply_shrinkage(returns: np.ndarray, alpha: float = config.SHRINKAGE_ALPHA) -> np.ndarray:
        """
        Applies econometric shrinkage to point return forecasts:
        r_shrunk = alpha * r_raw
        """
        return np.asarray(returns) * alpha

    # -----------------------------------------------------------------------
    # Backwards Compatibility / Research Helpers
    # -----------------------------------------------------------------------

    def get_loaded_adapters(self) -> List[str]:
        """Return list of successfully loaded research adapter names."""
        if self.tfm is None:
            self._init_tfm()
        return list(self._loaded_adapters.keys())

    def get_expert_wrapper(self, adapter_name: str) -> ExpertAdapterWrapper:
        """Returns a callable wrapper for a specific adapter (research use)."""
        key = adapter_name.lower().strip()
        if key not in self._wrappers:
            if self.tfm is None:
                self._init_tfm()
            adapter_path = self._loaded_adapters.get(key, config.LOCAL_ADAPTERS_DIR)
            self._wrappers[key] = ExpertAdapterWrapper(self, key, adapter_path, self.device)
        return self._wrappers[key]

    def load_base_model(self) -> Any:
        """Returns the underlying TimesFM model instance."""
        return self._init_tfm()

    def load_general_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("general")

    def load_bull_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("bull")

    def load_bear_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("bear")

    def load_crisis_model(self) -> ExpertAdapterWrapper:
        return self.get_expert_wrapper("crisis")
