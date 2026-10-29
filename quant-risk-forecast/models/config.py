"""
Configuration for Module 5: Model Integration Layer (TimesFM + LoRA Experts).

Specifies Google Drive folder paths for Google TimesFM Base Model and
the 4 LoRA Expert Adapters (General, Bull, Bear, Crisis).
All paths are configurable via environment variables without hardcoding.
"""

import os
import torch
from config.settings import PROJECT_ROOT

# Base local adapters directory inside project root
LOCAL_ADAPTERS_DIR: str = os.path.join(PROJECT_ROOT, "adapters")

# Fallback Google Drive root directory (for Colab / GCP environments)
GDRIVE_ROOT: str = os.getenv("GDRIVE_ROOT", "/content/drive/MyDrive/quant-risk-forecast")

# ---------------------------------------------------------------------------
# Base Model and LoRA Expert Adapters Paths
# ---------------------------------------------------------------------------

BASE_MODEL_NAME_OR_PATH: str = os.getenv(
    "BASE_MODEL_PATH",
    "google/timesfm-2.5-200m-pytorch"
)

# Backwards compatibility alias
BASE_MODEL_PATH = BASE_MODEL_NAME_OR_PATH

# Production vs Research: in production, base TimesFM is used without LoRA adapters
LOAD_LORA_ADAPTERS_IN_PRODUCTION: bool = os.getenv("LOAD_LORA_ADAPTERS", "false").lower() == "true"

GENERAL_ADAPTER_PATH: str = os.getenv(
    "GENERAL_ADAPTER_PATH",
    os.path.join(LOCAL_ADAPTERS_DIR, "general")
)

BULL_ADAPTER_PATH: str = os.getenv(
    "BULL_ADAPTER_PATH",
    os.path.join(LOCAL_ADAPTERS_DIR, "bull")
)

BEAR_ADAPTER_PATH: str = os.getenv(
    "BEAR_ADAPTER_PATH",
    os.path.join(LOCAL_ADAPTERS_DIR, "bear")
)

CRISIS_ADAPTER_PATH: str = os.getenv(
    "CRISIS_ADAPTER_PATH",
    os.path.join(LOCAL_ADAPTERS_DIR, "crisis")
)

# ---------------------------------------------------------------------------
# Time-Series Windowing & Forecasting Specifications
# ---------------------------------------------------------------------------
DEFAULT_CONTEXT_LENGTH: int = int(os.getenv("DEFAULT_CONTEXT_LENGTH", "120"))
MIN_CONTEXT_LENGTH: int = int(os.getenv("MIN_CONTEXT_LENGTH", "32"))
MAX_CONTEXT_LENGTH: int = 512

DEFAULT_FORECAST_HORIZON: int = int(os.getenv("DEFAULT_FORECAST_HORIZON", "20"))
MAX_FORECAST_HORIZON: int = 128

# Validation-tuned shrinkage parameter for return variance dampening
# (Locked on validation set 2021-2023, eliminates econometric variance penalty)
SHRINKAGE_ALPHA: float = float(os.getenv("SHRINKAGE_ALPHA", "0.1"))

# ---------------------------------------------------------------------------
# Hardware & Execution Environment
# ---------------------------------------------------------------------------

DEVICE: str = os.getenv(
    "MODEL_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu"
)
