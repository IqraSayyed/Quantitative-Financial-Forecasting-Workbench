"""
Configuration for Module 5: Model Integration Layer (TimesFM + LoRA Experts).

Specifies Google Drive folder paths for Google TimesFM Base Model and
the 4 LoRA Expert Adapters (General, Bull, Bear, Crisis).
All paths are configurable via environment variables without hardcoding.
"""

import os
import torch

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
# Hardware & Execution Environment
# ---------------------------------------------------------------------------

DEVICE: str = os.getenv(
    "MODEL_DEVICE",
    "cuda" if torch.cuda.is_available() else "cpu"
)
