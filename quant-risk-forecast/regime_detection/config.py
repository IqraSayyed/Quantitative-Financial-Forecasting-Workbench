"""
Regime detection configuration.

All tunables for the market regime detection module. Values can be
overridden via environment variables prefixed with ``REGIME_``.
"""

import os

from config.settings import PROJECT_ROOT

# ---------------------------------------------------------------------------
# Regime model hyper-parameters
# ---------------------------------------------------------------------------

REGIME_CANDIDATES = [int(x) for x in os.environ.get("REGIME_CANDIDATES", "3,4,5,6").split(",")]
ALGORITHM: str = os.environ.get("REGIME_ALGORITHM", "hmm").lower()
HMM_COVARIANCE_TYPE: str = os.environ.get("REGIME_HMM_COV", "full")
GMM_COVARIANCE_TYPE: str = os.environ.get("REGIME_GMM_COV", "full")
N_ITER: int = int(os.environ.get("REGIME_N_ITER", "200"))
RANDOM_STATE: int = int(os.environ.get("REGIME_RANDOM_STATE", "42"))

# ---------------------------------------------------------------------------
# Dataset splits
# ---------------------------------------------------------------------------

TRAIN_END_DATE = "2023-12-31"
VAL_END_DATE = "2024-12-31"

# ---------------------------------------------------------------------------
# Expert groups
# ---------------------------------------------------------------------------

EXPERT_NAMES = ["bull", "bear", "crisis"]

# ---------------------------------------------------------------------------
# Directory paths
# ---------------------------------------------------------------------------

DATA_DIR: str = os.path.join(PROJECT_ROOT, "processed_data")
MONTHLY_DIR: str = os.path.join(DATA_DIR, "monthly")
DAILY_DIR: str = os.path.join(DATA_DIR, "daily")
MARKET_EVENTS_PATH: str = os.path.join(DATA_DIR, "market_events.csv")

OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, "models", "regime")
DATASET_DIR: str = os.path.join(PROJECT_ROOT, "datasets")
EVAL_DIR: str = os.path.join(PROJECT_ROOT, "evaluation", "regime")
