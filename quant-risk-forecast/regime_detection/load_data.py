"""
Data loading for regime detection.

Reads monthly and daily Parquet splits produced by Module 2,
plus the market events CSV used only for evaluation.
"""

import logging
import os
from typing import Dict, Optional

import pandas as pd

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.load_data")


def _load_splits(directory: str) -> Dict[str, pd.DataFrame]:
    """
    Load train / validation / test Parquet files from a directory.

    Args:
        directory: Path containing ``train.parquet``, ``validation.parquet``,
                   ``test.parquet``.

    Returns:
        Dictionary mapping split name to DataFrame.

    Raises:
        FileNotFoundError: If any expected file is missing.
    """
    splits: Dict[str, pd.DataFrame] = {}
    for name in ("train", "validation", "test"):
        filepath = os.path.join(directory, f"{name}.parquet")
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Expected {filepath} — run Module 2 pipeline first."
            )
        df = pd.read_parquet(filepath)
        splits[name] = df
        logger.info(f"  Loaded {name}: {len(df):,} rows from {filepath}")
    return splits


def load_monthly_splits() -> Dict[str, pd.DataFrame]:
    """Load monthly window splits for regime discovery."""
    logger.info("Loading monthly splits …")
    return _load_splits(config.MONTHLY_DIR)


def load_daily_splits() -> Dict[str, pd.DataFrame]:
    """Load daily window splits for labeling."""
    logger.info("Loading daily splits …")
    return _load_splits(config.DAILY_DIR)


def load_market_events() -> Optional[pd.DataFrame]:
    """
    Load market events CSV (evaluation only — never used in training).

    Returns:
        DataFrame with columns ``start_date``, ``end_date``, ``event``,
        ``category``, or ``None`` if the file is missing.
    """
    path = config.MARKET_EVENTS_PATH
    if not os.path.exists(path):
        logger.warning(f"Market events file not found: {path}")
        return None

    df = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    logger.info(f"Loaded {len(df)} market events from {path}")
    return df
