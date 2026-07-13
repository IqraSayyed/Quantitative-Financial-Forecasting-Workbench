"""
Market features aggregator.

Collects Level 2 technical indicator outputs and ensures every training
sample includes the market-context features for that date. Also adds
cross-asset derived features (e.g. log returns for context assets).
"""

import logging
from typing import List

import numpy as np
import pandas as pd

from config.settings import MARKET_CONTEXT_TICKERS

logger = logging.getLogger("quant_risk.fe.market_features")


def add_market_context_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add daily and log returns for all market-context assets.

    These returns complement the Level 2 technical indicators, giving every
    training sample a picture of how the broader market moved that day.

    Args:
        df: Wide-form DataFrame with ``{ticker}_close`` columns.

    Returns:
        DataFrame with return columns appended.
    """
    available = [
        t for t in MARKET_CONTEXT_TICKERS if f"{t}_close" in df.columns
    ]
    logger.info(
        f"Adding market-context returns for {len(available)} assets"
    )

    for ticker in available:
        close_col = f"{ticker}_close"

        # Daily return (skip if already present from Level 1 or Level 2)
        ret_col = f"{ticker}_daily_return"
        if ret_col not in df.columns:
            df[ret_col] = df[close_col].pct_change()

        # Log return
        log_ret_col = f"{ticker}_log_return"
        if log_ret_col not in df.columns:
            df[log_ret_col] = np.log(
                df[close_col] / df[close_col].shift(1)
            )

    return df


def get_market_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Return the list of all market-context feature column names.

    Useful for downstream modules that need to know which columns represent
    the broader market state vs. individual equity features.

    Args:
        df: DataFrame with feature columns.

    Returns:
        Sorted list of market-context column names.
    """
    market_cols: List[str] = []
    for ticker in MARKET_CONTEXT_TICKERS:
        ticker_cols = [c for c in df.columns if c.startswith(f"{ticker}_")]
        market_cols.extend(ticker_cols)

    return sorted(market_cols)
