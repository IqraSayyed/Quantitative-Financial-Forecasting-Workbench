"""
Level 1 price features for individual equities.

Generates lightweight features for each of the 15 US equities:
    * Daily Return
    * Log Return
    * Rolling Volatility (20-day, annualised)
    * Rolling Drawdown

No RSI, MACD, ATR, EMA, or SMA — those are Level 2 (market context only).
"""

import logging
from typing import List

import numpy as np
import pandas as pd

from config.settings import US_EQUITY_TICKERS

logger = logging.getLogger("quant_risk.fe.price_features")


def _get_close_columns(
    df: pd.DataFrame,
    tickers: List[str],
) -> List[str]:
    """Return the list of close-price columns present in the DataFrame."""
    return [f"{t}_close" for t in tickers if f"{t}_close" in df.columns]


def add_daily_return(
    df: pd.DataFrame,
    tickers: List[str],
) -> pd.DataFrame:
    """
    Compute daily simple return for each ticker.

    Formula: ``(close[t] - close[t-1]) / close[t-1]``
    """
    for ticker in tickers:
        close_col = f"{ticker}_close"
        if close_col not in df.columns:
            continue
        df[f"{ticker}_daily_return"] = df[close_col].pct_change()

    return df


def add_log_return(
    df: pd.DataFrame,
    tickers: List[str],
) -> pd.DataFrame:
    """
    Compute log return for each ticker.

    Formula: ``log(close[t] / close[t-1])``
    """
    for ticker in tickers:
        close_col = f"{ticker}_close"
        if close_col not in df.columns:
            continue
        df[f"{ticker}_log_return"] = np.log(
            df[close_col] / df[close_col].shift(1)
        )

    return df


def add_rolling_volatility(
    df: pd.DataFrame,
    tickers: List[str],
    window: int = 20,
) -> pd.DataFrame:
    """
    Compute annualised rolling volatility from log returns.

    Formula: ``std(log_returns, window) * sqrt(252)``

    Args:
        df: Input DataFrame.
        tickers: List of ticker symbols.
        window: Rolling window size in trading days.
    """
    for ticker in tickers:
        log_ret_col = f"{ticker}_log_return"
        if log_ret_col not in df.columns:
            continue
        df[f"{ticker}_rolling_vol_{window}d"] = (
            df[log_ret_col].rolling(window=window).std() * np.sqrt(252)
        )

    return df


def add_rolling_drawdown(
    df: pd.DataFrame,
    tickers: List[str],
) -> pd.DataFrame:
    """
    Compute rolling drawdown from the running maximum.

    Formula: ``close / cummax(close) - 1``
    """
    for ticker in tickers:
        close_col = f"{ticker}_close"
        if close_col not in df.columns:
            continue
        running_max = df[close_col].cummax()
        df[f"{ticker}_drawdown"] = df[close_col] / running_max - 1

    return df


def generate_level1_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate Level 1 features for all US equities.

    Level 1 features (per equity):
        - Daily Return
        - Log Return
        - Rolling Volatility (20-day)
        - Rolling Drawdown

    Args:
        df: Merged wide-form DataFrame with ``{ticker}_close`` columns.

    Returns:
        DataFrame with Level 1 feature columns appended.
    """
    # Determine which equity tickers are present in the data
    available = [
        t for t in US_EQUITY_TICKERS if f"{t}_close" in df.columns
    ]
    logger.info(f"Generating Level 1 features for {len(available)} equities")

    df = add_daily_return(df, available)
    df = add_log_return(df, available)
    df = add_rolling_volatility(df, available, window=20)
    df = add_rolling_drawdown(df, available)

    new_cols = len(available) * 4  # 4 features per equity
    logger.info(f"Level 1 features added: ~{new_cols} columns")
    return df
