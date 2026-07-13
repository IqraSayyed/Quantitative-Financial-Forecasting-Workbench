"""
Volatility feature utilities.

Shared helper module for computing rolling volatility metrics. Used by both
Level 1 (equity) and Level 2 (market context) feature generation.

Kept as a separate module so downstream modules (regime detector, experts)
can import volatility helpers independently.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger("quant_risk.fe.volatility_features")


def compute_rolling_volatility(
    series: pd.Series,
    window: int = 20,
    annualise: bool = True,
) -> pd.Series:
    """
    Compute rolling volatility from a price series.

    Steps:
        1. Compute log returns.
        2. Calculate rolling standard deviation.
        3. Optionally annualise (× √252).

    Args:
        series: Price series (e.g. close prices).
        window: Rolling window in trading days.
        annualise: Whether to annualise the volatility.

    Returns:
        Rolling volatility series.
    """
    log_returns = np.log(series / series.shift(1))
    vol = log_returns.rolling(window=window).std()

    if annualise:
        vol = vol * np.sqrt(252)

    return vol


def compute_realised_volatility(
    log_returns: pd.Series,
    window: int = 20,
) -> pd.Series:
    """
    Compute realised volatility from log returns (annualised).

    Args:
        log_returns: Series of log returns.
        window: Rolling window in trading days.

    Returns:
        Annualised realised volatility series.
    """
    return log_returns.rolling(window=window).std() * np.sqrt(252)


def compute_max_drawdown(
    prices: pd.Series,
    window: int = 252,
) -> pd.Series:
    """
    Compute rolling maximum drawdown over a window.

    Args:
        prices: Price series.
        window: Rolling window in trading days (default 252 ≈ 1 year).

    Returns:
        Rolling maximum drawdown series (negative values).
    """
    def _max_dd(x: np.ndarray) -> float:
        """Max drawdown within a window."""
        cummax = np.maximum.accumulate(x)
        drawdowns = x / cummax - 1.0
        return float(np.min(drawdowns))

    return prices.rolling(window=window).apply(_max_dd, raw=True)


def add_volatility_features(
    df: pd.DataFrame,
    tickers: List[str],
    window: int = 20,
) -> pd.DataFrame:
    """
    Add rolling volatility features for a list of tickers.

    Args:
        df: Wide-form DataFrame.
        tickers: Ticker symbols to compute volatility for.
        window: Rolling window in trading days.

    Returns:
        DataFrame with volatility columns appended.
    """
    available = [t for t in tickers if f"{t}_close" in df.columns]
    logger.info(f"Computing volatility features for {len(available)} tickers")

    for ticker in available:
        close_col = f"{ticker}_close"
        col_name = f"{ticker}_rolling_vol_{window}d"

        # Only add if not already present (Level 1 may have added it)
        if col_name not in df.columns:
            df[col_name] = compute_rolling_volatility(
                df[close_col], window=window
            )

    return df
