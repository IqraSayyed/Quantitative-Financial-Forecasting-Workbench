"""
Sliding window generator for TimesFM training samples.

Converts the historical feature DataFrame into fixed-length windows.
Window length is read from ``settings.WINDOW_LENGTH`` (configurable via
.env, default 120 trading days).

For each window, metadata is also computed:
    * Average Return
    * Rolling Volatility
    * Maximum Drawdown
    * Window Start Date
    * Window End Date

These are NOT labels — they are metadata for the router / regime detector.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config.settings import US_EQUITY_TICKERS, settings

logger = logging.getLogger("quant_risk.fe.window_generator")


def _compute_window_metadata(
    window_df: pd.DataFrame,
    ticker: str,
) -> Dict[str, float]:
    """
    Compute metadata for a single window.

    Args:
        window_df: Slice of the feature DataFrame for this window.
        ticker: The equity ticker this window belongs to.

    Returns:
        Dictionary with window metadata.
    """
    ret_col = f"{ticker}_daily_return"
    close_col = f"{ticker}_close"

    metadata: Dict[str, float] = {
        "window_start_date": window_df.index[0].isoformat()
        if isinstance(window_df.index[0], pd.Timestamp)
        else str(window_df.index[0]),
        "window_end_date": window_df.index[-1].isoformat()
        if isinstance(window_df.index[-1], pd.Timestamp)
        else str(window_df.index[-1]),
    }

    # Average return over the window
    if ret_col in window_df.columns:
        metadata["avg_return"] = float(window_df[ret_col].mean())
    else:
        metadata["avg_return"] = 0.0

    # Annualised volatility over the window
    if ret_col in window_df.columns:
        metadata["rolling_volatility"] = float(
            window_df[ret_col].std() * np.sqrt(252)
        )
    else:
        metadata["rolling_volatility"] = 0.0

    # Maximum drawdown within the window.
    # Raw close prices are not kept in the windowed feature set, so we
    # reconstruct a synthetic cumulative price from daily returns instead.
    if ret_col in window_df.columns:
        returns = window_df[ret_col].fillna(0.0).values
        cum_price = np.cumprod(1.0 + returns)
        cummax = np.maximum.accumulate(cum_price)
        drawdowns = cum_price / cummax - 1.0
        metadata["max_drawdown"] = float(np.min(drawdowns))
    elif close_col in window_df.columns:
        # Fallback: use raw close prices if somehow available
        prices = window_df[close_col].values
        cummax = np.maximum.accumulate(prices)
        drawdowns = prices / cummax - 1.0
        metadata["max_drawdown"] = float(np.min(drawdowns))
    else:
        metadata["max_drawdown"] = 0.0

    return metadata


def generate_windows(
    df: pd.DataFrame,
    window_length: int = None,
    stride: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate sliding windows for all equities.

    For each equity, creates overlapping windows of ``window_length``
    trading days. Each window becomes one training sample.

    Args:
        df: Feature-engineered DataFrame with DatetimeIndex.
        window_length: Number of trading days per window. Defaults to
                       ``settings.WINDOW_LENGTH``.
        stride: The step size between windows. Defaults to 1.

    Returns:
        Tuple of:
            - ``windows_df``: DataFrame where each row is a flattened window
              with columns ``ticker``, ``window_id``, all feature values,
              and window metadata.
            - ``dates_df``: DataFrame mapping window_id to target date
              (the day after the window ends).
    """
    if window_length is None:
        window_length = settings.WINDOW_LENGTH

    logger.info(
        f"Generating {window_length}-day sliding windows …"
    )

    available_tickers = [
        t for t in US_EQUITY_TICKERS if any(c.startswith(f"{t}_") for c in df.columns)
    ]

    all_windows: List[Dict] = []
    all_dates: List[Dict] = []
    window_id = 0

    for ticker in available_tickers:
        logger.debug(f"  Windows for {ticker} …")

        # Identify columns relevant to this ticker + all market context
        ticker_prefix = f"{ticker}_"
        # Include: this ticker's columns + all market-context columns
        relevant_cols = [
            c for c in df.columns
            if c.startswith(ticker_prefix)
            or not any(c.startswith(f"{t}_") for t in US_EQUITY_TICKERS if t != ticker)
        ]

        # Also include market context columns explicitly
        # (they don't start with any equity ticker prefix)
        feature_cols = sorted(set(relevant_cols) & set(df.columns))

        for i in range(window_length, len(df), stride):
            window_slice = df.iloc[i - window_length: i]
            target_date = df.index[i]

            # Skip windows with too many NaN values
            nan_frac = window_slice[feature_cols].isna().mean().mean()
            if nan_frac > 0.1:
                continue

            # Compute window metadata
            meta = _compute_window_metadata(window_slice, ticker)

            # Build the window record
            record = {
                "window_id": window_id,
                "ticker": ticker,
                "target_date": target_date,
                **meta,
            }

            # Store the last row of features as the window's feature vector
            # (the model will use the full window via the windowed arrays)
            last_row = window_slice.iloc[-1][feature_cols].to_dict()
            record.update(last_row)

            all_windows.append(record)
            all_dates.append({
                "window_id": window_id,
                "ticker": ticker,
                "target_date": target_date,
                "window_start": window_slice.index[0],
                "window_end": window_slice.index[-1],
            })

            window_id += 1

    if not all_windows:
        logger.error(f"df shape: {df.shape}")
        logger.error(f"available_tickers: {available_tickers}")
        logger.error(f"window_length: {window_length}, stride: {stride}")
        raise ValueError("No valid windows could be generated")

    windows_df = pd.DataFrame(all_windows)
    dates_df = pd.DataFrame(all_dates)

    logger.info(
        f"Generated {len(windows_df):,} windows for "
        f"{len(available_tickers)} tickers "
        f"(window_length={window_length})"
    )

    return windows_df, dates_df
