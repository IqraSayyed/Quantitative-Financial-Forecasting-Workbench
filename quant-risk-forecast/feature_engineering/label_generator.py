"""
Label generation module.

Generates forward-looking labels for supervised training:
    * Future Return — simple return over the forward horizon
    * Future Realised Volatility — annualised std of log returns

Does NOT compute VaR or Expected Shortfall — those are generated during
expert training (Module 4+) after forecasting, not during data preparation.
"""

import logging

import numpy as np
import pandas as pd

from config.settings import US_EQUITY_TICKERS, settings

logger = logging.getLogger("quant_risk.fe.label_generator")


def generate_future_return(
    df: pd.DataFrame,
    tickers: list,
    horizon: int = None,
) -> pd.DataFrame:
    """
    Generate future return labels.

    Formula: ``close[t+h] / close[t] - 1``

    Args:
        df: Feature DataFrame with DatetimeIndex.
        tickers: List of ticker symbols.
        horizon: Forward horizon in trading days. Defaults to
                 ``settings.LABEL_HORIZON``.

    Returns:
        DataFrame with future return columns appended.
    """
    if horizon is None:
        horizon = settings.LABEL_HORIZON

    for ticker in tickers:
        close_col = f"{ticker}_close"
        if close_col not in df.columns:
            continue

        df[f"{ticker}_future_return_{horizon}d"] = (
            df[close_col].shift(-horizon) / df[close_col] - 1
        )

    return df


def generate_future_volatility(
    df: pd.DataFrame,
    tickers: list,
    horizon: int = None,
) -> pd.DataFrame:
    """
    Generate future realised volatility labels.

    Formula: ``std(log_returns[t+1:t+h+1]) * sqrt(252)``

    Args:
        df: Feature DataFrame with DatetimeIndex.
        tickers: List of ticker symbols.
        horizon: Forward horizon in trading days. Defaults to
                 ``settings.LABEL_HORIZON``.

    Returns:
        DataFrame with future volatility columns appended.
    """
    if horizon is None:
        horizon = settings.LABEL_HORIZON

    for ticker in tickers:
        close_col = f"{ticker}_close"
        if close_col not in df.columns:
            continue

        # Compute log returns
        log_returns = np.log(df[close_col] / df[close_col].shift(1))

        # Forward-looking rolling volatility (shift result backwards)
        fwd_vol = (
            log_returns
            .shift(-horizon)
            .rolling(window=horizon)
            .std()
            * np.sqrt(252)
        )
        # Shift to align: we want vol computed over [t+1, t+h]
        df[f"{ticker}_future_vol_{horizon}d"] = fwd_vol.shift(horizon - 1)

    return df


def generate_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate all labels for the dataset.

    Labels generated:
        - Future Return (``{ticker}_future_return_{horizon}d``)
        - Future Realised Volatility (``{ticker}_future_vol_{horizon}d``)

    Args:
        df: Feature-engineered DataFrame with DatetimeIndex.

    Returns:
        DataFrame with label columns appended. Rows where labels cannot
        be computed (near the end of the series) will have NaN labels.
    """
    available = [
        t for t in US_EQUITY_TICKERS if f"{t}_close" in df.columns
    ]
    horizon = settings.LABEL_HORIZON

    logger.info(
        f"Generating labels for {len(available)} tickers "
        f"(horizon={horizon} days)"
    )

    df = generate_future_return(df, available, horizon)
    df = generate_future_volatility(df, available, horizon)

    # Count label columns created
    label_cols = [
        c for c in df.columns
        if "_future_return_" in c or "_future_vol_" in c
    ]
    logger.info(f"Label columns created: {len(label_cols)}")

    return df


def get_label_columns(df: pd.DataFrame) -> list:
    """
    Return the list of label column names in the DataFrame.

    Args:
        df: DataFrame with label columns.

    Returns:
        List of label column names.
    """
    return [
        c for c in df.columns
        if "_future_return_" in c or "_future_vol_" in c
    ]
