"""
Selective scaling module.

Applies StandardScaler ONLY to technical indicator columns.
Returns and log-return columns are left unscaled.
Prices are already converted to log returns in the feature pipeline.

The fitted scaler is persisted for inference reuse.
"""

import logging
import os
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config.settings import PROJECT_ROOT

logger = logging.getLogger("quant_risk.fe.scaling")

# Suffixes that indicate technical indicator columns (should be scaled)
_INDICATOR_SUFFIXES: List[str] = [
    "_sma_", "_ema_", "_rsi", "_macd", "_macd_signal", "_macd_hist",
    "_momentum", "_roc", "_atr", "_hist_vol",
    "_rolling_mean_", "_rolling_std_", "_rolling_var_",
    "_skewness_", "_kurtosis_",
]

# Suffixes that indicate return columns (should NOT be scaled)
_RETURN_SUFFIXES: List[str] = [
    "_daily_return", "_log_return", "_drawdown",
    "_rolling_vol_",
]


def identify_scalable_columns(
    columns: List[str],
) -> Tuple[List[str], List[str]]:
    """
    Classify columns into scalable (technical indicators) and non-scalable.

    Args:
        columns: List of column names.

    Returns:
        Tuple of (scalable_columns, non_scalable_columns).
    """
    scalable: List[str] = []
    non_scalable: List[str] = []

    for col in columns:
        is_indicator = any(suf in col for suf in _INDICATOR_SUFFIXES)
        is_return = any(suf in col for suf in _RETURN_SUFFIXES)

        if is_indicator and not is_return:
            scalable.append(col)
        else:
            non_scalable.append(col)

    return scalable, non_scalable


def fit_scaler(
    df: pd.DataFrame,
    scalable_cols: List[str],
) -> StandardScaler:
    """
    Fit a StandardScaler on the specified columns.

    Should be called with training data only to prevent data leakage.

    Args:
        df: Training DataFrame.
        scalable_cols: Columns to fit the scaler on.

    Returns:
        Fitted StandardScaler.
    """
    present_cols = [c for c in scalable_cols if c in df.columns]
    logger.info(f"Fitting StandardScaler on {len(present_cols)} indicator columns")

    scaler = StandardScaler()
    # Use .values to avoid column name issues
    scaler.fit(df[present_cols].values)

    # Store column names as an attribute for later use
    scaler.feature_names_in_ = np.array(present_cols)

    return scaler


def apply_scaler(
    df: pd.DataFrame,
    scaler: StandardScaler,
) -> pd.DataFrame:
    """
    Apply a fitted StandardScaler to the DataFrame.

    Only transforms columns that were present during fitting.

    Args:
        df: DataFrame to transform.
        scaler: Fitted StandardScaler.

    Returns:
        DataFrame with indicator columns scaled.
    """
    cols = list(scaler.feature_names_in_)
    present_cols = [c for c in cols if c in df.columns]

    if not present_cols:
        logger.warning("No scalable columns found in DataFrame")
        return df

    df = df.copy()
    # Map column indices for partial transform
    col_indices = [list(scaler.feature_names_in_).index(c) for c in present_cols]

    for i, col in zip(col_indices, present_cols):
        mean = scaler.mean_[i]
        scale = scaler.scale_[i]
        if scale > 0:
            df[col] = (df[col] - mean) / scale

    return df


def save_scaler(
    scaler: StandardScaler,
    output_dir: str,
) -> str:
    """
    Save the fitted scaler to disk.

    Args:
        scaler: Fitted StandardScaler.
        output_dir: Directory to save the file.

    Returns:
        Path to the saved scaler file.
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "scaler.joblib")
    joblib.dump(scaler, filepath)
    logger.info(f"Scaler saved: {filepath}")
    return filepath


def load_scaler(filepath: str) -> StandardScaler:
    """
    Load a previously saved scaler for inference.

    Args:
        filepath: Path to the saved scaler file.

    Returns:
        Fitted StandardScaler.
    """
    scaler = joblib.load(filepath)
    logger.info(f"Scaler loaded: {filepath}")
    return scaler
