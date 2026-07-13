"""
Data cleaning module.

Handles missing values, duplicate rows, invalid timestamps, and outliers.
Uses conservative outlier bounds (5× IQR) to preserve legitimate crash data.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("quant_risk.fe.clean_data")


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows, keeping the last occurrence."""
    before = len(df)
    df = df[~df.index.duplicated(keep="last")]
    removed = before - len(df)
    if removed > 0:
        logger.warning(f"Removed {removed} duplicate rows")
    return df


def drop_invalid_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with invalid or future timestamps."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")

    # Drop NaT index values
    nat_count = int(df.index.isna().sum())
    if nat_count > 0:
        logger.warning(f"Dropping {nat_count} rows with NaT timestamps")
        df = df[df.index.notna()]

    # Drop future dates
    today = pd.Timestamp.now().normalize()
    future_count = int((df.index > today).sum())
    if future_count > 0:
        logger.warning(f"Dropping {future_count} rows with future dates")
        df = df[df.index <= today]

    return df


def clip_outliers(
    df: pd.DataFrame,
    iqr_multiplier: float = 5.0,
    exclude_patterns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Clip extreme outliers using IQR-based bounds.

    Uses a wide multiplier (5× IQR by default) to preserve legitimate
    market crash and spike data while removing erroneous values.

    Args:
        df: Input DataFrame.
        iqr_multiplier: Multiplier for IQR bounds (higher = more permissive).
        exclude_patterns: Column name patterns to exclude from clipping
                          (e.g. volume columns).

    Returns:
        DataFrame with outliers clipped.
    """
    if exclude_patterns is None:
        exclude_patterns = ["volume"]

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cols_to_clip = [
        c for c in numeric_cols
        if not any(pat in c.lower() for pat in exclude_patterns)
    ]

    total_clipped = 0
    for col in cols_to_clip:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr

        clipped = int(((df[col] < lower) | (df[col] > upper)).sum())
        if clipped > 0:
            df[col] = df[col].clip(lower=lower, upper=upper)
            total_clipped += clipped

    if total_clipped > 0:
        logger.info(f"Clipped {total_clipped} outlier values (IQR × {iqr_multiplier})")

    return df


def drop_high_nan_columns(
    df: pd.DataFrame,
    threshold: float = 0.30,
) -> pd.DataFrame:
    """
    Drop columns where the fraction of NaN values exceeds ``threshold``.

    Args:
        df: Input DataFrame.
        threshold: Maximum fraction of NaN allowed (0.30 = 30%).

    Returns:
        DataFrame with high-NaN columns removed.
    """
    nan_fractions = df.isna().mean()
    high_nan_cols = nan_fractions[nan_fractions > threshold].index.tolist()

    if high_nan_cols:
        logger.warning(
            f"Dropping {len(high_nan_cols)} columns with >{threshold*100:.0f}% NaN: "
            f"{high_nan_cols[:10]}{'…' if len(high_nan_cols) > 10 else ''}"
        )
        df = df.drop(columns=high_nan_cols)

    return df


def fill_remaining_gaps(df: pd.DataFrame, max_gap: int = 5) -> pd.DataFrame:
    """
    Forward-fill then backward-fill remaining small gaps.

    Args:
        df: Input DataFrame.
        max_gap: Maximum consecutive NaN values to fill.

    Returns:
        DataFrame with small gaps filled.
    """
    nan_before = int(df.isna().sum().sum())
    df = df.ffill(limit=max_gap)
    df = df.bfill(limit=max_gap)
    nan_after = int(df.isna().sum().sum())

    if nan_before != nan_after:
        logger.info(f"Gap fill reduced NaN: {nan_before:,} → {nan_after:,}")

    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full data-cleaning pipeline.

    Steps:
        1. Remove duplicate rows
        2. Drop invalid timestamps
        3. Clip outliers (5× IQR)
        4. Fill remaining small gaps
        5. Drop columns with >30% NaN

    Args:
        df: Raw merged DataFrame from ``merge_all_assets()``.

    Returns:
        Cleaned DataFrame ready for feature engineering.
    """
    logger.info(f"Cleaning data: {df.shape[0]} rows × {df.shape[1]} columns")

    df = remove_duplicates(df)
    df = drop_invalid_timestamps(df)
    df = clip_outliers(df)
    df = fill_remaining_gaps(df)
    df = drop_high_nan_columns(df)

    # Drop rows that still have any NaN (after all cleaning)
    rows_before = len(df)
    df = df.dropna()
    rows_dropped = rows_before - len(df)
    if rows_dropped > 0:
        logger.info(f"Dropped {rows_dropped} rows with remaining NaN values")

    logger.info(f"Cleaning complete: {df.shape[0]} rows × {df.shape[1]} columns")
    return df
