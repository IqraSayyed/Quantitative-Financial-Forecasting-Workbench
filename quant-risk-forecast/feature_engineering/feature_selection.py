"""
Feature selection module.

Removes low-quality features:
    * Constant or near-constant columns (variance < 1e-10)
    * Columns with excessive missing values (>30%)
    * One of each highly-correlated pair (|r| > 0.95)

Keeps feature engineering modular so new features can be added later
without touching selection logic.
"""

import json
import logging
import os
from typing import List, Tuple

import numpy as np
import pandas as pd

from config.settings import PROJECT_ROOT

logger = logging.getLogger("quant_risk.fe.feature_selection")


def remove_constant_columns(
    df: pd.DataFrame,
    variance_threshold: float = 1e-10,
) -> pd.DataFrame:
    """
    Remove columns with near-zero variance.

    Args:
        df: Input DataFrame.
        variance_threshold: Minimum variance to keep a column.

    Returns:
        DataFrame with constant columns removed.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    variances = df[numeric_cols].var()
    constant_cols = variances[variances < variance_threshold].index.tolist()

    if constant_cols:
        logger.info(f"Removing {len(constant_cols)} constant columns")
        df = df.drop(columns=constant_cols)

    return df


def remove_high_nan_columns(
    df: pd.DataFrame,
    threshold: float = 0.30,
) -> pd.DataFrame:
    """
    Remove columns with more than ``threshold`` fraction of NaN.

    Args:
        df: Input DataFrame.
        threshold: Maximum allowed NaN fraction.

    Returns:
        DataFrame with high-NaN columns removed.
    """
    nan_frac = df.isna().mean()
    drop_cols = nan_frac[nan_frac > threshold].index.tolist()

    if drop_cols:
        logger.info(
            f"Removing {len(drop_cols)} columns with >"
            f"{threshold*100:.0f}% NaN"
        )
        df = df.drop(columns=drop_cols)

    return df


def remove_highly_correlated(
    df: pd.DataFrame,
    threshold: float = 0.95,
) -> pd.DataFrame:
    """
    Remove one of each pair of columns with Pearson |r| > ``threshold``.

    When two columns are highly correlated, the second one (column order)
    is dropped.

    Args:
        df: Input DataFrame.
        threshold: Correlation threshold.

    Returns:
        DataFrame with redundant columns removed.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) == 0:
        return df

    logger.info(
        f"Computing correlation matrix for {len(numeric_cols)} columns …"
    )
    corr_matrix = df[numeric_cols].corr().abs()

    # Upper triangle mask
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    )

    # Find columns to drop
    drop_cols = [
        col for col in upper.columns
        if any(upper[col] > threshold)
    ]

    if drop_cols:
        logger.info(
            f"Removing {len(drop_cols)} highly-correlated columns "
            f"(|r| > {threshold})"
        )
        df = df.drop(columns=drop_cols)

    return df


def select_features(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Run the full feature-selection pipeline.

    Steps:
        1. Remove constant/near-constant columns
        2. Remove columns with >30% NaN
        3. Remove highly-correlated pairs (|r| > 0.95)

    Args:
        df: DataFrame with engineered features.

    Returns:
        Tuple of (cleaned DataFrame, list of kept feature names).
    """
    initial_cols = len(df.columns)
    logger.info(f"Feature selection: starting with {initial_cols} columns")

    df = remove_constant_columns(df)
    df = remove_high_nan_columns(df)
    df = remove_highly_correlated(df)

    feature_names = sorted(df.columns.tolist())
    logger.info(
        f"Feature selection complete: {initial_cols} → {len(feature_names)} columns"
    )

    return df, feature_names


def save_feature_list(
    feature_names: List[str],
    output_dir: str,
) -> str:
    """
    Save the feature list to a JSON file.

    Args:
        feature_names: List of feature column names.
        output_dir: Directory to save the file.

    Returns:
        Path to the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "feature_list.json")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)

    logger.info(f"Feature list saved: {filepath} ({len(feature_names)} features)")
    return filepath
