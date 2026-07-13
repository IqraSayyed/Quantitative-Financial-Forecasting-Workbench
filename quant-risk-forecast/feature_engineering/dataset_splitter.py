"""
Chronological dataset splitter.

Splits the windowed dataset into train / validation / test sets based on
the target date. Financial time-series are NEVER randomly shuffled.

Default split boundaries:
    Train:      1995-01-01 → 2020-12-31
    Validation: 2021-01-01 → 2023-12-31
    Test:       2024-01-01 → present
"""

import logging
from typing import Dict, Tuple

import pandas as pd

logger = logging.getLogger("quant_risk.fe.dataset_splitter")

# Default split boundaries
TRAIN_END = "2020-12-31"
VALIDATION_END = "2023-12-31"


def split_by_date(
    df: pd.DataFrame,
    date_column: str = "target_date",
    train_end: str = TRAIN_END,
    validation_end: str = VALIDATION_END,
) -> Dict[str, pd.DataFrame]:
    """
    Split a DataFrame chronologically into train / validation / test sets.

    Args:
        df: DataFrame with a date column.
        date_column: Name of the column containing the target date.
        train_end: Last date in the training set (inclusive).
        validation_end: Last date in the validation set (inclusive).

    Returns:
        Dictionary with keys ``"train"``, ``"validation"``, ``"test"``,
        each mapping to a DataFrame.
    """
    # Ensure the date column is datetime
    df[date_column] = pd.to_datetime(df[date_column])

    train_cutoff = pd.Timestamp(train_end)
    val_cutoff = pd.Timestamp(validation_end)

    train_df = df[df[date_column] <= train_cutoff].copy()
    val_df = df[
        (df[date_column] > train_cutoff) & (df[date_column] <= val_cutoff)
    ].copy()
    test_df = df[df[date_column] > val_cutoff].copy()

    logger.info(
        f"Chronological split:\n"
        f"  Train:      {len(train_df):>8,} samples "
        f"(→ {train_end})\n"
        f"  Validation: {len(val_df):>8,} samples "
        f"({train_end} → {validation_end})\n"
        f"  Test:       {len(test_df):>8,} samples "
        f"({validation_end} →)"
    )

    if len(train_df) == 0:
        logger.warning("Training set is empty!")
    if len(val_df) == 0:
        logger.warning("Validation set is empty!")
    if len(test_df) == 0:
        logger.warning("Test set is empty!")

    return {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }
