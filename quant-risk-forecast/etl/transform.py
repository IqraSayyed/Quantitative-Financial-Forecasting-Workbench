"""
Data transformation module.

Applies type casting, column selection, and final cleanup to validated
DataFrames before they are loaded into the database.

Transformations performed:
    * Convert ``date`` column to ``datetime.date``.
    * Cast price columns to ``float64``.
    * Cast ``volume`` to ``int64`` (fill NaN with 0).
    * Trim whitespace from ``ticker``.
    * Select only the columns expected by the target table.
"""

import logging
from typing import List

import pandas as pd

logger = logging.getLogger("quant_risk.transform")


# Columns expected by each table type
_COLUMNS_OHLCV = [
    "ticker", "date", "open", "high", "low", "close", "adj_close", "volume",
]
_COLUMNS_VIX = [
    "ticker", "date", "open", "high", "low", "close",
]


def transform_dataframe(
    df: pd.DataFrame,
    data_type: str,
) -> pd.DataFrame:
    """
    Transform a validated DataFrame for database loading.

    Args:
        df: Validated DataFrame from ``validate_dataframe()``.
        data_type: Human-readable label (``"stocks"``, ``"vix"``, etc.)
                   — also used to decide which columns to keep.

    Returns:
        Transformed DataFrame ready for insertion.
    """
    if df.empty:
        logger.warning(f"[{data_type}] Empty DataFrame — nothing to transform")
        return df

    logger.info(f"[{data_type}] Transforming {len(df)} rows …")

    # --- Date conversion ---------------------------------------------------
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

    # --- Price columns → float64 ------------------------------------------
    price_cols: List[str] = [
        c for c in ("open", "high", "low", "close", "adj_close")
        if c in df.columns
    ]
    for col in price_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # --- Volume → int64 ---------------------------------------------------
    if "volume" in df.columns:
        df["volume"] = (
            pd.to_numeric(df["volume"], errors="coerce")
            .fillna(0)
            .astype("int64")
        )

    # --- Ticker cleanup ----------------------------------------------------
    df["ticker"] = df["ticker"].astype(str).str.strip()

    # --- Column selection --------------------------------------------------
    if data_type == "vix":
        target_cols = _COLUMNS_VIX
    else:
        target_cols = _COLUMNS_OHLCV

    available_cols = [c for c in target_cols if c in df.columns]
    df = df[available_cols]

    logger.info(f"[{data_type}] Transform complete: {len(df)} rows")
    return df
