"""
Merge all asset categories into a single aligned DataFrame.

Pivots each category from long-form (ticker × date) into wide-form columns
(e.g. ``AAPL_close``, ``AAPL_volume``) and outer-joins everything on date.
"""

import logging
from typing import Dict, List

import pandas as pd

logger = logging.getLogger("quant_risk.fe.merge_assets")

# Price columns to pivot into wide form
_PRICE_COLS: List[str] = ["open", "high", "low", "close", "volume"]


def _pivot_to_wide(
    df: pd.DataFrame,
    value_cols: List[str],
) -> pd.DataFrame:
    """
    Pivot a long-form DataFrame to wide-form with ticker-prefixed columns.

    Args:
        df: Long-form DataFrame with ``ticker``, ``date``, and value columns.
        value_cols: Columns to pivot (e.g. ``["open", "high", "low", "close", "volume"]``).

    Returns:
        Wide-form DataFrame indexed by date with columns like
        ``AAPL_close``, ``MSFT_volume``, etc.
    """
    if df.empty:
        return pd.DataFrame()

    available_cols = [c for c in value_cols if c in df.columns]
    if not available_cols:
        logger.warning("No value columns found to pivot")
        return pd.DataFrame()

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    pivoted_frames: List[pd.DataFrame] = []
    for col in available_cols:
        pivot = df.pivot_table(
            index="date", columns="ticker", values=col, aggfunc="last"
        )
        # Rename columns: ticker → ticker_col  (e.g. AAPL → AAPL_close)
        pivot.columns = [f"{ticker}_{col}" for ticker in pivot.columns]
        pivoted_frames.append(pivot)

    if not pivoted_frames:
        return pd.DataFrame()

    return pd.concat(pivoted_frames, axis=1)


def merge_all_assets(
    tables: Dict[str, pd.DataFrame],
    max_ffill_days: int = 5,
) -> pd.DataFrame:
    """
    Merge all asset categories into one unified DataFrame.

    Steps:
        1. Pivot each table from long to wide form.
        2. Outer-join all on date.
        3. Forward-fill gaps (up to ``max_ffill_days``).
        4. Drop rows that are still entirely NaN.

    Args:
        tables: Dict of DataFrames keyed by table name (from ``load_all_tables``).
        max_ffill_days: Maximum number of consecutive days to forward-fill.

    Returns:
        Wide-form DataFrame indexed by date with all assets as columns.
    """
    wide_frames: List[pd.DataFrame] = []

    for table_name, df in tables.items():
        if df.empty:
            logger.warning(f"Skipping empty table: {table_name}")
            continue

        logger.info(f"Pivoting {table_name} to wide form …")
        wide = _pivot_to_wide(df, _PRICE_COLS)
        if not wide.empty:
            wide_frames.append(wide)
            logger.info(f"  → {wide.shape[1]} columns")

    if not wide_frames:
        raise ValueError("No data available to merge")

    # Outer join on date
    logger.info("Merging all asset categories on date …")
    merged = pd.concat(wide_frames, axis=1, join="outer")
    merged = merged.sort_index()

    logger.info(
        f"Merged shape: {merged.shape[0]} rows × {merged.shape[1]} columns"
    )

    # Forward-fill small gaps, then backward-fill at series start
    nan_before = int(merged.isna().sum().sum())
    merged = merged.ffill(limit=max_ffill_days)
    merged = merged.bfill(limit=max_ffill_days)
    nan_after = int(merged.isna().sum().sum())
    logger.info(f"Fill reduced NaN count: {nan_before:,} → {nan_after:,}")

    # Drop rows that are entirely NaN (e.g. holidays where no data exists)
    merged = merged.dropna(how="all")

    logger.info(f"Final merged shape: {merged.shape[0]} rows × {merged.shape[1]} columns")
    return merged
