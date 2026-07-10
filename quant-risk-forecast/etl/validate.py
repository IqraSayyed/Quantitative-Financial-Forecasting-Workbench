"""
Data validation module.

Applies a battery of checks to raw DataFrames and removes any rows that
fail validation.  Invalid rows are never inserted into the database.

Checks performed:
    1. Invalid tickers (null / empty string)
    2. Invalid timestamps (NaT, future dates)
    3. Duplicate (ticker, date) rows
    4. Negative prices (open, high, low, close, adj_close)
    5. Negative volume
    6. Missing OHLC values
"""

import logging
from typing import List

import pandas as pd

logger = logging.getLogger("quant_risk.validate")


def validate_dataframe(df: pd.DataFrame, data_type: str) -> pd.DataFrame:
    """
    Validate a fetched DataFrame and drop invalid rows.

    Args:
        df: Raw DataFrame from a ``fetch_*`` module.
        data_type: Human-readable label for log messages
                   (e.g. ``"stocks"``, ``"indices"``).

    Returns:
        A cleaned DataFrame containing only valid rows.
    """
    if df.empty:
        logger.warning(f"[{data_type}] Empty DataFrame — nothing to validate")
        return df

    initial_count = len(df)

    # --- 1. Invalid tickers ------------------------------------------------
    df = _drop_invalid(
        df,
        mask=df["ticker"].isna() | (df["ticker"].astype(str).str.strip() == ""),
        reason="invalid ticker",
        data_type=data_type,
    )

    # --- 2. Invalid / missing dates ----------------------------------------
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = _drop_invalid(
        df,
        mask=df["date"].isna() | (df["date"] > pd.Timestamp.now()),
        reason="invalid / future date",
        data_type=data_type,
    )

    # --- 3. Duplicate (ticker, date) rows ----------------------------------
    before = len(df)
    df = df.drop_duplicates(subset=["ticker", "date"], keep="last")
    removed = before - len(df)
    if removed > 0:
        logger.warning(f"[{data_type}] Removed {removed} duplicate rows")

    # --- 4. Negative prices ------------------------------------------------
    price_cols: List[str] = [
        c for c in ("open", "high", "low", "close", "adj_close")
        if c in df.columns
    ]
    for col in price_cols:
        df = _drop_invalid(
            df,
            mask=df[col] < 0,
            reason=f"negative {col}",
            data_type=data_type,
        )

    # --- 5. Negative volume ------------------------------------------------
    if "volume" in df.columns:
        df = _drop_invalid(
            df,
            mask=df["volume"] < 0,
            reason="negative volume",
            data_type=data_type,
        )

    # --- 6. Missing OHLC values --------------------------------------------
    required_cols: List[str] = [
        c for c in ("open", "high", "low", "close") if c in df.columns
    ]
    if required_cols:
        df = _drop_invalid(
            df,
            mask=df[required_cols].isna().any(axis=1),
            reason="missing OHLC values",
            data_type=data_type,
        )

    # --- Summary -----------------------------------------------------------
    final_count = len(df)
    removed_total = initial_count - final_count
    logger.info(
        f"[{data_type}] Validation complete: "
        f"{initial_count} → {final_count} rows "
        f"({removed_total} removed)"
    )

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _drop_invalid(
    df: pd.DataFrame,
    mask: pd.Series,
    reason: str,
    data_type: str,
) -> pd.DataFrame:
    """Drop rows matching *mask* and log the removal count."""
    removed = int(mask.sum())
    if removed > 0:
        logger.warning(
            f"[{data_type}] Removed {removed} rows — {reason}"
        )
        return df[~mask].copy()
    return df
