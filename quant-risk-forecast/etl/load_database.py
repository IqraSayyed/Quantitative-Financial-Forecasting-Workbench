"""
Database loading module.

Inserts transformed DataFrames into Neon PostgreSQL using SQLAlchemy Core
with PostgreSQL ``ON CONFLICT … DO UPDATE`` (UPSERT).  Data is inserted
in configurable batches within a transaction.
"""

import logging

import pandas as pd
from sqlalchemy import MetaData, Table, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from config.database import engine
from config.settings import settings

logger = logging.getLogger("quant_risk.load_database")


# ---------------------------------------------------------------------------
# Table reflection cache
# ---------------------------------------------------------------------------

_metadata = MetaData()
_table_cache: dict[str, Table] = {}


def _get_table(table_name: str) -> Table:
    """
    Reflect a table from the database (cached after first call).

    Args:
        table_name: Name of the database table.

    Returns:
        SQLAlchemy ``Table`` object.
    """
    if table_name not in _table_cache:
        _table_cache[table_name] = Table(
            table_name, _metadata, autoload_with=engine
        )
    return _table_cache[table_name]


# ---------------------------------------------------------------------------
# UPSERT loader
# ---------------------------------------------------------------------------

def load_to_database(
    df: pd.DataFrame,
    table_name: str,
    session: Session,
) -> int:
    """
    Insert data into the database using UPSERT.

    Uses PostgreSQL ``INSERT … ON CONFLICT (ticker, date) DO UPDATE``
    to avoid duplicates while allowing corrected data to overwrite stale
    records.

    Args:
        df: Validated and transformed DataFrame.
        table_name: Target table name (e.g. ``"stock_prices"``).
        session: Active SQLAlchemy session (caller manages commit/rollback).

    Returns:
        Total number of rows inserted or updated.
    """
    if df.empty:
        logger.warning(f"No data to load into {table_name}")
        return 0

    logger.info(f"Loading {len(df)} rows into {table_name} …")

    table = _get_table(table_name)
    records = df.to_dict(orient="records")

    # Determine which columns to update on conflict
    skip_cols = {"id", "created_at", "ticker", "date"}
    update_cols = {
        col.name: getattr(insert(table).excluded, col.name)
        for col in table.columns
        if col.name not in skip_cols
    }
    # Always refresh updated_at
    update_cols["updated_at"] = text("CURRENT_TIMESTAMP")

    total_loaded = 0
    batch_size = settings.BATCH_SIZE

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]

        stmt = (
            insert(table)
            .values(batch)
            .on_conflict_do_update(
                index_elements=["ticker", "date"],
                set_=update_cols,
            )
        )
        session.execute(stmt)
        total_loaded += len(batch)

        # Progress logging every 10 batches
        if (i // batch_size + 1) % 10 == 0:
            logger.info(
                f"  … {total_loaded:,}/{len(records):,} rows "
                f"loaded into {table_name}"
            )

    logger.info(
        f"Successfully loaded {total_loaded:,} rows into {table_name}"
    )
    return total_loaded
