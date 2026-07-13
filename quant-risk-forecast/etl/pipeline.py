"""
Master ETL pipeline orchestrator.

Runs the full Extract → Validate → Transform → Load cycle for every data
category (US equities, indices, volatility, commodities, forex) and
produces a summary report.

Usage::

    from etl.pipeline import run_pipeline
    run_pipeline()
"""

import logging
import time
from typing import Any, Callable, Dict, List, Tuple

from config.database import get_session
from config.logging_config import setup_logging
from database.init_db import initialize_database
from etl.fetch_commodities import fetch_commodity_data
from etl.fetch_forex import fetch_forex_data
from etl.fetch_indices import fetch_index_prices
from etl.fetch_prices import fetch_stock_prices
from etl.fetch_vix import fetch_volatility_data
from etl.load_database import load_to_database
from etl.transform import transform_dataframe
from etl.validate import validate_dataframe

logger = logging.getLogger("quant_risk.pipeline")


# ---------------------------------------------------------------------------
# Per-category ETL
# ---------------------------------------------------------------------------

def _process_category(
    name: str,
    fetch_fn: Callable,
    table_name: str,
    data_type: str,
) -> Dict[str, Any]:
    """
    Run the ETL cycle for a single data category.

    Steps:
        1. Fetch data via yfinance
        2. Validate (drop bad rows)
        3. Transform (cast types, select columns)
        4. Load into PostgreSQL via UPSERT

    Args:
        name: Human-readable category name for the summary.
        fetch_fn: Callable that returns a raw ``pd.DataFrame``.
        table_name: Target database table.
        data_type: Label passed to validate / transform.

    Returns:
        A result dict with ``name``, ``fetched``, ``loaded``, ``status``,
        and optional ``error``.
    """
    result: Dict[str, Any] = {
        "name": name,
        "fetched": 0,
        "loaded": 0,
        "status": "success",
        "error": None,
    }

    try:
        logger.info("=" * 60)
        logger.info(f"Processing: {name}")
        logger.info("=" * 60)

        # Step 1 — Fetch
        df = fetch_fn()
        result["fetched"] = len(df)

        if df.empty:
            logger.warning(f"No data fetched for {name}")
            result["status"] = "no_data"
            return result

        # Step 2 — Validate
        df = validate_dataframe(df, data_type)

        # Step 3 — Transform
        df = transform_dataframe(df, data_type)

        # Step 4 — Load
        with get_session() as session:
            rows_loaded = load_to_database(df, table_name, session)
            result["loaded"] = rows_loaded

        logger.info(
            f"Completed {name}: "
            f"{result['fetched']} fetched → {result['loaded']} loaded"
        )

    except Exception as exc:
        logger.error(f"Failed to process {name}: {exc}", exc_info=True)
        result["status"] = "error"
        result["error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

# Category definitions:  (display name, fetch function, table, data_type)
_CATEGORIES: List[Tuple[str, Callable, str, str]] = [
    (
        "US Equities (15 large-cap stocks)",
        fetch_stock_prices,
        "stock_prices",
        "stocks",
    ),
    (
        "Market Indices (S&P 500, Nasdaq-100)",
        fetch_index_prices,
        "index_prices",
        "indices",
    ),
    (
        "Volatility Indices (VIX, VXN)",
        fetch_volatility_data,
        "volatility_data",
        "volatility",
    ),
    (
        "Commodities (Gold, Silver, Oil, Gas)",
        fetch_commodity_data,
        "commodity_prices",
        "commodities",
    ),
    (
        "Forex (EUR/USD, USD/JPY, GBP/USD)",
        fetch_forex_data,
        "forex_prices",
        "forex",
    ),
]


def run_pipeline() -> None:
    """
    Run the complete ETL pipeline.

    1. Initialise logging and database schema.
    2. For each data category, run Fetch → Validate → Transform → Load.
    3. Print a summary report.
    """
    setup_logging()

    logger.info("=" * 70)
    logger.info("QUANT RISK FORECAST — ETL PIPELINE STARTED")
    logger.info("=" * 70)

    start_time = time.time()

    # Ensure tables exist
    initialize_database()

    # Process each category
    results: List[Dict[str, Any]] = []
    for name, fetch_fn, table_name, data_type in _CATEGORIES:
        result = _process_category(name, fetch_fn, table_name, data_type)
        results.append(result)

    # ----- Summary report --------------------------------------------------
    elapsed = time.time() - start_time

    logger.info("=" * 70)
    logger.info("PIPELINE SUMMARY")
    logger.info("=" * 70)

    for r in results:
        icon = (
            "✓" if r["status"] == "success"
            else "✗" if r["status"] == "error"
            else "○"
        )
        logger.info(
            f"  {icon} {r['name']}: "
            f"fetched={r['fetched']:,}, loaded={r['loaded']:,}, "
            f"status={r['status']}"
        )
        if r.get("error"):
            logger.info(f"    Error: {r['error']}")

    logger.info(f"Total elapsed time: {elapsed:.1f}s")
    logger.info("=" * 70)
    logger.info("ETL PIPELINE COMPLETED")
    logger.info("=" * 70)
