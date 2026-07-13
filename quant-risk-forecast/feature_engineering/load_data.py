"""
Load raw market data from Neon PostgreSQL.

Reads all five database tables (stock_prices, index_prices, volatility_data,
commodity_prices, forex_prices) and returns them as a dictionary of DataFrames.
"""

import logging
from typing import Dict

import pandas as pd
from sqlalchemy import text

from config.database import engine

logger = logging.getLogger("quant_risk.fe.load_data")

# Tables to load and their human-readable labels
_TABLES: Dict[str, str] = {
    "stock_prices": "equities",
    "index_prices": "indices",
    "volatility_data": "volatility",
    "commodity_prices": "commodities",
    "forex_prices": "forex",
}


def load_all_tables() -> Dict[str, pd.DataFrame]:
    """
    Read all market data tables from Neon PostgreSQL.

    Returns:
        Dictionary keyed by table name, each value a DataFrame with columns
        ``ticker, date, open, high, low, close, adj_close, volume``.
    """
    data: Dict[str, pd.DataFrame] = {}

    with engine.connect() as conn:
        for table_name, label in _TABLES.items():
            logger.info(f"Loading {label} from {table_name} …")

            query = text(
                f"SELECT ticker, date, open, high, low, close, "
                f"adj_close, volume FROM {table_name} ORDER BY date"
            )
            df = pd.read_sql(query, conn, parse_dates=["date"])

            if df.empty:
                logger.warning(f"No data found in {table_name}")
            else:
                logger.info(
                    f"  Loaded {len(df):,} rows, "
                    f"{df['ticker'].nunique()} tickers, "
                    f"date range: {df['date'].min()} → {df['date'].max()}"
                )

            data[table_name] = df

    total_rows = sum(len(df) for df in data.values())
    logger.info(f"Total rows loaded: {total_rows:,}")
    return data
