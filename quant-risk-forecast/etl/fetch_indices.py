"""
Fetch daily OHLCV data for market indices.

Downloads historical data for NIFTY50, BANKNIFTY, and SENSEX indices.
"""

import logging
from typing import List, Optional

import pandas as pd

from config.settings import INDEX_TICKERS, settings
from etl._fetcher import fetch_tickers

logger = logging.getLogger("quant_risk.fetch_indices")


def fetch_index_prices(
    tickers: Optional[List[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV data for market indices.

    Args:
        tickers: Override the default index list.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).

    Returns:
        DataFrame with columns:
        ``date, open, high, low, close, adj_close, volume, ticker``.
    """
    return fetch_tickers(
        tickers=tickers or INDEX_TICKERS,
        start=start or settings.START_DATE,
        end=end or settings.END_DATE,
        category="index prices",
    )
