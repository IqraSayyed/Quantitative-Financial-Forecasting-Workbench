"""
Fetch daily OHLCV data for commodity futures.

Downloads Gold, Silver, WTI Crude Oil, and Natural Gas futures from yfinance.
"""

import logging
from typing import List, Optional

import pandas as pd

from config.settings import COMMODITY_TICKERS, settings
from etl._fetcher import fetch_tickers

logger = logging.getLogger("quant_risk.fetch_commodities")


def fetch_commodity_data(
    tickers: Optional[List[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV data for commodity futures.

    Args:
        tickers: Override the default commodity ticker list.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).

    Returns:
        DataFrame with columns:
        ``date, open, high, low, close, adj_close, volume, ticker``.
    """
    return fetch_tickers(
        tickers=tickers or COMMODITY_TICKERS,
        start=start or settings.START_DATE,
        end=end or settings.END_DATE,
        category="commodity prices",
    )
