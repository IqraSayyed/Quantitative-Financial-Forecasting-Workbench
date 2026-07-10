"""
Fetch daily OHLCV data for individual stocks.

Downloads historical price data for all NIFTY50 and BANKNIFTY component
stocks using yfinance.  Duplicates between the two index lists are
removed before fetching.
"""

import logging
from typing import List, Optional

import pandas as pd

from config.settings import (
    NIFTY50_TICKERS,
    BANKNIFTY_TICKERS,
    settings,
)
from etl._fetcher import fetch_tickers

logger = logging.getLogger("quant_risk.fetch_prices")


def fetch_stock_prices(
    tickers: Optional[List[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV data for NIFTY50 + BANKNIFTY component stocks.

    Args:
        tickers: Override the default stock list.
        start: Start date (YYYY-MM-DD).  Defaults to ``settings.START_DATE``.
        end: End date (YYYY-MM-DD).  Defaults to ``settings.END_DATE``.

    Returns:
        DataFrame with columns:
        ``date, open, high, low, close, adj_close, volume, ticker``.
    """
    if tickers is None:
        tickers = list(set(NIFTY50_TICKERS + BANKNIFTY_TICKERS))

    return fetch_tickers(
        tickers=tickers,
        start=start or settings.START_DATE,
        end=end or settings.END_DATE,
        category="stock prices",
    )
