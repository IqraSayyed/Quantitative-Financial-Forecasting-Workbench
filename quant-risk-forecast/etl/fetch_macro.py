"""
Fetch daily macro-economic indicator data.

Downloads USDINR exchange rate, US 10-Year Treasury Yield, Gold Futures,
and Crude Oil Futures from yfinance.
"""

import logging
from typing import List, Optional

import pandas as pd

from config.settings import MACRO_TICKERS, settings
from etl._fetcher import fetch_tickers

logger = logging.getLogger("quant_risk.fetch_macro")


def fetch_macro_data(
    tickers: Optional[List[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily macro-economic data.

    Args:
        tickers: Override the default macro ticker list.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).

    Returns:
        DataFrame with columns:
        ``date, open, high, low, close, adj_close, volume, ticker``.
    """
    return fetch_tickers(
        tickers=tickers or MACRO_TICKERS,
        start=start or settings.START_DATE,
        end=end or settings.END_DATE,
        category="macro data",
    )
