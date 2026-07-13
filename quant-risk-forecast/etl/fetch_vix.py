"""
Fetch daily volatility index data.

Downloads VIX (``^VIX``) and VXN (``^VXN``) from yfinance.
"""

import logging
from typing import List, Optional

import pandas as pd

from config.settings import VOLATILITY_TICKERS, settings
from etl._fetcher import fetch_tickers

logger = logging.getLogger("quant_risk.fetch_vix")


def fetch_volatility_data(
    tickers: Optional[List[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily data for volatility indices (VIX, VXN).

    Args:
        tickers: Override the default volatility ticker list.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).

    Returns:
        DataFrame with columns:
        ``date, open, high, low, close, adj_close, volume, ticker``.
    """
    return fetch_tickers(
        tickers=tickers or VOLATILITY_TICKERS,
        start=start or settings.START_DATE,
        end=end or settings.END_DATE,
        category="volatility indices",
    )
