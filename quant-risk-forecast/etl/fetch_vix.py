"""
Fetch daily India VIX data.

Downloads the India VIX (``^INDIAVIX``) from yfinance.
"""

import logging
from typing import Optional

import pandas as pd

from config.settings import VIX_TICKER, settings
from etl._fetcher import fetch_tickers

logger = logging.getLogger("quant_risk.fetch_vix")


def fetch_vix_data(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily India VIX data.

    Args:
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).

    Returns:
        DataFrame with columns: ``date, open, high, low, close, ticker``.
    """
    return fetch_tickers(
        tickers=[VIX_TICKER],
        start=start or settings.START_DATE,
        end=end or settings.END_DATE,
        category="India VIX",
    )
