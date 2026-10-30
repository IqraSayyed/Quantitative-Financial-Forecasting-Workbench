"""
Fetch daily OHLCV data for US equities.

Downloads historical price data for the 15 US large-cap stocks using
yfinance.
"""

import logging
from typing import List, Optional

import pandas as pd

from config.settings import ETF_TICKERS, US_EQUITY_TICKERS, settings
from etl._fetcher import fetch_tickers

logger = logging.getLogger("quant_risk.fetch_prices")


def fetch_stock_prices(
    tickers: Optional[List[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV data for US large-cap equities.

    Args:
        tickers: Override the default stock list.
        start: Start date (YYYY-MM-DD).  Defaults to ``settings.START_DATE``.
        end: End date (YYYY-MM-DD).  Defaults to ``settings.END_DATE``.

    Returns:
        DataFrame with columns:
        ``date, open, high, low, close, adj_close, volume, ticker``.
    """
    return fetch_tickers(
        # ETFs are fetched alongside equities: the portfolio workspace needs
        # real fund prices for SPY/QQQ/GLD, and both live in ``stock_prices``.
        tickers=tickers or (US_EQUITY_TICKERS + ETF_TICKERS),
        start=start or settings.START_DATE,
        end=end or settings.END_DATE,
        category="US equity prices",
    )
