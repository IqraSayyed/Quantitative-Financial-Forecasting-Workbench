"""
Application settings loaded from environment variables.

Uses pydantic-settings to parse and validate configuration from a .env file.
All configurable parameters (database URL, date range, log level) are
centralised here so the rest of the codebase imports a single ``settings``
instance.
"""

import os
from datetime import date
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings


# ---------------------------------------------------------------------------
# Project root path (one level above this file's directory)
# ---------------------------------------------------------------------------
PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Ticker lists
# ---------------------------------------------------------------------------

# NIFTY50 component stocks (NSE symbols with .NS suffix for yfinance)
NIFTY50_TICKERS: List[str] = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BPCL.NS", "BHARTIARTL.NS", "BRITANNIA.NS", "CIPLA.NS",
    "COALINDIA.NS", "DIVISLAB.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS",
    "ITC.NS", "INDUSINDBK.NS", "INFY.NS", "JSWSTEEL.NS",
    "KOTAKBANK.NS", "LT.NS", "M&M.NS", "MARUTI.NS",
    "NTPC.NS", "NESTLEIND.NS", "ONGC.NS", "POWERGRID.NS",
    "RELIANCE.NS", "SBILIFE.NS", "SHRIRAMFIN.NS", "SBIN.NS",
    "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS", "TATAMOTORS.NS",
    "TATASTEEL.NS", "TECHM.NS", "TITAN.NS", "ULTRACEMCO.NS",
    "WIPRO.NS", "TRENT.NS",
]

# BANKNIFTY component stocks
BANKNIFTY_TICKERS: List[str] = [
    "AXISBANK.NS", "BANDHANBNK.NS", "BANKBARODA.NS", "FEDERALBNK.NS",
    "HDFCBANK.NS", "ICICIBANK.NS", "IDFCFIRSTB.NS", "INDUSINDBK.NS",
    "KOTAKBANK.NS", "PNB.NS", "SBIN.NS", "AUBANK.NS",
]

# Market indices
INDEX_TICKERS: List[str] = [
    "^NSEI",       # NIFTY 50
    "^NSEBANK",    # BANK NIFTY
    "^BSESN",      # SENSEX
]

# India VIX
VIX_TICKER: str = "^INDIAVIX"

# Macro-economic tickers
MACRO_TICKERS: List[str] = [
    "USDINR=X",    # USD / INR exchange rate
    "^TNX",        # US 10-Year Treasury Yield
    "GC=F",        # Gold Futures
    "CL=F",        # Crude Oil Futures (WTI)
]


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """Application settings validated and loaded from ``.env``."""

    DATABASE_URL: str = Field(
        ..., description="Neon PostgreSQL connection string"
    )
    START_DATE: str = Field(
        default="2010-01-01",
        description="Earliest date to fetch historical data (YYYY-MM-DD)",
    )
    END_DATE: str = Field(
        default_factory=lambda: date.today().isoformat(),
        description="Latest date to fetch historical data (YYYY-MM-DD)",
    )
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Python logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    BATCH_SIZE: int = Field(
        default=1000,
        description="Number of rows per batch insert into the database",
    )

    model_config = {
        "env_file": os.path.join(PROJECT_ROOT, ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Singleton instance – import this everywhere.
settings = Settings()
