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
# Ticker lists — US Market Universe
# ---------------------------------------------------------------------------

# US large-cap equities
US_EQUITY_TICKERS: List[str] = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META",
    "AMZN", "WMT", "JPM", "BAC", "JNJ",
    "UNH", "XOM", "CVX", "CAT", "AMD",
]

# US-listed ETFs used by the portfolio workspace. These are real fund prices
# (not index levels) and are stored in the same OHLCV table as equities.
ETF_TICKERS: List[str] = [
    "SPY",      # SPDR S&P 500 ETF Trust
    "QQQ",      # Invesco QQQ Trust (Nasdaq-100)
    "GLD",      # SPDR Gold Shares
]

# Market indices
INDEX_TICKERS: List[str] = [
    "^GSPC",    # S&P 500
    "^NDX",     # Nasdaq-100
]

# Volatility indices
VOLATILITY_TICKERS: List[str] = [
    "^VIX",     # CBOE Volatility Index
    "^VXN",     # CBOE Nasdaq-100 Volatility Index
]

# Commodity futures
COMMODITY_TICKERS: List[str] = [
    "GC=F",     # Gold Futures
    "SI=F",     # Silver Futures
    "CL=F",     # WTI Crude Oil Futures
    "NG=F",     # Natural Gas Futures
]

# Forex pairs
FOREX_TICKERS: List[str] = [
    "EURUSD=X",   # EUR / USD
    "JPY=X",      # USD / JPY
    "GBPUSD=X",   # GBP / USD
]

# Market-context tickers — used for Level 2 (rich) feature generation
MARKET_CONTEXT_TICKERS: List[str] = (
    INDEX_TICKERS + VOLATILITY_TICKERS + COMMODITY_TICKERS + FOREX_TICKERS
)


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """Application settings validated and loaded from ``.env``."""

    DATABASE_URL: str = Field(
        default=os.environ.get("DATABASE_URL", ""),
        description="Neon PostgreSQL connection string",
    )
    START_DATE: str = Field(
        default="1995-01-01",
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
    WINDOW_LENGTH: int = Field(
        default=120,
        description="Sliding window length in trading days for feature engineering",
    )
    LABEL_HORIZON: int = Field(
        default=20,
        description="Forward-looking horizon in trading days for label generation",
    )
    DAILY_STRIDE: int = Field(
        default=1,
        description="Stride for daily windows (TimesFM PEFT training)",
    )
    MONTHLY_STRIDE: int = Field(
        default=21,
        description="Stride for monthly windows (Market Regime Detection)",
    )

    model_config = {
        "env_file": os.path.join(PROJECT_ROOT, ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Singleton instance – import this everywhere.
settings = Settings()
