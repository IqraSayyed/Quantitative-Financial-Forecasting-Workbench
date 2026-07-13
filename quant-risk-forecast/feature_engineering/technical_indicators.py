"""
Level 2 technical indicators for market-context assets.

Generates rich features ONLY for market-context assets (indices, volatility
indices, commodities, forex) — not for individual equities.

Market-context assets:
    S&P 500, Nasdaq-100, VIX, VXN, Gold, Silver, Oil, Gas,
    EUR/USD, USD/JPY, GBP/USD

Features generated:
    Trend:       SMA(20, 50, 200), EMA(20, 50)
    Momentum:    RSI(14), MACD(12,26,9), Momentum(10), Rate of Change(10)
    Volatility:  ATR(14), Historical Volatility(60)
    Statistical: Rolling Mean(20), Rolling Std(20), Rolling Variance(20),
                 Skewness(60), Kurtosis(60)

All computed with pure NumPy/Pandas — no TA-Lib dependency.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

from config.settings import MARKET_CONTEXT_TICKERS

logger = logging.getLogger("quant_risk.fe.technical_indicators")


# ---------------------------------------------------------------------------
# Trend indicators
# ---------------------------------------------------------------------------

def _add_sma(
    df: pd.DataFrame, ticker: str, windows: List[int],
) -> pd.DataFrame:
    """Add Simple Moving Averages."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df
    for w in windows:
        df[f"{ticker}_sma_{w}"] = df[close_col].rolling(window=w).mean()
    return df


def _add_ema(
    df: pd.DataFrame, ticker: str, spans: List[int],
) -> pd.DataFrame:
    """Add Exponential Moving Averages."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df
    for s in spans:
        df[f"{ticker}_ema_{s}"] = df[close_col].ewm(span=s, adjust=False).mean()
    return df


# ---------------------------------------------------------------------------
# Momentum indicators
# ---------------------------------------------------------------------------

def _add_rsi(
    df: pd.DataFrame, ticker: str, period: int = 14,
) -> pd.DataFrame:
    """Add Relative Strength Index."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df

    delta = df[close_col].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df[f"{ticker}_rsi"] = 100 - (100 / (1 + rs))
    return df


def _add_macd(
    df: pd.DataFrame,
    ticker: str,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Add MACD, Signal line, and Histogram."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df

    ema_fast = df[close_col].ewm(span=fast, adjust=False).mean()
    ema_slow = df[close_col].ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    df[f"{ticker}_macd"] = macd_line
    df[f"{ticker}_macd_signal"] = signal_line
    df[f"{ticker}_macd_hist"] = macd_line - signal_line
    return df


def _add_momentum(
    df: pd.DataFrame, ticker: str, period: int = 10,
) -> pd.DataFrame:
    """Add Momentum (price difference over period)."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df
    df[f"{ticker}_momentum"] = df[close_col] - df[close_col].shift(period)
    return df


def _add_roc(
    df: pd.DataFrame, ticker: str, period: int = 10,
) -> pd.DataFrame:
    """Add Rate of Change."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df
    df[f"{ticker}_roc"] = df[close_col].pct_change(periods=period) * 100
    return df


# ---------------------------------------------------------------------------
# Volatility indicators
# ---------------------------------------------------------------------------

def _add_atr(
    df: pd.DataFrame, ticker: str, period: int = 14,
) -> pd.DataFrame:
    """Add Average True Range."""
    high_col = f"{ticker}_high"
    low_col = f"{ticker}_low"
    close_col = f"{ticker}_close"

    required = [high_col, low_col, close_col]
    if not all(c in df.columns for c in required):
        return df

    prev_close = df[close_col].shift(1)
    tr = pd.concat([
        df[high_col] - df[low_col],
        (df[high_col] - prev_close).abs(),
        (df[low_col] - prev_close).abs(),
    ], axis=1).max(axis=1)

    df[f"{ticker}_atr"] = tr.rolling(window=period).mean()
    return df


def _add_historical_volatility(
    df: pd.DataFrame, ticker: str, period: int = 60,
) -> pd.DataFrame:
    """Add annualised historical volatility from log returns."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df

    log_ret = np.log(df[close_col] / df[close_col].shift(1))
    df[f"{ticker}_hist_vol"] = log_ret.rolling(window=period).std() * np.sqrt(252)
    return df


# ---------------------------------------------------------------------------
# Statistical features
# ---------------------------------------------------------------------------

def _add_statistical_features(
    df: pd.DataFrame, ticker: str,
) -> pd.DataFrame:
    """Add rolling statistical features."""
    close_col = f"{ticker}_close"
    if close_col not in df.columns:
        return df

    series = df[close_col]

    df[f"{ticker}_rolling_mean_20"] = series.rolling(20).mean()
    df[f"{ticker}_rolling_std_20"] = series.rolling(20).std()
    df[f"{ticker}_rolling_var_20"] = series.rolling(20).var()
    df[f"{ticker}_skewness_60"] = series.rolling(60).skew()
    df[f"{ticker}_kurtosis_60"] = series.rolling(60).kurt()

    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_level2_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate Level 2 technical indicators for market-context assets.

    These assets describe the broader market regime and receive the full
    suite of technical indicators. Individual equities do NOT get these.

    Args:
        df: Merged wide-form DataFrame.

    Returns:
        DataFrame with Level 2 feature columns appended.
    """
    available = [
        t for t in MARKET_CONTEXT_TICKERS if f"{t}_close" in df.columns
    ]
    logger.info(
        f"Generating Level 2 features for {len(available)} "
        f"market-context assets"
    )

    for ticker in available:
        logger.debug(f"  Processing {ticker} …")

        # Trend
        df = _add_sma(df, ticker, windows=[20, 50, 200])
        df = _add_ema(df, ticker, spans=[20, 50])

        # Momentum
        df = _add_rsi(df, ticker)
        df = _add_macd(df, ticker)
        df = _add_momentum(df, ticker)
        df = _add_roc(df, ticker)

        # Volatility
        df = _add_atr(df, ticker)
        df = _add_historical_volatility(df, ticker)

        # Statistical
        df = _add_statistical_features(df, ticker)

    total_new = len(available) * 19  # ~19 features per context asset
    logger.info(f"Level 2 features added: ~{total_new} columns")
    return df
