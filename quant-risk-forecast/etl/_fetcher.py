"""
Common data-fetching utilities shared by all ``fetch_*`` modules.

Centralises yfinance download logic, column standardisation, and retry
behaviour so the individual fetch modules stay thin and DRY.
"""

import logging
from typing import List

import pandas as pd
import yfinance as yf
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

logger = logging.getLogger("quant_risk.fetcher")


# ---------------------------------------------------------------------------
# Column helpers
# ---------------------------------------------------------------------------

def standardize_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Flatten and normalise a yfinance DataFrame.

    * Drops the ``Ticker`` level from MultiIndex columns (yfinance ≥ 0.2.40).
    * Resets the ``Date`` index to a regular column.
    * Lower-cases and underscores all column names.
    * Adds a ``ticker`` column.

    Args:
        df: Raw yfinance output.
        ticker: Ticker symbol to attach.

    Returns:
        Standardised DataFrame with flat columns.
    """
    if df.empty:
        return df

    # Handle MultiIndex columns produced by recent yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(level=1)

    df = df.reset_index()
    df.columns = [
        str(col).strip().lower().replace(" ", "_") for col in df.columns
    ]
    df["ticker"] = ticker
    return df


# ---------------------------------------------------------------------------
# Single-ticker download with retries
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(
        (ConnectionError, TimeoutError, OSError)
    ),
    reraise=True,
)
def _download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download raw OHLCV data from yfinance (retried on network errors).

    ``auto_adjust=False`` is explicit: newer yfinance releases default it to
    ``True``, which drops the ``Adj Close`` column and would silently remove
    corporate-action-adjusted prices from the pipeline.
    """
    return yf.download(
        ticker, start=start, end=end, progress=False, auto_adjust=False
    )


def fetch_single_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch and standardise data for a single ticker.

    Args:
        ticker: yfinance ticker symbol (e.g. ``RELIANCE.NS``).
        start: Start date ``YYYY-MM-DD``.
        end: End date ``YYYY-MM-DD``.

    Returns:
        Standardised DataFrame, or an empty DataFrame on failure.
    """
    logger.info(f"Downloading {ticker} …")
    data = _download(ticker, start, end)

    if data.empty:
        logger.warning(f"No data returned for {ticker}")
        return pd.DataFrame()

    df = standardize_columns(data, ticker)
    logger.info(f"Downloaded {len(df)} rows for {ticker}")
    return df


# ---------------------------------------------------------------------------
# Multi-ticker fetcher
# ---------------------------------------------------------------------------

def fetch_tickers(
    tickers: List[str],
    start: str,
    end: str,
    category: str,
) -> pd.DataFrame:
    """
    Fetch data for multiple tickers, handling failures gracefully.

    Each ticker is fetched independently so a failure on one does **not**
    prevent the remaining tickers from being processed.

    Args:
        tickers: List of yfinance ticker symbols.
        start: Start date ``YYYY-MM-DD``.
        end: End date ``YYYY-MM-DD``.
        category: Human-readable category name for logging.

    Returns:
        Combined DataFrame across all successfully fetched tickers.
    """
    logger.info(
        f"Fetching {category} for {len(tickers)} tickers "
        f"from {start} to {end}"
    )

    all_data: List[pd.DataFrame] = []
    failed: List[str] = []

    for ticker in sorted(tickers):
        try:
            df = fetch_single_ticker(ticker, start, end)
            if not df.empty:
                all_data.append(df)
        except Exception as exc:
            logger.error(
                f"Failed to fetch {ticker}: {exc}", exc_info=True
            )
            failed.append(ticker)

    if failed:
        logger.warning(
            f"Failed tickers ({len(failed)}): {failed}"
        )

    if not all_data:
        logger.warning(f"No {category} data fetched")
        return pd.DataFrame()

    combined = pd.concat(all_data, ignore_index=True)
    logger.info(f"Total {category} rows fetched: {len(combined)}")
    return combined
