"""
Controlled market-data seeding / refresh for the Quant Risk Forecast platform.

This script is the ONLY place external market data is downloaded. The API and
services never fetch data on a request; they read the persisted Parquet store
(written here) or a configured PostgreSQL database.

Downloaded observations are validated before persistence:
- required OHLCV columns present,
- ISO dates, unique (ticker, date) rows,
- non-finite and non-positive closes rejected (never interpolated or filled),
- per-asset minimum observation count enforced.

Usage::

    # Refresh the local dataset in data/market_data.parquet
    python scripts/seed_market_data.py

    # Report what would be written without touching the dataset
    python scripts/seed_market_data.py --dry-run

    # Restricted universe / window
    python scripts/seed_market_data.py --tickers SPY QQQ --start 2022-01-01 --end 2024-03-28

    # Validate an existing dataset without downloading anything
    python scripts/seed_market_data.py --validate-only
"""

import argparse
import logging
import os
import sys
from typing import List, Optional

import numpy as np
import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.settings import (  # noqa: E402
    PROJECT_ROOT,
    US_EQUITY_TICKERS,
    INDEX_TICKERS,
    VOLATILITY_TICKERS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("seed_market_data")

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_PARQUET_PATH = os.path.join(DATA_DIR, "market_data.parquet")

# Explicit seeding universe: configured equity/index/volatility universes plus
# the tradable ETFs and crypto pair used by the workbench.
EXTRA_TICKERS: List[str] = ["SPY", "QQQ", "BTC-USD"]
SEED_UNIVERSE: List[str] = list(
    dict.fromkeys(US_EQUITY_TICKERS + INDEX_TICKERS + VOLATILITY_TICKERS + EXTRA_TICKERS)
)

DEFAULT_START_DATE = "2020-01-01"
DEFAULT_END_DATE = "2024-04-01"

REQUIRED_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]
MIN_OBSERVATIONS = 30


def validate_dataset(df: pd.DataFrame, source: str = "dataset") -> pd.DataFrame:
    """
    Validate and normalise an OHLCV dataset. Invalid rows are dropped and
    reported; nothing is imputed.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing required columns: {', '.join(missing)}")

    work = df.copy()
    original_rows = len(work)

    work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in PRICE_COLUMNS + ["volume"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=["ticker", "date", "close"])
    close = work["close"].to_numpy(dtype=np.float64)
    work = work[np.isfinite(close) & (close > 0)]

    for col in PRICE_COLUMNS:
        values = work[col].to_numpy(dtype=np.float64)
        work.loc[~np.isfinite(values), col] = np.nan

    work = work.sort_values(["ticker", "date"], kind="mergesort")
    work = work.drop_duplicates(subset=["ticker", "date"], keep="last").reset_index(drop=True)

    dropped = original_rows - len(work)
    if dropped:
        logger.warning(f"{source}: dropped {dropped} unusable observation(s).")

    usable = []
    for ticker, sub in work.groupby("ticker", sort=True):
        if len(sub) < MIN_OBSERVATIONS:
            logger.warning(
                f"{source}: skipping {ticker} with only {len(sub)} observations "
                f"(minimum {MIN_OBSERVATIONS})."
            )
            continue
        usable.append(ticker)
    work = work[work["ticker"].isin(usable)].reset_index(drop=True)

    if work.empty:
        raise ValueError(f"{source}: no usable observations remain after validation.")
    return work


def report_coverage(df: pd.DataFrame) -> None:
    """Log per-asset coverage so unequal histories are explicit."""
    coverage = df.groupby("ticker")["date"].agg(["min", "max", "count"])
    logger.info(f"Coverage for {len(coverage)} assets ({len(df)} observations):")
    for ticker, row in coverage.iterrows():
        logger.info(f"  {ticker:8s} {row['min']} -> {row['max']}  ({row['count']} bars)")


def fetch(symbols: List[str], start: str, end: str) -> pd.DataFrame:
    """Download daily bars for the explicit seeding universe."""
    import yfinance as yf

    frames = []
    for symbol in symbols:
        try:
            logger.info(f"Fetching {symbol} ({start} -> {end}) ...")
            frame = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=False)
            if frame.empty:
                logger.warning(f"No data returned for {symbol}; skipping.")
                continue

            frame = frame.reset_index()
            date_col = "Date" if "Date" in frame.columns else "Datetime"
            frame["date"] = pd.to_datetime(frame[date_col]).dt.strftime("%Y-%m-%d")
            frame["ticker"] = symbol.upper()
            frame = frame.rename(columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            })
            if "adj_close" not in frame.columns:
                frame["adj_close"] = frame["close"]

            frames.append(frame[REQUIRED_COLUMNS])
        except Exception as exc:
            logger.error(f"Error fetching {symbol}: {exc}")

    if not frames:
        raise RuntimeError("No data fetched for any requested symbol.")
    return pd.concat(frames, ignore_index=True)


def write_atomic(df: pd.DataFrame, path: str) -> None:
    """Persist the dataset atomically so a failed write cannot corrupt it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Seed/validate the local market dataset.")
    parser.add_argument("--tickers", nargs="+", default=SEED_UNIVERSE, help="Symbols to refresh.")
    parser.add_argument("--start", default=DEFAULT_START_DATE, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", default=DEFAULT_END_DATE, help="End date (YYYY-MM-DD).")
    parser.add_argument("--output", default=DEFAULT_PARQUET_PATH, help="Parquet output path.")
    parser.add_argument("--dry-run", action="store_true", help="Fetch and validate without writing.")
    parser.add_argument("--validate-only", action="store_true", help="Validate --output without downloading.")
    args = parser.parse_args(argv)

    if args.validate_only:
        if not os.path.exists(args.output):
            logger.error(f"Dataset not found: {args.output}")
            return 1
        validated = validate_dataset(pd.read_parquet(args.output), source=args.output)
        report_coverage(validated)
        logger.info("Validation passed.")
        return 0

    raw = fetch(args.tickers, args.start, args.end)
    validated = validate_dataset(raw, source="download")
    report_coverage(validated)

    if args.dry_run:
        logger.info("Dry run: no data written.")
        return 0

    write_atomic(validated, args.output)
    logger.info(f"Persisted {len(validated)} validated observations to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
