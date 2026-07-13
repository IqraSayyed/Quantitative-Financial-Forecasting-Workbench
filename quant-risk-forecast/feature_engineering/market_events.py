"""
Market events metadata generator.

Creates ``processed_data/market_events.csv`` with major historical market
events. This is METADATA ONLY — not used for training. Future modules will
use it for evaluation overlays and regime validation.
"""

import logging
import os

import pandas as pd

from config.settings import PROJECT_ROOT

logger = logging.getLogger("quant_risk.fe.market_events")

# Default output directory
OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, "processed_data")

# Major market events (start_date, end_date, event_name, category)
_MARKET_EVENTS = [
    ("1997-07-02", "1998-01-31", "Asian Financial Crisis", "Crisis"),
    ("2000-03-10", "2000-03-10", "Dot-com Bubble Peak", "Bubble"),
    ("2000-03-11", "2002-10-09", "Dot-com Crash", "Crash"),
    ("2001-09-11", "2001-09-21", "September 11 Attacks", "Crisis"),
    ("2007-10-09", "2009-03-09", "Global Financial Crisis", "Crash"),
    ("2010-05-06", "2010-05-06", "Flash Crash", "Crash"),
    ("2011-07-01", "2012-01-01", "European Debt Crisis", "Crisis"),
    ("2020-02-20", "2020-03-23", "COVID Crash", "Crash"),
    ("2022-01-03", "2022-10-12", "Inflation / Bear Market", "Bear"),
    ("2023-03-08", "2023-05-01", "SVB Banking Crisis", "Crisis"),
    ("2024-01-01", "2025-12-31", "AI Bull Market", "Bull"),
]


def generate_market_events_csv(
    output_dir: str = OUTPUT_DIR,
) -> str:
    """
    Generate the market events metadata CSV.

    This file is used by downstream modules for evaluation and
    visualization only — it is never used as training input.

    Args:
        output_dir: Directory to save the file.

    Returns:
        Path to the saved CSV file.
    """
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(
        _MARKET_EVENTS,
        columns=["start_date", "end_date", "event", "category"],
    )
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])

    filepath = os.path.join(output_dir, "market_events.csv")
    df.to_csv(filepath, index=False)

    logger.info(f"Market events saved: {filepath} ({len(df)} events)")
    return filepath
