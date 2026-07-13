"""
Dataset persistence module.

Saves processed datasets as Parquet files along with metadata:
    * train.parquet, validation.parquet, test.parquet
    * metadata.json — feature count, window length, split dates, etc.
"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from config.settings import PROJECT_ROOT, settings

logger = logging.getLogger("quant_risk.fe.save_dataset")

# Default output directory
OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, "processed_data")


def save_splits(
    splits: Dict[str, pd.DataFrame],
    output_dir: str = OUTPUT_DIR,
) -> Dict[str, str]:
    """
    Save train / validation / test DataFrames as Parquet files.

    Args:
        splits: Dictionary with keys ``"train"``, ``"validation"``,
                ``"test"``, each mapping to a DataFrame.
        output_dir: Directory to save files.

    Returns:
        Dictionary mapping split name to file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    for split_name, df in splits.items():
        filepath = os.path.join(output_dir, f"{split_name}.parquet")
        df.to_parquet(filepath, index=False, engine="pyarrow")
        paths[split_name] = filepath
        logger.info(
            f"Saved {split_name}: {len(df):,} rows → {filepath}"
        )

    return paths


def save_metadata(
    feature_names: List[str],
    label_columns: List[str],
    splits: Dict[str, pd.DataFrame],
    output_dir: str = OUTPUT_DIR,
    scaler_path: Optional[str] = None,
) -> str:
    """
    Save pipeline metadata to JSON.

    Args:
        feature_names: List of feature column names.
        label_columns: List of label column names.
        splits: Dictionary of split DataFrames (for date range info).
        output_dir: Directory to save the file.
        scaler_path: Path to the saved scaler file.

    Returns:
        Path to the saved metadata file.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Extract date ranges from splits
    date_ranges: Dict[str, Dict[str, str]] = {}
    for split_name, df in splits.items():
        if "target_date" in df.columns and len(df) > 0:
            dates = pd.to_datetime(df["target_date"])
            date_ranges[split_name] = {
                "start": dates.min().isoformat(),
                "end": dates.max().isoformat(),
                "count": len(df),
            }

    metadata = {
        "created_at": datetime.now().isoformat(),
        "window_length": settings.WINDOW_LENGTH,
        "label_horizon": settings.LABEL_HORIZON,
        "feature_count": len(feature_names),
        "label_columns": label_columns,
        "date_ranges": date_ranges,
        "scaler_path": scaler_path,
        "start_date": settings.START_DATE,
        "end_date": settings.END_DATE,
    }

    filepath = os.path.join(output_dir, "metadata.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info(f"Metadata saved: {filepath}")
    return filepath
