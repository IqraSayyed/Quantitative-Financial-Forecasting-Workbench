"""
PEFT dataset generator.

Splits labeled daily windows into four PEFT-ready datasets:
    * General — all windows
    * Bull    — expert_label == "bull"
    * Bear    — expert_label == "bear"
    * Crisis  — expert_label == "crisis"

Each dataset is saved as chronological train / validation / test Parquet
files under ``datasets/{expert_name}/``.
"""

import logging
import os
from typing import Dict

import pandas as pd

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.dataset_generator")


def generate_peft_datasets(
    labeled_daily_df: pd.DataFrame,
    output_dir: str = None,
) -> Dict[str, Dict[str, str]]:
    """
    Generate four PEFT datasets from all labeled daily windows.
    Splits the data chronologically into train/validation/test *after* filtering.

    Args:
        labeled_daily_df: The complete, labeled daily window DataFrame.
        output_dir: Root directory for datasets. Defaults to
                    ``config.DATASET_DIR``.

    Returns:
        Nested dictionary mapping dataset name → split name → file path.
    """
    output_dir = output_dir or config.DATASET_DIR
    result: Dict[str, Dict[str, str]] = {}

    # The four datasets to produce
    expert_filters = {
        "general": None,           # all windows
        "bull": "bull",
        "bear": "bear",
        "crisis": "crisis",
    }

    # Determine date column for splitting
    date_col = "target_date" if "target_date" in labeled_daily_df.columns else "window_end_date"
    
    # Pre-calculate boolean masks for splits
    train_mask = labeled_daily_df[date_col] <= config.TRAIN_END_DATE
    val_mask = (labeled_daily_df[date_col] > config.TRAIN_END_DATE) & (labeled_daily_df[date_col] <= config.VAL_END_DATE)
    test_mask = labeled_daily_df[date_col] > config.VAL_END_DATE

    for dataset_name, expert_filter in expert_filters.items():
        ds_dir = os.path.join(output_dir, dataset_name)
        os.makedirs(ds_dir, exist_ok=True)
        result[dataset_name] = {}

        if expert_filter is not None:
            expert_mask = labeled_daily_df["expert_label"] == expert_filter
        else:
            expert_mask = pd.Series(True, index=labeled_daily_df.index)

        # Create splits
        splits = {
            "train": labeled_daily_df[expert_mask & train_mask].copy(),
            "validation": labeled_daily_df[expert_mask & val_mask].copy(),
            "test": labeled_daily_df[expert_mask & test_mask].copy(),
        }

        for split_name, split_df in splits.items():
            # general → train.parquet  (unprefixed, matches dataloader.py)
            # bear/bull/crisis → bear_train.parquet  (prefixed, matches disk layout)
            if dataset_name == "general":
                filename = f"{split_name}.parquet"
            else:
                filename = f"{dataset_name}_{split_name}.parquet"
            filepath = os.path.join(ds_dir, filename)
            split_df.to_parquet(filepath, index=False, engine="pyarrow")
            result[dataset_name][split_name] = filepath

            logger.info(
                f"  {dataset_name}/{split_name}: "
                f"{len(split_df):,} rows → {filepath}"
            )

    # Summary
    for ds_name in expert_filters:
        total = sum(
            len(pd.read_parquet(result[ds_name][s]))
            for s in ("train", "validation", "test")
        )
        logger.info(f"Dataset '{ds_name}': {total:,} total samples")

    return result
