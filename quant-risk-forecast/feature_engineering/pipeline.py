"""
Feature Engineering pipeline orchestrator.

Transforms raw market data from Neon PostgreSQL into model-ready datasets
for downstream regime detection and TimesFM LoRA expert training.

Usage::

    python feature_engineering/pipeline.py

Steps:
    1.  Load data from Neon PostgreSQL (5 tables)
    2.  Merge all assets on trading dates
    3.  Clean data (duplicates, NaN, outliers)
    4.  Level 1 features — equities: daily return, log return, vol, drawdown
    5.  Level 2 features — market-context: full technical indicators
    6.  Market-context returns
    7.  Generate labels (future return, future realised volatility)
    8.  Feature selection (remove constant, NaN-heavy, correlated)
    9.  Selective scaling (StandardScaler on technical indicators only)
    10. Generate sliding windows + window metadata
    11. Split chronologically (train / validation / test)
    12. Save Parquet files + metadata + market events
"""

import logging
import os
import sys
import time

# Ensure the project root is on sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from config.logging_config import setup_logging
from config.settings import PROJECT_ROOT, settings
from feature_engineering.clean_data import clean_dataframe
from feature_engineering.dataset_splitter import split_by_date
from feature_engineering.feature_selection import (
    save_feature_list,
    select_features,
)
from feature_engineering.label_generator import (
    generate_labels,
    get_label_columns,
)
from feature_engineering.load_data import load_all_tables
from feature_engineering.market_events import generate_market_events_csv
from feature_engineering.market_features import add_market_context_returns
from feature_engineering.merge_assets import merge_all_assets
from feature_engineering.price_features import generate_level1_features
from feature_engineering.save_dataset import (
    OUTPUT_DIR,
    save_metadata,
    save_splits,
)
from feature_engineering.scaling import (
    apply_scaler,
    fit_scaler,
    identify_scalable_columns,
    save_scaler,
)
from feature_engineering.technical_indicators import generate_level2_features
from feature_engineering.window_generator import generate_windows

logger = logging.getLogger("quant_risk.fe.pipeline")


def run_feature_pipeline() -> None:
    """
    Run the complete feature engineering pipeline.

    Reads raw data from Neon PostgreSQL and produces model-ready
    Parquet files in ``processed_data/``.
    """
    setup_logging()

    logger.info("=" * 70)
    logger.info("FEATURE ENGINEERING PIPELINE — STARTED")
    logger.info("=" * 70)

    start_time = time.time()

    # ------------------------------------------------------------------
    # Step 1: Load data from PostgreSQL
    # ------------------------------------------------------------------
    logger.info("Step 1/12: Loading data from Neon PostgreSQL …")
    tables = load_all_tables()

    # ------------------------------------------------------------------
    # Step 2: Merge all assets on trading dates
    # ------------------------------------------------------------------
    logger.info("Step 2/12: Merging all assets …")
    merged_df = merge_all_assets(tables)

    # ------------------------------------------------------------------
    # Step 3: Clean data
    # ------------------------------------------------------------------
    logger.info("Step 3/12: Cleaning data …")
    clean_df = clean_dataframe(merged_df)

    # ------------------------------------------------------------------
    # Step 4: Level 1 features (equities)
    # ------------------------------------------------------------------
    logger.info("Step 4/12: Generating Level 1 features (equities) …")
    features_df = generate_level1_features(clean_df)

    # ------------------------------------------------------------------
    # Step 5: Level 2 features (market context)
    # ------------------------------------------------------------------
    logger.info("Step 5/12: Generating Level 2 features (market context) …")
    features_df = generate_level2_features(features_df)

    # ------------------------------------------------------------------
    # Step 6: Market context returns
    # ------------------------------------------------------------------
    logger.info("Step 6/12: Adding market-context returns …")
    features_df = add_market_context_returns(features_df)

    # ------------------------------------------------------------------
    # Step 7: Generate labels
    # ------------------------------------------------------------------
    logger.info("Step 7/12: Generating labels …")
    features_df = generate_labels(features_df)
    label_cols = get_label_columns(features_df)

    # ------------------------------------------------------------------
    # Step 8: Feature selection
    # ------------------------------------------------------------------
    logger.info("Step 8/12: Running feature selection …")
    # Temporarily separate labels before selection (don't drop them)
    label_data = features_df[label_cols].copy()
    non_label_cols = [c for c in features_df.columns if c not in label_cols]
    features_only = features_df[non_label_cols]

    features_only, feature_names = select_features(features_only)

    # Re-attach labels
    features_df = features_only.join(label_data)

    # ------------------------------------------------------------------
    # Step 9: Selective scaling
    # ------------------------------------------------------------------
    logger.info("Step 9/12: Applying selective scaling …")
    scalable_cols, non_scalable_cols = identify_scalable_columns(
        [c for c in features_df.columns if c not in label_cols]
    )
    logger.info(
        f"  Scalable (technical indicators): {len(scalable_cols)} columns\n"
        f"  Non-scalable (returns, prices): {len(non_scalable_cols)} columns"
    )

    # Fit scaler on training period only (up to 2020-12-31)
    train_mask = features_df.index <= "2020-12-31"
    train_data = features_df[train_mask]

    scaler = fit_scaler(train_data, scalable_cols)
    features_df = apply_scaler(features_df, scaler)
    scaler_path = save_scaler(scaler, OUTPUT_DIR)

    # ------------------------------------------------------------------
    # Step 10: Generate sliding windows + metadata
    # ------------------------------------------------------------------
    logger.info("Step 10/12: Generating sliding windows …")
    windows_df, dates_df = generate_windows(features_df)

    # ------------------------------------------------------------------
    # Step 11: Chronological split
    # ------------------------------------------------------------------
    logger.info("Step 11/12: Splitting dataset chronologically …")
    splits = split_by_date(windows_df, date_column="target_date")

    # ------------------------------------------------------------------
    # Step 12: Save everything
    # ------------------------------------------------------------------
    logger.info("Step 12/12: Saving datasets …")

    # Save Parquet files
    save_splits(splits, OUTPUT_DIR)

    # Save feature list
    save_feature_list(feature_names, OUTPUT_DIR)

    # Save metadata
    save_metadata(
        feature_names=feature_names,
        label_columns=label_cols,
        splits=splits,
        output_dir=OUTPUT_DIR,
        scaler_path=scaler_path,
    )

    # Save market events
    generate_market_events_csv(OUTPUT_DIR)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time

    logger.info("=" * 70)
    logger.info("FEATURE ENGINEERING PIPELINE — SUMMARY")
    logger.info("=" * 70)
    logger.info(f"  Total features:      {len(feature_names)}")
    logger.info(f"  Label columns:       {len(label_cols)}")
    logger.info(f"  Window length:       {settings.WINDOW_LENGTH} days")
    logger.info(f"  Label horizon:       {settings.LABEL_HORIZON} days")
    logger.info(f"  Train samples:       {len(splits['train']):,}")
    logger.info(f"  Validation samples:  {len(splits['validation']):,}")
    logger.info(f"  Test samples:        {len(splits['test']):,}")
    logger.info(f"  Output directory:    {OUTPUT_DIR}")
    logger.info(f"  Elapsed time:        {elapsed:.1f}s")
    logger.info("=" * 70)
    logger.info("FEATURE ENGINEERING PIPELINE — COMPLETED")
    logger.info("=" * 70)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        run_feature_pipeline()
    except KeyboardInterrupt:
        print("\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as exc:
        print(f"\nPipeline failed: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
