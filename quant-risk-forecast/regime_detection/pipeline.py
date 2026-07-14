"""
Market Regime Detection pipeline orchestrator.

Discovers latent market regimes from the complete historical monthly windows,
labels every daily window, splits chronologically, produces PEFT-ready datasets, 
and generates evaluation reports.

Usage::

    python regime_detection/pipeline.py

Steps:
    1.  Load full monthly + daily histories (concatenate all prior splits)
    2.  Extract regime features from the full monthly history
    3.  Evaluate candidate models (AIC/BIC) and select the optimal HMM
    4.  Analyze discovered regimes
    5.  Map regimes → expert groups
    6.  Label ALL daily windows with expert probabilities
    7.  Perform chronological train/val/test split and generate datasets
    8.  Run evaluation & save model artifacts
"""

import logging
import os
import sys
import time

# Ensure the project root is on sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from config.logging_config import setup_logging
from regime_detection import config
from regime_detection.load_data import (
    load_daily_splits,
    load_market_events,
    load_monthly_splits,
)
from regime_detection.regime_features import extract_regime_features
from regime_detection.clustering import train_and_select_model
from regime_detection.cluster_analysis import compute_regime_statistics
from regime_detection.cluster_mapping import (
    build_cluster_mapping,
    save_cluster_mapping,
)
from regime_detection.window_labeler import label_daily_windows
from regime_detection.dataset_generator import generate_peft_datasets
from regime_detection.sampling import compute_sampling_weights, save_sampling_weights
from regime_detection.save_model import (
    save_regime_model,
    save_regime_scaler,
    save_regime_statistics,
    save_model_selection_report,
)
from regime_detection.evaluation import run_evaluation

import pandas as pd

logger = logging.getLogger("quant_risk.regime.pipeline")


def run_regime_pipeline() -> None:
    """
    Run the complete market regime detection pipeline.
    """
    setup_logging()

    logger.info("=" * 70)
    logger.info("MARKET REGIME DETECTION PIPELINE — STARTED")
    logger.info("=" * 70)
    logger.info(f"  Algorithm:   {config.ALGORITHM.upper()}")
    logger.info(f"  Candidates:  {config.REGIME_CANDIDATES}")
    logger.info(f"  Max iter:    {config.N_ITER}")

    start_time = time.time()

    # ------------------------------------------------------------------
    # Step 1/8: Load full history
    # ------------------------------------------------------------------
    logger.info("Step 1/8: Loading full monthly + daily histories …")
    monthly_splits = load_monthly_splits()
    daily_splits = load_daily_splits()
    market_events = load_market_events()

    # Concatenate all data to form the complete history
    monthly_all = pd.concat(
        [monthly_splits[s] for s in ("train", "validation", "test")],
        ignore_index=True,
    ).sort_values("window_end_date").reset_index(drop=True)
    
    daily_all = pd.concat(
        [daily_splits[s] for s in ("train", "validation", "test")],
        ignore_index=True,
    ).sort_values("target_date").reset_index(drop=True)

    logger.info(
        f"  Monthly total: {len(monthly_all):,} | "
        f"Daily total: {len(daily_all):,}"
    )

    # ------------------------------------------------------------------
    # Step 2/8: Extract regime features
    # ------------------------------------------------------------------
    logger.info("Step 2/8: Extracting regime features from full monthly history …")
    regime_features_all, regime_scaler = extract_regime_features(monthly_all)
    feature_columns = list(regime_features_all.columns)

    logger.info(f"  Regime features: {len(feature_columns)} columns")

    # ------------------------------------------------------------------
    # Step 3/8: Model selection (AIC/BIC)
    # ------------------------------------------------------------------
    logger.info("Step 3/8: Model selection via AIC/BIC …")
    X_all = regime_features_all.values
    model, all_labels, all_posteriors, model_report = train_and_select_model(X_all)

    # ------------------------------------------------------------------
    # Step 4/8: Analyze discovered regimes
    # ------------------------------------------------------------------
    logger.info("Step 4/8: Analyzing discovered regimes …")
    regime_stats = compute_regime_statistics(
        monthly_all, all_labels, model
    )

    logger.info("  Regime summary:")
    for rid, info in regime_stats["regimes"].items():
        logger.info(
            f"    Regime {rid}: count={info['count']}, "
            f"freq={info['frequency']:.1%}, "
            f"avg_return={info['avg_return']:.6f}, "
            f"avg_vol={info['avg_volatility']:.4f}, "
            f"avg_dd={info['avg_drawdown']:.4f}"
        )

    # ------------------------------------------------------------------
    # Step 5/8: Map regimes → expert groups
    # ------------------------------------------------------------------
    logger.info("Step 5/8: Mapping regimes → expert groups …")
    cluster_mapping = build_cluster_mapping(regime_stats)

    # ------------------------------------------------------------------
    # Step 6/8: Label daily windows
    # ------------------------------------------------------------------
    logger.info("Step 6/8: Labeling FULL daily history …")
    labeled_daily_all = label_daily_windows(
        daily_all, model, regime_scaler, cluster_mapping, feature_columns
    )

    # ------------------------------------------------------------------
    # Step 7/8: Generate PEFT datasets + sampling weights
    # ------------------------------------------------------------------
    logger.info("Step 7/8: Generating PEFT datasets with chronological split …")
    dataset_paths = generate_peft_datasets(labeled_daily_all)

    logger.info("Computing sampling weights from the new Train split …")
    # Read the generated general train split to compute weights
    train_general_df = pd.read_parquet(dataset_paths["general"]["train"])
    weights = compute_sampling_weights(train_general_df)

    # ------------------------------------------------------------------
    # Step 8/8: Save model artifacts + evaluation
    # ------------------------------------------------------------------
    logger.info("Step 8/8: Saving model artifacts & running evaluation …")

    save_regime_model(model)
    save_regime_scaler(regime_scaler)
    save_cluster_mapping(cluster_mapping)
    save_sampling_weights(weights)
    save_regime_statistics(regime_stats)
    save_model_selection_report(model_report)

    # Evaluation plots
    eval_paths = run_evaluation(
        monthly_all, all_labels, regime_stats, cluster_mapping, market_events, model_report
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time

    logger.info("=" * 70)
    logger.info("MARKET REGIME DETECTION PIPELINE — SUMMARY")
    logger.info("=" * 70)
    logger.info(f"  Algorithm:          {config.ALGORITHM.upper()}")
    logger.info(f"  Regimes discovered: {config.N_REGIMES}")
    logger.info(f"  Expert groups:      {config.EXPERT_NAMES}")

    for ds_name in ("general", "bull", "bear", "crisis"):
        if ds_name in dataset_paths:
            total = sum(
                len(pd.read_parquet(p))
                for p in dataset_paths[ds_name].values()
            )
            logger.info(f"  Dataset '{ds_name}': {total:,} samples")

    logger.info(f"  Sampling weights:   {weights}")
    logger.info(f"  Model dir:          {config.OUTPUT_DIR}")
    logger.info(f"  Dataset dir:        {config.DATASET_DIR}")
    logger.info(f"  Evaluation dir:     {config.EVAL_DIR}")
    logger.info(f"  Eval plots:         {len(eval_paths)}")
    logger.info(f"  Elapsed time:       {elapsed:.1f}s")
    logger.info("=" * 70)
    logger.info("MARKET REGIME DETECTION PIPELINE — COMPLETED")
    logger.info("=" * 70)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        run_regime_pipeline()
    except KeyboardInterrupt:
        print("\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as exc:
        print(f"\nPipeline failed: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
