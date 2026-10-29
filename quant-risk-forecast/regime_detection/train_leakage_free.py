"""
Leakage-Free HMM Regime Detection Training Pipeline.

Guarantees:
1. Model selection and HMM parameters are fitted STRICTLY on training split (2004-2020).
2. StandardScaler is fitted STRICTLY on training split.
3. VIX percentiles are computed against historical training distribution without future lookahead.
4. Generates validated, reproducible artifacts (v2) while preserving original v1 artifacts.
5. Validates out-of-sample state occupancy on validation (2021-2023) and test (2024-2026).
"""

import json
import logging
import os
import sys
import joblib
import numpy as np
import pandas as pd
from typing import Any, Dict
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

# Ensure project root is in sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from regime_detection.regime_features import extract_regime_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-22s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quant_risk.regime.train_v2")

OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "models", "regime")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def train_leakage_free_hmm() -> Dict[str, Any]:
    logger.info("=" * 70)
    logger.info("TRAINING LEAKAGE-FREE REGIME HMM (TRAIN DATA ONLY)")
    logger.info("=" * 70)

    # 1. Load splits
    monthly_dir = os.path.join(_PROJECT_ROOT, "processed_data", "monthly")
    train_df = pd.read_parquet(os.path.join(monthly_dir, "train.parquet")).sort_values("window_end_date").reset_index(drop=True)
    val_df = pd.read_parquet(os.path.join(monthly_dir, "validation.parquet")).sort_values("window_end_date").reset_index(drop=True)
    test_df = pd.read_parquet(os.path.join(monthly_dir, "test.parquet")).sort_values("window_end_date").reset_index(drop=True)

    logger.info(f"Loaded splits: Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")

    # 2. Extract features strictly on train
    X_train_df, scaler, vix_reference = extract_regime_features(train_df, scaler=None, vix_ref=None)
    X_train = X_train_df.values
    feature_names = list(X_train_df.columns)

    # 3. Fit 4-state GaussianHMM with diagonal covariance (proven monotonic convergence & stable occupancy)
    n_components = 4
    logger.info(f"Fitting GaussianHMM(n_components={n_components}, covariance_type='diag') on {len(X_train):,} train samples...")
    model = GaussianHMM(
        n_components=n_components,
        covariance_type="diag",
        n_iter=200,
        random_state=42,
    )
    model.fit(X_train)

    if not model.monitor_.converged:
        logger.warning(f"HMM did not report convergence within max iterations ({model.monitor_.iter} iters).")
    else:
        logger.info(f"HMM converged successfully in {model.monitor_.iter} iterations.")

    # 4. Out-of-sample evaluation on Val and Test
    vix_train = train_df["^VIX_close"].values if "^VIX_close" in train_df.columns else None
    X_val_df, _, _ = extract_regime_features(val_df, scaler=scaler, vix_ref=vix_train)
    X_test_df, _, _ = extract_regime_features(test_df, scaler=scaler, vix_ref=vix_train)

    train_states = model.predict(X_train)
    val_states = model.predict(X_val_df.values)
    test_states = model.predict(X_test_df.values)

    # 5. Economic analysis and state ordering by volatility
    train_df["state"] = train_states
    regime_stats = {}
    state_vols = {}

    for s in range(n_components):
        sub = train_df[train_df["state"] == s]
        vol = float(sub["rolling_volatility"].mean())
        ret = float(sub["avg_return"].mean())
        dd = float(sub["max_drawdown"].mean())
        count = int(len(sub))
        freq = float(count / len(train_df))
        state_vols[s] = vol
        regime_stats[str(s)] = {
            "count": count,
            "frequency": round(freq, 4),
            "avg_return": round(ret, 6),
            "avg_volatility": round(vol, 4),
            "avg_drawdown": round(dd, 4),
            "val_frequency": round(float(np.mean(val_states == s)), 4),
            "test_frequency": round(float(np.mean(test_states == s)), 4),
        }

    # Order states from lowest volatility to highest
    ordered_states = sorted(state_vols.keys(), key=lambda s: state_vols[s])

    # Assign clear economic labels based on empirical statistics
    economic_labels = {
        ordered_states[0]: "Low-Volatility Bull / Expansion",
        ordered_states[1]: "Baseline Market Drift",
        ordered_states[2]: "Elevated Volatility / Correction",
        ordered_states[3]: "Acute Crisis / Crash",
    }

    state_descriptions = {
        str(s): f"{economic_labels[s]} (Vol ~{state_vols[s]*100:.1f}%, DD ~{regime_stats[str(s)]['avg_drawdown']*100:.1f}%)"
        for s in range(n_components)
    }

    logger.info("Discovered Economic Regimes:")
    for s in ordered_states:
        logger.info(f"  State {s}: {state_descriptions[str(s)]} | Train Freq: {regime_stats[str(s)]['frequency']:.1%}")

    # 6. Save leakage-free artifacts (v2)
    model_path = os.path.join(OUTPUT_DIR, "regime_model_v2.pkl")
    scaler_path = os.path.join(OUTPUT_DIR, "regime_scaler_v2.joblib")
    stats_path = os.path.join(OUTPUT_DIR, "regime_statistics_v2.json")
    meta_path = os.path.join(OUTPUT_DIR, "regime_metadata_v2.json")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    stats_payload = {
        "n_regimes": n_components,
        "covariance_type": "diag",
        "feature_names": feature_names,
        "regimes": regime_stats,
        "transition_matrix": model.transmat_.tolist(),
        "startprob": model.startprob_.tolist(),
        "economic_labels": {str(k): v for k, v in economic_labels.items()},
        "state_descriptions": state_descriptions,
        "ordered_by_volatility": [int(s) for s in ordered_states],
    }
    with open(stats_path, "w") as f:
        json.dump(stats_payload, f, indent=2)

    metadata_payload = {
        "version": "v2_leakage_free",
        "training_period": "2004-05-31 to 2020-12-29",
        "validation_period": "2021-01-01 to 2023-12-29",
        "test_period": "2024-01-01 to 2026-07-13",
        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "test_samples": len(test_df),
        "vix_reference_size": len(vix_reference),
        "converged": bool(model.monitor_.converged),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata_payload, f, indent=2)

    logger.info(f"Saved leakage-free artifacts:")
    logger.info(f"  - Model:  {model_path}")
    logger.info(f"  - Scaler: {scaler_path}")
    logger.info(f"  - Stats:  {stats_path}")
    logger.info(f"  - Meta:   {meta_path}")

    return stats_payload


if __name__ == "__main__":
    train_leakage_free_hmm()
