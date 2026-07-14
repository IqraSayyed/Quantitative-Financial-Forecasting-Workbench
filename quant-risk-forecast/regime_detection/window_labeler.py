"""
Daily window labeler.

Assigns every daily window a regime label, expert group, and confidence
score using the trained regime model.
"""

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from regime_detection import config
from regime_detection.regime_features import extract_regime_features

logger = logging.getLogger("quant_risk.regime.window_labeler")


def label_daily_windows(
    daily_df: pd.DataFrame,
    model: Any,
    scaler: StandardScaler,
    cluster_mapping: Dict[str, Any],
    feature_columns: list = None,
) -> pd.DataFrame:
    """
    Label every daily window with regime ID, expert label, and confidence.

    Steps:
        1. Extract the same regime features used during training.
        2. Scale using the training-fitted scaler.
        3. Use the model's ``predict`` / ``predict_proba`` to assign.
        4. Map regime → expert label via ``cluster_mapping``.

    Args:
        daily_df: Daily window DataFrame (all splits concatenated or
                  a single split).
        model: Trained regime model (GaussianHMM or GaussianMixture).
        scaler: Fitted ``StandardScaler`` from training.
        cluster_mapping: Output of ``build_cluster_mapping``.
        feature_columns: Ordered list of feature column names used
                         during training. If None, re-derives them.

    Returns:
        Copy of *daily_df* with three new columns:
            - ``regime_id``
            - ``expert_label``
            - ``confidence_score``
    """
    logger.info(f"Labeling {len(daily_df):,} daily windows …")

    # Extract regime features (un-scaled)
    regime_feat_df, _ = extract_regime_features(daily_df)

    # Re-scale using the training scaler
    if feature_columns is not None:
        # Ensure column alignment
        for col in feature_columns:
            if col not in regime_feat_df.columns:
                regime_feat_df[col] = 0.0
        regime_feat_df = regime_feat_df[feature_columns]

    X = scaler.transform(regime_feat_df.values)

    # Predict
    if hasattr(model, "predict_proba"):
        posteriors = model.predict_proba(X)
        labels = posteriors.argmax(axis=1)
        confidence = posteriors.max(axis=1)
    elif hasattr(model, "predict"):
        labels = model.predict(X)
        confidence = np.ones(len(labels))
    else:
        raise ValueError("Model must implement predict or predict_proba")

    # Map regime → expert
    r2e = cluster_mapping["regime_to_expert"]
    expert_labels = [
        r2e.get(str(lbl), "bull") for lbl in labels
    ]

    # Attach to DataFrame
    result = daily_df.copy()
    result["regime_id"] = labels
    result["expert_label"] = expert_labels
    result["confidence_score"] = confidence

    # Calculate probabilities per expert group
    if hasattr(model, "predict_proba"):
        for expert_name in config.EXPERT_NAMES:
            # Find which regimes map to this expert group
            expert_regimes = [
                int(rid) for rid, exp in r2e.items() if exp == expert_name
            ]
            if expert_regimes:
                # Sum the posteriors of the mapped regimes
                result[f"{expert_name}_probability"] = posteriors[:, expert_regimes].sum(axis=1)
            else:
                result[f"{expert_name}_probability"] = 0.0
    else:
        # Fallback for models without probabilities
        for expert_name in config.EXPERT_NAMES:
            result[f"{expert_name}_probability"] = (result["expert_label"] == expert_name).astype(float)

    # Log distribution
    dist = result["expert_label"].value_counts()
    logger.info(f"Expert label distribution:\n{dist.to_string()}")

    return result
