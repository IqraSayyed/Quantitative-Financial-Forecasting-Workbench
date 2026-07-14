"""
Sampling weight calculator.

Computes inverse-frequency sampling weights for each expert class.
These weights are passed to the downstream PEFT trainer to handle
class imbalance — NO oversampling or duplication is performed.
"""

import json
import logging
import os
from typing import Dict

import pandas as pd

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.sampling")


def compute_sampling_weights(
    train_df: pd.DataFrame,
    label_column: str = "expert_label",
) -> Dict[str, float]:
    """
    Compute inverse-frequency sampling weights from the training set.

    Formula::

        weight(class) = total_samples / (n_classes × class_count)

    The weights are normalised so that the majority class has weight 1.0.

    Args:
        train_df: Training DataFrame with an ``expert_label`` column.
        label_column: Name of the label column.

    Returns:
        Dictionary mapping expert name to weight, e.g.
        ``{"bull": 1.0, "bear": 1.5, "crisis": 3.0}``.
    """
    counts = train_df[label_column].value_counts()
    n_classes = len(counts)
    total = len(train_df)

    raw_weights = {
        label: total / (n_classes * count)
        for label, count in counts.items()
    }

    # Normalise: majority class → 1.0
    min_weight = min(raw_weights.values())
    weights = {
        label: round(w / min_weight, 4)
        for label, w in raw_weights.items()
    }

    logger.info("Sampling weights (normalised):")
    for label, w in sorted(weights.items()):
        logger.info(f"  {label}: {w}")

    return weights


def save_sampling_weights(
    weights: Dict[str, float],
    output_dir: str = None,
) -> str:
    """
    Save sampling weights to JSON.

    Args:
        weights: Output of ``compute_sampling_weights``.
        output_dir: Directory to save. Defaults to ``config.OUTPUT_DIR``.

    Returns:
        Path to the saved file.
    """
    output_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, "sampling_weights.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)

    logger.info(f"Sampling weights saved: {filepath}")
    return filepath
