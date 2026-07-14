"""
Cluster analysis.

Computes descriptive statistics for each discovered regime:
    * Average return, volatility, drawdown
    * Typical duration (consecutive window count)
    * Transition probabilities
    * Occurrence frequency
"""

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.cluster_analysis")


def compute_regime_statistics(
    df: pd.DataFrame,
    labels: np.ndarray,
    model: Any = None,
) -> Dict[str, Any]:
    """
    Compute per-regime statistics.

    Args:
        df: Monthly window DataFrame (with metadata columns).
        labels: Regime labels array aligned with *df*.
        model: Fitted model (HMM or GMM) — used for transition matrix
               if the model exposes ``transmat_``.

    Returns:
        Dictionary suitable for JSON serialisation:

        .. code-block:: python

            {
                "n_regimes": 5,
                "regimes": {
                    "0": {
                        "count": 150,
                        "frequency": 0.30,
                        "avg_return": 0.0012,
                        "avg_volatility": 0.15,
                        "avg_drawdown": -0.05,
                        "avg_duration": 4.2,
                    },
                    ...
                },
                "transition_matrix": [[...], ...],
            }
    """
    n_regimes = config.N_REGIMES
    result: Dict[str, Any] = {"n_regimes": n_regimes, "regimes": {}}

    for regime_id in range(n_regimes):
        mask = labels == regime_id
        count = int(mask.sum())
        freq = count / len(labels) if len(labels) > 0 else 0.0

        regime_data = df.iloc[mask.nonzero()[0]] if isinstance(mask, np.ndarray) else df[mask]

        stats: Dict[str, Any] = {
            "count": count,
            "frequency": round(freq, 4),
        }

        # Average return
        if "avg_return" in regime_data.columns:
            stats["avg_return"] = round(float(regime_data["avg_return"].mean()), 6)
        else:
            stats["avg_return"] = 0.0

        # Average volatility
        if "rolling_volatility" in regime_data.columns:
            stats["avg_volatility"] = round(
                float(regime_data["rolling_volatility"].mean()), 6
            )
        else:
            stats["avg_volatility"] = 0.0

        # Average drawdown
        if "max_drawdown" in regime_data.columns:
            stats["avg_drawdown"] = round(
                float(regime_data["max_drawdown"].mean()), 6
            )
        else:
            stats["avg_drawdown"] = 0.0

        # Average duration (consecutive windows in same regime)
        stats["avg_duration"] = round(_compute_avg_duration(labels, regime_id), 2)

        result["regimes"][str(regime_id)] = stats

    # Transition matrix
    result["transition_matrix"] = _compute_transition_matrix(
        labels, n_regimes, model
    )

    logger.info(f"Computed statistics for {n_regimes} regimes")
    return result


def _compute_avg_duration(labels: np.ndarray, regime_id: int) -> float:
    """Average number of consecutive windows in *regime_id*."""
    durations: List[int] = []
    current_run = 0
    for lbl in labels:
        if lbl == regime_id:
            current_run += 1
        else:
            if current_run > 0:
                durations.append(current_run)
            current_run = 0
    if current_run > 0:
        durations.append(current_run)

    return float(np.mean(durations)) if durations else 0.0


def _compute_transition_matrix(
    labels: np.ndarray,
    n_regimes: int,
    model: Any = None,
) -> List[List[float]]:
    """
    Return the regime transition matrix.

    If the model exposes ``transmat_`` (HMM), use that directly.
    Otherwise compute an empirical transition matrix from *labels*.
    """
    if model is not None and hasattr(model, "transmat_"):
        return model.transmat_.tolist()

    # Empirical
    matrix = np.zeros((n_regimes, n_regimes))
    for i in range(len(labels) - 1):
        matrix[labels[i], labels[i + 1]] += 1

    # Normalise rows
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    matrix = matrix / row_sums

    return matrix.tolist()
