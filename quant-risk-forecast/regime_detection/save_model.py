"""
Model persistence for regime detection.

Saves all trained artifacts to ``models/regime/``:
    * regime_model.pkl
    * regime_scaler.joblib
    * cluster_mapping.json   (saved by cluster_mapping module)
    * sampling_weights.json  (saved by sampling module)
    * regime_statistics.json
"""

import json
import logging
import os
import pickle
from typing import Any, Dict

import joblib
from sklearn.preprocessing import StandardScaler

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.save_model")


def save_regime_model(
    model: Any,
    output_dir: str = None,
) -> str:
    """
    Serialise the trained regime model.

    Args:
        model: Fitted HMM or GMM instance.
        output_dir: Directory to save. Defaults to ``config.OUTPUT_DIR``.

    Returns:
        Path to the saved file.
    """
    output_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, "regime_model.pkl")
    with open(filepath, "wb") as f:
        pickle.dump(model, f)

    logger.info(f"Regime model saved: {filepath}")
    return filepath


def save_regime_scaler(
    scaler: StandardScaler,
    output_dir: str = None,
) -> str:
    """
    Save the regime feature scaler.

    Args:
        scaler: Fitted StandardScaler used for regime features.
        output_dir: Directory to save. Defaults to ``config.OUTPUT_DIR``.

    Returns:
        Path to the saved file.
    """
    output_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, "regime_scaler.joblib")
    joblib.dump(scaler, filepath)

    logger.info(f"Regime scaler saved: {filepath}")
    return filepath


def save_regime_statistics(
    statistics: Dict[str, Any],
    output_dir: str = None,
) -> str:
    """
    Save regime statistics to JSON.

    Args:
        statistics: Output of ``compute_regime_statistics``.
        output_dir: Directory to save. Defaults to ``config.OUTPUT_DIR``.

    Returns:
        Path to the saved file.
    """
    output_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, "regime_statistics.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(statistics, f, indent=2, default=str)

    logger.info(f"Regime statistics saved: {filepath}")
    return filepath


def load_regime_model(filepath: str) -> Any:
    """Load a previously saved regime model."""
    with open(filepath, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Regime model loaded: {filepath}")
    return model


def load_regime_scaler(filepath: str) -> StandardScaler:
    """Load a previously saved regime scaler."""
    scaler = joblib.load(filepath)
    logger.info(f"Regime scaler loaded: {filepath}")
    return scaler


def save_model_selection_report(
    report: Dict[str, Any],
    output_dir: str = None,
) -> str:
    """
    Save the model selection report (AIC/BIC metrics) to JSON.
    
    Args:
        report: Dictionary with model selection metrics.
        output_dir: Directory to save. Defaults to ``config.OUTPUT_DIR``.
        
    Returns:
        Path to the saved file.
    """
    output_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    
    filepath = os.path.join(output_dir, "model_selection_report.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
        
    logger.info(f"Model selection report saved: {filepath}")
    return filepath
