import os
import joblib
import pandas as pd
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler
import logging
from training.config import SCALER_PATH

logger = logging.getLogger("quant_risk.training.preprocessing")

def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Identifies features to be used for model input by excluding metadata and target columns.
    """
    metadata_cols = {
        'window_id', 'ticker', 'target_date', 'window_start_date', 'window_end_date',
        'regime_id', 'expert_label', 'confidence_score', 'cluster_id',
        'bull_probability', 'bear_probability', 'crisis_probability', 'avg_return', 
        'rolling_volatility', 'max_drawdown'
    }
    
    # Exclude metadata and future target columns
    feature_cols = [
        col for col in df.columns
        if col not in metadata_cols and "future_" not in col
    ]
    return sorted(feature_cols)

def load_or_create_scaler(df: pd.DataFrame, feature_cols: List[str]) -> StandardScaler:
    """
    Loads an existing StandardScaler or creates and fits a new one if it doesn't exist.
    """
    if os.path.exists(SCALER_PATH):
        logger.info(f"Loading existing scaler from {SCALER_PATH}")
        scaler = joblib.load(SCALER_PATH)
        return scaler
    
    logger.info("Scaler not found. Fitting a new StandardScaler...")
    scaler = StandardScaler()
    # Fit only on the provided DataFrame (which should be the training set)
    scaler.fit(df[feature_cols])
    
    # Save the scaler
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    logger.info(f"Saved new scaler to {SCALER_PATH}")
    
    return scaler
