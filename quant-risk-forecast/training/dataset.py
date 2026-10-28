import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import logging
from typing import Dict, Any

from training.config import SEQUENCE_LENGTH, TARGET_COLUMN_SUFFIX
from training.preprocessing import get_feature_columns, load_or_create_scaler

logger = logging.getLogger("quant_risk.training.dataset")

class FinancialDataset(Dataset):
    """
    PyTorch Dataset for TimesFM.
    Reconstructs historical context sequences (past_values) from daily flat vectors.
    """
    def __init__(self, dataset_path: str, sequence_length: int = SEQUENCE_LENGTH, target_column_suffix: str = TARGET_COLUMN_SUFFIX, is_train: bool = False):
        """
        Args:
            dataset_path: Path to the parquet dataset (train, validation, or test).
            sequence_length: The length of the historical context window.
            target_column_suffix: Suffix for the target label (e.g., 'future_return_20d').
            is_train: If True, it will fit/save a new scaler (if not exists). Otherwise, it only loads it.
        """
        self.sequence_length = sequence_length
        self.target_column_suffix = target_column_suffix
        
        logger.info(f"Loading dataset from {dataset_path} ...")
        self.df = pd.read_parquet(dataset_path)
        
        # Sort chronologically by ticker and date to ensure consecutive rows are correct
        self.df.sort_values(by=["ticker", "target_date"], inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        
        # Get feature columns
        self.feature_cols = get_feature_columns(self.df)
        
        # Determine valid indices
        # We need at least `sequence_length` consecutive rows for a single ticker to form a valid sequence
        self.valid_indices = self._build_valid_indices()
        
        logger.info(f"Loaded {len(self.valid_indices)} valid sequences out of {len(self.df)} total rows.")
        
        # Setup Scaler
        # If is_train=False, it should still use load_or_create_scaler which will load the one fitted during train
        self.scaler = load_or_create_scaler(self.df, self.feature_cols)

    def _build_valid_indices(self) -> np.ndarray:
        """
        Finds all row indices `i` where we have `sequence_length` consecutive rows for the same ticker ending at `i`.
        """
        valid_indices = []
        
        # A simple vectorised way is to check if the ticker at i is the same as the ticker at i - sequence_length + 1
        tickers = self.df['ticker'].values
        for i in range(self.sequence_length - 1, len(self.df)):
            if tickers[i] == tickers[i - self.sequence_length + 1]:
                valid_indices.append(i)
                
        return np.array(valid_indices)

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Returns:
            {
                "past_values": tensor of shape (sequence_length, num_features),
                "future_values": tensor of shape (1,),
                "metadata": dict with metadata
            }
        """
        # The actual row index in the dataframe
        end_idx = self.valid_indices[idx]
        start_idx = end_idx - self.sequence_length + 1
        
        # Extract past_values window
        window_df = self.df.iloc[start_idx:end_idx + 1]
        
        # Extract features and scale them
        features_raw = window_df[self.feature_cols].values
        features_scaled = self.scaler.transform(features_raw)
        
        # Extract target value from the end of the window
        end_row = self.df.iloc[end_idx]
        ticker = end_row['ticker']
        
        # The target column has the ticker prepended, e.g. AAPL_future_return_20d
        target_col = f"{ticker}_{self.target_column_suffix}"
        
        # future_values is the target to predict
        if target_col in end_row:
            target_val = end_row[target_col]
        else:
            target_val = 0.0 # Fallback, shouldn't happen
            
        # Compile metadata
        metadata = {
            "window_id": end_row.get("window_id", -1),
            "ticker": ticker,
            "target_date": str(end_row.get("target_date", "")),
            "expert_label": end_row.get("expert_label", "unknown"),
        }
        
        return {
            "past_values": torch.tensor(features_scaled, dtype=torch.float32),
            "future_values": torch.tensor([target_val], dtype=torch.float32),
            "metadata": metadata
        }
