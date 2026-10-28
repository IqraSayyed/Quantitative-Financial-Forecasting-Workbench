import os
from typing import Dict
from torch.utils.data import DataLoader
import logging

from training.dataset import FinancialDataset
from training.config import BATCH_SIZE, NUM_WORKERS, PIN_MEMORY

logger = logging.getLogger("quant_risk.training.dataloader")

def create_dataloaders(
    dataset_dir: str, 
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    pin_memory: bool = PIN_MEMORY,
) -> Dict[str, DataLoader]:
    """
    Creates PyTorch DataLoaders for train, validation, and test splits.
    
    Args:
        dataset_dir: Directory containing train.parquet, validation.parquet, test.parquet.
        batch_size: Batch size for DataLoaders.
        num_workers: Number of workers for data loading.
        pin_memory: Whether to pin memory (good for GPU).
        
    Returns:
        Dictionary containing "train", "validation", and "test" DataLoaders.
    """
    
    def _find_split_path(directory: str, split: str) -> str:
        standard_path = os.path.join(directory, f"{split}.parquet")
        if os.path.exists(standard_path):
            return standard_path
        # Search for prefixed split file (e.g., bear_train.parquet)
        if os.path.isdir(directory):
            for fname in os.listdir(directory):
                if fname.endswith(f"_{split}.parquet"):
                    return os.path.join(directory, fname)
        return standard_path

    train_path = _find_split_path(dataset_dir, "train")
    val_path = _find_split_path(dataset_dir, "validation")
    test_path = _find_split_path(dataset_dir, "test")
    
    dataloaders = {}
    
    if os.path.exists(train_path):
        logger.info(f"Creating Train DataLoader from {train_path}")
        train_ds = FinancialDataset(train_path, is_train=True)
        dataloaders["train"] = DataLoader(
            train_ds, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    else:
        logger.warning(f"Train dataset not found at {train_path}")
        
    if os.path.exists(val_path):
        logger.info(f"Creating Validation DataLoader from {val_path}")
        val_ds = FinancialDataset(val_path, is_train=False)
        dataloaders["validation"] = DataLoader(
            val_ds, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
    if os.path.exists(test_path):
        logger.info(f"Creating Test DataLoader from {test_path}")
        test_ds = FinancialDataset(test_path, is_train=False)
        dataloaders["test"] = DataLoader(
            test_ds, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
    return dataloaders
