import os
import sys
import logging

# Ensure project root is in python path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from training.config import DATASET_DIR
from training.utils import inspect_dataset
from training.dataloader import create_dataloaders

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("quant_risk.training.test_dataset")

def main():
    logger.info("Starting Dataset Pipeline Test")
    
    # 1. Select the General Dataset Directory
    general_dataset_dir = os.path.join(DATASET_DIR, "general")
    train_parquet_path = os.path.join(general_dataset_dir, "train.parquet")
    
    if not os.path.exists(train_parquet_path):
        logger.error(f"Could not find {train_parquet_path}. Make sure Module 3 has been run.")
        return
        
    # 2. Inspect Dataset (Step 1)
    logger.info("--- Step 1: Inspect Dataset ---")
    inspect_dataset(train_parquet_path)
    
    # 3. Create DataLoaders (Steps 2-7)
    logger.info("--- Step 2: Create DataLoaders ---")
    dataloaders = create_dataloaders(general_dataset_dir, batch_size=4, num_workers=0) # num_workers=0 for simple test
    
    if "train" not in dataloaders:
        logger.error("Failed to create Train DataLoader.")
        return
        
    train_loader = dataloaders["train"]
    logger.info(f"Train DataLoader created. Number of batches: {len(train_loader)}")
    
    # 4. Fetch one batch and validate shapes (Steps 8-9)
    logger.info("--- Step 3: Validating Batch Shapes ---")
    batch = next(iter(train_loader))
    
    past_values = batch["past_values"]
    future_values = batch["future_values"]
    metadata = batch["metadata"]
    
    logger.info("Past Values:")
    logger.info(f"  Shape: {past_values.shape}")
    logger.info(f"  DType: {past_values.dtype}")
    
    logger.info("Future Values:")
    logger.info(f"  Shape: {future_values.shape}")
    logger.info(f"  DType: {future_values.dtype}")
    
    logger.info("Metadata sample (first in batch):")
    logger.info(f"  Ticker: {metadata['ticker'][0]}")
    logger.info(f"  Target Date: {metadata['target_date'][0]}")
    
    # Verify exact requirements
    assert len(past_values.shape) == 3, "past_values should be [batch_size, sequence_length, num_features]"
    assert past_values.shape[0] == 4, "Batch size mismatch"
    assert past_values.shape[1] == 120, "Sequence length mismatch"
    
    logger.info("Validation Successful! The dataset format is compatible with TimesFM.")

if __name__ == "__main__":
    main()
