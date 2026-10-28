import pandas as pd
import logging

logger = logging.getLogger("quant_risk.training.utils")

def inspect_dataset(parquet_path: str):
    """
    Inspects a parquet dataset and prints a summary report.
    """
    logger.info(f"Inspecting dataset: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    
    # Metadata columns
    metadata_cols = ['window_id', 'ticker', 'target_date', 'window_start_date', 'window_end_date',
                     'regime_id', 'expert_label', 'confidence_score', 'cluster_id',
                     'bull_probability', 'bear_probability', 'crisis_probability']
    found_metadata = [c for c in metadata_cols if c in df.columns]
    
    # Target columns
    target_cols = [c for c in df.columns if 'future_' in c]
    
    # Feature columns (everything else)
    feature_cols = [c for c in df.columns if c not in found_metadata and c not in target_cols]
    
    # Missing values
    missing_vals = df.isna().sum().sum()
    
    logger.info("=" * 50)
    logger.info(f"DATASET SUMMARY: {parquet_path}")
    logger.info("=" * 50)
    logger.info(f"Total rows:        {len(df)}")
    logger.info(f"Total columns:     {len(df.columns)}")
    logger.info(f"Metadata columns:  {len(found_metadata)}")
    logger.info(f"Target columns:    {len(target_cols)}")
    logger.info(f"Feature columns:   {len(feature_cols)}")
    logger.info(f"Missing values:    {missing_vals}")
    logger.info("-" * 50)
    logger.info("Sample feature columns:")
    for c in feature_cols[:5]:
        logger.info(f"  - {c} ({df[c].dtype})")
    logger.info("Sample target columns:")
    for c in target_cols[:5]:
        logger.info(f"  - {c} ({df[c].dtype})")
    logger.info("=" * 50)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from training.config import DATASET_DIR
    import os
    sample_path = os.path.join(DATASET_DIR, "general", "train.parquet")
    if os.path.exists(sample_path):
        inspect_dataset(sample_path)
