import os

# Base directory for the project
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset root
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets")

# TimesFM Model specific
SEQUENCE_LENGTH = 120
PREDICTION_HORIZON = 1

# Target column suffix (e.g. AAPL_future_return_20d -> "future_return_20d")
TARGET_COLUMN_SUFFIX = "future_return_20d"

# Dataloader configurations
BATCH_SIZE = 32
NUM_WORKERS = 2
PIN_MEMORY = True

# Scaler configurations
SCALER_PATH = os.path.join(PROJECT_ROOT, "processed_data", "module4_scaler.pkl")
