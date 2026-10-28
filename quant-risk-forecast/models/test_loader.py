"""
Test script for Module 5: Model Integration Layer.

Verifies:
1. Loading of Google TimesFM base model and all 4 LoRA adapters (General, Bull, Bear, Crisis).
2. Model caching mechanism (reuse of already loaded models).
3. System status reporting (Model Loaded Successfully, Adapter Name, Device, Memory Usage).
4. Running inference on the same sample across all expert adapters.
5. Structured pipeline logging.

Usage::

    python models/test_loader.py
"""

import sys
import os
import logging
import torch
import numpy as np

# Ensure project root is on sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.config import DEVICE, BASE_MODEL_PATH
from models.cache import cache
from models.expert_loader import expert_loader

# Configure logging to console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-22s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("quant_risk.models.test")


def main() -> None:
    print("\n" + "=" * 75)
    print("      QUANT RISK FORECAST — MODULE 5: MODEL INTEGRATION LAYER TEST      ")
    print("=" * 75 + "\n")

    logger.info("Initializing Module 5 Expert Loader Test ...")
    logger.info(f"Target Execution Device: {DEVICE}")
    logger.info(f"Base TimesFM Model Path: {BASE_MODEL_PATH}")

    expert_names = ["general", "bull", "bear", "crisis"]
    loaded_experts = {}

    # -----------------------------------------------------------------------
    # STEP 5: Load each expert and report status
    # -----------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("STEP 5: Loading LoRA Expert Adapters & Verifying Caching")
    print("-" * 75)

    for name in expert_names:
        logger.info(f"Requesting '{name}' expert adapter ...")
        model = expert_loader.get(name)
        loaded_experts[name] = model

        adapter_name = getattr(model, "adapter_name", name).capitalize()
        device_info = getattr(model, "device", DEVICE)
        mem_usage = cache.get_memory_usage()

        print(f"\n[+] Model Loaded Successfully")
        print(f"    • Adapter Name : {adapter_name} Expert")
        print(f"    • Device       : {device_info}")
        print(f"    • Memory Usage : {mem_usage}\n")

    # -----------------------------------------------------------------------
    # Caching Verification Step
    # -----------------------------------------------------------------------
    logger.info("Testing Model Cache reuse (requesting 'bull' expert again) ...")
    cached_bull = expert_loader.get("bull")
    assert cached_bull is loaded_experts["bull"], "Cache check failed: instance mismatch"
    logger.info("Cache Verification Passed: Reused in-memory expert without reload.")

    # -----------------------------------------------------------------------
    # STEP 6: Run Inference across all Experts on the Same Sample
    # -----------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("STEP 6: Running Inference Verification on Sample Context (120 trading days)")
    print("-" * 75)

    logger.info("Running inference...")

    # Create a 120-day normalized sample context vector (simulating market log-returns)
    np.random.seed(42)
    sample_context_np = np.sin(np.linspace(0, 4 * np.pi, 120)) * 0.02 + np.random.normal(0, 0.005, 120)
    sample_tensor = torch.tensor(sample_context_np, dtype=torch.float32).unsqueeze(0)

    forecasts = {}

    for name in ["bull", "bear", "crisis", "general"]:
        expert = loaded_experts[name]
        
        # Check if expert has forecast() method or is callable PyTorch module
        if hasattr(expert, "forecast") and callable(expert.forecast):
            out = expert.forecast(sample_tensor)
        else:
            with torch.no_grad():
                out = expert(sample_tensor)
        
        # Convert tensor to numpy array for display
        if isinstance(out, torch.Tensor):
            forecast_arr = out.squeeze().cpu().numpy()
        else:
            forecast_arr = np.array(out).squeeze()
            
        forecasts[name] = forecast_arr

    # Print Forecast Outputs for each expert
    print("\n" + "=" * 75)
    print("                  EXPERT FORECAST COMPARISON (20-Day Horizon)           ")
    print("=" * 75)

    for name in ["bull", "bear", "crisis", "general"]:
        fc = forecasts[name]
        fc_preview = [round(float(v), 5) for v in fc[:5]]
        mean_val = float(np.mean(fc))
        std_val = float(np.std(fc))
        
        print(f"\n[{name.upper()} FORECAST]")
        print(f"  • Sample 5-day Head : {fc_preview}")
        print(f"  • Horizon Mean      : {mean_val:+.5f}")
        print(f"  • Horizon Volatility: {std_val:.5f}")

    print("\n" + "=" * 75)
    logger.info("Forecast Complete.")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
