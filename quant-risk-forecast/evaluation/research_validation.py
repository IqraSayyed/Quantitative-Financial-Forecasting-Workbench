"""
Module 9: Research Validation & Statistical Benchmarking Suite.

Conducts rigorous out-of-sample evaluation of:
1. Base TimesFM 2.5 200M (Production Foundation Model)
2. Shrunk TimesFM (Validation-Tuned Shrinkage alpha = 0.1)
3. Zero-Return Baseline (0.0 forecast)
4. Historical Mean Baseline (Rolling 120-day mean)
5. General Adapter (Research LoRA)
6. Hard-Routed MoE / Soft-Routed MoE (if adapters loaded)

Evaluates strictly held-out test data (2024-01-02 to 2026-03-05) across representative
large-cap tickers, ensuring no frozen tails or lookahead leakage, computing daily and
cumulative MAE, RMSE, directional accuracy, prediction bias, and paired statistical tests.
"""

import os
import sys
import json
import logging
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.router import MoERouter, STATE_TO_ADAPTER_MAP, STATE_DESCRIPTIONS
from models.model_manager import ModelManager
from feature_engineering.data_validator import MarketDataValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-22s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quant_risk.research.validation")

EVAL_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "evaluation")
os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)


def load_evaluation_data(tickers: List[str]) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Loads validation and test splits chronologically so that test observations
    have complete 120-day historical contexts without lookahead or boundary truncation.
    """
    val_path = os.path.join(_PROJECT_ROOT, "processed_data", "daily", "validation.parquet")
    test_path = os.path.join(_PROJECT_ROOT, "processed_data", "daily", "test.parquet")
    
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)
    
    combined = pd.concat([val_df, test_df], ignore_index=True)
    logger.info(f"Loaded validation ({len(val_df):,} rows) and test ({len(test_df):,} rows).")
    
    ticker_series: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        df_t = combined[combined["ticker"] == t].sort_values("target_date").reset_index(drop=True)
        ticker_series[t] = df_t
        logger.info(f"Ticker '{t}': {len(df_t):,} total rows available.")
        
    return test_df, ticker_series


def extract_evaluation_samples(
    ticker_series: Dict[str, pd.DataFrame],
    stride: int = 10,
    horizon: int = 20,
    lookback: int = 120,
    max_date: str = "2026-03-05",
) -> List[Dict[str, Any]]:
    """
    Extracts strictly out-of-sample prediction dates and contexts.
    Ensures 120 historical days exist strictly before date t, and 20 forward days exist after t.
    Filters out any windows with frozen tails or missing data.
    """
    samples = []
    validator = MarketDataValidator(min_context_length=lookback, max_flat_streak=3)
    
    for ticker, df in ticker_series.items():
        # Find index where test split begins (>= 2024-01-01)
        test_indices = df[
            (df["target_date"] >= "2024-01-02") & 
            (df["target_date"] <= max_date)
        ].index.values
        
        # Apply stride
        sampled_indices = test_indices[::stride]
        
        for idx in sampled_indices:
            # Check we have full lookback
            if idx < lookback - 1:
                continue
            # Check we have full forward horizon
            if idx + horizon >= len(df):
                continue
                
            row = df.iloc[idx]
            target_date = str(row["target_date"])[:10]
            
            # Context: 120 historical daily returns
            context_df = df.iloc[idx - lookback + 1 : idx + 1]
            context_rets = context_df[f"{ticker}_daily_return"].values.astype(np.float32)
            
            # Ground truth forward returns
            forward_df = df.iloc[idx + 1 : idx + horizon + 1]
            forward_rets = forward_df[f"{ticker}_daily_return"].values.astype(np.float32)
            
            # Check validity: ensure full horizon and exclude zero-padded tails
            if len(forward_rets) != horizon or np.count_nonzero(forward_rets == 0.0) > 3:
                continue
            if np.count_nonzero(context_rets[-5:] == 0.0) >= 3:
                continue
                
            ground_truth_cum_return = float(np.prod(1.0 + forward_rets) - 1.0)
            
            samples.append({
                "ticker": ticker,
                "target_date": target_date,
                "row_index": idx,
                "row_metadata": row,
                "context_returns": context_rets,
                "ground_truth_daily": forward_rets,
                "ground_truth_cum": ground_truth_cum_return,
            })
            
    logger.info(f"Extracted {len(samples)} eligible evaluation samples across {len(ticker_series)} tickers (stride={stride}).")
    return samples


def run_batch_evaluation(
    samples: List[Dict[str, Any]],
    manager: ModelManager,
    router: Optional[MoERouter] = None,
    horizon: int = 20,
) -> pd.DataFrame:
    """
    Runs production Base TimesFM 2.5, Shrunk TimesFM, and baselines across all samples.
    If research adapters are loaded, also runs adapter models.
    """
    all_contexts = [s["context_returns"] for s in samples]
    n_samples = len(samples)
    
    # -------------------------------------------------------------
    # 1. Base TimesFM Predictions (Production Engine)
    # -------------------------------------------------------------
    logger.info("Executing Base TimesFM 2.5 batch inference ...")
    batch_size = 32
    base_preds_list = []
    
    # Ensure adapters are disabled for pure base model inference
    if hasattr(manager.tfm.model, "disable_adapter"):
        try:
            manager.tfm.model.disable_adapter()
        except Exception:
            pass

    for i in range(0, n_samples, batch_size):
        batch_ctx = all_contexts[i : i + batch_size]
        pts, _ = manager.tfm.forecast(horizon=horizon, inputs=batch_ctx)
        base_preds_list.append(pts)
        
    base_forecasts = np.vstack(base_preds_list)  # Shape: (N, 20)
    logger.info(f"Completed Base TimesFM forecasts: {base_forecasts.shape}")

    # Shrunk TimesFM with validation-tuned shrinkage factor alpha = 0.1
    shrunk_forecasts = base_forecasts * 0.1

    # -------------------------------------------------------------
    # 2. Check if LoRA Adapters are Active
    # -------------------------------------------------------------
    has_adapters = bool(manager.load_adapters and manager._loaded_adapters)
    adapter_forecasts: Dict[str, np.ndarray] = {}
    router_decisions = []

    if has_adapters and router is not None:
        logger.info("Evaluating HMM regime posteriors and router decisions ...")
        for s in samples:
            decision = router.route(s["row_metadata"], ticker=s["ticker"], mode="hard")
            router_decisions.append(decision)

        adapters = ["general", "bull", "bear", "crisis"]
        for adapter in adapters:
            logger.info(f"Running TimesFM batch inference with adapter: '{adapter}' ...")
            if hasattr(manager.tfm.model, "set_adapter"):
                manager.tfm.model.set_adapter(adapter)
            
            preds_list = []
            for i in range(0, n_samples, batch_size):
                batch_ctx = all_contexts[i : i + batch_size]
                pts, _ = manager.tfm.forecast(horizon=horizon, inputs=batch_ctx)
                preds_list.append(pts)
            adapter_forecasts[adapter] = np.vstack(preds_list)

    # -------------------------------------------------------------
    # 3. Assemble Forecasts for All Models
    # -------------------------------------------------------------
    logger.info("Synthesizing predictions and metrics across all evaluation models ...")
    records = []
    for i, s in enumerate(samples):
        gt_daily = s["ground_truth_daily"]
        gt_cum = s["ground_truth_cum"]
        ctx = s["context_returns"]
        
        p_base = base_forecasts[i]
        p_shrunk = shrunk_forecasts[i]
        p_zero = np.zeros(horizon, dtype=np.float32)
        p_mean = np.full(horizon, float(np.mean(ctx)), dtype=np.float32)

        model_dict = {
            "Base_TimesFM": p_base,
            "Shrunk_TimesFM": p_shrunk,
            "Zero_Baseline": p_zero,
            "Hist_Mean_Baseline": p_mean,
        }

        if has_adapters:
            dec = router_decisions[i]
            p_gen = adapter_forecasts["general"][i]
            p_bull = adapter_forecasts["bull"][i]
            p_bear = adapter_forecasts["bear"][i]
            p_crisis = adapter_forecasts["crisis"][i]
            p_hard = adapter_forecasts[dec.selected_adapter][i]
            w_bull = dec.adapter_probabilities["bull"]
            w_bear = dec.adapter_probabilities["bear"]
            w_crisis = dec.adapter_probabilities["crisis"]
            w_gen = dec.adapter_probabilities["general"]
            p_soft = w_bull * p_bull + w_bear * p_bear + w_crisis * p_crisis + w_gen * p_gen
            model_dict.update({
                "General": p_gen,
                "Bull_Expert": p_bull,
                "Bear_Expert": p_bear,
                "Crisis_Expert": p_crisis,
                "Hard_MoE": p_hard,
                "Soft_MoE": p_soft,
            })

        base_record = {
            "ticker": s["ticker"],
            "target_date": s["target_date"],
            "gt_cum_return": gt_cum,
            "gt_daily_mean": float(np.mean(gt_daily)),
            "gt_daily_std": float(np.std(gt_daily)),
            "context_mean": float(np.mean(ctx)),
            "context_std": float(np.std(ctx)),
        }
        if has_adapters:
            base_record["hmm_state"] = router_decisions[i].primary_state
            base_record["selected_adapter"] = router_decisions[i].selected_adapter
            base_record["confidence"] = router_decisions[i].confidence

        for m_name, pred_daily in model_dict.items():
            pred_cum = float(np.prod(1.0 + pred_daily) - 1.0)
            daily_mae = float(np.mean(np.abs(pred_daily - gt_daily)))
            daily_rmse = float(np.sqrt(np.mean((pred_daily - gt_daily) ** 2)))
            cum_mae = float(np.abs(pred_cum - gt_cum))
            cum_rmse = float((pred_cum - gt_cum) ** 2)
            bias = float(pred_cum - gt_cum)
            dir_correct = int(np.sign(pred_cum) == np.sign(gt_cum))
            daily_dir = float(np.mean(np.sign(pred_daily) == np.sign(gt_daily)))
            
            base_record[f"{m_name}_pred_cum"] = pred_cum
            base_record[f"{m_name}_daily_mae"] = daily_mae
            base_record[f"{m_name}_daily_rmse"] = daily_rmse
            base_record[f"{m_name}_cum_mae"] = cum_mae
            base_record[f"{m_name}_cum_rmse"] = cum_rmse
            base_record[f"{m_name}_bias"] = bias
            base_record[f"{m_name}_dir_acc"] = dir_correct
            base_record[f"{m_name}_daily_dir_acc"] = daily_dir

        records.append(base_record)
        
    return pd.DataFrame(records)


def compute_aggregate_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes overall summary statistics and statistical comparisons."""
    candidate_models = [
        "Base_TimesFM", "Shrunk_TimesFM", "Zero_Baseline", "Hist_Mean_Baseline",
        "General", "Bull_Expert", "Bear_Expert", "Crisis_Expert", "Hard_MoE", "Soft_MoE"
    ]
    models = [m for m in candidate_models if f"{m}_cum_mae" in df.columns]

    summary: Dict[str, Any] = {
        "n_samples": len(df),
        "date_range": [str(df["target_date"].min()), str(df["target_date"].max())],
        "tickers": list(df["ticker"].unique()),
        "models": {},
        "statistical_tests": {},
    }

    for m in models:
        cum_mae = float(df[f"{m}_cum_mae"].mean())
        cum_rmse = float(np.sqrt(df[f"{m}_cum_rmse"].mean()))
        daily_mae = float(df[f"{m}_daily_mae"].mean())
        daily_rmse = float(df[f"{m}_daily_rmse"].mean())
        cum_dir_acc = float(df[f"{m}_dir_acc"].mean())
        daily_dir_acc = float(df[f"{m}_daily_dir_acc"].mean())
        bias = float(df[f"{m}_bias"].mean())
        
        summary["models"][m] = {
            "daily_mae": daily_mae,
            "daily_rmse": daily_rmse,
            "cum_mae": cum_mae,
            "cum_rmse": cum_rmse,
            "cum_directional_accuracy": cum_dir_acc,
            "daily_directional_accuracy": daily_dir_acc,
            "mean_bias": bias,
        }

    # Statistical significance: compare Base_TimesFM and Shrunk_TimesFM against Zero_Baseline
    zero_errors = df["Zero_Baseline_cum_mae"].values
    for test_target in ["Base_TimesFM", "Shrunk_TimesFM"]:
        if f"{test_target}_cum_mae" in df.columns:
            target_errors = df[f"{test_target}_cum_mae"].values
            t_stat, p_val = stats.ttest_rel(target_errors, zero_errors)
            w_stat, w_pval = stats.wilcoxon(target_errors, zero_errors)
            summary["statistical_tests"][f"{test_target}_vs_Zero_Baseline"] = {
                "t_statistic": float(t_stat),
                "p_value_parametric": float(p_val),
                "wilcoxon_stat": float(w_stat),
                "p_value_nonparametric": float(w_pval),
                "significant_at_05": bool(p_val < 0.05),
            }

    return summary


def main() -> None:
    print("\n" + "=" * 80)
    print("      QUANT RISK FORECAST — MODULE 9: RESEARCH VALIDATION BENCHMARK     ")
    print("=" * 80 + "\n")
    
    tickers = ["AAPL", "MSFT", "AMZN", "JPM", "XOM"]
    _, ticker_series = load_evaluation_data(tickers)
    samples = extract_evaluation_samples(ticker_series, stride=10, horizon=20, lookback=120)
    
    logger.info("Initializing ModelManager (Base TimesFM, load_adapters=False) ...")
    manager = ModelManager(device="cpu", load_adapters=False)
    manager._init_tfm()
    
    results_df = run_batch_evaluation(samples, manager, router=None, horizon=20)
    
    csv_path = os.path.join(EVAL_OUTPUT_DIR, "research_forecasts_v2.csv")
    results_df.to_csv(csv_path, index=False)
    logger.info(f"Saved forecast results table to {csv_path}")
    
    summary = compute_aggregate_metrics(results_df)
    json_path = os.path.join(EVAL_OUTPUT_DIR, "research_metrics_v2.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved research metrics to {json_path}")
    
    print("\n" + "=" * 80)
    print("              OUT-OF-SAMPLE FORECAST BENCHMARK RESULTS (2024-2026)      ")
    print("=" * 80)
    print(f"Total Evaluated Windows : {summary['n_samples']} observations")
    print(f"Historical Date Range   : {summary['date_range'][0]} to {summary['date_range'][1]}")
    print(f"Target Assets Evaluated : {', '.join(summary['tickers'])}")
    print("-" * 80)
    
    header = f"{'Model':<20} | {'Cum MAE':<9} | {'Cum RMSE':<9} | {'Dir Acc':<8} | {'Daily MAE':<10} | {'Bias':<9}"
    print(header)
    print("-" * len(header))
    
    for m, vals in summary["models"].items():
        print(
            f"{m:<20} | {vals['cum_mae']*100:>7.3f}% | {vals['cum_rmse']*100:>7.3f}% | "
            f"{vals['cum_directional_accuracy']*100:>6.1f}% | {vals['daily_mae']*100:>8.4f}% | {vals['mean_bias']*100:>+7.3f}%"
        )
    print("=" * 80)
    
    print("\n[+] Statistical Significance (vs Zero Baseline):")
    for test_name, res in summary["statistical_tests"].items():
        sig_str = "YES (p < 0.05)" if res["significant_at_05"] else "NO (p >= 0.05)"
        print(f"  * {test_name:<30}: t = {res['t_statistic']:+.4f}, p = {res['p_value_parametric']:.4f} | Statistically Significant: {sig_str}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
