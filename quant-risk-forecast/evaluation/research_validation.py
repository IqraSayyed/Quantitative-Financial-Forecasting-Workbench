"""
Module 9: Research Validation & Statistical Benchmarking Suite.

Conducts rigorous out-of-sample evaluation of:
1. General Adapter
2. Bull Adapter
3. Bear Adapter
4. Crisis Adapter
5. Hard-Routed MoE
6. Soft-Routed MoE
7. Zero-Return Baseline (0.0 forecast)
8. Historical Mean Baseline (Rolling 120-day mean)

Evaluates strictly held-out test data (2024-01-02 to 2026-03-05) across representative
large-cap tickers, computing daily and cumulative MAE, RMSE, directional accuracy,
prediction bias, statistical significance tests, and regime-stratified breakdowns.
"""

import os
import sys
import json
import logging
from typing import Dict, List, Any, Tuple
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-22s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quant_risk.research.validation")

def get_output_dir() -> str:
    """Returns writable output directory, falling back to brain scratch if needed."""
    candidate = os.path.join(_PROJECT_ROOT, "evaluation")
    try:
        os.makedirs(candidate, exist_ok=True)
        test_file = os.path.join(candidate, ".write_test")
        with open(test_file, "w") as f:
            f.write("ok")
        os.remove(test_file)
        return candidate
    except (PermissionError, OSError):
        scratch_dir = os.path.join(
            r"C:\Users\om jadhav\.gemini\antigravity-cli\brain\1b2025be-caf1-459d-8596-c5967311b9ad\scratch",
            "evaluation",
        )
        os.makedirs(scratch_dir, exist_ok=True)
        return scratch_dir

EVAL_OUTPUT_DIR = get_output_dir()
logger.info(f"Using evaluation output directory: {EVAL_OUTPUT_DIR}")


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
    """
    samples = []
    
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
            
            # Check validity: ensure full horizon and exclude zero-padded tail (> 3 flat days)
            if len(forward_rets) != horizon or np.count_nonzero(forward_rets == 0.0) > 3:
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
    router: MoERouter,
    horizon: int = 20,
) -> pd.DataFrame:
    """
    Runs all 8 forecasting models across all samples using batched TimesFM execution.
    """
    all_contexts = [s["context_returns"] for s in samples]
    n_samples = len(samples)
    
    # -------------------------------------------------------------
    # 1. Evaluate HMM Regimes & Router Decisions
    # -------------------------------------------------------------
    logger.info("Evaluating HMM regime posteriors and router decisions ...")
    router_decisions = []
    for s in samples:
        decision = router.route(s["row_metadata"], ticker=s["ticker"], mode="hard")
        router_decisions.append(decision)
        
    # -------------------------------------------------------------
    # 2. Batch Forecast with TimesFM Adapters
    # -------------------------------------------------------------
    adapters = ["general", "bull", "bear", "crisis"]
    adapter_forecasts: Dict[str, np.ndarray] = {}
    
    # Batch size for TimesFM inference
    batch_size = 32
    
    for adapter in adapters:
        logger.info(f"Running TimesFM batch inference with adapter: '{adapter}' ...")
        manager.tfm.model.set_adapter(adapter)
        
        preds_list = []
        for i in range(0, n_samples, batch_size):
            batch_ctx = all_contexts[i : i + batch_size]
            pts, _ = manager.tfm.forecast(horizon=horizon, inputs=batch_ctx)
            preds_list.append(pts)
            
        adapter_forecasts[adapter] = np.vstack(preds_list)  # Shape: (N, 20)
        logger.info(f"Completed '{adapter}' adapter forecasts: {adapter_forecasts[adapter].shape}")
        
    # -------------------------------------------------------------
    # 3. Assemble Forecasts for All 8 Models
    # -------------------------------------------------------------
    logger.info("Synthesizing predictions for all 8 evaluation models ...")
    
    records = []
    for i, s in enumerate(samples):
        dec = router_decisions[i]
        gt_daily = s["ground_truth_daily"]
        gt_cum = s["ground_truth_cum"]
        ctx = s["context_returns"]
        
        # Expert predictions
        p_gen = adapter_forecasts["general"][i]
        p_bull = adapter_forecasts["bull"][i]
        p_bear = adapter_forecasts["bear"][i]
        p_crisis = adapter_forecasts["crisis"][i]
        
        # Hard MoE: select adapter based on argmax state
        p_hard = adapter_forecasts[dec.selected_adapter][i]
        
        # Soft MoE: weighted average across all adapters by posterior probability
        w_bull = dec.adapter_probabilities["bull"]
        w_bear = dec.adapter_probabilities["bear"]
        w_crisis = dec.adapter_probabilities["crisis"]
        w_gen = dec.adapter_probabilities["general"]
        p_soft = w_bull * p_bull + w_bear * p_bear + w_crisis * p_crisis + w_gen * p_gen
        
        # Baseline 1: Zero return
        p_zero = np.zeros(horizon, dtype=np.float32)
        
        # Baseline 2: Historical mean of 120-day context
        hist_mean = float(np.mean(ctx))
        p_mean = np.full(horizon, hist_mean, dtype=np.float32)
        
        model_dict = {
            "General": p_gen,
            "Bull_Expert": p_bull,
            "Bear_Expert": p_bear,
            "Crisis_Expert": p_crisis,
            "Hard_MoE": p_hard,
            "Soft_MoE": p_soft,
            "Zero_Baseline": p_zero,
            "Hist_Mean_Baseline": p_mean,
        }
        
        base_record = {
            "ticker": s["ticker"],
            "target_date": s["target_date"],
            "hmm_state": dec.primary_state,
            "selected_adapter": dec.selected_adapter,
            "confidence": dec.confidence,
            "gt_cum_return": gt_cum,
            "gt_daily_mean": float(np.mean(gt_daily)),
            "gt_daily_std": float(np.std(gt_daily)),
            "context_mean": float(np.mean(ctx)),
            "context_std": float(np.std(ctx)),
        }
        
        # Compute errors for each model
        for m_name, pred_daily in model_dict.items():
            pred_cum = float(np.prod(1.0 + pred_daily) - 1.0)
            
            daily_mae = float(np.mean(np.abs(pred_daily - gt_daily)))
            daily_rmse = float(np.sqrt(np.mean((pred_daily - gt_daily) ** 2)))
            cum_mae = float(np.abs(pred_cum - gt_cum))
            cum_rmse = float((pred_cum - gt_cum) ** 2)
            bias = float(pred_cum - gt_cum)
            
            # Directional accuracy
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
        
    results_df = pd.DataFrame(records)
    return results_df


def compute_aggregate_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes overall summary statistics, statistical comparisons, and regime breakdowns.
    """
    models = [
        "General", "Bull_Expert", "Bear_Expert", "Crisis_Expert",
        "Hard_MoE", "Soft_MoE", "Zero_Baseline", "Hist_Mean_Baseline"
    ]
    
    summary: Dict[str, Any] = {
        "n_samples": len(df),
        "date_range": [str(df["target_date"].min()), str(df["target_date"].max())],
        "tickers": list(df["ticker"].unique()),
        "models": {},
        "regime_breakdown": {},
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
        
    # Statistical significance: Paired t-test between Hard_MoE vs General & Baselines
    for baseline in ["General", "Zero_Baseline", "Hist_Mean_Baseline"]:
        moe_errors = df["Hard_MoE_cum_mae"].values
        base_errors = df[f"{baseline}_cum_mae"].values
        t_stat, p_val = stats.ttest_rel(moe_errors, base_errors)
        w_stat, w_pval = stats.wilcoxon(moe_errors, base_errors)
        
        summary["statistical_tests"][f"Hard_MoE_vs_{baseline}"] = {
            "t_statistic": float(t_stat),
            "p_value_parametric": float(p_val),
            "wilcoxon_stat": float(w_stat),
            "p_value_nonparametric": float(w_pval),
            "significant_at_05": bool(p_val < 0.05),
        }
        
    # Performance by HMM Regime
    adapter_to_model = {
        "general": "General",
        "bull": "Bull_Expert",
        "bear": "Bear_Expert",
        "crisis": "Crisis_Expert",
    }
    for state_id, group in df.groupby("hmm_state"):
        state_id = int(state_id)
        desc = STATE_DESCRIPTIONS.get(state_id, f"State {state_id}")
        assigned_adapter = STATE_TO_ADAPTER_MAP.get(state_id, "general")
        expert_m = adapter_to_model.get(assigned_adapter, "General")
        
        regime_models = list(dict.fromkeys(["Hard_MoE", "General", expert_m, "Zero_Baseline"]))
        
        summary["regime_breakdown"][str(state_id)] = {
            "description": desc,
            "assigned_adapter": assigned_adapter,
            "count": len(group),
            "percentage": float(len(group) / len(df)),
            "models": {
                m: {
                    "cum_mae": float(group[f"{m}_cum_mae"].mean()),
                    "cum_rmse": float(np.sqrt(group[f"{m}_cum_rmse"].mean())),
                    "cum_directional_accuracy": float(group[f"{m}_dir_acc"].mean()),
                    "mean_bias": float(group[f"{m}_bias"].mean()),
                }
                for m in regime_models
            }
        }
        
    return summary


def generate_validation_plots(df: pd.DataFrame, summary: Dict[str, Any]) -> List[str]:
    """Generates visualization charts for the research validation report."""
    plots_saved = []
    
    # ------------------------------------------------------------------
    # Plot 1: Cumulative Return MAE and RMSE Comparison Across All 8 Models
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    models = list(summary["models"].keys())
    cum_maes = [summary["models"][m]["cum_mae"] * 100 for m in models]
    cum_rmses = [summary["models"][m]["cum_rmse"] * 100 for m in models]
    
    colors = ["#2b5c8f", "#e26d5c", "#723c70", "#d4a373", "#2a9d8f", "#e76f51", "#6c757d", "#495057"]
    
    ax1.barh(models, cum_maes, color=colors)
    ax1.set_xlabel("Cumulative 20-Day Return MAE (%)")
    ax1.set_title("Forecast Accuracy (Lower is Better)")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    
    ax2.barh(models, cum_rmses, color=colors)
    ax2.set_xlabel("Cumulative 20-Day Return RMSE (%)")
    ax2.set_title("Root Mean Square Error (Lower is Better)")
    ax2.grid(axis="x", linestyle="--", alpha=0.6)
    
    plt.tight_layout()
    p1_path = os.path.join(EVAL_OUTPUT_DIR, "research_error_comparison.png")
    fig.savefig(p1_path, dpi=300)
    plt.close(fig)
    plots_saved.append(p1_path)
    
    # ------------------------------------------------------------------
    # Plot 2: Directional Accuracy Across Models
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    dir_accs = [summary["models"][m]["cum_directional_accuracy"] * 100 for m in models]
    
    bars = ax.bar(models, dir_accs, color=colors)
    ax.axhline(50.0, color="red", linestyle="--", label="Random Guess (50%)")
    ax.set_ylabel("Directional Accuracy (%)")
    ax.set_title("Cumulative 20-Day Return Directional Accuracy")
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9)
        
    plt.tight_layout()
    p2_path = os.path.join(EVAL_OUTPUT_DIR, "research_directional_accuracy.png")
    fig.savefig(p2_path, dpi=300)
    plt.close(fig)
    plots_saved.append(p2_path)
    
    # ------------------------------------------------------------------
    # Plot 3: Predicted vs Actual Scatter Plot for Hard MoE vs Zero Baseline
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 8))
    
    gt_cum = df["gt_cum_return"].values * 100
    moe_cum = df["Hard_MoE_pred_cum"].values * 100
    
    ax.scatter(gt_cum, moe_cum, alpha=0.5, color="#2a9d8f", edgecolors="none", label="Hard MoE Forecasts")
    
    lims = [
        np.min([ax.get_xlim(), ax.get_ylim()]),
        np.max([ax.get_xlim(), ax.get_ylim()]),
    ]
    ax.plot(lims, lims, "r--", alpha=0.75, label="Perfect Forecast Line (1:1)")
    ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(0, color="gray", linestyle=":", alpha=0.5)
    
    ax.set_xlabel("Actual 20-Day Cumulative Return (%)")
    ax.set_ylabel("Predicted 20-Day Cumulative Return (%)")
    ax.set_title("Out-of-Sample Predictions vs Actual Realized Returns")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    p3_path = os.path.join(EVAL_OUTPUT_DIR, "research_predictions_scatter.png")
    fig.savefig(p3_path, dpi=300)
    plt.close(fig)
    plots_saved.append(p3_path)
    
    logger.info(f"Saved {len(plots_saved)} research validation plots to {EVAL_OUTPUT_DIR}")
    return plots_saved


def main() -> None:
    print("\n" + "=" * 80)
    print("      QUANT RISK FORECAST — MODULE 9: RESEARCH VALIDATION BENCHMARK     ")
    print("=" * 80 + "\n")
    
    # 5 Major Liquid US Equities across diverse sectors
    tickers = ["AAPL", "MSFT", "AMZN", "JPM", "XOM"]
    
    # Load data
    _, ticker_series = load_evaluation_data(tickers)
    
    # Extract out-of-sample samples (stride 10 = semi-overlapping, 269 samples)
    samples = extract_evaluation_samples(ticker_series, stride=10, horizon=20, lookback=120)
    
    # Initialize Engine & Router
    logger.info("Initializing ModelManager and MoERouter ...")
    manager = ModelManager(device="cpu")
    manager._init_tfm()
    router = MoERouter()
    
    # Run Batch Evaluation
    results_df = run_batch_evaluation(samples, manager, router, horizon=20)
    
    # Save Forecasts Table
    csv_path = os.path.join(EVAL_OUTPUT_DIR, "research_forecasts.csv")
    results_df.to_csv(csv_path, index=False)
    logger.info(f"Saved forecast results table to {csv_path}")
    
    # Compute Summary Metrics
    summary = compute_aggregate_metrics(results_df)
    
    # Save Machine-Readable JSON
    json_path = os.path.join(EVAL_OUTPUT_DIR, "research_metrics.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved research metrics to {json_path}")
    
    # Generate Plots
    plots = generate_validation_plots(results_df, summary)
    
    # Print Metrics Summary Table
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
    
    print("\n[+] Statistical Significance (Hard MoE vs Baselines):")
    for test_name, res in summary["statistical_tests"].items():
        sig_str = "YES (p < 0.05)" if res["significant_at_05"] else "NO (p >= 0.05)"
        print(f"  • {test_name:<26}: t = {res['t_statistic']:+.4f}, p = {res['p_value_parametric']:.4f} | Statistically Significant: {sig_str}")
        
    print("\n[+] Regime-Specific Evaluation Breakdown:")
    for sid, rdata in summary["regime_breakdown"].items():
        print(f"  • State {sid} ({rdata['description']}) — {rdata['count']} samples ({rdata['percentage']*100:.1f}%):")
        for m_name, m_vals in rdata["models"].items():
            print(f"      - {m_name:<16}: Cum MAE = {m_vals['cum_mae']*100:.3f}%, Dir Acc = {m_vals['cum_directional_accuracy']*100:.1f}%")
            
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
