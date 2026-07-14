"""
Regime evaluation & visualisation.

Generates diagnostic plots comparing discovered regimes against
known market events.  These are for validation ONLY — never used
during training.

Plots produced (saved to ``evaluation/regime/``):
    * Regime timeline with market-event overlays
    * Transition matrix heatmap
    * Duration histogram per regime
    * Regime distribution bar chart
"""

import logging
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.evaluation")

# Colour palette for regimes
_REGIME_COLORS = [
    "#d62728",  # crisis  — red
    "#ff7f0e",  # bear    — orange
    "#2ca02c",  # recovery — green
    "#1f77b4",  # weak bull — blue
    "#9467bd",  # strong bull — purple
]

# Expert group colours
_EXPERT_COLORS = {
    "crisis": "#d62728",
    "bear": "#ff7f0e",
    "bull": "#2ca02c",
}


def run_evaluation(
    monthly_df: pd.DataFrame,
    labels: np.ndarray,
    regime_statistics: Dict[str, Any],
    cluster_mapping: Dict[str, Any],
    market_events: Optional[pd.DataFrame] = None,
    model_selection_report: Optional[Dict[str, Any]] = None,
    output_dir: str = None,
) -> List[str]:
    """
    Generate all evaluation plots.

    Args:
        monthly_df: Monthly window DataFrame (with ``target_date`` or
                    ``window_end_date`` for the x-axis).
        labels: Regime labels aligned with *monthly_df*.
        regime_statistics: Output of ``compute_regime_statistics``.
        cluster_mapping: Output of ``build_cluster_mapping``.
        market_events: Market events DataFrame (optional).
        model_selection_report: Output of ``train_and_select_model`` (optional).
        output_dir: Directory to save plots. Defaults to ``config.EVAL_DIR``.

    Returns:
        List of saved file paths.
    """
    output_dir = output_dir or config.EVAL_DIR
    os.makedirs(output_dir, exist_ok=True)

    saved: List[str] = []

    # Determine date column
    date_col = None
    for candidate in ("target_date", "window_end_date"):
        if candidate in monthly_df.columns:
            date_col = candidate
            break
    if date_col is None:
        logger.warning("No date column found — skipping timeline plot")
        dates = pd.date_range("2000-01-01", periods=len(labels), freq="M")
    else:
        dates = pd.to_datetime(monthly_df[date_col])

    # 1) Regime timeline
    path = _plot_regime_timeline(
        dates, labels, cluster_mapping, market_events, output_dir
    )
    saved.append(path)

    # 2) Transition matrix
    path = _plot_transition_matrix(
        regime_statistics, cluster_mapping, output_dir
    )
    saved.append(path)

    # 3) Duration histogram
    path = _plot_duration_histogram(labels, cluster_mapping, output_dir)
    saved.append(path)

    # 4) Regime distribution
    path = _plot_regime_distribution(
        labels, regime_statistics, cluster_mapping, output_dir
    )
    saved.append(path)
    
    # 5) Model selection (AIC/BIC)
    if model_selection_report is not None and "metrics" in model_selection_report:
        path = _plot_model_selection(model_selection_report, output_dir)
        saved.append(path)

    logger.info(f"Evaluation plots saved to {output_dir}")
    return saved


# -----------------------------------------------------------------------
# Individual plots
# -----------------------------------------------------------------------

def _plot_model_selection(report: Dict, output_dir: str) -> str:
    """Plot AIC, BIC, and Log-Likelihood for candidate models."""
    metrics = report["metrics"]
    if not metrics:
        return ""
        
    n_regimes = [m["n_regimes"] for m in metrics]
    aic = [m["aic"] for m in metrics]
    bic = [m["bic"] for m in metrics]
    ll = [m["log_likelihood"] for m in metrics]
    best_n = report.get("best_n_regimes")
    
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    # Plot AIC and BIC on primary y-axis
    ax1.plot(n_regimes, aic, marker='o', label="AIC", color="tab:blue")
    ax1.plot(n_regimes, bic, marker='s', label="BIC", color="tab:orange")
    ax1.set_xlabel("Number of Regimes (Hidden States)")
    ax1.set_ylabel("Information Criterion (Lower is better)")
    ax1.set_xticks(n_regimes)
    
    # Highlight the selected best model
    if best_n:
        ax1.axvline(best_n, color="grey", linestyle="--", alpha=0.5, label=f"Selected (N={best_n})")
        
    # Plot Log-Likelihood on secondary y-axis
    ax2 = ax1.twinx()
    ax2.plot(n_regimes, ll, marker='^', label="Log-Likelihood", color="tab:green", linestyle=":")
    ax2.set_ylabel("Log-Likelihood (Higher is better)")
    
    # Combine legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")
    
    plt.title("Model Selection: AIC / BIC vs. Log-Likelihood")
    plt.tight_layout()
    path = os.path.join(output_dir, "model_selection.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

def _plot_regime_timeline(
    dates: pd.Series,
    labels: np.ndarray,
    cluster_mapping: Dict,
    market_events: Optional[pd.DataFrame],
    output_dir: str,
) -> str:
    """Regime timeline with market-event overlays."""
    fig, ax = plt.subplots(figsize=(18, 5))

    regime_names = cluster_mapping.get("regime_names", {})
    r2e = cluster_mapping.get("regime_to_expert", {})

    # Colour each point by expert group
    colors = [
        _EXPERT_COLORS.get(r2e.get(str(lbl), "bull"), "#999999")
        for lbl in labels
    ]
    ax.scatter(dates, labels, c=colors, s=8, alpha=0.7, zorder=3)

    # Overlay market events as shaded regions
    if market_events is not None:
        for _, event in market_events.iterrows():
            ax.axvspan(
                event["start_date"], event["end_date"],
                alpha=0.15, color="grey", zorder=1,
            )
            mid = event["start_date"] + (event["end_date"] - event["start_date"]) / 2
            ax.text(
                mid, config.N_REGIMES - 0.3,
                event["event"], ha="center", va="top",
                fontsize=6, rotation=45, color="dimgrey",
            )

    ax.set_xlabel("Date")
    ax.set_ylabel("Regime ID")
    ax.set_title("Market Regime Timeline")
    ax.set_yticks(range(config.N_REGIMES))
    ax.set_yticklabels(
        [regime_names.get(str(i), f"Regime {i}") for i in range(config.N_REGIMES)],
        fontsize=8,
    )

    # Legend
    patches = [
        mpatches.Patch(color=c, label=n.title())
        for n, c in _EXPERT_COLORS.items()
    ]
    ax.legend(handles=patches, loc="upper left", fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, "regime_timeline.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_transition_matrix(
    regime_statistics: Dict,
    cluster_mapping: Dict,
    output_dir: str,
) -> str:
    """Transition matrix heatmap."""
    matrix = np.array(regime_statistics["transition_matrix"])
    regime_names = cluster_mapping.get("regime_names", {})
    tick_labels = [
        regime_names.get(str(i), f"R{i}") for i in range(len(matrix))
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix)))
    ax.set_yticks(range(len(matrix)))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(tick_labels, fontsize=8)

    # Annotate cells
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            ax.text(
                j, i, f"{matrix[i, j]:.2f}",
                ha="center", va="center", fontsize=7,
                color="white" if matrix[i, j] > 0.5 else "black",
            )

    ax.set_title("Regime Transition Matrix")
    ax.set_xlabel("To Regime")
    ax.set_ylabel("From Regime")
    fig.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    path = os.path.join(output_dir, "transition_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_duration_histogram(
    labels: np.ndarray,
    cluster_mapping: Dict,
    output_dir: str,
) -> str:
    """Duration histogram per regime."""
    regime_names = cluster_mapping.get("regime_names", {})
    n_regimes = config.N_REGIMES

    fig, axes = plt.subplots(1, n_regimes, figsize=(4 * n_regimes, 4), sharey=True)
    if n_regimes == 1:
        axes = [axes]

    for rid in range(n_regimes):
        durations = _get_durations(labels, rid)
        ax = axes[rid]
        if durations:
            ax.hist(durations, bins=max(5, len(set(durations))),
                    color=_REGIME_COLORS[rid % len(_REGIME_COLORS)],
                    edgecolor="white", alpha=0.8)
        ax.set_title(regime_names.get(str(rid), f"Regime {rid}"), fontsize=9)
        ax.set_xlabel("Duration (windows)")
        if rid == 0:
            ax.set_ylabel("Count")

    fig.suptitle("Regime Duration Distributions", fontsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, "duration_histogram.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_regime_distribution(
    labels: np.ndarray,
    regime_statistics: Dict,
    cluster_mapping: Dict,
    output_dir: str,
) -> str:
    """Regime distribution bar chart."""
    regime_names = cluster_mapping.get("regime_names", {})
    regimes = regime_statistics["regimes"]

    names = []
    counts = []
    colors = []
    r2e = cluster_mapping.get("regime_to_expert", {})

    for rid in sorted(regimes.keys(), key=int):
        names.append(regime_names.get(rid, f"Regime {rid}"))
        counts.append(regimes[rid]["count"])
        expert = r2e.get(rid, "bull")
        colors.append(_EXPERT_COLORS.get(expert, "#999999"))

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, counts, color=colors, edgecolor="white")
    ax.set_ylabel("Window Count")
    ax.set_title("Regime Distribution")

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            str(count), ha="center", va="bottom", fontsize=9,
        )

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path = os.path.join(output_dir, "regime_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _get_durations(labels: np.ndarray, regime_id: int) -> List[int]:
    """Get list of consecutive-window durations for a regime."""
    durations = []
    run = 0
    for lbl in labels:
        if lbl == regime_id:
            run += 1
        else:
            if run > 0:
                durations.append(run)
            run = 0
    if run > 0:
        durations.append(run)
    return durations
