"""
Regime feature engineering.

Extracts features that characterise the *market state* from each monthly
window.  These features drive the HMM / GMM clustering — they are NOT
the same as the price features used for forecasting.

Features produced:
    * avg_return          — already in monthly data
    * rolling_volatility  — already in monthly data
    * max_drawdown        — already in monthly data
    * vix_percentile      — VIX level as a percentile within the dataset
    * cross_asset_corr    — average pairwise correlation of equity returns
    * trend_strength      — return / volatility ratio (Sharpe-like)
    * market_breadth      — fraction of tickers with positive avg return
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config.settings import US_EQUITY_TICKERS

logger = logging.getLogger("quant_risk.regime.regime_features")

# Columns produced by the window generator that are always present
_METADATA_COLS = [
    "avg_return",
    "rolling_volatility",
    "max_drawdown",
]


def _safe_col(df: pd.DataFrame, candidates: List[str]) -> str | None:
    """Return the first column from *candidates* found in *df*, or None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def extract_regime_features(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Build the regime-feature matrix from monthly windows.

    The function looks for pre-computed metadata columns (``avg_return``,
    ``rolling_volatility``, ``max_drawdown``) and derives additional
    market-state descriptors.

    Args:
        df: Monthly window DataFrame (concatenation of train+val+test or
            train-only, depending on the caller).

    Returns:
        Tuple of:
            - ``features``: Scaled numeric DataFrame (N×D) ready for
              clustering, indexed identically to *df*.
            - ``scaler``: Fitted ``StandardScaler`` for re-use during
              daily-window labeling.
    """
    features: dict[str, pd.Series] = {}

    # ------------------------------------------------------------------
    # 1) Core metadata columns
    # ------------------------------------------------------------------
    for col in _METADATA_COLS:
        if col in df.columns:
            features[col] = df[col].astype(float)
        else:
            logger.warning(f"Missing expected column: {col}")
            features[col] = pd.Series(0.0, index=df.index)

    # ------------------------------------------------------------------
    # 2) VIX percentile
    # ------------------------------------------------------------------
    vix_col = _safe_col(df, ["^VIX_close", "VIX_close", "^VIX_rolling_vol_20"])
    if vix_col is not None:
        vix = df[vix_col].astype(float)
        features["vix_percentile"] = vix.rank(pct=True)
    else:
        # Fall back: use rolling_volatility as a proxy
        features["vix_percentile"] = features["rolling_volatility"].rank(pct=True)
        logger.info("VIX column not found — using rolling_volatility percentile")

    # ------------------------------------------------------------------
    # 3) Trend strength (return / volatility = Sharpe-like)
    # ------------------------------------------------------------------
    vol = features["rolling_volatility"].replace(0, np.nan)
    features["trend_strength"] = features["avg_return"] / vol
    features["trend_strength"] = features["trend_strength"].fillna(0.0)

    # ------------------------------------------------------------------
    # 4) Market breadth  (fraction of tickers with positive return)
    # ------------------------------------------------------------------
    return_cols = [
        c for c in df.columns
        if c.endswith("_daily_return") or c.endswith("_log_return")
    ]
    if return_cols:
        breadth = (df[return_cols].astype(float) > 0).mean(axis=1)
        features["market_breadth"] = breadth
    else:
        features["market_breadth"] = pd.Series(0.5, index=df.index)

    # ------------------------------------------------------------------
    # 5) Cross-asset correlation proxy
    # ------------------------------------------------------------------
    # Average absolute correlation among equity returns within each window
    # (computed per-row as mean of the last-row return values — a rough proxy)
    equity_return_cols = [
        c for c in df.columns
        if any(c.startswith(f"{t}_") for t in US_EQUITY_TICKERS)
        and ("_daily_return" in c or "_log_return" in c)
    ]
    if len(equity_return_cols) >= 2:
        equity_returns = df[equity_return_cols].astype(float)
        # Row-wise std across tickers — low std ≈ high correlation
        row_std = equity_returns.std(axis=1)
        row_mean_abs = equity_returns.abs().mean(axis=1)
        features["cross_asset_corr"] = 1.0 - (row_std / row_mean_abs.replace(0, np.nan)).fillna(0)
    else:
        features["cross_asset_corr"] = pd.Series(0.0, index=df.index)

    # ------------------------------------------------------------------
    # Assemble & scale
    # ------------------------------------------------------------------
    feature_df = pd.DataFrame(features, index=df.index)

    # Fill remaining NaN
    feature_df = feature_df.fillna(0.0)

    # Clip extreme outliers (±5 σ of each column)
    for col in feature_df.columns:
        mean, std = feature_df[col].mean(), feature_df[col].std()
        if std > 0:
            feature_df[col] = feature_df[col].clip(mean - 5 * std, mean + 5 * std)

    # Standard-scale
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_df.values)
    scaled_df = pd.DataFrame(scaled, columns=feature_df.columns, index=df.index)

    logger.info(
        f"Regime features: {scaled_df.shape[1]} columns, "
        f"{scaled_df.shape[0]:,} samples"
    )

    return scaled_df, scaler
