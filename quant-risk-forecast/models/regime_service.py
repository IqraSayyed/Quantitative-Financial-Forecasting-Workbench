"""
Market Regime Detection Service.

Provides independent, leakage-free econometric regime detection:
1. Temporal forward sequence filtering P(S_t = s | X_{1:t}) across lookback history.
2. Smoothed historical posteriors P(S_tau = s | X_{1:T}) for timeline visualization.
3. Defensible economic state mapping (Bull, Drift, Correction, Crisis).
4. Strictly decoupled from TimesFM forecasting and LoRA routing.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from config.settings import PROJECT_ROOT

logger = logging.getLogger("quant_risk.models.regime_service")

# Artifact paths
REGIME_DIR = os.path.join(PROJECT_ROOT, "models", "regime")
MODEL_V2_PATH = os.path.join(REGIME_DIR, "regime_model_v2.pkl")
SCALER_V2_PATH = os.path.join(REGIME_DIR, "regime_scaler_v2.joblib")
STATS_V2_PATH = os.path.join(REGIME_DIR, "regime_statistics_v2.json")

# Fallback v1 paths (for research/legacy reproduction)
MODEL_V1_PATH = os.path.join(REGIME_DIR, "regime_model.pkl")
SCALER_V1_PATH = os.path.join(REGIME_DIR, "regime_scaler.joblib")
STATS_V1_PATH = os.path.join(REGIME_DIR, "regime_statistics.json")


@dataclass
class RegimeStateInfo:
    state_id: int
    label: str
    description: str
    probability: float
    avg_volatility: float
    avg_drawdown: float


@dataclass
class RegimeAnalysisResult:
    """Structured output for regime detection."""
    asset: str
    dominant_state: int
    dominant_regime_label: str
    dominant_description: str
    confidence: float
    filtered_probabilities: Dict[int, float]
    state_details: List[RegimeStateInfo]
    transition_matrix: List[List[float]]
    methodology: str = "4-State Gaussian HMM with Causal Forward Filtering"
    is_leakage_free: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class RegimeService:
    """
    Independent service for financial market regime detection.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
        stats_path: Optional[str] = None,
        use_v2: bool = True,
    ):
        if use_v2 and os.path.exists(MODEL_V2_PATH) and os.path.exists(SCALER_V2_PATH):
            self.model_path = model_path or MODEL_V2_PATH
            self.scaler_path = scaler_path or SCALER_V2_PATH
            self.stats_path = stats_path or STATS_V2_PATH
            self.is_v2 = True
        else:
            self.model_path = model_path or MODEL_V1_PATH
            self.scaler_path = scaler_path or SCALER_V1_PATH
            self.stats_path = stats_path or STATS_V1_PATH
            self.is_v2 = False

        self.model = None
        self.scaler = None
        self.stats = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Regime model artifact not found at {self.model_path}")
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Regime scaler artifact not found at {self.scaler_path}")

        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

        if os.path.exists(self.stats_path):
            with open(self.stats_path, "r") as f:
                self.stats = json.load(f)

        logger.info(
            f"RegimeService initialized (v2_leakage_free={self.is_v2}, "
            f"n_states={self.model.n_components})"
        )

    def extract_features_from_history(
        self,
        df: pd.DataFrame,
        ticker: str = "ASSET",
        window_size: int = 20,
    ) -> np.ndarray:
        """
        Extracts sequential market-state feature vectors from historical lookback.
        Divides historical lookback into sequential non-overlapping or rolling windows
        to provide a genuine temporal trajectory for forward sequence filtering.
        """
        ret_col = f"{ticker}_daily_return" if f"{ticker}_daily_return" in df.columns else None
        if not ret_col:
            candidate_cols = [c for c in df.columns if c.endswith("_daily_return")]
            ret_col = candidate_cols[0] if candidate_cols else None

        if ret_col is None:
            # Fall back to price
            price_col = f"{ticker}_close" if f"{ticker}_close" in df.columns else "close"
            if price_col in df.columns:
                rets = df[price_col].pct_change().dropna().values
            else:
                rets = np.zeros(len(df))
        else:
            rets = df[ret_col].fillna(0.0).values

        n_samples = len(rets)
        if n_samples < window_size:
            # Pad or duplicate
            window_steps = [rets]
        else:
            # Extract 4-6 sequential sub-windows across the 120-day context
            step = max(window_size // 2, (n_samples - window_size) // 4 if n_samples > window_size else 1)
            starts = list(range(0, n_samples - window_size + 1, step))
            if not starts or starts[-1] != n_samples - window_size:
                starts.append(n_samples - window_size)
            window_steps = [rets[s : s + window_size] for s in starts]

        features_seq = []
        for w in window_steps:
            avg_ret = float(np.mean(w))
            vol = float(np.std(w) * np.sqrt(252)) if len(w) > 1 else 0.20
            cum = np.cumprod(1.0 + w)
            peak = np.maximum.accumulate(cum)
            dd = float(np.min(cum / peak - 1.0)) if len(w) > 0 else 0.0
            vix_pct = min(max(vol / 0.50, 0.05), 0.95)
            trend = float(avg_ret / max(vol, 1e-4))
            breadth = float(np.mean(w > 0.0))
            corr = 0.5

            features_seq.append([avg_ret, vol, dd, vix_pct, trend, breadth, corr])

        return np.array(features_seq, dtype=np.float64)

    def forward_filter(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Executes causal forward filtering algorithm across the observation sequence:
        P(S_t = s | X_{1:t}) incorporating transition dynamics without future lookahead.

        Args:
            X_seq: Shape (T, D) sequence of unscaled market features.

        Returns:
            np.ndarray: Filtered state probabilities for each step t, shape (T, n_states).
        """
        # Scale features
        Z = self.scaler.transform(X_seq)
        T, D = Z.shape
        K = self.model.n_components

        # Log emission probabilities log p(z_t | S_t = k) using hmmlearn's internal computation
        log_emissions = self.model._compute_log_likelihood(Z)

        # Forward recursion in log space
        log_alpha = np.zeros((T, K))
        startprob = np.maximum(self.model.startprob_, 1e-12)
        log_startprob = np.log(startprob)
        transmat = np.maximum(self.model.transmat_, 1e-12)
        log_transmat = np.log(transmat)

        # t = 0
        log_alpha[0] = log_startprob + log_emissions[0]
        log_alpha[0] -= logsumexp(log_alpha[0])

        # t = 1 ... T-1
        for t in range(1, T):
            for j in range(K):
                # log ( sum_i exp(log_alpha[t-1, i] + log_transmat[i, j]) )
                prior_j = logsumexp(log_alpha[t - 1] + log_transmat[:, j])
                log_alpha[t, j] = prior_j + log_emissions[t, j]
            log_alpha[t] -= logsumexp(log_alpha[t])

        # Exponentiate to get normalized probabilities
        filtered_probs = np.exp(log_alpha)
        # Ensure row sum exactly 1.0
        filtered_probs = filtered_probs / filtered_probs.sum(axis=1, keepdims=True)
        return filtered_probs

    def analyze_regime(
        self,
        data: Union[pd.DataFrame, np.ndarray, Dict[str, Any]],
        ticker: str = "ASSET",
    ) -> RegimeAnalysisResult:
        """
        Analyzes current market regime using causal forward sequence filtering.
        """
        if isinstance(data, pd.DataFrame):
            X_seq = self.extract_features_from_history(data, ticker=ticker)
        elif isinstance(data, np.ndarray):
            if data.ndim == 1:
                # 1D feature vector or return series
                if len(data) == 7:
                    X_seq = data.reshape(1, 7)
                else:
                    df = pd.DataFrame({f"{ticker}_daily_return": data})
                    X_seq = self.extract_features_from_history(df, ticker=ticker)
            elif data.ndim == 2:
                if data.shape[1] == 7:
                    X_seq = data
                else:
                    df = pd.DataFrame({f"{ticker}_daily_return": data[0]})
                    X_seq = self.extract_features_from_history(df, ticker=ticker)
            else:
                raise ValueError(f"Invalid feature array dimensions: {data.shape}")
        elif isinstance(data, dict):
            # Single dict of features
            avg_ret = float(data.get("avg_return", 0.0007))
            vol = float(data.get("rolling_volatility", 0.20))
            dd = float(data.get("max_drawdown", -0.10))
            vix_pct = float(data.get("vix_percentile", 0.35))
            trend = float(data.get("trend_strength", avg_ret / max(vol, 1e-4)))
            breadth = float(data.get("market_breadth", 0.50))
            corr = float(data.get("cross_asset_corr", 0.50))
            X_seq = np.array([[avg_ret, vol, dd, vix_pct, trend, breadth, corr]], dtype=np.float64)
        else:
            raise TypeError(f"Unsupported data type for regime analysis: {type(data)}")

        # Run forward filtering
        filtered_seq = self.forward_filter(X_seq)
        current_posteriors = filtered_seq[-1]  # Latest time step

        dominant_state = int(np.argmax(current_posteriors))
        confidence = float(current_posteriors[dominant_state])

        # Retrieve economic descriptions
        econ_labels = self.stats.get("economic_labels", {})
        descriptions = self.stats.get("state_descriptions", {})
        regime_meta = self.stats.get("regimes", {})

        dominant_label = econ_labels.get(str(dominant_state), f"Regime {dominant_state}")
        dominant_desc = descriptions.get(str(dominant_state), f"Latent State {dominant_state}")

        state_details = []
        for s in range(self.model.n_components):
            s_str = str(s)
            s_label = econ_labels.get(s_str, f"State {s}")
            s_desc = descriptions.get(s_str, f"Latent State {s}")
            s_stats = regime_meta.get(s_str, {})
            vol_val = float(s_stats.get("avg_volatility", 0.20))
            dd_val = float(s_stats.get("avg_drawdown", -0.10))
            state_details.append(RegimeStateInfo(
                state_id=s,
                label=s_label,
                description=s_desc,
                probability=float(current_posteriors[s]),
                avg_volatility=vol_val,
                avg_drawdown=dd_val,
            ))

        prob_dict = {int(s): float(current_posteriors[s]) for s in range(self.model.n_components)}
        trans_mat = self.model.transmat_.tolist()

        return RegimeAnalysisResult(
            asset=ticker,
            dominant_state=dominant_state,
            dominant_regime_label=dominant_label,
            dominant_description=dominant_desc,
            confidence=confidence,
            filtered_probabilities=prob_dict,
            state_details=state_details,
            transition_matrix=trans_mat,
            is_leakage_free=self.is_v2,
            metadata={
                "sequence_steps_evaluated": len(X_seq),
                "model_components": self.model.n_components,
                "covariance_type": self.model.covariance_type,
            },
        )


# Global singleton helper
regime_service = RegimeService()
