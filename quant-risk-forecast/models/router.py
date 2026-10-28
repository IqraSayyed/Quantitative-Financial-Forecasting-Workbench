"""
MoE Router for Module 6: Regime-Aware Mixture of Experts.

Performs:
1. Feature extraction of unscaled market-state indicators from the 120-day lookback window.
2. Single-pass standardization via the saved training scaler (`models/regime/regime_scaler.joblib`).
3. Latent state posterior estimation via the saved HMM (`models/regime/regime_model.pkl`).
4. Mapping of HMM states to the appropriate fine-tuned LoRA expert adapter using the
   Module 3 behavioral routing table.
5. Soft/hard routing dispatch to the real Google TimesFM 2.5 PyTorch engine.
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
import torch

from config.settings import PROJECT_ROOT
from models.model_manager import ModelManager

logger = logging.getLogger("quant_risk.models.router")

# File paths to saved regime artifacts
REGIME_DIR = os.path.join(PROJECT_ROOT, "models", "regime")
HMM_MODEL_PATH = os.path.join(REGIME_DIR, "regime_model.pkl")
HMM_SCALER_PATH = os.path.join(REGIME_DIR, "regime_scaler.joblib")

# Human-readable physical descriptions of each HMM state
STATE_DESCRIPTIONS = {
    0: "Volatile Correction / Bear Transition (Vol ~28%, DD ~ -17.5%)",
    1: "High-Sharpe Steady Bull (Vol ~18%, DD ~ -9.8%)",
    2: "Ultra-Low Volatility Calm Bull (Vol ~13.4%, DD ~ -7.9%)",
    3: "Baseline Market Drift (Vol ~22.8%, DD ~ -13.2%)",
    4: "High-Beta Volatile Expansion (Vol ~40.5%, DD ~ -24.2%)",
    5: "Acute Crisis / Panic Crash (Vol ~65.5%, DD ~ -38.5%)",
}

# Correct behavioral state-to-adapter mapping derived from the Module 3 data audit.
# Maps each physical market state to the adapter that was ACTUALLY trained on that behavior:
# - State 5 (Crisis Crash) was partition-labeled into bull_train.parquet -> 'bull' adapter
# - State 2 (Calm Bull) was partition-labeled into crisis_train.parquet -> 'crisis' adapter
# - State 0 (Correction) was partition-labeled into bear_train.parquet -> 'bear' adapter
# - States 1, 3, 4 (Steady drift / expansion) -> 'general' adapter
STATE_TO_ADAPTER_MAP: Dict[int, str] = {
    5: "bull",     # Functions as the Crash / Extreme Volatility Expert
    2: "crisis",   # Functions as the Low-Volatility Steady Bull Expert
    0: "bear",     # Functions as the Volatile Correction Expert
    1: "general",  # Functions as the General / Steady Drift Expert
    3: "general",  # Functions as the Baseline Market Expert
    4: "general",  # Functions as the High-Beta Expansion Expert
}


@dataclass
class RoutingDecision:
    """Detailed decision output from the MoE Router."""
    primary_state: int
    primary_description: str
    selected_adapter: str
    confidence: float
    state_posteriors: Dict[int, float]
    adapter_probabilities: Dict[str, float]
    routing_mode: str  # 'hard' or 'soft'


@dataclass
class ForecastResult:
    """Structured end-to-end forecast output."""
    ticker: str
    horizon: int
    point_forecast: np.ndarray  # Shape: (horizon,) - forecasted daily returns
    cumulative_return: float    # Compounded return over horizon: prod(1 + r) - 1
    annualized_volatility: float  # Projected annualized volatility
    routing: RoutingDecision
    metadata: Dict[str, Any] = field(default_factory=dict)


class MoERouter:
    """
    Mixture-of-Experts Router linking HMM regime posteriors to TimesFM LoRA adapters.
    """

    def __init__(
        self,
        hmm_path: str = HMM_MODEL_PATH,
        scaler_path: str = HMM_SCALER_PATH,
    ):
        self.hmm_path = hmm_path
        self.scaler_path = scaler_path
        self.hmm = None
        self.scaler = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load the trained HMM and StandardScaler artifacts."""
        if not os.path.exists(self.hmm_path):
            raise FileNotFoundError(f"HMM model artifact not found at {self.hmm_path}")
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"HMM scaler artifact not found at {self.scaler_path}")

        self.hmm = joblib.load(self.hmm_path)
        self.scaler = joblib.load(self.scaler_path)
        logger.info(f"MoERouter initialized with {self.hmm.n_components}-state HMM.")

    def extract_unscaled_features(
        self,
        window_df_or_series: Union[pd.DataFrame, pd.Series, Dict[str, Any]],
        ticker: Optional[str] = None,
    ) -> np.ndarray:
        """
        Extracts the 7 unscaled regime features for a single 120-day historical window.
        Crucially avoids double-scaling: produces raw physical features ready for
        the saved scaler's .transform() method.

        Features:
            1. avg_return: mean daily return
            2. rolling_volatility: annualized std of returns
            3. max_drawdown: peak-to-trough decline
            4. vix_percentile: percentile proxy
            5. trend_strength: avg_return / vol
            6. market_breadth: positive return fraction
            7. cross_asset_corr: correlation proxy (1.0)
        """
        if isinstance(window_df_or_series, pd.Series) or isinstance(window_df_or_series, dict):
            data = dict(window_df_or_series)
            avg_return = float(data.get("avg_return", 0.0))
            vol = float(data.get("rolling_volatility", 0.20))
            dd = float(data.get("max_drawdown", -0.10))
            vix_pct = float(data.get("vix_percentile", min(max(vol / 0.50, 0.05), 0.95)))
            trend = float(avg_return / max(vol, 1e-6))
            breadth = float(data.get("market_breadth", 0.25))
            corr = 1.0
        elif isinstance(window_df_or_series, pd.DataFrame):
            df = window_df_or_series
            # If metadata columns already exist on the row/window
            if "avg_return" in df.columns:
                avg_return = float(df["avg_return"].iloc[-1])
            else:
                ret_col = f"{ticker}_daily_return" if ticker and f"{ticker}_daily_return" in df.columns else None
                if not ret_col:
                    ret_cols = [c for c in df.columns if c.endswith("_daily_return")]
                    ret_col = ret_cols[0] if ret_cols else None
                avg_return = float(df[ret_col].mean()) if ret_col else 0.0007

            if "rolling_volatility" in df.columns:
                vol = float(df["rolling_volatility"].iloc[-1])
            else:
                vol = float(df[ret_col].std() * np.sqrt(252)) if ret_col else 0.20

            if "max_drawdown" in df.columns:
                dd = float(df["max_drawdown"].iloc[-1])
            else:
                rets = df[ret_col].fillna(0.0).values if ret_col else np.zeros(len(df))
                cum_p = np.cumprod(1.0 + rets)
                dd = float(np.min(cum_p / np.maximum.accumulate(cum_p) - 1.0))

            vix_pct = min(max(vol / 0.50, 0.05), 0.95)
            trend = float(avg_return / max(vol, 1e-6))

            ret_cols = [c for c in df.columns if c.endswith("_daily_return") or c.endswith("_log_return")]
            if ret_cols:
                breadth = float((df[ret_cols].iloc[-1] > 0).mean())
            else:
                breadth = 0.25
            corr = 1.0
        else:
            raise TypeError(f"Unsupported data type: {type(window_df_or_series)}")

        raw_vec = np.array([[avg_return, vol, dd, vix_pct, trend, breadth, corr]], dtype=np.float64)
        return raw_vec

    def compute_posteriors(self, raw_features: np.ndarray) -> Tuple[int, float, Dict[int, float]]:
        """
        Applies saved scaler and evaluates HMM posteriors.
        """
        scaled_features = self.scaler.transform(raw_features)
        posteriors_array = self.hmm.predict_proba(scaled_features)[0]

        posteriors_dict = {
            int(i): float(p) for i, p in enumerate(posteriors_array)
        }
        primary_state = int(np.argmax(posteriors_array))
        confidence = float(posteriors_array[primary_state])

        return primary_state, confidence, posteriors_dict

    def route(
        self,
        window_data: Union[pd.DataFrame, pd.Series, Dict[str, Any]],
        ticker: Optional[str] = None,
        mode: str = "hard",
    ) -> RoutingDecision:
        """
        Extracts features, evaluates HMM, and maps state to expert adapter.

        Args:
            window_data: 120-day market window (DataFrame, Series, or dict).
            ticker: Asset ticker symbol.
            mode: 'hard' (argmax dispatch) or 'soft' (posterior probabilities).

        Returns:
            RoutingDecision object with selected adapter and full probabilities.
        """
        raw_features = self.extract_unscaled_features(window_data, ticker=ticker)
        primary_state, confidence, state_posteriors = self.compute_posteriors(raw_features)

        # Aggregate probability mass per expert adapter based on behavioral mapping
        adapter_probs: Dict[str, float] = {
            "bull": 0.0,
            "bear": 0.0,
            "crisis": 0.0,
            "general": 0.0,
        }

        for state_id, prob in state_posteriors.items():
            target_adapter = STATE_TO_ADAPTER_MAP.get(state_id, "general")
            adapter_probs[target_adapter] += prob

        # Select target adapter
        if mode == "hard":
            # Select the adapter mapped to the argmax state, with general fallback
            selected_adapter = STATE_TO_ADAPTER_MAP.get(primary_state, "general")
        else:
            # Select adapter with highest cumulative probability
            selected_adapter = max(adapter_probs.keys(), key=lambda k: adapter_probs[k])

        description = STATE_DESCRIPTIONS.get(primary_state, f"State {primary_state}")

        decision = RoutingDecision(
            primary_state=primary_state,
            primary_description=description,
            selected_adapter=selected_adapter,
            confidence=confidence,
            state_posteriors=state_posteriors,
            adapter_probabilities=adapter_probs,
            routing_mode=mode,
        )

        logger.info(
            f"[MoERouter] State {primary_state} ({description}) -> Adapter '{selected_adapter}' "
            f"(Confidence: {confidence:.2%})"
        )
        return decision


class MoEInferenceEngine:
    """
    End-to-end Inference Pipeline connecting Market Data -> Preprocessing -> HMM Router -> TimesFM.
    """

    def __init__(self, manager: Optional[ModelManager] = None, router: Optional[MoERouter] = None):
        self.manager = manager or ModelManager()
        self.router = router or MoERouter()

    def predict(
        self,
        context_returns: Union[List[float], np.ndarray, torch.Tensor],
        window_metadata: Union[pd.DataFrame, pd.Series, Dict[str, Any]],
        ticker: str = "ASSET",
        horizon: int = 20,
        routing_mode: str = "hard",
    ) -> ForecastResult:
        """
        Runs complete regime-aware forecast.

        Flow:
            1. Market window -> extract unscaled regime features.
            2. Scaler -> standardizes features exactly once.
            3. HMM -> computes 6-state posterior distribution.
            4. Router -> determines target LoRA adapter.
            5. TimesFM -> generates real 20-step forecast using the active adapter.
            6. Output conversion -> calculates 20-day cumulative return and volatility.
        """
        # Step 1-4: Route window to expert adapter
        routing = self.router.route(window_metadata, ticker=ticker, mode=routing_mode)

        # Step 5: TimesFM forecast
        if routing_mode == "hard":
            point_forecast = self.manager.forecast(
                context=context_returns,
                adapter_name=routing.selected_adapter,
                horizon=horizon,
            )
            forecast_trajectory = point_forecast.squeeze()
        else:
            # Soft ensemble mode: run all active adapters and weight by adapter probabilities
            weighted_trajectory = np.zeros(horizon, dtype=np.float32)
            for adapter_name, weight in routing.adapter_probabilities.items():
                if weight > 0.001:
                    fc = self.manager.forecast(context_returns, adapter_name=adapter_name, horizon=horizon).squeeze()
                    weighted_trajectory += weight * fc
            forecast_trajectory = weighted_trajectory

        # Step 6: Output conversions and risk projections
        # Cumulative 20-day simple return: prod(1 + r_i) - 1
        cum_ret = float(np.prod(1.0 + forecast_trajectory) - 1.0)
        ann_vol = float(np.std(forecast_trajectory) * np.sqrt(252))

        return ForecastResult(
            ticker=ticker,
            horizon=horizon,
            point_forecast=forecast_trajectory,
            cumulative_return=cum_ret,
            annualized_volatility=ann_vol,
            routing=routing,
            metadata={
                "context_length": len(context_returns) if hasattr(context_returns, "__len__") else 120,
                "model_architecture": "TimesFM-2.5-200M + LoRA",
            },
        )
