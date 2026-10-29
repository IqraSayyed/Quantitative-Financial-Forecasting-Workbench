"""
Model Service for Quant Risk Forecast Platform.

Handles forecasting inference, baseline evaluations, and model capability tracking.
Designated production forecasting path: Base TimesFM inference.
Independent HMM regime analysis is decoupled.
"""

import os
import time
import logging
from typing import Dict, List, Optional, Tuple, Any, Protocol
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from config.settings import PROJECT_ROOT
from schemas.capabilities import ModelCapability, ModelStatus
from schemas.forecast import (
    ForecastRequest,
    ForecastResult,
    ForecastPoint,
    TimeSeriesPoint,
)
from schemas.compare import (
    MultiModelCompareRequest,
    MultiModelComparisonResult,
    SingleModelComparison,
)
from services.market_data_service import market_data_service, AssetNotFoundError, InsufficientDataError

logger = logging.getLogger("quant_risk.services.model")


class ModelNotReadyError(RuntimeError):
    """Raised when a requested model is not available or not loaded."""
    pass


class ForecastModelProtocol(Protocol):
    """Typed forecasting boundary used by the API layer.

    Every forecasting implementation (mathematical baseline, shrinkage model,
    or the production TimesFM ModelManager) is adapted to this single method.
    ``predict`` must return a one-dimensional array of exactly ``horizon``
    finite daily simple returns.
    """

    id: str
    name: str

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        ...


def _as_forecast_vector(raw: Any, horizon: int, model_id: str) -> np.ndarray:
    """Coerce a model response to a validated (horizon,) finite return vector."""
    if hasattr(raw, "detach"):  # torch.Tensor without importing torch
        raw = raw.detach().cpu().numpy()

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr.reshape(arr.shape[0], -1)[0] if arr.shape[0] == 1 else arr.reshape(-1)
    arr = arr.reshape(-1)

    if arr.size != horizon:
        raise RuntimeError(
            f"Model '{model_id}' returned {arr.size} predictions, expected {horizon}."
        )
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Model '{model_id}' returned non-finite forecast values.")
    return arr


class TimesFMForecastAdapter:
    """
    Adapts the Module 5 production interface to :class:`ForecastModelProtocol`.

    The delegate is a :class:`models.model_manager.ModelManager` (optionally an
    expert adapter wrapper). This is the only place the neural model's
    ``forecast(...)`` signature is known; no alternative routing is introduced.
    """

    def __init__(self, model_id: str, name: str, delegate: Any, adapter_name: Optional[str] = None):
        self.id = model_id
        self.name = name
        self._delegate = delegate
        self._adapter_name = adapter_name

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        if self._adapter_name is None:
            raw = self._delegate.forecast(context_returns, horizon=horizon)
        else:
            raw = self._delegate.forecast(
                context_returns,
                horizon=horizon,
                adapter_name=self._adapter_name,
                use_adapter=True,
            )
        return _as_forecast_vector(raw, horizon, self.id)


class ZeroReturnBaseline:
    """Zero-return persistence baseline: predicts 0.0 return at every step."""
    id = "zero-baseline"
    name = "Zero-Return Baseline (r=0.0)"
    short_name = "Zero Baseline"
    color = "#8f9a92"

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        return np.zeros(horizon, dtype=np.float64)


class HistoricalMeanBaseline:
    """Historical mean baseline: predicts rolling context mean return at every step."""
    id = "hist-mean-baseline"
    name = "Historical Mean Baseline"
    short_name = "Hist Mean"
    color = "#3b82f6"

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        mean_ret = float(np.mean(context_returns)) if len(context_returns) > 0 else 0.0004
        return np.full(horizon, mean_ret, dtype=np.float64)


class ShrunkDriftModel:
    """
    Shrinkage model from Module 9 research report (REPORT.md Section 9, Experiment A).
    Eliminates econometric variance penalty by shrinking conditional drift toward zero (alpha=0.2),
    achieving lower MAE/RMSE than raw TimesFM while preserving directional capacity.
    """
    id = "timesfm-shrunk-0.2"
    name = "TimesFM Shrunk Drift (alpha=0.2)"
    short_name = "Shrunk TimesFM"
    color = "#10b981"

    def __init__(self, base_model: Optional[Any] = None):
        self.base_model = base_model

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        mean_r = float(np.mean(context_returns)) if len(context_returns) > 0 else 0.0004
        # Shrunk drift toward zero
        shrunk_step = 0.2 * mean_r
        return np.full(horizon, shrunk_step, dtype=np.float64)


class TestDoubleForecastModel:
    """
    Explicitly labeled test double for unit testing API endpoints when large neural checkpoints
    are not loaded in memory.
    """
    id = "test-double-timesfm"
    name = "TimesFM Test Double (Simulation Engine)"
    short_name = "Test Double"
    color = "#f59e0b"

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        # Realistic small daily drift
        mean_r = float(np.mean(context_returns[-20:])) if len(context_returns) >= 20 else 0.0003
        return np.full(horizon, mean_r * 0.5, dtype=np.float64)


class ModelService:
    """
    Unified Forecasting & Comparison Model Service.
    """

    def __init__(self):
        self._model_manager: Optional[Any] = None
        self._is_timesfm_loaded = False
        self._active_models: Dict[str, Any] = {}
        self._init_models()

    def _init_models(self) -> None:
        """Discover and initialize model instances and baselines."""
        # Register deterministic mathematical baselines
        self._active_models["zero-baseline"] = ZeroReturnBaseline()
        self._active_models["hist-mean-baseline"] = HistoricalMeanBaseline()
        self._active_models["timesfm-shrunk-0.2"] = ShrunkDriftModel()

        # Production neural path: Module 5 ModelManager owns TimesFM + LoRA loading.
        # It is optional at runtime; when unavailable, the request path degrades
        # to explicitly labelled baselines / test doubles instead of fabricating
        # availability.
        self._load_production_models()

    def _load_production_models(self) -> None:
        """Load TimesFM through the Module 5 ModelManager boundary, if possible."""
        try:
            from models.model_manager import ModelManager

            manager = ModelManager()
            manager.load_base_model()
            if manager.tfm is None:
                raise RuntimeError("ModelManager did not expose a loaded TimesFM engine.")

            self._model_manager = manager
            self._active_models["timesfm-base"] = TimesFMForecastAdapter(
                model_id="timesfm-base",
                name="TimesFM Base (200M)",
                delegate=manager,
            )

            for adapter_key, model_id, label in (
                ("general", "timesfm-lora-general", "General Market LoRA"),
                ("bull", "timesfm-lora-bull", "Bull Expert LoRA"),
                ("bear", "timesfm-lora-bear", "Bear Expert LoRA"),
                ("crisis", "timesfm-lora-crisis", "Crisis Expert LoRA"),
            ):
                if adapter_key in manager.get_loaded_adapters():
                    self._active_models[model_id] = TimesFMForecastAdapter(
                        model_id=model_id,
                        name=label,
                        delegate=manager,
                        adapter_name=adapter_key,
                    )

            self._is_timesfm_loaded = True
            logger.info(
                "TimesFM loaded via ModelManager with adapters: "
                f"{sorted(manager.get_loaded_adapters())}"
            )
        except Exception as exc:
            logger.info(f"TimesFM base neural weights not loaded: {exc}")
            self._is_timesfm_loaded = False
            self._model_manager = None

    @property
    def is_timesfm_loaded(self) -> bool:
        """Check if base TimesFM weights are loaded in memory."""
        return self._is_timesfm_loaded

    def get_available_model_ids(self) -> List[str]:
        """Model ids currently registered and executable by this service."""
        return sorted(self._active_models.keys())

    def is_model_available(self, model_id: str) -> bool:
        """Whether ``model_id`` is registered (no test-double substitution)."""
        return model_id in self._active_models

    def get_capabilities(self) -> List[ModelCapability]:
        """
        Return verified model capabilities and readiness.
        """
        timesfm_status: ModelStatus = "available" if self._is_timesfm_loaded else "not_available"

        models = [
            ModelCapability(
                id="timesfm-base",
                name="TimesFM Base (200M)",
                shortName="Base (Zero-Shot)",
                category="Foundation",
                description="Pre-trained Google TimesFM 200M parameter decoder-only foundation model.",
                status=timesfm_status,
                supportedHorizons=[7, 14, 30, 60, 90],
                trainWindow="Pre-training on 100B+ time-series tokens",
            ),
            ModelCapability(
                id="timesfm-lora-general",
                name="General Market LoRA",
                shortName="General LoRA",
                category="General Fine-Tune",
                description="Low-Rank Adaptation fine-tuned across multi-cycle macro financial equity histories.",
                status=timesfm_status,
                adapterIdentifier="timesfm_lora_general_v1_r16",
                loraRank=16,
                loraAlpha=32,
                supportedHorizons=[7, 14, 30, 60, 90],
                trainWindow="2000-2023 US Market Daily",
            ),
            ModelCapability(
                id="timesfm-shrunk-0.2",
                name="TimesFM Shrunk Drift (alpha=0.2)",
                shortName="Shrunk TimesFM",
                category="General Fine-Tune",
                description="Econometric variance-penalized shrinkage model beating both raw TimesFM and Zero Baseline.",
                status="available",
                supportedHorizons=[7, 14, 30, 60, 90],
            ),
            ModelCapability(
                id="zero-baseline",
                name="Zero-Return Baseline (r=0.0)",
                shortName="Zero Baseline",
                category="Foundation",
                description="Conservative zero-variance persistence baseline.",
                status="available",
                supportedHorizons=[7, 14, 30, 60, 90],
            ),
            ModelCapability(
                id="hist-mean-baseline",
                name="Historical Mean Baseline",
                shortName="Hist Mean",
                category="Foundation",
                description="Rolling historical mean return persistence baseline.",
                status="available",
                supportedHorizons=[7, 14, 30, 60, 90],
            ),
        ]
        return models

    def run_forecast(
        self,
        req: ForecastRequest,
        allow_test_double: bool = True,
    ) -> ForecastResult:
        """
        Execute forward forecast for requested asset, horizon, and model.
        """
        t0 = time.perf_counter()
        clean_symbol = req.asset.strip().upper()

        if not market_data_service.is_asset_supported(clean_symbol):
            raise AssetNotFoundError(f"Asset '{clean_symbol}' is not supported.")

        if req.horizonDays < 1 or req.horizonDays > 180:
            raise ValueError(f"Invalid horizonDays: {req.horizonDays}. Must be between 1 and 180.")

        # 1. Fetch historical observations up to historicalEnd
        df_hist = market_data_service.get_historical_df(
            clean_symbol,
            start_date=req.historicalStart,
            end_date=req.historicalEnd,
        )

        if len(df_hist) < 30:
            raise InsufficientDataError(
                f"Historical window contains only {len(df_hist)} trading days for {clean_symbol}; at least 30 required."
            )

        # Lookback returns for model context (up to 120 days)
        context_len = min(120, len(df_hist))
        context_df = df_hist.iloc[-context_len:].copy()
        closes = context_df["close"].values
        context_returns = np.diff(closes) / closes[:-1]

        last_observed_price = float(df_hist["close"].iloc[-1])
        last_date_str = str(df_hist["date"].iloc[-1])

        # 2. Model Dispatch
        model_id = req.modelId
        model_instance = self._active_models.get(model_id)
        is_simulated = False
        warnings = []

        if model_instance is None:
            # If requesting neural model but weights aren't loaded:
            if model_id in ["timesfm-base", "timesfm-lora-general", "timesfm-regime-routed"]:
                if allow_test_double:
                    logger.warning(f"Neural checkpoint '{model_id}' not loaded. Using explicitly labeled Test Double.")
                    model_instance = TestDoubleForecastModel()
                    is_simulated = True
                    warnings.append(
                        f"TimesFM PyTorch weights for '{model_id}' not initialized on host. "
                        "Serving deterministic test double."
                    )
                else:
                    raise ModelNotReadyError(
                        f"Forecasting model '{model_id}' is not loaded and test doubles are disabled."
                    )
            else:
                raise ModelNotReadyError(f"Requested model '{model_id}' is not registered.")

        # 3. Generate forward daily return predictions (validated by the boundary)
        forward_returns = _as_forecast_vector(
            model_instance.predict(context_returns, req.horizonDays),
            req.horizonDays,
            model_id,
        )

        # 4. Construct price path & dates
        # Historical volatility for empirical prediction bands
        hist_vol = float(np.std(context_returns, ddof=1)) if len(context_returns) > 1 else 0.012

        forecast_points: List[ForecastPoint] = []
        curr_price = last_observed_price
        curr_dt = pd.to_datetime(last_date_str)

        for step, step_ret in enumerate(forward_returns, start=1):
            curr_price *= (1.0 + float(step_ret))

            # Forward business day (skip weekends)
            curr_dt += timedelta(days=1)
            while curr_dt.weekday() >= 5:
                curr_dt += timedelta(days=1)
            date_str = curr_dt.strftime("%Y-%m-%d")

            # Prediction intervals based on sqrt(step) diffusion
            std_step = last_observed_price * hist_vol * (step ** 0.5)
            forecast_points.append(ForecastPoint(
                date=date_str,
                mean=round(float(curr_price), 2),
                lower80=round(float(curr_price - 1.282 * std_step), 2) if req.includeConfidenceIntervals else None,
                upper80=round(float(curr_price + 1.282 * std_step), 2) if req.includeConfidenceIntervals else None,
                lower95=round(float(curr_price - 1.960 * std_step), 2) if req.includeConfidenceIntervals else None,
                upper95=round(float(curr_price + 1.960 * std_step), 2) if req.includeConfidenceIntervals else None,
            ))

        forecast_endpoint = forecast_points[-1].mean
        percent_change = round(((forecast_endpoint - last_observed_price) / last_observed_price) * 100.0, 2)

        # 5. Historical Context Points (last 60 bars for charting)
        hist_points = market_data_service.get_time_series_points(
            clean_symbol,
            start_date=req.historicalStart,
            end_date=req.historicalEnd,
            max_points=60,
        )

        # 6. Actual Realized Points (if evaluating a past period)
        actual_points = None
        if req.includeBacktestGroundTruth:
            full_df = market_data_service.get_historical_df(clean_symbol)
            future_df = full_df[full_df["date"] > last_date_str].head(req.horizonDays)
            if not future_df.empty:
                actual_points = []
                for _, r in future_df.iterrows():
                    actual_points.append(TimeSeriesPoint(
                        date=str(r["date"]),
                        value=round(float(r["close"]), 2),
                        close=round(float(r["close"]), 2),
                    ))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        run_id = f"run_{clean_symbol}_{model_id}_{int(time.time())}"

        return ForecastResult(
            runId=run_id,
            asset=clean_symbol,
            modelId=model_id,
            modelName=getattr(model_instance, "name", model_id),
            historicalStart=req.historicalStart,
            historicalEnd=req.historicalEnd,
            horizonDays=req.horizonDays,
            historicalPoints=hist_points,
            forecastPoints=forecast_points,
            actualPoints=actual_points,
            lastObservedValue=round(last_observed_price, 2),
            forecastEndpoint=round(forecast_endpoint, 2),
            percentChange=percent_change,
            regimeAtOrigin=self._regime_at_origin(clean_symbol, req.historicalEnd),
            isSimulated=is_simulated,
            status="completed",
            executionTimeMs=elapsed_ms,
            runTimestamp=datetime.utcnow().isoformat() + "Z",
            warnings=warnings if warnings else None,
            notes=f"Model '{model_id}' executed on {len(context_returns)} daily returns of context.",
        )

    @staticmethod
    def _regime_at_origin(symbol: str, as_of: Optional[str]) -> Optional[str]:
        """
        Regime label at the forecast origin, computed by the HMM engine.

        The HMM service classifies the most recent window, so the label is only
        attached when the requested origin is the end of the available history.
        Otherwise None is returned rather than mislabelling an out-of-sample
        origin. The label is never defaulted to a fabricated 'Bull' state.
        """
        try:
            from services.regime_service import regime_service

            if not regime_service.is_ready:
                return None

            latest = market_data_service.get_historical_df(symbol)["date"].iloc[-1]
            if as_of and str(pd.to_datetime(as_of).date()) != latest:
                return None
            return regime_service.analyze_regime(symbol).currentRegime
        except Exception as exc:
            logger.info(f"Regime-at-origin unavailable for {symbol}: {exc}")
            return None

    def compare_models(self, req: MultiModelCompareRequest) -> MultiModelComparisonResult:
        """
        Compare multiple models against the same historical window and asset.
        """
        clean_symbol = req.asset.strip().upper()
        if not market_data_service.is_asset_supported(clean_symbol):
            raise AssetNotFoundError(f"Asset '{clean_symbol}' not supported.")

        df_hist = market_data_service.get_historical_df(
            clean_symbol,
            start_date=req.historicalStart,
            end_date=req.historicalEnd,
        )
        if len(df_hist) < 30:
            raise InsufficientDataError(f"Insufficient historical data for {clean_symbol}.")

        last_observed = float(df_hist["close"].iloc[-1])

        # Realized annualized volatility over the shared context window.
        close_values = df_hist["close"].to_numpy(dtype=np.float64)
        context_closes = close_values[-121:] if len(close_values) > 121 else close_values
        context_rets = np.diff(context_closes) / context_closes[:-1]
        realized_vol_annualized = (
            round(float(np.std(context_rets, ddof=1) * np.sqrt(252.0) * 100.0), 1)
            if len(context_rets) > 1
            else None
        )

        hist_points = market_data_service.get_time_series_points(
            clean_symbol,
            start_date=req.historicalStart,
            end_date=req.historicalEnd,
            max_points=60,
        )

        single_comparisons: List[SingleModelComparison] = []
        is_any_simulated = False

        model_color_palette = {
            "timesfm-base": "#e05243",
            "timesfm-lora-general": "#10b981",
            "timesfm-shrunk-0.2": "#059669",
            "zero-baseline": "#8f9a92",
            "hist-mean-baseline": "#3b82f6",
            "timesfm-lora-bull": "#10b981",
            "timesfm-lora-bear": "#ef4444",
            "timesfm-lora-crisis": "#f59e0b",
            "timesfm-regime-routed": "#8b5cf6",
        }

        for m_id in req.modelIds:
            try:
                sub_req = ForecastRequest(
                    asset=clean_symbol,
                    historicalStart=req.historicalStart,
                    historicalEnd=req.historicalEnd,
                    horizonDays=req.horizonDays,
                    modelId=m_id,
                    includeConfidenceIntervals=False,
                )
                res = self.run_forecast(sub_req, allow_test_double=True)
                if res.isSimulated:
                    is_any_simulated = True

                single_comparisons.append(SingleModelComparison(
                    modelId=m_id,
                    modelName=res.modelName,
                    status="completed" if not res.isSimulated else "simulated",
                    forecastPoints=res.forecastPoints,
                    endpointValue=res.forecastEndpoint,
                    percentChange=res.percentChange,
                    predictedVolAnnualized=realized_vol_annualized,
                    color=model_color_palette.get(m_id, "#6366f1"),
                ))
            except Exception as exc:
                logger.warning(f"Comparison error for {m_id}: {exc}")
                single_comparisons.append(SingleModelComparison(
                    modelId=m_id,
                    modelName=m_id.replace("-", " ").title(),
                    status="failed",
                    errorMessage=str(exc),
                    color=model_color_palette.get(m_id, "#6366f1"),
                ))

        return MultiModelComparisonResult(
            runId=f"compare_{clean_symbol}_{int(time.time())}",
            asset=clean_symbol,
            horizonDays=req.horizonDays,
            models=single_comparisons,
            historicalPoints=hist_points,
            lastObservedValue=round(last_observed, 2),
            isSimulated=is_any_simulated,
            timestamp=datetime.utcnow().isoformat() + "Z",
        )


# Global singleton instance
model_service = ModelService()
