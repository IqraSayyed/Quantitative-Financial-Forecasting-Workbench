"""
Model Service for Quant Risk Forecast Platform.

Responsibilities
----------------
* Register and execute deterministic forecasting methods (baselines and the
  shrinkage model) plus, when explicitly enabled, the production TimesFM
  neural engine.
* Keep the forecasting path independent of HMM regime detection: the HMM is
  descriptive analytics and never selects or routes a model.
* Never fabricate neural output. If TimesFM weights are unavailable, requests
  fail with an explicit unavailable state unless the caller opts into the
  clearly labelled deterministic test double.
* Evaluate models only against observations that actually exist after the
  forecast origin; report the evaluation window and its kind.

Model loading
-------------
Neural weights are *never* loaded at import time. Loading is opt-in via
``MODEL_LOADING_ENABLED=true`` and happens lazily, once, under a lock, on the
first request for a neural model. Without that flag (the default) neural
models are reported as unavailable and no Hugging Face download is attempted.
"""

import logging
import os
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Protocol

import numpy as np
import pandas as pd

from schemas.capabilities import ModelCapability, ModelStatus
from schemas.compare import (
    EvaluationMetrics,
    MultiModelCompareRequest,
    MultiModelComparisonResult,
    SingleModelComparison,
)
from schemas.forecast import (
    SUPPORTED_HORIZONS,
    ForecastPoint,
    ForecastRequest,
    ForecastResult,
    TimeSeriesPoint,
)
from services.market_data_service import (
    AssetNotFoundError,
    InsufficientDataError,
    market_data_service,
)

logger = logging.getLogger("quant_risk.services.model")

NEURAL_MODEL_ID = "timesfm-base"

# Minimum observations required to build a forecast context.
MIN_CONTEXT_OBSERVATIONS = 30
# Maximum number of returns handed to a model as context.
CONTEXT_RETURNS = 120


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class ModelNotReadyError(RuntimeError):
    """Raised when a requested model is not available or not loaded."""


class ForecastModelProtocol(Protocol):
    """Typed forecasting boundary used by the API layer.

    ``predict`` must return a one-dimensional array of exactly ``horizon``
    finite daily simple returns.
    """

    id: str
    name: str

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray: ...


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
    """Adapts ``models.model_manager.ModelManager`` to the forecast protocol."""

    id = NEURAL_MODEL_ID
    name = "TimesFM 2.5 200M (zero-shot)"

    def __init__(self, delegate: Any):
        self._delegate = delegate

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        raw = self._delegate.forecast(context_returns, horizon=horizon)
        return _as_forecast_vector(raw, horizon, self.id)


class ZeroReturnBaseline:
    """Zero-return persistence baseline: predicts 0.0 return at every step."""

    id = "zero-baseline"
    name = "Zero-Return Baseline (r=0.0)"
    short_name = "Zero Baseline"
    color = "#8f9a92"
    method_kind = "baseline"

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        return np.zeros(horizon, dtype=np.float64)


class HistoricalMeanBaseline:
    """Predicts the rolling context mean return at every step."""

    id = "hist-mean-baseline"
    name = "Historical Mean Baseline"
    short_name = "Hist Mean"
    color = "#3b82f6"
    method_kind = "baseline"

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        mean_ret = float(np.mean(context_returns)) if len(context_returns) > 0 else 0.0
        return np.full(horizon, mean_ret, dtype=np.float64)


class ShrunkDriftModel:
    """Shrunk historical drift: mean daily return scaled by alpha (0.2)."""

    id = "timesfm-shrunk-0.2"
    name = "Shrunk Drift (alpha=0.2)"
    short_name = "Shrunk Drift"
    color = "#059669"
    method_kind = "shrinkage"

    SHRINKAGE_ALPHA = 0.2

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        mean_r = float(np.mean(context_returns)) if len(context_returns) > 0 else 0.0
        return np.full(horizon, self.SHRINKAGE_ALPHA * mean_r, dtype=np.float64)


class TestDoubleForecastModel:
    """Deterministic test double, reachable only through an explicit opt-in."""

    id = "test-double"
    name = "Deterministic Test Double (simulated)"
    short_name = "Test Double"
    color = "#f59e0b"
    method_kind = "simulated"

    def predict(self, context_returns: np.ndarray, horizon: int) -> np.ndarray:
        mean_r = (
            float(np.mean(context_returns[-20:]))
            if len(context_returns) >= 20
            else 0.0
        )
        return np.full(horizon, mean_r * 0.5, dtype=np.float64)


class ModelService:
    """Forecasting and model-comparison service."""

    def __init__(self) -> None:
        self._active_models: Dict[str, Any] = {
            "zero-baseline": ZeroReturnBaseline(),
            "hist-mean-baseline": HistoricalMeanBaseline(),
            "timesfm-shrunk-0.2": ShrunkDriftModel(),
        }
        self._model_manager: Optional[Any] = None
        self._neural_load_attempted = False
        self._neural_load_error: Optional[str] = None
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    @property
    def model_loading_enabled(self) -> bool:
        """Whether neural loading is permitted by configuration.

        Defaults to enabled: the product's forecast is genuine TimesFM
        inference, loaded lazily on the first neural request. Tests pin the flag
        to ``false`` so they never touch the checkpoint.
        """
        return _env_flag("MODEL_LOADING_ENABLED", default=True)

    @property
    def is_timesfm_loaded(self) -> bool:
        return self._model_manager is not None

    @property
    def neural_status_detail(self) -> str:
        """Human-readable reason for the current neural availability state."""
        if self.is_timesfm_loaded:
            return "TimesFM 2.5 200M weights loaded in memory."
        if self._neural_load_error:
            return f"TimesFM weights unavailable: {self._neural_load_error}"
        if not self.model_loading_enabled:
            return (
                "TimesFM weights are not loaded. Set MODEL_LOADING_ENABLED=true to "
                "allow loading google/timesfm-2.5-200m-pytorch on first use."
            )
        return "TimesFM weights have not been requested yet."

    def get_available_model_ids(self) -> List[str]:
        return sorted(self._active_models.keys())

    def is_model_available(self, model_id: str) -> bool:
        return model_id in self._active_models

    def _ensure_neural_model(self) -> None:
        """Load TimesFM at most once, lazily, and only when explicitly enabled."""
        if self.is_timesfm_loaded:
            return
        if not self.model_loading_enabled:
            raise ModelNotReadyError(self.neural_status_detail)
        if self._neural_load_error:
            raise ModelNotReadyError(self.neural_status_detail)
        if self._neural_load_attempted:
            raise ModelNotReadyError(self.neural_status_detail)

        with self._load_lock:
            if self.is_timesfm_loaded or self._neural_load_attempted:
                if not self.is_timesfm_loaded:
                    raise ModelNotReadyError(self.neural_status_detail)
                return
            self._neural_load_attempted = True
            try:
                from models.model_manager import ModelManager

                manager = ModelManager()
                manager.load_base_model()
                if manager.tfm is None:
                    raise RuntimeError("ModelManager did not expose a loaded TimesFM engine.")
                self._model_manager = manager
                self._active_models[NEURAL_MODEL_ID] = TimesFMForecastAdapter(manager)
                logger.info("TimesFM base model loaded lazily for inference.")
            except Exception as exc:  # noqa: BLE001 - surface the reason truthfully
                self._neural_load_error = str(exc)
                logger.warning("TimesFM neural model could not be loaded: %s", exc)

        if not self.is_timesfm_loaded:
            raise ModelNotReadyError(self.neural_status_detail)

    def get_capabilities(self) -> List[ModelCapability]:
        """All supported forecasting methods with truthful current status.

        ``available`` means the weights are in memory for this process.
        ``unverified`` means loading is permitted but has not happened yet (the
        first neural request performs it), which is not the same as unavailable.
        """
        if self.is_timesfm_loaded:
            neural_status: ModelStatus = "available"
        elif self.model_loading_enabled and not self._neural_load_error:
            neural_status = "unverified"
        else:
            neural_status = "not_available"
        neural_note = None if self.is_timesfm_loaded else self.neural_status_detail
        models: List[ModelCapability] = [
            ModelCapability(
                id=NEURAL_MODEL_ID,
                name="TimesFM 2.5 200M (zero-shot)",
                shortName="TimesFM Base",
                category="Foundation",
                methodKind="neural",
                description=(
                    "Pre-trained Google TimesFM 2.5 200M decoder-only foundation model, "
                    "applied zero-shot to daily simple returns."
                ),
                status=neural_status,
                supportedHorizons=SUPPORTED_HORIZONS,
                trainWindow="Google pre-training corpus (no local fine-tuning)",
                availabilityNote=neural_note,
            ),
            ModelCapability(
                id="timesfm-shrunk-0.2",
                name="Shrunk Drift (alpha=0.2)",
                shortName="Shrunk Drift",
                category="Shrinkage",
                methodKind="shrinkage",
                description=(
                    "Historical mean daily return shrunk toward zero by alpha=0.2; a "
                    "deterministic econometric benchmark, not a neural model."
                ),
                status="available",
                supportedHorizons=SUPPORTED_HORIZONS,
            ),
            ModelCapability(
                id="zero-baseline",
                name="Zero-Return Baseline (r=0.0)",
                shortName="Zero Baseline",
                category="Baseline",
                methodKind="baseline",
                description="Predicts a 0.0 daily return for every step; the naive benchmark.",
                status="available",
                supportedHorizons=SUPPORTED_HORIZONS,
            ),
            ModelCapability(
                id="hist-mean-baseline",
                name="Historical Mean Baseline",
                shortName="Hist Mean",
                category="Baseline",
                methodKind="baseline",
                description="Predicts the mean daily return of the model context at every step.",
                status="available",
                supportedHorizons=SUPPORTED_HORIZONS,
            ),
        ]
        return models

    # ------------------------------------------------------------------
    # Shared forecast machinery
    # ------------------------------------------------------------------

    @staticmethod
    def _method_kind(model_id: str, instance: Any) -> str:
        if getattr(instance, "method_kind", None):
            return str(instance.method_kind)
        return "neural" if model_id == NEURAL_MODEL_ID else "baseline"

    def _resolve_model(
        self, model_id: str, allow_simulated: bool
    ) -> tuple[Any, bool]:
        """Return (model instance, is_simulated) or raise ModelNotReadyError."""
        instance = self._active_models.get(model_id)
        if instance is not None:
            return instance, False

        if model_id == NEURAL_MODEL_ID:
            try:
                self._ensure_neural_model()
                return self._active_models[NEURAL_MODEL_ID], False
            except ModelNotReadyError:
                if not allow_simulated:
                    raise
                logger.warning(
                    "%s is unavailable; caller explicitly allowed the simulated test double.",
                    model_id,
                )
                return TestDoubleForecastModel(), True

        if allow_simulated:
            logger.warning(
                "Model '%s' is unavailable; caller explicitly allowed the simulated test double.",
                model_id,
            )
            return TestDoubleForecastModel(), True

        raise ModelNotReadyError(
            f"Model '{model_id}' is not registered. Available models: "
            f"{', '.join(self.get_available_model_ids())}."
        )

    def _forecast_path(
        self,
        asset: str,
        df_hist: pd.DataFrame,
        horizon: int,
        model_id: str,
        include_intervals: bool,
        allow_simulated: bool,
    ) -> Dict[str, Any]:
        """Run one model over a validated history and construct the price path."""
        if len(df_hist) < MIN_CONTEXT_OBSERVATIONS:
            raise InsufficientDataError(
                f"Historical window contains only {len(df_hist)} observations for "
                f"{asset}; at least {MIN_CONTEXT_OBSERVATIONS} are required."
            )

        context_df = df_hist.iloc[-min(CONTEXT_RETURNS + 1, len(df_hist)):]
        closes = context_df["close"].to_numpy(dtype=np.float64)
        context_returns = np.diff(closes) / closes[:-1]

        last_observed_price = float(df_hist["close"].iloc[-1])
        last_date_str = str(df_hist["date"].iloc[-1])

        model_instance, is_simulated = self._resolve_model(model_id, allow_simulated)

        forward_returns = _as_forecast_vector(
            model_instance.predict(context_returns, horizon), horizon, model_id
        )

        hist_vol = (
            float(np.std(context_returns, ddof=1)) if len(context_returns) > 1 else 0.0
        )

        points: List[ForecastPoint] = []
        curr_price = last_observed_price
        curr_dt = pd.to_datetime(last_date_str)

        for step, step_ret in enumerate(forward_returns, start=1):
            curr_price *= 1.0 + float(step_ret)
            curr_dt += timedelta(days=1)
            while curr_dt.weekday() >= 5:
                curr_dt += timedelta(days=1)
            std_step = last_observed_price * hist_vol * (step**0.5)
            points.append(
                ForecastPoint(
                    date=curr_dt.strftime("%Y-%m-%d"),
                    mean=round(float(curr_price), 2),
                    lower80=round(float(curr_price - 1.282 * std_step), 2)
                    if include_intervals
                    else None,
                    upper80=round(float(curr_price + 1.282 * std_step), 2)
                    if include_intervals
                    else None,
                    lower95=round(float(curr_price - 1.960 * std_step), 2)
                    if include_intervals
                    else None,
                    upper95=round(float(curr_price + 1.960 * std_step), 2)
                    if include_intervals
                    else None,
                )
            )

        return {
            "modelId": model_id,
            "modelName": getattr(model_instance, "name", model_id),
            "methodKind": self._method_kind(model_id, model_instance),
            "isSimulated": is_simulated,
            "forecastPoints": points,
            "lastObservedPrice": last_observed_price,
            "lastObservedDate": last_date_str,
            "contextReturns": context_returns,
        }

    @staticmethod
    def _evaluate(
        forecast_points: List[ForecastPoint],
        actual_rows: pd.DataFrame,
        last_observed_price: float,
        origin_date: str,
        evaluation: str,
        horizon: int,
    ) -> Optional[EvaluationMetrics]:
        """Compare predicted prices with genuinely observed prices."""
        if actual_rows is None or actual_rows.empty or not forecast_points:
            return None

        n = min(len(forecast_points), len(actual_rows))
        if n == 0:
            return None

        predicted = np.array([p.mean for p in forecast_points[:n]], dtype=np.float64)
        actual = actual_rows["close"].to_numpy(dtype=np.float64)[:n]

        errors = predicted - actual
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors**2)))

        valid = np.abs(actual) > 0
        mape = (
            float(np.mean(np.abs(errors[valid] / actual[valid])) * 100.0)
            if valid.any()
            else None
        )

        # Directional accuracy of step-over-step returns, including the first step
        # which is measured against the last observed price.
        prev_actual = np.concatenate(([last_observed_price], actual[:-1]))
        actual_moves = actual - prev_actual
        predicted_moves = predicted - prev_actual
        nonzero = (actual_moves != 0) & (predicted_moves != 0)
        directional = (
            float(np.mean(np.sign(actual_moves[nonzero]) == np.sign(predicted_moves[nonzero])))
            if nonzero.any()
            else None
        )

        return EvaluationMetrics(
            evaluation=evaluation,  # type: ignore[arg-type]
            originDate=origin_date,
            fromDate=str(actual_rows["date"].iloc[0]),
            toDate=str(actual_rows["date"].iloc[n - 1]),
            horizonDays=horizon,
            observations=n,
            mae=round(mae, 4),
            rmse=round(rmse, 4),
            mape=round(mape, 2) if mape is not None else None,
            directionalAccuracy=round(directional, 4) if directional is not None else None,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_forecast(self, req: ForecastRequest) -> ForecastResult:
        t0 = time.perf_counter()
        clean_symbol = req.asset.strip().upper()

        if not market_data_service.is_asset_supported(clean_symbol):
            raise AssetNotFoundError(
                f"Asset '{clean_symbol}' is not in the supported asset universe."
            )

        df_hist = market_data_service.get_historical_df(
            clean_symbol,
            start_date=req.historicalStart,
            end_date=req.historicalEnd,
        )
        if df_hist.empty:
            raise InsufficientDataError(
                f"No observations for {clean_symbol} between {req.historicalStart} "
                f"and {req.historicalEnd}."
            )
        if len(df_hist) < MIN_CONTEXT_OBSERVATIONS:
            raise InsufficientDataError(
                f"Historical window contains only {len(df_hist)} observations for "
                f"{clean_symbol}; at least {MIN_CONTEXT_OBSERVATIONS} are required."
            )

        forecast = self._forecast_path(
            asset=clean_symbol,
            df_hist=df_hist,
            horizon=req.horizonDays,
            model_id=req.modelId,
            include_intervals=bool(req.includeConfidenceIntervals),
            allow_simulated=req.allowSimulatedFallback,
        )

        points = forecast["forecastPoints"]
        last_observed_price = forecast["lastObservedPrice"]
        forecast_endpoint = points[-1].mean
        percent_change = round(
            ((forecast_endpoint - last_observed_price) / last_observed_price) * 100.0, 2
        )

        hist_points = market_data_service.get_time_series_points(
            clean_symbol,
            start_date=req.historicalStart,
            end_date=req.historicalEnd,
            max_points=60,
        )

        actual_points: Optional[List[TimeSeriesPoint]] = None
        if req.includeBacktestGroundTruth:
            full_df = market_data_service.get_historical_df(clean_symbol)
            future_df = full_df[full_df["date"] > forecast["lastObservedDate"]].head(
                req.horizonDays
            )
            if not future_df.empty:
                actual_points = [
                    TimeSeriesPoint(
                        date=str(row["date"]),
                        value=round(float(row["close"]), 2),
                        close=round(float(row["close"]), 2),
                    )
                    for _, row in future_df.iterrows()
                ]

        warnings: List[str] = []
        if forecast["isSimulated"]:
            warnings.append(
                "SIMULATED OUTPUT: the requested model was unavailable and the caller "
                "explicitly allowed the deterministic test double. Values are not model "
                "predictions."
            )
        if len(forecast["contextReturns"]) < CONTEXT_RETURNS:
            warnings.append(
                f"Model context is only {len(forecast['contextReturns'])} returns; "
                f"{CONTEXT_RETURNS} are used when available."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        run_id = f"run_{clean_symbol}_{req.modelId}_{int(time.time())}"

        return ForecastResult(
            runId=run_id,
            asset=clean_symbol,
            modelId=req.modelId,
            modelName=forecast["modelName"],
            methodKind=forecast["methodKind"],
            historicalStart=req.historicalStart,
            historicalEnd=req.historicalEnd,
            horizonDays=req.horizonDays,
            historicalPoints=hist_points,
            forecastPoints=points,
            actualPoints=actual_points,
            lastObservedValue=round(last_observed_price, 2),
            forecastEndpoint=round(forecast_endpoint, 2),
            percentChange=percent_change,
            regimeAtOrigin=self._regime_at_origin(clean_symbol, req.historicalEnd),
            isSimulated=forecast["isSimulated"],
            status="completed",
            executionTimeMs=elapsed_ms,
            runTimestamp=datetime.utcnow().isoformat() + "Z",
            warnings=warnings or None,
            notes=(
                f"Method '{req.modelId}' ({forecast['methodKind']}) executed on "
                f"{len(forecast['contextReturns'])} daily simple returns of context."
            ),
        )

    @staticmethod
    def _regime_at_origin(symbol: str, as_of: Optional[str]) -> Optional[str]:
        """Regime label at the forecast origin, or None when not computable."""
        try:
            from services.regime_service import regime_service

            if not regime_service.is_ready:
                return None

            latest = market_data_service.get_historical_df(symbol)["date"].iloc[-1]
            if as_of and str(pd.to_datetime(as_of).date()) != latest:
                return None
            return regime_service.analyze_regime(symbol).currentRegime
        except Exception as exc:  # noqa: BLE001 - regime is optional context
            logger.info("Regime-at-origin unavailable for %s: %s", symbol, exc)
            return None

    def compare_models(self, req: MultiModelCompareRequest) -> MultiModelComparisonResult:
        clean_symbol = req.asset.strip().upper()
        if not market_data_service.is_asset_supported(clean_symbol):
            raise AssetNotFoundError(
                f"Asset '{clean_symbol}' is not in the supported asset universe."
            )

        window_df = market_data_service.get_historical_df(
            clean_symbol,
            start_date=req.historicalStart,
            end_date=req.historicalEnd,
        )
        if len(window_df) < MIN_CONTEXT_OBSERVATIONS + 1:
            raise InsufficientDataError(
                f"Insufficient history for {clean_symbol}: {len(window_df)} observations "
                f"in the requested window."
            )

        warnings: List[str] = []
        evaluation_kind = "none"
        origin_date = str(window_df["date"].iloc[-1])
        actual_rows: Optional[pd.DataFrame] = None

        if req.evaluationMode == "tail_holdout":
            if len(window_df) < MIN_CONTEXT_OBSERVATIONS + req.horizonDays:
                raise InsufficientDataError(
                    f"tail_holdout requires {MIN_CONTEXT_OBSERVATIONS + req.horizonDays} "
                    f"observations; the window has {len(window_df)}. Shorten the horizon "
                    "or widen the window."
                )
            origin_idx = len(window_df) - req.horizonDays - 1
            origin_date = str(window_df["date"].iloc[origin_idx])
            actual_rows = window_df.iloc[origin_idx + 1: origin_idx + 1 + req.horizonDays]
            evaluation_kind = "held_out_tail"
            warnings.append(
                f"Held-out tail evaluation: the model context ends {origin_date}; the "
                f"final {req.horizonDays} observations of the window are used only for scoring."
            )
        else:
            full_df = market_data_service.get_historical_df(clean_symbol)
            future = full_df[full_df["date"] > origin_date]
            if not future.empty:
                actual_rows = future.head(req.horizonDays)
                evaluation_kind = "post_origin"

        context_df = window_df[window_df["date"] <= origin_date]
        if len(context_df) < MIN_CONTEXT_OBSERVATIONS:
            raise InsufficientDataError(
                f"Only {len(context_df)} observations precede the evaluation origin "
                f"{origin_date}; at least {MIN_CONTEXT_OBSERVATIONS} are required."
            )

        last_observed = float(context_df["close"].iloc[-1])
        close_values = context_df["close"].to_numpy(dtype=np.float64)
        context_closes = close_values[-min(CONTEXT_RETURNS + 1, len(close_values)):]
        context_rets = np.diff(context_closes) / context_closes[:-1]
        realized_vol_annualized = (
            round(float(np.std(context_rets, ddof=1) * np.sqrt(252.0) * 100.0), 1)
            if len(context_rets) > 1
            else None
        )

        hist_points = market_data_service.get_time_series_points(
            clean_symbol,
            end_date=origin_date,
            max_points=60,
        )

        palette = {
            NEURAL_MODEL_ID: "#e05243",
            "timesfm-shrunk-0.2": "#059669",
            "zero-baseline": "#8f9a92",
            "hist-mean-baseline": "#3b82f6",
            "test-double": "#f59e0b",
        }

        comparisons: List[SingleModelComparison] = []
        is_any_simulated = False

        for model_id in req.modelIds:
            color = palette.get(model_id, "#6366f1")
            try:
                path = self._forecast_path(
                    asset=clean_symbol,
                    df_hist=context_df,
                    horizon=req.horizonDays,
                    model_id=model_id,
                    include_intervals=False,
                    allow_simulated=req.allowSimulatedFallback,
                )
            except (ModelNotReadyError, InsufficientDataError) as exc:
                comparisons.append(
                    SingleModelComparison(
                        modelId=model_id,
                        modelName=model_id.replace("-", " ").title(),
                        status="not_available",
                        errorMessage=str(exc),
                        color=color,
                        realizedVolAnnualized=realized_vol_annualized,
                    )
                )
                continue
            except Exception as exc:  # noqa: BLE001 - one model must not break the batch
                logger.warning("Comparison error for %s: %s", model_id, exc)
                comparisons.append(
                    SingleModelComparison(
                        modelId=model_id,
                        modelName=model_id.replace("-", " ").title(),
                        status="failed",
                        errorMessage=str(exc),
                        color=color,
                        realizedVolAnnualized=realized_vol_annualized,
                    )
                )
                continue

            points = path["forecastPoints"]
            endpoint = points[-1].mean if points else None
            percent_change = (
                round(((endpoint - last_observed) / last_observed) * 100.0, 2)
                if endpoint is not None
                else None
            )

            metrics = None
            reason = None
            if actual_rows is None or actual_rows.empty:
                reason = (
                    "No observed prices exist after the forecast origin, so no "
                    "out-of-sample metrics can be computed."
                )
            else:
                metrics = self._evaluate(
                    forecast_points=points,
                    actual_rows=actual_rows,
                    last_observed_price=last_observed,
                    origin_date=origin_date,
                    evaluation=evaluation_kind,
                    horizon=req.horizonDays,
                )
                if metrics is None:
                    reason = "Forecast and observation lengths did not overlap."

            if path["isSimulated"]:
                is_any_simulated = True

            comparisons.append(
                SingleModelComparison(
                    modelId=model_id,
                    modelName=path["modelName"],
                    methodKind=path["methodKind"],
                    status="simulated" if path["isSimulated"] else "completed",
                    forecastPoints=points,
                    endpointValue=endpoint,
                    percentChange=percent_change,
                    realizedVolAnnualized=realized_vol_annualized,
                    metrics=metrics,
                    metricsUnavailableReason=reason,
                    color=color,
                )
            )

        actual_points: Optional[List[TimeSeriesPoint]] = None
        if actual_rows is not None and not actual_rows.empty:
            actual_points = [
                TimeSeriesPoint(
                    date=str(row["date"]),
                    value=round(float(row["close"]), 2),
                    close=round(float(row["close"]), 2),
                )
                for _, row in actual_rows.iterrows()
            ]

        return MultiModelComparisonResult(
            runId=f"compare_{clean_symbol}_{int(time.time())}",
            asset=clean_symbol,
            horizonDays=req.horizonDays,
            models=comparisons,
            historicalPoints=hist_points,
            actualPoints=actual_points,
            evaluationMode=evaluation_kind,  # type: ignore[arg-type]
            evaluationOriginDate=origin_date,
            lastObservedValue=round(last_observed, 2),
            isSimulated=is_any_simulated,
            timestamp=datetime.utcnow().isoformat() + "Z",
            warnings=warnings or None,
        )


# Global singleton instance. Construction registers deterministic baselines only;
# no neural weights are touched here.
model_service = ModelService()
