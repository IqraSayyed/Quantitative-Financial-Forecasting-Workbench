"""
Unified Model Layer Service for Quant Risk Forecast.

Canonical Production Contract:
Validated Historical Data ->
    1. Base TimesFM 2.5 Point Forecasting (Independent)
    2. Independent HMM Market Regime Detection (Sequence Forward Filtering)
    3. Quantitative Risk Engine (Historical & Forecast-Conditioned Tail Risk)
-> Structured ModelLayerOutput with Full Provenance

Decoupling Invariants:
- Zero LoRA adapters or MoE routing dependencies in production inference.
- HMM regime detection is strictly descriptive and does not alter forecasting models.
- Point forecasts are conditional means; forecast-conditioned risk is derived via Filtered Historical Simulation.
- Comprehensive data-quality auditing prevents frozen tails or lookahead contamination.
"""

from datetime import datetime, timezone
import logging
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
import pandas as pd

from models import config
from models.model_manager import ModelManager
from models.regime_service import RegimeService, RegimeAnalysisResult
from feature_engineering.data_validator import MarketDataValidator, ValidationResult
from risk_engine.returns import compute_simple_returns, MissingDataPolicy
from risk_engine.volatility import compute_rolling_volatility
from risk_engine.var_calculator import (
    compute_historical_var,
    compute_historical_es,
    compute_parametric_normal_var_es,
    compute_parametric_student_t_var_es,
)
from risk_engine.backtest import (
    evaluate_basel_traffic_light,
    run_kupiec_pof_test,
    TrafficLightZone,
)
from risk_engine.forecast_interface import (
    RiskForecastInput,
    FilteredHistoricalSimulator,
    FHSResult,
)

logger = logging.getLogger("quant_risk.models.service")


@dataclass
class ForecastPayload:
    """Forecasting outputs from Base Google TimesFM 2.5."""
    horizon_days: int
    target_units: str  # "daily_decimal_simple_return"
    raw_daily_forecast: List[float]
    shrunk_daily_forecast: List[float]
    cumulative_return: float
    shrunk_cumulative_return: float
    projected_prices: Optional[List[float]] = None
    shrunk_projected_prices: Optional[List[float]] = None
    forecast_timestamps: Optional[List[str]] = None


@dataclass
class RegimePayload:
    """Regime diagnosis from independent 4-state HMM."""
    dominant_state: int
    regime_label: str
    description: str
    confidence: float
    state_probabilities: Dict[int, float]
    transition_matrix: List[List[float]]
    is_leakage_free: bool = True


@dataclass
class HistoricalRiskPayload:
    """Historical risk diagnostics from the Risk Engine."""
    realized_volatility_20d: float
    realized_volatility_60d: float
    historical_var_95: float
    historical_var_99: float
    historical_es_95: float
    historical_es_99: float
    parametric_var_95: float
    parametric_var_99: float
    max_drawdown_context: float
    basel_zone_99: str  # Green, Yellow, Red
    basel_exceptions_count: int


@dataclass
class ForecastConditionedRiskPayload:
    """Forward-looking risk estimates conditioned on TimesFM drift via FHS."""
    fhs_var_95: float
    fhs_var_99: float
    fhs_es_95: float
    fhs_es_99: float
    num_simulated_paths: int
    is_calibrated: bool  # False by definition until out-of-sample backtested
    methodology: str
    disclaimer: str


@dataclass
class ModelLayerOutput:
    """
    Standardized, canonical output container for model-layer integration.
    """
    asset: str
    calculation_timestamp: str  # ISO 8601 UTC
    is_valid: bool
    data_summary: Dict[str, Any]
    forecast: Optional[ForecastPayload] = None
    regime: Optional[RegimePayload] = None
    historical_risk: Optional[HistoricalRiskPayload] = None
    forecast_conditioned_risk: Optional[ForecastConditionedRiskPayload] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelLayerService:
    """
    Unified model layer service coordinating forecasting, regime detection,
    and quantitative risk analytics.
    """

    def __init__(
        self,
        manager: Optional[ModelManager] = None,
        regime_service: Optional[RegimeService] = None,
        validator: Optional[MarketDataValidator] = None,
    ):
        self.manager = manager or ModelManager(device=config.DEVICE, load_adapters=False)
        self.regime_service = regime_service or RegimeService(use_v2=True)
        self.validator = validator or MarketDataValidator(
            min_context_length=config.MIN_CONTEXT_LENGTH,
            max_flat_streak=3,
            auto_trim_frozen_tail=True,
        )
        self.fhs_simulator = FilteredHistoricalSimulator(num_simulations=5000, random_seed=42)

    def process_asset(
        self,
        asset: str,
        data: Union[pd.DataFrame, pd.Series, np.ndarray, List[float]],
        horizon: int = config.DEFAULT_FORECAST_HORIZON,
        last_price: Optional[float] = None,
        confidence_levels: Sequence[float] = (0.95, 0.99),
    ) -> ModelLayerOutput:
        """
        Executes end-to-end model-layer pipeline for an asset.

        Args:
            asset: Ticker identifier (e.g. 'AAPL', 'MSFT').
            data: Historical DataFrame, return series, or price array.
            horizon: Forward forecasting horizon in trading days (default 20).
            last_price: Closing price P_0 for price compounding (optional).
            confidence_levels: Tail risk confidence levels (default 0.95, 0.99).

        Returns:
            ModelLayerOutput: Structured response containing all validated model outputs.
        """
        calc_timestamp = datetime.now(timezone.utc).isoformat()
        warnings: List[str] = []
        errors: List[str] = []

        # ------------------------------------------------------------------
        # 1. Data Quality and Preprocessing Validation
        # ------------------------------------------------------------------
        if isinstance(data, pd.DataFrame):
            val_res = self.validator.validate_dataframe(data, ticker=asset)
            df_source = data
        elif isinstance(data, pd.Series):
            val_res = self.validator.validate_returns(data, ticker=asset)
            df_source = pd.DataFrame({f"{asset}_daily_return": data.values})
        else:
            val_res = self.validator.validate_returns(data, ticker=asset)
            df_source = pd.DataFrame({f"{asset}_daily_return": np.asarray(data)})

        warnings.extend(val_res.warnings)
        errors.extend(val_res.errors)

        data_summary = {
            "total_observations": val_res.total_observations,
            "valid_observations": val_res.valid_observations,
            "frozen_tail_count": val_res.frozen_tail_count,
            "trimmed_tail": val_res.trimmed_tail,
            "start_date": val_res.start_date,
            "end_date": val_res.end_date,
            "mean_daily_return": val_res.mean_daily_return,
            "annualized_volatility": val_res.annualized_volatility,
        }

        # If data is completely invalid, fail early without mock predictions
        if not val_res.is_valid or val_res.clean_series is None:
            return ModelLayerOutput(
                asset=asset,
                calculation_timestamp=calc_timestamp,
                is_valid=False,
                data_summary=data_summary,
                provenance=self._get_provenance(),
                warnings=warnings,
                errors=errors,
            )

        clean_returns = val_res.clean_series
        context_returns = clean_returns[-config.DEFAULT_CONTEXT_LENGTH:] if len(clean_returns) >= config.DEFAULT_CONTEXT_LENGTH else clean_returns

        # Resolve last price if not provided
        if last_price is None and isinstance(data, pd.DataFrame):
            price_col = f"{asset}_close" if f"{asset}_close" in data.columns else ("close" if "close" in data.columns else None)
            if price_col:
                valid_prices = data[price_col].dropna().values
                if len(valid_prices) > 0:
                    last_price = float(valid_prices[-1])

        # ------------------------------------------------------------------
        # 2. Base TimesFM Forecasting (Independent)
        # ------------------------------------------------------------------
        forecast_payload: Optional[ForecastPayload] = None
        try:
            # Raw point forecast in decimal daily simple returns
            raw_pred = self.manager.forecast(context_returns, horizon=horizon, use_adapter=False, shrinkage=None)
            raw_daily = [float(x) for x in raw_pred]
            raw_cum = self.manager.compounded_return(raw_pred)

            # Shrunk forecast (validation-tuned variance dampener alpha = 0.1)
            shrunk_pred = self.manager.apply_shrinkage(raw_pred, alpha=config.SHRINKAGE_ALPHA)
            shrunk_daily = [float(x) for x in shrunk_pred]
            shrunk_cum = self.manager.compounded_return(shrunk_pred)

            # Price path projection if last price is available
            projected_prices = None
            shrunk_prices = None
            if last_price is not None and last_price > 0:
                p_path = self.manager.returns_to_price_path(last_price, raw_pred)
                projected_prices = [round(float(p), 4) for p in p_path]
                p_shrunk_path = self.manager.returns_to_price_path(last_price, shrunk_pred)
                shrunk_prices = [round(float(p), 4) for p in p_shrunk_path]

            forecast_payload = ForecastPayload(
                horizon_days=horizon,
                target_units="daily_decimal_simple_return",
                raw_daily_forecast=raw_daily,
                shrunk_daily_forecast=shrunk_daily,
                cumulative_return=raw_cum,
                shrunk_cumulative_return=shrunk_cum,
                projected_prices=projected_prices,
                shrunk_projected_prices=shrunk_prices,
            )
        except Exception as exc:
            logger.error(f"[{asset}] TimesFM forecasting failed: {exc}")
            errors.append(f"Forecasting Engine Error: {str(exc)}")

        # ------------------------------------------------------------------
        # 3. Independent HMM Market Regime Detection
        # ------------------------------------------------------------------
        regime_payload: Optional[RegimePayload] = None
        try:
            reg_res = self.regime_service.analyze_regime(df_source, ticker=asset)
            regime_payload = RegimePayload(
                dominant_state=reg_res.dominant_state,
                regime_label=reg_res.dominant_regime_label,
                description=reg_res.dominant_description,
                confidence=reg_res.confidence,
                state_probabilities=reg_res.filtered_probabilities,
                transition_matrix=reg_res.transition_matrix,
                is_leakage_free=reg_res.is_leakage_free,
            )
        except Exception as exc:
            logger.error(f"[{asset}] Regime detection failed: {exc}")
            errors.append(f"Regime Engine Error: {str(exc)}")

        # ------------------------------------------------------------------
        # 4. Historical Quantitative Risk Analytics
        # ------------------------------------------------------------------
        hist_risk_payload: Optional[HistoricalRiskPayload] = None
        try:
            rets_s = pd.Series(clean_returns)
            losses_s = -rets_s  # L_t = -R_t

            # Realized rolling volatilities
            vol_20_s = compute_rolling_volatility(rets_s, window=20, lag=1)
            vol_60_s = compute_rolling_volatility(rets_s, window=60, lag=1)
            vol_20 = float(vol_20_s.iloc[-1]) if not np.isnan(vol_20_s.iloc[-1]) else float(np.std(clean_returns) * np.sqrt(252))
            vol_60 = float(vol_60_s.iloc[-1]) if not np.isnan(vol_60_s.iloc[-1]) else float(np.std(clean_returns) * np.sqrt(252))

            # Historical VaR and ES
            h_es_95, h_var_95, _, _ = compute_historical_es(losses_s, confidence_level=0.95)
            h_es_99, h_var_99, _, _ = compute_historical_es(losses_s, confidence_level=0.99)

            # Parametric VaR and ES
            p_var_95, _ = compute_parametric_normal_var_es(rets_s, confidence_level=0.95)
            p_var_99, _ = compute_parametric_normal_var_es(rets_s, confidence_level=0.99)

            # Max drawdown over context
            cum_rets = np.cumprod(1.0 + clean_returns)
            peak = np.maximum.accumulate(cum_rets)
            max_dd = float(np.min(cum_rets / peak - 1.0))

            # Basel traffic light classification on 99% VaR over the last 250 days
            eval_window = clean_returns[-250:] if len(clean_returns) >= 250 else clean_returns
            exceptions_99 = int(np.sum((-eval_window) > h_var_99))
            basel_eval = evaluate_basel_traffic_light(exceptions_99, total_observations=len(eval_window))

            hist_risk_payload = HistoricalRiskPayload(
                realized_volatility_20d=vol_20,
                realized_volatility_60d=vol_60,
                historical_var_95=float(h_var_95),
                historical_var_99=float(h_var_99),
                historical_es_95=float(h_es_95),
                historical_es_99=float(h_es_99),
                parametric_var_95=float(p_var_95),
                parametric_var_99=float(p_var_99),
                max_drawdown_context=max_dd,
                basel_zone_99=basel_eval.zone.value,
                basel_exceptions_count=exceptions_99,
            )
        except Exception as exc:
            logger.error(f"[{asset}] Historical risk calculation failed: {exc}")
            errors.append(f"Historical Risk Engine Error: {str(exc)}")

        # ------------------------------------------------------------------
        # 5. Forecast-Conditioned Risk Analytics (Filtered Historical Simulation)
        # ------------------------------------------------------------------
        fhs_risk_payload: Optional[ForecastConditionedRiskPayload] = None
        try:
            forecast_drift = raw_pred if forecast_payload is not None else None
            # Conditional volatility vector: constant annualized rolling vol converted to daily
            daily_vol = vol_20 / np.sqrt(252) if hist_risk_payload is not None else float(np.std(clean_returns))
            vol_path = np.full(horizon, daily_vol)

            risk_input = RiskForecastInput(
                historical_returns=clean_returns,
                forecast_mean=forecast_drift,
                volatility_forecast=vol_path,
                horizon=horizon,
                residual_type="historical_innovation",
                provenance={"asset": asset, "model": "timesfm-2.5-base"},
            )

            fhs_res: FHSResult = self.fhs_simulator.simulate(risk_input, confidence_levels=(0.95, 0.99))
            fhs_var_95 = float(fhs_res.metrics[0.95].var)
            fhs_var_99 = float(fhs_res.metrics[0.99].var)
            fhs_es_95 = float(fhs_res.metrics[0.95].es)
            fhs_es_99 = float(fhs_res.metrics[0.99].es)

            fhs_risk_payload = ForecastConditionedRiskPayload(
                fhs_var_95=fhs_var_95,
                fhs_var_99=fhs_var_99,
                fhs_es_95=fhs_es_95,
                fhs_es_99=fhs_es_99,
                num_simulated_paths=fhs_res.num_simulations,
                is_calibrated=fhs_res.is_calibrated,
                methodology="Filtered Historical Simulation (Barone-Adesi et al. 1999)",
                disclaimer=fhs_res.disclaimer,
            )
        except Exception as exc:
            logger.error(f"[{asset}] Forecast-conditioned risk calculation failed: {exc}")
            errors.append(f"Forecast-Conditioned Risk Engine Error: {str(exc)}")

        return ModelLayerOutput(
            asset=asset,
            calculation_timestamp=calc_timestamp,
            is_valid=len(errors) == 0,
            data_summary=data_summary,
            forecast=forecast_payload,
            regime=regime_payload,
            historical_risk=hist_risk_payload,
            forecast_conditioned_risk=fhs_risk_payload,
            provenance=self._get_provenance(),
            warnings=warnings,
            errors=errors,
        )

    def _get_provenance(self) -> Dict[str, Any]:
        return {
            "foundation_model": config.BASE_MODEL_NAME_OR_PATH,
            "architecture": "Google TimesFM 2.5 200M PyTorch",
            "device": config.DEVICE,
            "peft_lora_active": False,
            "moe_routing_active": False,
            "shrinkage_alpha": config.SHRINKAGE_ALPHA,
            "regime_model_version": "v2_leakage_free",
            "regime_components": 4,
            "preprocessing_version": "1.0_leakage_safe",
        }


# Global singleton instance for model layer integration
model_layer_service = ModelLayerService()
