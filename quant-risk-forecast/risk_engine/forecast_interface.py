"""
Risk Engine — Module 4: Forecast and Residual Interfaces.

Architectural Principles & Econometric Guardrails:
1. Mean Forecasts vs Complete Predictive Distributions:
   - CRITICAL STATISTICAL PRINCIPLE: TimesFM predicts a conditional mean trajectory
     \\mathbb{E}[R_{t+h} \\mid \\mathcal{F}_t]. A mean forecast ALONE is mathematically
     insufficient to compute calibrated Value-at-Risk or Expected Shortfall.
   - Point forecasts contain NO information about higher moments (variance, skewness,
     excess kurtosis). Attempting to compute tail quantiles from point forecasts without
     an innovation distribution produces catastrophic underestimation of tail risk.

2. Residual Provenance and In-Sample vs Out-of-Sample Integrity:
   - In-sample residuals (e_t^{\\text{IS}} = y_t^{\\text{train}} - \\hat{y}_t^{\\text{train}})
     suffer from optimization optimism and understate true forecast dispersion.
   - Genuine out-of-sample residuals (e_t^{\\text{OOS}} = y_t^{\\text{test}} - \\hat{y}_t^{\\text{test}})
     reflect true forecast errors under real market uncertainty.
   - The engine strictly tracks `residual_type` and issues explicit warnings if in-sample
     residuals are supplied.

3. Filtered Historical Simulation (FHS) Workflow (Barone-Adesi, Giannopoulos & Vosper 1999):
   - Combines parametric conditional mean/volatility with non-parametric empirical innovations:
       1. Standardize historical residuals: z_t = e_t / \\sigma_t
       2. Draw bootstrap innovations z^{*(s)} with replacement from the standardized pool.
       3. Scale by forward conditional volatility and shift by forward conditional mean:
            r_{t+h}^{(s)} = \\hat{\\mu}_{t+h} + \\hat{\\sigma}_{t+h} \\cdot z^{*(s)}
   - PRE-EVALUATION DISCLAIMER: FHS generates structured scenarios, but is NOT calibrated
     by default. Its coverage must be verified via Kupiec and Christoffersen backtests
     before any deployment in capital allocation.
"""

from dataclasses import dataclass, field
from typing import Union, Optional, Dict, Any, List, Tuple, Sequence
import numpy as np
import pandas as pd

from risk_engine.returns import (
    compute_portfolio_return,
    compute_portfolio_loss,
    normalize_weights,
    MissingDataPolicy,
)
from risk_engine.var_calculator import (
    compute_historical_var,
    compute_historical_es,
    RiskMetricResult,
)


@dataclass
class RiskForecastInput:
    """
    Standardized interface container decoupling the Risk Engine from model internals.

    Attributes:
        historical_returns: DataFrame or Series of historical asset simple returns.
        forecast_mean: Optional 1D or 2D array/Series of TimesFM conditional mean returns.
        residuals: Historical or out-of-sample forecast residuals (r_t - \\hat{\\mu}_t).
        residual_type: 'out_of_sample', 'in_sample', or 'historical_innovation'.
        volatility_forecast: Optional conditional volatility estimates \\hat{\\sigma}_{1:h}.
        weights: Optional portfolio weights.
        horizon: Forecast horizon (e.g. 20 trading days).
        provenance: Metadata tracking model identity, timestamp, adapter name, git hash, etc.
    """
    historical_returns: Union[pd.DataFrame, pd.Series, np.ndarray]
    forecast_mean: Optional[Union[pd.Series, pd.DataFrame, np.ndarray]] = None
    residuals: Optional[Union[pd.Series, np.ndarray]] = None
    residual_type: str = "unspecified"  # 'out_of_sample', 'in_sample', 'historical_innovation'
    volatility_forecast: Optional[Union[pd.Series, np.ndarray]] = None
    weights: Optional[Union[Dict[str, float], pd.Series, np.ndarray]] = None
    horizon: int = 20
    provenance: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        """Validate input consistency and issue econometric warnings."""
        warnings = []

        if self.forecast_mean is not None and self.residuals is None and self.volatility_forecast is None:
            warnings.append(
                "Econometric Warning: Provided forecast_mean alone without residuals or volatility. "
                "TimesFM predicted mean is NOT a predictive distribution and cannot produce calibrated VaR/ES."
            )

        if self.residual_type.lower() == "in_sample":
            warnings.append(
                "Integrity Warning: In-sample residuals detected. In-sample residuals understate true "
                "out-of-sample forecast variance and must not be used as genuine out-of-sample forecast errors."
            )

        if self.forecast_mean is not None:
            mean_arr = np.asarray(self.forecast_mean, dtype=np.float64)
            if mean_arr.ndim == 1 and len(mean_arr) != self.horizon:
                warnings.append(
                    f"Horizon mismatch: forecast_mean has {len(mean_arr)} steps, but horizon is {self.horizon}."
                )

        if self.volatility_forecast is not None:
            vol_arr = np.asarray(self.volatility_forecast, dtype=np.float64)
            if np.any(vol_arr <= 0.0):
                warnings.append("Invalid volatility: volatility_forecast contains non-positive values.")

        return warnings


@dataclass
class FHSResult:
    """Results from Filtered Historical Simulation."""
    simulated_scenarios: np.ndarray  # Shape: (num_simulations, horizon)
    simulated_cumulative_returns: np.ndarray  # Shape: (num_simulations,)
    simulated_cumulative_losses: np.ndarray  # Shape: (num_simulations,)
    metrics: Dict[float, RiskMetricResult]  # confidence_level -> RiskMetricResult
    num_simulations: int
    horizon: int
    is_calibrated: bool  # Strictly False until out-of-sample evaluated
    disclaimer: str
    warnings: List[str] = field(default_factory=list)


class FilteredHistoricalSimulator:
    """
    Filtered Historical Simulation (FHS) Engine.

    Combines conditional drift from TimesFM, conditional volatility from EWMA/GARCH,
    and empirical standardized residuals to simulate non-Gaussian forward paths.
    """

    def __init__(
        self,
        num_simulations: int = 5000,
        random_seed: Optional[int] = 42,
    ):
        self.num_simulations = num_simulations
        self.random_seed = random_seed

    def simulate(
        self,
        forecast_input: RiskForecastInput,
        confidence_levels: Sequence[float] = (0.95, 0.99),
    ) -> FHSResult:
        """
        Run Filtered Historical Simulation for the given forecast input.

        Formula for scenario s at step h:
            r_{t+h}^{(s)} = \\hat{\\mu}_{t+h} + \\hat{\\sigma}_{t+h} \\cdot z^{*(s)}
        where z^{*(s)} \\sim \\text{Bootstrap}(\\{z_1, \\dots, z_T\\}).

        Args:
            forecast_input: Validated RiskForecastInput instance.
            confidence_levels: Confidence levels for VaR and ES calculation.

        Returns:
            FHSResult containing simulated trajectories, tail metrics, and calibration disclaimers.
        """
        warnings = forecast_input.validate()

        if self.random_seed is not None:
            np.random.seed(self.random_seed)

        horizon = forecast_input.horizon

        # 1. Establish conditional mean drift vector (length = horizon)
        if forecast_input.forecast_mean is not None:
            mu_vec = np.asarray(forecast_input.forecast_mean, dtype=np.float64).flatten()
            if len(mu_vec) != horizon:
                mu_vec = np.resize(mu_vec, horizon)
        else:
            # Zero-return baseline fallback
            mu_vec = np.zeros(horizon, dtype=np.float64)

        # 2. Establish conditional volatility vector (length = horizon)
        if forecast_input.volatility_forecast is not None:
            vol_vec = np.asarray(forecast_input.volatility_forecast, dtype=np.float64).flatten()
            if len(vol_vec) != horizon:
                vol_vec = np.resize(vol_vec, horizon)
        else:
            # Estimate from historical returns
            hist = np.asarray(forecast_input.historical_returns, dtype=np.float64).flatten()
            hist_clean = hist[~np.isnan(hist)]
            daily_std = float(np.std(hist_clean, ddof=1)) if len(hist_clean) > 1 else 0.015
            vol_vec = np.full(horizon, fill_value=daily_std)

        # 3. Establish standardized residual pool
        if forecast_input.residuals is not None:
            res_arr = np.asarray(forecast_input.residuals, dtype=np.float64).flatten()
            res_clean = res_arr[~np.isnan(res_arr)]
            if len(res_clean) < 20:
                warnings.append(
                    f"Small residual pool: only {len(res_clean)} residuals available. "
                    "Bootstrap sampling has limited tail diversity."
                )
            res_std = float(np.std(res_clean, ddof=1)) if len(res_clean) > 1 else 1.0
            z_pool = (res_clean - np.mean(res_clean)) / (res_std if res_std > 1e-8 else 1.0)
        else:
            # Fallback to demeaned and standardized historical returns
            hist = np.asarray(forecast_input.historical_returns, dtype=np.float64).flatten()
            hist_clean = hist[~np.isnan(hist)]
            hist_std = float(np.std(hist_clean, ddof=1)) if len(hist_clean) > 1 else 1.0
            z_pool = (hist_clean - np.mean(hist_clean)) / (hist_std if hist_std > 1e-8 else 1.0)

        # 4. Bootstrap standardized innovations: shape (num_simulations, horizon)
        boot_idx = np.random.choice(len(z_pool), size=(self.num_simulations, horizon), replace=True)
        z_boot = z_pool[boot_idx]

        # 5. Generate daily paths: r_{t+h}^{(s)} = mu_h + vol_h * z^{*(s)}
        sim_paths = mu_vec + vol_vec * z_boot

        # 6. Compound to cumulative returns over horizon: R_cum = prod(1 + r) - 1
        sim_cum_returns = np.prod(1.0 + sim_paths, axis=1) - 1.0
        sim_cum_losses = -sim_cum_returns

        # 7. Compute VaR and ES on simulated cumulative losses
        metrics = {}
        for conf in confidence_levels:
            es_val, var_val, tail_count, sample_warn = compute_historical_es(
                sim_cum_losses,
                confidence_level=conf,
            )
            warnings.extend(sample_warn)
            metrics[conf] = RiskMetricResult(
                confidence_level=conf,
                var=var_val,
                es=es_val,
                tail_observations=tail_count,
                sample_size=self.num_simulations,
                method="filtered_historical",
                warnings=sample_warn,
            )

        disclaimer = (
            "Filtered Historical Simulation result: uncalibrated simulation. "
            "Calibration must be verified via out-of-sample backtesting."
        )

        return FHSResult(
            simulated_scenarios=sim_paths,
            simulated_cumulative_returns=sim_cum_returns,
            simulated_cumulative_losses=sim_cum_losses,
            metrics=metrics,
            num_simulations=self.num_simulations,
            horizon=horizon,
            is_calibrated=False,  # Uncalibrated by definition until backtested
            disclaimer=disclaimer,
            warnings=list(set(warnings)),
        )
