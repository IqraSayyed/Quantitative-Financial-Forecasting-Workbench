"""
Unit Tests for Module 4: Forecast and Residual Interfaces.
"""

import pytest
import numpy as np
import pandas as pd

from risk_engine.forecast_interface import (
    RiskForecastInput,
    FilteredHistoricalSimulator,
    FHSResult,
)


class TestForecastInputValidation:
    def test_warns_on_mean_forecast_alone(self):
        # Providing mean forecast without residuals or volatility must trigger warning
        input_data = RiskForecastInput(
            historical_returns=np.random.normal(0, 0.01, size=100),
            forecast_mean=np.full(20, 0.001),
            residuals=None,
            volatility_forecast=None,
            horizon=20,
        )
        warnings = input_data.validate()
        assert len(warnings) > 0
        assert any("predicted mean is NOT a predictive distribution" in w for w in warnings)

    def test_warns_on_in_sample_residuals(self):
        input_data = RiskForecastInput(
            historical_returns=np.random.normal(0, 0.01, size=100),
            residuals=np.random.normal(0, 0.01, size=100),
            residual_type="in_sample",
            horizon=20,
        )
        warnings = input_data.validate()
        assert any("In-sample residuals detected" in w for w in warnings)

    def test_out_of_sample_residual_passes_cleanly(self):
        input_data = RiskForecastInput(
            historical_returns=np.random.normal(0, 0.01, size=100),
            forecast_mean=np.full(20, 0.001),
            residuals=np.random.normal(0, 0.01, size=50),
            residual_type="out_of_sample",
            volatility_forecast=np.full(20, 0.012),
            horizon=20,
        )
        warnings = input_data.validate()
        assert len(warnings) == 0


class TestFilteredHistoricalSimulation:
    def test_fhs_simulation_shape_and_uncalibrated_disclaimer(self):
        np.random.seed(42)
        hist_returns = np.random.normal(0.0005, 0.015, size=250)
        mean_forecast = np.full(20, 0.001)  # 20 steps
        vol_forecast = np.full(20, 0.015)   # 20 steps
        oos_residuals = np.random.normal(0, 0.014, size=100)

        f_input = RiskForecastInput(
            historical_returns=hist_returns,
            forecast_mean=mean_forecast,
            volatility_forecast=vol_forecast,
            residuals=oos_residuals,
            residual_type="out_of_sample",
            horizon=20,
        )

        simulator = FilteredHistoricalSimulator(num_simulations=1000, random_seed=42)
        res = simulator.simulate(f_input, confidence_levels=[0.95, 0.99])

        # 1. Output shapes
        assert res.simulated_scenarios.shape == (1000, 20)
        assert res.simulated_cumulative_returns.shape == (1000,)
        assert res.simulated_cumulative_losses.shape == (1000,)

        # 2. Mathematical coherence
        expected_losses = -(res.simulated_cumulative_returns)
        assert np.allclose(res.simulated_cumulative_losses, expected_losses)

        # 3. VaR and ES
        var_95 = res.metrics[0.95].var
        es_95 = res.metrics[0.95].es
        var_99 = res.metrics[0.99].var
        es_99 = res.metrics[0.99].es

        assert es_95 >= var_95
        assert var_99 >= var_95
        assert es_99 >= es_95

        # 4. Strict Calibration Disclaimer
        assert res.is_calibrated is False
        assert "uncalibrated simulation" in res.disclaimer
        assert "Calibration must be verified via out-of-sample backtesting" in res.disclaimer

    def test_fhs_mean_shift_responsiveness(self):
        # Higher positive mean drift should reduce cumulative losses
        np.random.seed(42)
        residuals = np.random.normal(0, 0.01, size=100)

        input_zero_drift = RiskForecastInput(
            historical_returns=np.random.normal(0, 0.01, size=100),
            forecast_mean=np.zeros(20),
            residuals=residuals,
            volatility_forecast=np.full(20, 0.01),
            horizon=20,
        )
        input_pos_drift = RiskForecastInput(
            historical_returns=np.random.normal(0, 0.01, size=100),
            forecast_mean=np.full(20, 0.01),  # Strong positive drift
            residuals=residuals,
            volatility_forecast=np.full(20, 0.01),
            horizon=20,
        )

        sim = FilteredHistoricalSimulator(num_simulations=1000, random_seed=42)
        res_zero = sim.simulate(input_zero_drift)
        res_pos = sim.simulate(input_pos_drift)

        # Mean return of positive drift scenarios should be noticeably higher
        assert np.mean(res_pos.simulated_cumulative_returns) > np.mean(res_zero.simulated_cumulative_returns)
        # VaR should be lower (less loss) with positive return drift
        assert res_pos.metrics[0.95].var < res_zero.metrics[0.95].var
