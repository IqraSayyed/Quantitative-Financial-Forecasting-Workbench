"""
Unit Tests for Module 2: Volatility Estimation.
"""

import pytest
import numpy as np
import pandas as pd

from risk_engine.volatility import (
    compute_rolling_volatility,
    compute_ewma_volatility,
    GARCH11Model,
    GARCH11FitResult,
)


class TestRollingVolatility:
    def test_constant_returns_zero_volatility(self):
        # A constant series has variance 0
        const_rets = pd.Series([0.01] * 30)
        vol = compute_rolling_volatility(const_rets, window=10, annualize=False)
        valid_vol = vol.dropna()
        assert len(valid_vol) == 21
        assert np.allclose(valid_vol, 0.0, atol=1e-8)

    def test_known_sample_variance(self):
        # Known sample: [-0.02, 0.02, -0.02, 0.02, -0.02]
        rets = np.array([-0.02, 0.02, -0.02, 0.02, -0.02])
        # sample std of these 5 numbers:
        # mean = -0.004
        # (x - mean)^2: 4 * 0.024^2 + 1 * 0.016^2 = 4 * 0.000576 + 0.000256 = 0.00256
        # var = 0.00256 / 4 = 0.00064
        # std = sqrt(0.00064) = 0.02529822128
        vol = compute_rolling_volatility(rets, window=5, annualize=False, ddof=1)
        expected_std = np.std(rets, ddof=1)
        assert np.isclose(vol[-1], expected_std, atol=1e-8)

    def test_annualization_scaling(self):
        rets = pd.Series([0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.02, -0.02])
        vol_daily = compute_rolling_volatility(rets, window=5, annualize=False)
        vol_ann = compute_rolling_volatility(rets, window=5, annualize=True, annualization_factor=252.0)
        assert np.allclose(vol_ann.dropna(), vol_daily.dropna() * np.sqrt(252.0))

    def test_lookahead_bias_prevention(self):
        """
        Verify that changing future data at t+k does NOT alter the volatility estimate at t.
        """
        np.random.seed(42)
        base_rets = np.random.normal(0, 0.01, size=100)
        vol_base = compute_rolling_volatility(base_rets, window=20, annualize=False)

        # Mutate returns from index 50 onwards
        altered_rets = base_rets.copy()
        altered_rets[50:] = 0.50  # massive shock in the future

        vol_altered = compute_rolling_volatility(altered_rets, window=20, annualize=False)

        # Estimates up to t=49 MUST be identical
        assert np.allclose(vol_base[:50], vol_altered[:50], equal_nan=True)
        # From t=50 onwards, they should differ
        assert not np.isnan(vol_altered[50])
        assert vol_altered[50] != vol_base[50]

    def test_invalid_window_raises(self):
        with pytest.raises(ValueError, match="Rolling window must be at least 2"):
            compute_rolling_volatility([0.01, 0.02], window=1)


class TestEWMAVolatility:
    def test_step_by_step_recurrence(self):
        """
        Test that recursive formula sigma_t^2 = lambda * sigma_{t-1}^2 + (1-lambda) * r_t^2 matches.
        """
        rets = np.array([0.01, -0.02, 0.03, 0.00])
        decay = 0.90
        # seed with r[0]^2 = 0.0001
        seed_var = rets[0] ** 2

        # Step 0: 0.90 * seed_var + 0.10 * (0.01^2) = 0.0001
        # Step 1: 0.90 * 0.0001 + 0.10 * (-0.02^2) = 0.00009 + 0.00004 = 0.00013
        # Step 2: 0.90 * 0.00013 + 0.10 * (0.03^2) = 0.000117 + 0.00009 = 0.000207
        # Step 3: 0.90 * 0.000207 + 0.10 * (0.00^2) = 0.0001863

        ewma_vol = compute_ewma_volatility(
            rets,
            decay_factor=decay,
            annualize=False,
            initial_variance=seed_var,
            demean=False,
            lag=0,
        )

        expected_vars = [0.0001, 0.00013, 0.000207, 0.0001863]
        expected_vols = np.sqrt(expected_vars)
        assert np.allclose(ewma_vol, expected_vols, atol=1e-8)

    def test_ewma_lookahead_shift_lag(self):
        rets = np.array([0.01, 0.02, 0.03, 0.04])
        vol_lag0 = compute_ewma_volatility(rets, decay_factor=0.94, annualize=False, lag=0)
        vol_lag1 = compute_ewma_volatility(rets, decay_factor=0.94, annualize=False, lag=1)

        assert np.isnan(vol_lag1[0])
        assert np.allclose(vol_lag1[1:], vol_lag0[:-1])

    def test_invalid_decay_factor(self):
        with pytest.raises(ValueError, match="Decay factor lambda must be in"):
            compute_ewma_volatility([0.01, 0.02], decay_factor=1.05)


class TestGARCH11Model:
    def test_garch_fit_and_stationarity(self):
        # Generate synthetic GARCH(1,1) process
        np.random.seed(123)
        T = 300
        true_omega = 1e-5
        true_alpha = 0.08
        true_beta = 0.88

        rets = np.zeros(T)
        sigma2 = np.zeros(T)
        sigma2[0] = true_omega / (1.0 - true_alpha - true_beta)

        for t in range(1, T):
            sigma2[t] = true_omega + true_alpha * (rets[t-1] ** 2) + true_beta * sigma2[t-1]
            rets[t] = np.sqrt(sigma2[t]) * np.random.normal(0, 1)

        model = GARCH11Model()
        res = model.fit(rets)

        assert res.success
        assert res.omega > 0
        assert res.alpha >= 0
        assert res.beta >= 0
        assert res.persistence < 1.0  # Stationarity guaranteed
        assert len(res.conditional_volatilities) == T
        assert np.all(res.conditional_volatilities > 0)

    def test_garch_multistep_forecast(self):
        np.random.seed(42)
        rets = np.random.normal(0, 0.015, size=200)
        model = GARCH11Model()
        res = model.fit(rets)

        forecasts = model.forecast_variance(horizon=20)
        assert len(forecasts) == 20
        assert np.all(forecasts > 0)
        # As h -> infinity, variance forecast should approach long run variance
        long_run = res.omega / (1.0 - res.persistence)
        # Last forecast should be closer to long run than initial
        diff_0 = abs(forecasts[0] - long_run)
        diff_last = abs(forecasts[-1] - long_run)
        assert diff_last <= diff_0 + 1e-10

    def test_sample_size_check(self):
        short_rets = np.array([0.01, -0.02, 0.03] * 5)  # 15 items < 30
        model = GARCH11Model()
        with pytest.raises(ValueError, match="at least 30 observations"):
            model.fit(short_rets)
