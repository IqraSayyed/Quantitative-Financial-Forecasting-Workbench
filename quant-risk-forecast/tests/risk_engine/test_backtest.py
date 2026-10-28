"""
Unit Tests for Module 5: Risk Backtesting.
"""

import pytest
import numpy as np
import pandas as pd

from risk_engine.backtest import VaRBacktester, VaRBacktestResult


class TestVaRBacktester:
    def test_well_calibrated_model_kupiec(self):
        # T=500, confidence=0.95 -> expected exceptions = 25
        # Simulate exactly 25 exceptions evenly distributed
        T = 500
        losses = np.zeros(T)
        var_forecasts = np.ones(T)

        # Place 25 exceptions: losses[k] = 2.0 > 1.0
        step = T // 25
        for i in range(25):
            losses[i * step] = 2.0

        backtester = VaRBacktester()
        res = backtester.evaluate(losses, var_forecasts, confidence_level=0.95)

        assert res.total_observations == 500
        assert res.observed_exceptions == 25
        assert pytest.approx(res.observed_rate, 1e-4) == 0.05
        assert pytest.approx(res.ratio_observed_to_expected, 1e-4) == 1.0
        # Should not reject H0
        assert not res.kupiec_pof_reject_null
        assert res.kupiec_pof_pvalue > 0.50

    def test_underestimated_risk_kupiec_rejects(self):
        # T=250, 95% VaR (expected 12.5), but 40 exceptions occur (16%)
        T = 250
        losses = np.zeros(T)
        var_forecasts = np.ones(T)
        losses[:40] = 2.0  # 40 exceptions

        backtester = VaRBacktester()
        res = backtester.evaluate(losses, var_forecasts, confidence_level=0.95)

        assert res.observed_exceptions == 40
        assert res.kupiec_pof_reject_null
        assert res.kupiec_pof_pvalue < 1e-4

    def test_basel_traffic_lights_250_days_99_var(self):
        # Basel standard: 250 days, 99% VaR (p=0.01)
        # Green: 0-4, Yellow: 5-9, Red: 10+
        backtester = VaRBacktester()

        def make_scenario(x: int) -> VaRBacktestResult:
            losses = np.zeros(250)
            var_forecasts = np.ones(250)
            losses[:x] = 2.0
            return backtester.evaluate(losses, var_forecasts, confidence_level=0.99)

        assert make_scenario(2).basel_zone == "GREEN"
        assert make_scenario(4).basel_zone == "GREEN"
        assert make_scenario(5).basel_zone == "YELLOW"
        assert make_scenario(8).basel_zone == "YELLOW"
        assert make_scenario(10).basel_zone == "RED"
        assert make_scenario(15).basel_zone == "RED"

    def test_christoffersen_clustering_detection(self):
        # T=200, 10 exceptions clustered together in consecutive days:
        # [0, 0, ..., 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ..., 0]
        T = 200
        losses = np.zeros(T)
        var_forecasts = np.ones(T)
        losses[50:60] = 2.0  # 10 consecutive exceptions -> heavy clustering!

        backtester = VaRBacktester()
        res = backtester.evaluate(losses, var_forecasts, confidence_level=0.95)

        assert res.transition_counts["T11"] == 9
        # Clustering test should strongly reject independence
        assert res.christoffersen_ind_reject_null
        assert res.christoffersen_ind_pvalue < 0.01

    def test_overlapping_horizon_warning(self):
        T = 100
        losses = np.zeros(T)
        var_forecasts = np.ones(T)

        backtester = VaRBacktester()
        res = backtester.evaluate(
            losses,
            var_forecasts,
            confidence_level=0.95,
            horizon=20,
            stride=1,  # Overlapping!
        )

        assert any("Overlapping horizon detected" in w for w in res.warnings)
        assert any("MA(19)" in w for w in res.warnings)

    def test_zero_exceptions_boundary(self):
        # When 0 exceptions occur, ensure math doesn't crash with divide-by-zero or log(0)
        T = 100
        losses = np.zeros(T)
        var_forecasts = np.ones(T)  # losses < var everywhere

        backtester = VaRBacktester()
        res = backtester.evaluate(losses, var_forecasts, confidence_level=0.95)

        assert res.observed_exceptions == 0
        assert res.observed_rate == 0.0
        assert not np.isnan(res.kupiec_pof_stat)
        assert not np.isnan(res.christoffersen_ind_stat)
