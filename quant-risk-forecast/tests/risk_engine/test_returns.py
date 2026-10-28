"""
Unit Tests for Module 1: Return and Portfolio Calculations.
"""

import pytest
import numpy as np
import pandas as pd

from risk_engine.returns import (
    compute_simple_returns,
    compute_log_returns,
    simple_to_log_returns,
    log_to_simple_returns,
    compound_simple_returns,
    compound_log_returns,
    align_asset_returns,
    normalize_weights,
    compute_portfolio_return,
    compute_portfolio_loss,
    to_percent,
)


class TestReturnCalculations:
    def test_simple_returns_series(self):
        prices = pd.Series([100.0, 105.0, 94.5, 103.95])
        # Returns: [NaN, +0.05, -0.10, +0.10]
        rets = compute_simple_returns(prices)
        assert np.isnan(rets.iloc[0])
        assert pytest.approx(rets.iloc[1], 1e-6) == 0.05
        assert pytest.approx(rets.iloc[2], 1e-6) == -0.10
        assert pytest.approx(rets.iloc[3], 1e-6) == 0.10

    def test_simple_returns_array(self):
        prices = np.array([100.0, 110.0, 121.0])
        rets = compute_simple_returns(prices)
        assert np.isnan(rets[0])
        assert pytest.approx(rets[1], 1e-6) == 0.10
        assert pytest.approx(rets[2], 1e-6) == 0.10

    def test_negative_price_raises_error(self):
        with pytest.raises(ValueError, match="Prices must be strictly positive"):
            compute_simple_returns(pd.Series([100.0, -50.0, 60.0]))

        with pytest.raises(ValueError, match="Prices must be strictly positive"):
            compute_log_returns(pd.Series([100.0, 0.0, 60.0]))

    def test_log_returns_series(self):
        prices = pd.Series([100.0, 105.0, 100.0])
        log_rets = compute_log_returns(prices)
        assert np.isnan(log_rets.iloc[0])
        assert pytest.approx(log_rets.iloc[1], 1e-6) == np.log(1.05)
        assert pytest.approx(log_rets.iloc[2], 1e-6) == np.log(100.0 / 105.0)

    def test_conversion_roundtrip(self):
        simple = np.array([0.02, -0.05, 0.12, -0.01])
        log_rets = simple_to_log_returns(simple)
        recovered_simple = log_to_simple_returns(log_rets)
        assert np.allclose(simple, recovered_simple, atol=1e-12)

    def test_simple_to_log_invalid_lower_bound(self):
        with pytest.raises(ValueError, match="Simple return must be > -1.0"):
            simple_to_log_returns(np.array([-1.05, 0.02]))

    def test_compounding(self):
        # 100 -> 110 (+10%) -> 99 (-10%) -> cumulative is -1% (-0.01)
        simple = [0.10, -0.10]
        cum_simple = compound_simple_returns(simple)
        assert pytest.approx(cum_simple, 1e-6) == -0.01

        # Check compounding log returns gives identical cumulative simple return
        log_rets = [np.log(1.10), np.log(0.90)]
        cum_from_log = compound_log_returns(log_rets, as_simple_cumulative=True)
        assert pytest.approx(cum_from_log, 1e-6) == -0.01

        cum_log_sum = compound_log_returns(log_rets, as_simple_cumulative=False)
        assert pytest.approx(cum_log_sum, 1e-6) == np.log(0.99)


class TestPortfolioCalculations:
    def test_normalize_weights_dict(self):
        w = {"AAPL": 0.6, "MSFT": 0.4}
        norm_w = normalize_weights(w, asset_names=["AAPL", "MSFT"])
        assert np.allclose(norm_w, [0.6, 0.4])

    def test_normalize_weights_invalid_sum(self):
        w = {"AAPL": 0.5, "MSFT": 0.3}  # sums to 0.8
        with pytest.raises(ValueError, match="violates unity constraint"):
            normalize_weights(w, tolerance=1e-4)

    def test_normalize_weights_nan(self):
        w = [0.5, np.nan]
        with pytest.raises(ValueError, match="contain NaN or Inf"):
            normalize_weights(w)

    def test_portfolio_return_aggregation(self):
        df_returns = pd.DataFrame({
            "AAPL": [0.01, -0.02, 0.03],
            "MSFT": [0.02, 0.01, -0.01],
        }, index=pd.date_range("2026-01-01", periods=3))

        weights = {"AAPL": 0.7, "MSFT": 0.3}
        port_ret = compute_portfolio_return(df_returns, weights)

        # Expected:
        # t0: 0.7 * 0.01 + 0.3 * 0.02 = 0.007 + 0.006 = 0.013
        # t1: 0.7 * -0.02 + 0.3 * 0.01 = -0.014 + 0.003 = -0.011
        # t2: 0.7 * 0.03 + 0.3 * -0.01 = 0.021 - 0.003 = 0.018
        assert pytest.approx(port_ret.iloc[0], 1e-6) == 0.013
        assert pytest.approx(port_ret.iloc[1], 1e-6) == -0.011
        assert pytest.approx(port_ret.iloc[2], 1e-6) == 0.018

    def test_time_varying_weights(self):
        dates = pd.date_range("2026-01-01", periods=2)
        df_returns = pd.DataFrame({
            "A": [0.10, 0.20],
            "B": [0.05, -0.10],
        }, index=dates)

        weights_df = pd.DataFrame({
            "A": [0.5, 0.8],
            "B": [0.5, 0.2],
        }, index=dates)

        port_ret = compute_portfolio_return(df_returns, weights_df)
        assert pytest.approx(port_ret.iloc[0], 1e-6) == 0.5 * 0.10 + 0.5 * 0.05  # 0.075
        assert pytest.approx(port_ret.iloc[1], 1e-6) == 0.8 * 0.20 + 0.2 * -0.10  # 0.14

    def test_missing_data_policies(self):
        df_missing = pd.DataFrame({
            "A": [0.01, np.nan, 0.03],
            "B": [0.02, 0.01, 0.02],
        })

        with pytest.raises(ValueError, match="Missing observations encountered"):
            align_asset_returns(df_missing, missing_policy="raise")

        dropped = align_asset_returns(df_missing, missing_policy="drop")
        assert len(dropped) == 2

        ffilled = align_asset_returns(df_missing, missing_policy="ffill")
        assert len(ffilled) == 3
        assert pytest.approx(ffilled.loc[1, "A"], 1e-6) == 0.01


class TestLossConventionAndDisplay:
    def test_portfolio_loss_convention(self):
        returns = pd.Series([-0.05, 0.02, -0.01, 0.00], name="ret")
        losses = compute_portfolio_loss(returns)

        # Loss must be negative of return:
        # -0.05 return -> +0.05 loss
        # +0.02 return -> -0.02 loss
        assert pytest.approx(losses.iloc[0], 1e-6) == 0.05
        assert pytest.approx(losses.iloc[1], 1e-6) == -0.02
        assert pytest.approx(losses.iloc[2], 1e-6) == 0.01
        assert pytest.approx(losses.iloc[3], 1e-6) == 0.00
        assert losses.name == "portfolio_loss"

    def test_decimal_vs_percent_display(self):
        assert to_percent(0.05432) == "5.43%"
        assert to_percent(-0.028, precision=1) == "-2.8%"
        assert to_percent(0.0125, precision=2, include_sign=True) == "+1.25%"
        assert to_percent(np.nan) == "NaN"

        s = pd.Series([0.05, -0.02, np.nan])
        pct_s = to_percent(s, precision=1)
        assert pct_s.iloc[0] == "5.0%"
        assert pct_s.iloc[1] == "-2.0%"
        assert pct_s.iloc[2] == "NaN"
