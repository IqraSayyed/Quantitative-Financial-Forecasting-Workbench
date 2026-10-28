"""
Unit Tests for Module 3: VaR and Expected Shortfall Calculations.
"""

import pytest
import numpy as np
import pandas as pd

from risk_engine.var_calculator import (
    compute_historical_var,
    compute_historical_es,
    compute_parametric_normal_var_es,
    compute_parametric_student_t_var_es,
    compute_asset_risk_summary,
    PortfolioRiskCalculator,
)


class TestHistoricalVaRAndES:
    def test_uniform_loss_distribution(self):
        # 100 losses exactly from 0.01 to 1.00 in steps of 0.01
        losses = np.linspace(0.01, 1.00, 100)

        # 95% VaR: with 100 points, 95th percentile is ~0.95
        var_95, tail_95, warnings_95 = compute_historical_var(losses, confidence_level=0.95)
        assert pytest.approx(var_95, 1e-2) == 0.95
        assert tail_95 == 6 or tail_95 == 5

        # 95% ES: average of tail observations >= VaR
        es_95, var_ret, tail_es, _ = compute_historical_es(losses, confidence_level=0.95)
        assert es_95 >= var_95
        # Tail observations are [0.95, 0.96, 0.97, 0.98, 0.99, 1.00] -> mean is ~0.975 or 0.98
        assert 0.96 <= es_95 <= 1.00

    def test_es_strictly_greater_than_or_equal_var(self):
        np.random.seed(42)
        losses = np.random.standard_t(df=4, size=500) * 0.02
        for conf in [0.90, 0.95, 0.99]:
            es_val, var_val, _, _ = compute_historical_es(losses, confidence_level=conf)
            assert es_val >= var_val

    def test_small_sample_warning(self):
        # N=30 at 99% confidence: expected tail is 30 * 0.01 = 0.3 < 5
        short_losses = np.linspace(0.01, 0.30, 30)
        var_val, tail_count, warnings = compute_historical_var(short_losses, confidence_level=0.99)
        assert len(warnings) > 0
        assert "Small sample warning" in warnings[0]

    def test_empty_sample_raises(self):
        with pytest.raises(ValueError, match="Cannot compute VaR"):
            compute_historical_var([])

    def test_invalid_confidence_level_raises(self):
        with pytest.raises(ValueError, match="Confidence level must be in"):
            compute_historical_var([0.01, 0.02], confidence_level=1.05)


class TestParametricRisk:
    def test_parametric_normal_matches_analytical(self):
        # Known distribution: mean=0, std=0.02
        mu = 0.0
        sigma = 0.02
        # Normal 95% z = 1.6448536
        expected_var_95 = sigma * 1.6448536
        var_norm, es_norm = compute_parametric_normal_var_es(
            returns=[], confidence_level=0.95, mu=mu, sigma=sigma
        )
        assert pytest.approx(var_norm, 1e-5) == expected_var_95
        assert es_norm > var_norm

    def test_student_t_has_heavier_tails_than_normal(self):
        # For the same variance, Student-t (nu=4) must have higher 99% VaR than Normal
        mu = 0.0
        sigma = 0.02
        nu = 4.0
        # scale parameter s for t distribution with variance sigma^2: s = sigma * sqrt((nu-2)/nu)
        scale = sigma * np.sqrt((nu - 2.0) / nu)

        var_norm, es_norm = compute_parametric_normal_var_es([], confidence_level=0.99, mu=mu, sigma=sigma)
        var_t, es_t = compute_parametric_student_t_var_es([], confidence_level=0.99, df=nu, mu=mu, sigma=scale)

        assert var_t > var_norm
        assert es_t > es_norm


class TestPortfolioAndAssetSeparation:
    def test_diversification_benefit(self):
        # Generate 2 independent assets
        np.random.seed(99)
        N = 1000
        r_a = np.random.normal(0, 0.02, size=N)
        r_b = np.random.normal(0, 0.02, size=N)
        df_rets = pd.DataFrame({"AssetA": r_a, "AssetB": r_b})

        calc = PortfolioRiskCalculator(confidence_levels=[0.95, 0.99])
        result = calc.calculate_portfolio_risk(df_rets, weights={"AssetA": 0.5, "AssetB": 0.5})

        div_benefit_95 = result["diversification_benefits"][0.95]
        assert div_benefit_95["portfolio_var"] < div_benefit_95["weighted_standalone_var"]
        assert div_benefit_95["diversification_benefit_absolute"] > 0
        assert div_benefit_95["diversification_benefit_percent"] > 0

    def test_rolling_risk_shape_and_no_lookahead(self):
        np.random.seed(42)
        losses = pd.Series(np.random.normal(0.001, 0.02, size=300))
        calc = PortfolioRiskCalculator(confidence_levels=[0.95])
        rolling_df = calc.compute_rolling_risk(losses, window=100)

        assert len(rolling_df) == 300
        # First 99 entries should be NaN
        assert rolling_df["var_95"].iloc[:99].isna().all()
        # From index 99 onwards, valid numbers
        assert not np.isnan(rolling_df["var_95"].iloc[99])
        assert not np.isnan(rolling_df["es_95"].iloc[99])
