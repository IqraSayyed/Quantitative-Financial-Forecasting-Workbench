"""
Unit tests for independent RegimeService.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch", reason="requires PyTorch and the production TimesFM stack")
pytestmark = pytest.mark.live_model

from models.regime_service import RegimeService, RegimeAnalysisResult


@pytest.fixture(scope="module")
def service():
    return RegimeService(use_v2=True)


def test_regime_service_initialization(service):
    assert service.model is not None
    assert service.scaler is not None
    assert service.model.n_components == 4
    assert service.is_v2 is True


def test_forward_filtering_probabilities(service):
    # Create synthetic sequence of 5 steps in 7 dimensions
    seq = np.random.normal(0, 1, (5, 7))
    filtered = service.forward_filter(seq)
    assert filtered.shape == (5, 4)
    # Each row must sum to 1.0
    row_sums = filtered.sum(axis=1)
    np.testing.assert_allclose(row_sums, np.ones(5), atol=1e-5)
    # Probabilities in [0, 1]
    assert np.all(filtered >= 0.0)
    assert np.all(filtered <= 1.0)


def test_regime_analysis_from_dataframe(service):
    # 120 days of simulated returns
    rets = np.random.normal(0.0005, 0.012, 120)
    df = pd.DataFrame({"AAPL_daily_return": rets})
    result = service.analyze_regime(df, ticker="AAPL")

    assert isinstance(result, RegimeAnalysisResult)
    assert result.asset == "AAPL"
    assert 0 <= result.dominant_state < 4
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.filtered_probabilities) == 4
    assert np.isclose(sum(result.filtered_probabilities.values()), 1.0, atol=1e-5)
    assert len(result.state_details) == 4
    assert result.dominant_regime_label != ""
    assert result.is_leakage_free is True


def test_regime_distinguishes_calm_vs_crisis(service):
    # Low-volatility calm series (vol ~ 8%)
    calm_rets = np.random.normal(0.001, 0.005, 120)
    df_calm = pd.DataFrame({"TEST_daily_return": calm_rets})
    res_calm = service.analyze_regime(df_calm, ticker="TEST")

    # High-volatility crisis series (vol ~ 60%, severe drawdown)
    crisis_rets = np.random.normal(-0.005, 0.04, 120)
    df_crisis = pd.DataFrame({"TEST_daily_return": crisis_rets})
    res_crisis = service.analyze_regime(df_crisis, ticker="TEST")

    # High volatility series should have much higher probability of Crisis/Correction than calm series
    # In v2: State 0 is Low-Vol Bull, State 3 is Crisis
    assert res_calm.dominant_state != res_crisis.dominant_state or res_calm.confidence != res_crisis.confidence
    assert res_crisis.filtered_probabilities[3] > res_calm.filtered_probabilities[3]
