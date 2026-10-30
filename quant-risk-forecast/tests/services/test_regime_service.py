"""Unit tests for the API regime service on top of the v2 HMM artifacts."""

import importlib

import numpy as np
import pandas as pd
import pytest

from services.regime_service import RegimeService

# `services/__init__.py` re-exports the singleton under the module's name, so
# resolve the module object explicitly for monkeypatching.
regime_module = importlib.import_module("services.regime_service")


@pytest.fixture(scope="module")
def service():
    instance = RegimeService()
    if not instance.is_ready:
        pytest.skip(f"HMM artifacts unavailable: {instance.unavailable_reason}")
    return instance


def test_vectorised_filter_matches_reference_recursion(service):
    rng = np.random.default_rng(11)
    features = np.column_stack(
        [
            rng.normal(0.0005, 0.0002, 40),
            rng.uniform(0.10, 0.40, 40),
            rng.uniform(-0.30, -0.02, 40),
            rng.uniform(0.1, 0.9, 40),
            rng.normal(0.0, 0.1, 40),
            rng.uniform(0.3, 0.7, 40),
            np.full(40, 0.5),
        ]
    )

    vectorised = service._forward_filter(features)
    reference = service._hmm_service.forward_filter(features)

    np.testing.assert_allclose(vectorised, reference, atol=1e-10)
    np.testing.assert_allclose(vectorised.sum(axis=1), 1.0, atol=1e-10)


def test_features_use_only_trailing_window(service):
    rng = np.random.default_rng(3)
    n = 90
    closes = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2023-01-02", periods=n).strftime("%Y-%m-%d"),
            "close": closes,
        }
    )

    features, dates = service._build_feature_sequence(frame)
    window = 20
    assert features.shape == (n - window, 7)
    assert len(dates) == n - window

    # Recompute the last row from the final 20 returns only.
    returns = np.diff(closes) / closes[:-1]
    last_window = returns[-window:]
    expected_vol = float(np.std(last_window) * np.sqrt(252.0))
    assert features[-1][1] == pytest.approx(expected_vol, rel=1e-9)
    assert features[-1][6] == 0.5  # documented constant proxy

    # Perturbing the future must not change any earlier feature row.
    shifted = frame.copy()
    shifted.loc[n - 1, "close"] = shifted.loc[n - 1, "close"] * 1.5
    shifted_features, _ = service._build_feature_sequence(shifted)
    np.testing.assert_allclose(features[:-1], shifted_features[:-1], atol=1e-12)


def test_analysis_is_causal_and_bounded(service, monkeypatch):
    module = regime_module

    rng = np.random.default_rng(5)
    n = 300
    closes = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    frame = pd.DataFrame(
        {
            "ticker": "TEST",
            "date": pd.bdate_range("2020-01-02", periods=n).strftime("%Y-%m-%d"),
            "close": closes,
        }
    )

    monkeypatch.setattr(
        module.market_data_service, "is_asset_supported", lambda symbol: symbol == "TEST"
    )
    monkeypatch.setattr(
        module.market_data_service,
        "get_historical_df",
        lambda symbol, start_date=None, end_date=None: frame.copy(),
    )

    analysis = service.analyze_regime("TEST")
    assert analysis.asset == "TEST"
    assert analysis.evaluationWindowObservations == n - module.FEATURE_WINDOW
    assert analysis.evaluationWindowObservations <= module.REGIME_MAX_OBSERVATIONS

    # Regime labels are causal: truncating the series must not change earlier
    # labels, only the current step.
    truncated = frame.iloc[:-30].reset_index(drop=True)
    monkeypatch.setattr(
        module.market_data_service,
        "get_historical_df",
        lambda symbol, start_date=None, end_date=None: truncated.copy(),
    )
    shorter = service.analyze_regime("TEST")
    assert shorter.historicalTimeline[0].startDate == analysis.historicalTimeline[0].startDate
    assert shorter.dataTimestamp < analysis.dataTimestamp
