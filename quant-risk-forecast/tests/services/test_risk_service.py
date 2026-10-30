"""Deterministic tests for the risk service and its Risk Engine integration.

Synthetic prices with known returns let us verify the sign/unit conversion and
the absence of imputation, independently of whatever dataset is configured.
"""

import importlib

import numpy as np
import pandas as pd
import pytest

from risk_engine.returns import compute_simple_returns
from risk_engine.var_calculator import compute_historical_es, compute_historical_var

# `services/__init__.py` re-exports the singleton under the module's name, so
# resolve the module object explicitly for monkeypatching.
risk_service_module = importlib.import_module("services.risk_service")


@pytest.fixture()
def synthetic_history(monkeypatch):
    rng = np.random.default_rng(7)
    n = 80
    returns = rng.normal(0.0005, 0.012, n)
    closes = 100.0 * np.cumprod(1.0 + returns)
    dates = pd.bdate_range("2023-01-02", periods=n)
    frame = pd.DataFrame(
        {
            "ticker": "TEST",
            "date": dates.strftime("%Y-%m-%d"),
            "close": closes,
            "adj_close": closes,
            "open": closes,
            "high": closes,
            "low": closes,
            "volume": 1_000_000,
        }
    )

    service = risk_service_module.risk_service
    monkeypatch.setattr(
        risk_service_module.market_data_service,
        "is_asset_supported",
        lambda symbol: symbol == "TEST",
    )
    monkeypatch.setattr(
        risk_service_module.market_data_service,
        "get_historical_df",
        lambda symbol, start_date=None, end_date=None: frame.copy(),
    )
    return service, closes


def test_var_es_match_engine_on_synthetic_returns(synthetic_history):
    service, closes = synthetic_history
    analysis = service.analyze_risk("TEST")

    returns = compute_simple_returns(pd.Series(closes)).dropna().to_numpy()
    losses = -returns

    expected_var95, _, _ = compute_historical_var(losses, confidence_level=0.95)
    expected_es95, _, _, _ = compute_historical_es(losses, confidence_level=0.95)

    assert analysis.var95 == pytest.approx(-expected_var95 * 100.0, rel=1e-6, abs=1e-4)
    assert analysis.cvar95 == pytest.approx(-expected_es95 * 100.0, rel=1e-6, abs=1e-4)

    # Sign convention: losses are negative percentages, ES at least as severe.
    assert analysis.var95 < 0
    assert analysis.var99 <= analysis.var95
    assert analysis.cvar95 <= analysis.var95
    assert analysis.cvar99 <= analysis.var99


def test_conventions_are_explicit(synthetic_history):
    service, _ = synthetic_history
    analysis = service.analyze_risk("TEST")

    assert analysis.conventions.valueUnit == "percent"
    assert analysis.conventions.lossSign == "negative_return"
    assert analysis.conventions.horizonDays == 1
    assert analysis.conventions.annualizationDays == 252
    assert analysis.conventions.confidenceLevels == [0.95, 0.99]
    assert analysis.conventions.observationCount == analysis.observationCount - 1


def test_missing_rolling_windows_are_null_not_imputed(synthetic_history):
    service, _ = synthetic_history
    analysis = service.analyze_risk("TEST")

    # With 79 returns, the 60-day rolling volatility is undefined for the first
    # 59 observations. Those points must be null, never back-filled.
    assert any(point.vol60d is None for point in analysis.volatilitySeries)
    assert any(point.vol60d is not None for point in analysis.volatilitySeries)
    for point in analysis.volatilitySeries:
        if point.vol20d is not None:
            assert point.vol20d >= 0
        if point.vol60d is not None:
            assert point.vol60d >= 0


def test_unavailable_methods_are_reported_with_reason(synthetic_history):
    service, _ = synthetic_history
    analysis = service.analyze_risk("TEST")

    statuses = {method.id: method for method in analysis.methods}
    # 80 observations cannot support a 250-day rolling VaR backtest.
    assert statuses["var_backtest"].status == "unavailable"
    assert statuses["var_backtest"].reason
    assert analysis.backtest is None
    assert analysis.rollingRiskSeries == []

    # Every listed method is in a known state.
    for method in analysis.methods:
        assert method.status in {"computed", "unavailable"}
        if method.status == "unavailable":
            assert method.reason


def test_parametric_and_garch_status_is_truthful(synthetic_history):
    service, _ = synthetic_history
    analysis = service.analyze_risk("TEST")

    if analysis.parametricNormal is not None:
        assert analysis.parametricNormal.var95 < 0
    if analysis.parametricStudentT is not None:
        assert analysis.parametricStudentT.var95 < 0
    if analysis.garch is not None:
        assert 0 <= analysis.garch.alpha <= 1
        assert 0 <= analysis.garch.beta <= 1
        assert analysis.garch.currentConditionalVolAnnualized > 0
        assert 0 <= analysis.garch.persistence < 1


def test_insufficient_history_raises(synthetic_history, monkeypatch):
    service, _ = synthetic_history
    monkeypatch.setattr(risk_service_module, "MIN_OBSERVATIONS", 60)
    short = pd.DataFrame(
        {
            "ticker": "TEST",
            "date": pd.bdate_range("2024-01-01", periods=20).strftime("%Y-%m-%d"),
            "close": np.linspace(100, 105, 20),
            "adj_close": np.linspace(100, 105, 20),
            "open": np.linspace(100, 105, 20),
            "high": np.linspace(100, 105, 20),
            "low": np.linspace(100, 105, 20),
            "volume": 1_000_000,
        }
    )
    monkeypatch.setattr(
        risk_service_module.market_data_service,
        "get_historical_df",
        lambda symbol, start_date=None, end_date=None: short.copy(),
    )
    from services.market_data_service import InsufficientDataError

    with pytest.raises(InsufficientDataError):
        service.analyze_risk("TEST")
