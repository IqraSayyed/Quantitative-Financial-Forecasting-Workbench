"""Portfolio service tests.

Every expected value is recomputed independently from the same raw dataset
(``data/market_data.parquet``) with plain pandas/numpy, so the assertions verify
the service's arithmetic rather than restating it.
"""

import math
import os

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine

from config.settings import PROJECT_ROOT
from schemas.portfolio import HoldingInput, PortfolioCreateRequest, PortfolioUpdateRequest
from services.market_data_service import AssetNotFoundError
from services.portfolio_service import (
    PortfolioConflictError,
    PortfolioNotFoundError,
    PortfolioValidationError,
    portfolio_service,
)

PARQUET_PATH = os.path.join(PROJECT_ROOT, "data", "market_data.parquet")


@pytest.fixture()
def svc(tmp_path):
    """Portfolio service on a throwaway SQLite database.

    The previous engine is restored afterwards so a later test (for example the
    API suite, which shares the module-level singleton) is unaffected.
    """
    previous_engine = portfolio_service._engine
    previous_ready = portfolio_service._schema_ready
    engine = create_engine(f"sqlite:///{(tmp_path / 'portfolios.db').as_posix()}", future=True)
    portfolio_service.reset_for_testing(engine)
    try:
        yield portfolio_service
    finally:
        portfolio_service._engine = previous_engine
        portfolio_service._schema_ready = previous_ready


def reference_series(symbol: str) -> pd.Series:
    """Independent adjusted-close series read straight from the local dataset."""
    frame = pd.read_parquet(PARQUET_PATH)
    subset = frame[frame["ticker"] == symbol].sort_values("date")
    return pd.Series(subset["adj_close"].to_numpy(), index=subset["date"].to_numpy())


def reference_prices(*symbols: str) -> pd.DataFrame:
    return pd.concat(
        {symbol: reference_series(symbol) for symbol in symbols}, axis=1, join="inner"
    ).dropna(how="any")


def _create(svc, holdings, capital=10_000.0, mode="weight", inception="2023-01-03", name="Test PF"):
    return svc.create_portfolio(
        PortfolioCreateRequest(
            name=name,
            initialCapital=capital,
            allocationMode=mode,
            inceptionDate=inception,
            holdings=holdings,
        )
    )


# ---------------------------------------------------------------------------
# Sizing and valuation
# ---------------------------------------------------------------------------

def test_weight_portfolio_matches_independent_calculation(svc):
    summary = _create(
        svc,
        [HoldingInput(symbol="SPY", weight=0.5), HoldingInput(symbol="QQQ", weight=0.5)],
        capital=10_000.0,
    )

    analytics = svc.analyze(summary.id)

    prices = reference_prices("SPY", "QQQ")
    window = prices.loc[prices.index >= "2023-01-03"]
    qty_spy = 10_000.0 * 0.5 / window.iloc[0]["SPY"]
    qty_qqq = 10_000.0 * 0.5 / window.iloc[0]["QQQ"]
    value = qty_spy * window["SPY"] + qty_qqq * window["QQQ"]

    assert analytics.performance.inceptionDate == window.index[0]
    assert analytics.performance.valuationDate == window.index[-1]
    # Values are reported to 2 dp and quantities to 6 dp.
    assert analytics.performance.totalValue == pytest.approx(float(value.iloc[-1]), abs=0.02)
    assert analytics.performance.initialCapital == pytest.approx(10_000.0)
    assert analytics.performance.cashBalance == pytest.approx(0.0)

    by_symbol = {holding.symbol: holding for holding in analytics.holdings}
    assert by_symbol["SPY"].quantity == pytest.approx(qty_spy, abs=1e-5)
    assert by_symbol["QQQ"].quantity == pytest.approx(qty_qqq, abs=1e-5)
    assert sum(holding.weight for holding in analytics.holdings) == pytest.approx(1.0, abs=1e-6)

    # Holding market values must sum to the reported total value.
    assert sum(holding.marketValue for holding in analytics.holdings) == pytest.approx(
        analytics.performance.totalValue, abs=0.02
    )


def test_performance_statistics_match_independent_calculation(svc):
    summary = _create(
        svc,
        [HoldingInput(symbol="SPY", weight=0.6), HoldingInput(symbol="NVDA", weight=0.4)],
        capital=50_000.0,
    )
    analytics = svc.analyze(summary.id)

    prices = reference_prices("SPY", "NVDA")
    window = prices.loc[prices.index >= "2023-01-03"]
    value = (
        50_000.0 * 0.6 / window.iloc[0]["SPY"] * window["SPY"]
        + 50_000.0 * 0.4 / window.iloc[0]["NVDA"] * window["NVDA"]
    )
    returns = value.pct_change().dropna()

    expected_vol = float(np.std(returns.to_numpy(), ddof=1) * math.sqrt(252) * 100.0)
    expected_dd = float(((value / value.cummax() - 1.0) * 100.0).min())
    expected_total_return = (float(value.iloc[-1]) / 50_000.0 - 1.0) * 100.0

    # Percentage fields are rounded to 4 dp; the value series to 2 dp, so the
    # recomputation from published points can drift by a few 1e-4.
    assert analytics.performance.annualizedVolatilityPct == pytest.approx(expected_vol, abs=1e-3)
    assert analytics.performance.maxDrawdownPct == pytest.approx(expected_dd, abs=1e-3)
    assert analytics.performance.totalReturnPct == pytest.approx(expected_total_return, abs=1e-3)
    assert analytics.performance.bestDayPct == pytest.approx(float(returns.max()) * 100.0, abs=1e-3)
    assert analytics.performance.worstDayPct == pytest.approx(float(returns.min()) * 100.0, abs=1e-3)
    assert analytics.performance.observationCount == len(value)


def test_unallocated_capital_is_reported_as_cash_and_starts_at_face_value(svc):
    summary = _create(
        svc,
        [HoldingInput(symbol="SPY", weight=0.5), HoldingInput(symbol="QQQ", weight=0.3)],
        capital=10_000.0,
    )
    analytics = svc.analyze(summary.id)

    assert analytics.performance.cashBalance == pytest.approx(2_000.0)
    # The portfolio starts exactly at the configured capital: holdings are priced
    # at the inception observation and the remainder is cash.
    assert analytics.series[0].value == pytest.approx(10_000.0, abs=0.01)
    assert analytics.series[0].cumulativeReturnPct == pytest.approx(0.0)
    assert any("unallocated cash" in warning for warning in analytics.warnings)


def test_quantity_portfolio_values_explicit_share_counts(svc):
    prices = reference_prices("SPY", "QQQ")
    window = prices.loc[prices.index >= "2024-01-02"]
    inception = window.index[0]
    cost = 10 * window.iloc[0]["SPY"] + 5 * window.iloc[0]["QQQ"]
    capital = float(cost) + 1_000.0

    summary = _create(
        svc,
        [HoldingInput(symbol="SPY", quantity=10), HoldingInput(symbol="QQQ", quantity=5)],
        capital=capital,
        mode="quantity",
        inception=inception,
    )
    analytics = svc.analyze(summary.id)

    expected_total = 10 * float(window.iloc[-1]["SPY"]) + 5 * float(window.iloc[-1]["QQQ"]) + 1_000.0
    assert analytics.performance.totalValue == pytest.approx(expected_total, abs=0.02)
    assert analytics.performance.cashBalance == pytest.approx(1_000.0, rel=1e-6)
    assert {h.symbol: h.quantity for h in analytics.holdings} == {"QQQ": 5.0, "SPY": 10.0}


def test_quantity_portfolio_rejects_capital_below_inception_cost(svc):
    prices = reference_prices("SPY")
    window = prices.loc[prices.index >= "2024-01-02"]
    cost = 1_000 * float(window.iloc[0]["SPY"])

    summary = _create(
        svc,
        [HoldingInput(symbol="SPY", quantity=1_000)],
        capital=cost * 0.5,
        mode="quantity",
        inception=str(window.index[0]),
    )
    with pytest.raises(PortfolioValidationError):
        svc.analyze(summary.id)


def test_adjusted_closes_are_used_for_valuation(svc):
    """Value must track the split-adjusted series, not the raw share price."""
    summary = _create(svc, [HoldingInput(symbol="AAPL", weight=1.0)], capital=20_000.0)
    analytics = svc.analyze(summary.id)

    adjusted = reference_series("AAPL")
    raw = pd.read_parquet(PARQUET_PATH)
    raw = raw[raw["ticker"] == "AAPL"].sort_values("date")
    raw_series = pd.Series(raw["close"].to_numpy(), index=raw["date"].to_numpy())

    holding = analytics.holdings[0]
    window = adjusted.loc[adjusted.index >= "2023-01-03"]
    assert holding.valuationPrice == pytest.approx(float(window.iloc[-1]), abs=1e-4)
    assert holding.price == pytest.approx(float(raw_series.loc[window.index[-1]]), abs=1e-3)
    assert any("total-return basis" in warning for warning in analytics.warnings)


# ---------------------------------------------------------------------------
# Risk (Risk Engine integration)
# ---------------------------------------------------------------------------

def test_portfolio_risk_matches_independent_historical_var_and_es(svc):
    summary = _create(
        svc,
        [
            HoldingInput(symbol="SPY", weight=0.4),
            HoldingInput(symbol="QQQ", weight=0.3),
            HoldingInput(symbol="MSFT", weight=0.3),
        ],
        capital=100_000.0,
    )
    analytics = svc.analyze(summary.id)
    risk = svc.analyze_risk(summary.id)

    value = pd.Series(
        [point.value for point in analytics.series],
        index=[point.date for point in analytics.series],
    )
    returns = value.pct_change().dropna()
    losses = -returns.to_numpy()

    expected_var95 = float(np.quantile(losses, 0.95)) * 100.0
    tail = losses[losses >= float(np.quantile(losses, 0.95))]
    expected_es95 = float(tail.mean()) * 100.0

    assert risk.var95 == pytest.approx(-expected_var95, rel=1e-4)
    assert risk.cvar95 == pytest.approx(-expected_es95, rel=1e-4)

    # Sign and ordering conventions.
    assert risk.var95 < 0
    assert risk.var99 <= risk.var95
    assert risk.cvar95 <= risk.var95
    assert risk.cvar99 <= risk.var99
    assert risk.maxDrawdownPct == pytest.approx(analytics.performance.maxDrawdownPct, rel=1e-9)
    assert risk.realizedVol252d > 0
    assert risk.distribution is not None
    assert risk.distribution.positiveDays + risk.distribution.negativeDays + risk.distribution.zeroDays == (
        risk.observationCount
    )

    # Every method must report its status truthfully.
    statuses = {method["id"]: method["status"] for method in risk.methods}
    assert statuses["historical_var"] == "computed"
    assert statuses["var_backtest"] in {"computed", "unavailable"}
    assert risk.diversification is not None
    assert risk.diversification.largestWeight is not None
    if risk.diversification.diversificationBenefitVar95 is not None:
        assert risk.diversification.diversificationBenefitVar95 >= -1e-9


def test_parametric_var_is_consistent_with_the_return_moments(svc):
    summary = _create(svc, [HoldingInput(symbol="SPY", weight=1.0)], capital=10_000.0)
    risk = svc.analyze_risk(summary.id)

    from scipy import stats

    # Rebuild the value series and its returns independently.
    analytics = svc.analyze(summary.id)
    value = pd.Series(
        [point.value for point in analytics.series],
        index=[point.date for point in analytics.series],
    )
    returns = value.pct_change().dropna().to_numpy()
    z = stats.norm.ppf(0.95)
    expected_var95 = -((-float(np.mean(returns))) + float(np.std(returns, ddof=1)) * z) * 100.0

    assert risk.parametricNormal["var95"] == pytest.approx(expected_var95, rel=1e-4)


# ---------------------------------------------------------------------------
# Validation and persistence
# ---------------------------------------------------------------------------

def test_create_rejects_unsupported_asset(svc):
    with pytest.raises(AssetNotFoundError):
        _create(svc, [HoldingInput(symbol="NOT_A_TICKER", weight=1.0)])


def test_schema_rejects_duplicate_and_oversized_allocations():
    with pytest.raises(ValidationError):
        PortfolioCreateRequest(
            name="Dup",
            initialCapital=1_000.0,
            holdings=[
                HoldingInput(symbol="SPY", weight=0.5),
                HoldingInput(symbol="SPY", weight=0.5),
            ],
        )
    with pytest.raises(ValidationError):
        PortfolioCreateRequest(
            name="Over",
            initialCapital=1_000.0,
            holdings=[
                HoldingInput(symbol="SPY", weight=0.7),
                HoldingInput(symbol="QQQ", weight=0.7),
            ],
        )
    with pytest.raises(ValidationError):
        HoldingInput(symbol="SPY", quantity=-5)


def test_update_rejects_invalid_weights_for_existing_weight_portfolio(svc):
    summary = _create(svc, [HoldingInput(symbol="SPY", weight=1.0)])
    with pytest.raises(PortfolioValidationError):
        svc.update_portfolio(
            summary.id,
            PortfolioUpdateRequest(
                holdings=[
                    HoldingInput(symbol="SPY", weight=0.9),
                    HoldingInput(symbol="QQQ", weight=0.9),
                ]
            ),
        )


def test_portfolio_lifecycle_is_persisted_and_reflected_in_analytics(svc):
    created = _create(svc, [HoldingInput(symbol="SPY", weight=1.0)], name="Lifecycle")
    assert created.id > 0

    listed = svc.list_portfolios()
    assert any(item.id == created.id and item.name == "Lifecycle" for item in listed.portfolios)

    renamed = svc.update_portfolio(created.id, PortfolioUpdateRequest(name="Lifecycle Renamed"))
    assert renamed.name == "Lifecycle Renamed"

    # Holdings changes must be visible in the next valuation.
    before = svc.analyze(created.id)
    assert [holding.symbol for holding in before.holdings] == ["SPY"]

    svc.update_portfolio(
        created.id,
        PortfolioUpdateRequest(
            allocationMode="weight",
            holdings=[
                HoldingInput(symbol="SPY", weight=0.5),
                HoldingInput(symbol="QQQ", weight=0.5),
            ],
        ),
    )
    after = svc.analyze(created.id)
    assert [holding.symbol for holding in after.holdings] == ["QQQ", "SPY"]

    svc.delete_portfolio(created.id)
    with pytest.raises(PortfolioNotFoundError):
        svc.get_summary(created.id)


def test_duplicate_names_are_rejected(svc):
    _create(svc, [HoldingInput(symbol="SPY", weight=1.0)], name="Unique")
    with pytest.raises(PortfolioConflictError):
        _create(svc, [HoldingInput(symbol="QQQ", weight=1.0)], name="Unique")


def test_default_portfolio_is_seeded_once_with_supported_assets(svc):
    first = svc.seed_default_portfolio()
    second = svc.seed_default_portfolio()
    assert first == second

    analytics = svc.analyze(first)
    symbols = {holding.symbol for holding in analytics.holdings}
    assert {"SPY", "QQQ", "NVDA", "MSFT", "AAPL"} <= symbols
    # The local dataset has no GLD: the substitution must be disclosed, not hidden.
    assert "GLD" in analytics.portfolio.description
    assert sum(holding.weight for holding in analytics.holdings) == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(PortfolioValidationError):
        svc.delete_portfolio(first)


def test_unknown_portfolio_raises(svc):
    with pytest.raises(PortfolioNotFoundError):
        svc.analyze(999_999)
