"""Unit tests for MarketDataService validation and provenance."""

import os

import pandas as pd
import pytest

from services.market_data_service import (
    AssetNotFoundError,
    InsufficientDataError,
    MarketDataService,
    DEFAULT_PARQUET_PATH,
)


def _frame(rows):
    return pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"])


def _series(ticker, start="2023-01-02", days=40, price=100.0):
    dates = pd.bdate_range(start, periods=days)
    return [
        (ticker, d.strftime("%Y-%m-%d"), price, price, price, price, price, 1000)
        for d in dates
    ]


@pytest.fixture
def parquet_path(tmp_path):
    path = tmp_path / "market_data.parquet"
    rows = _series("AAA") + _series("BBB", price=250.0)
    _frame(rows).to_parquet(path, index=False)
    return str(path)


def test_invalid_observations_are_dropped_not_imputed(parquet_path):
    df = pd.read_parquet(parquet_path)
    extra = _frame([
        ("AAA", "2023-03-01", 1.0, 1.0, 1.0, float("nan"), 1.0, 10),      # NaN close
        ("AAA", "2023-03-02", 1.0, 1.0, 1.0, -5.0, 1.0, 10),              # negative close
        ("AAA", "2023-03-03", 1.0, 1.0, 1.0, float("inf"), 1.0, 10),      # infinite close
        ("AAA", "2023-03-06", 1.0, 1.0, 1.0, 99.0, 1.0, 10),              # duplicate date
    ])
    pd.concat([df, extra], ignore_index=True).to_parquet(parquet_path, index=False)

    service = MarketDataService(parquet_path=parquet_path)
    loaded = service.get_historical_df("AAA")

    assert (loaded["close"] > 0).all()
    assert loaded["close"].apply(lambda v: v == v).all()  # no NaN
    assert loaded["date"].is_unique
    assert loaded["date"].is_monotonic_increasing
    # The duplicate row replaced the earlier observation deterministically.
    assert loaded[loaded["date"] == "2023-03-06"]["close"].iloc[0] == 99.0
    coverage = service.get_data_coverage()
    assert coverage.source == "local_parquet"
    assert coverage.observationCount == len(loaded) + len(service.get_historical_df("BBB"))


def test_missing_required_column_reports_no_data(tmp_path):
    path = tmp_path / "broken.parquet"
    pd.DataFrame({"ticker": ["AAA"], "date": ["2023-01-03"], "close": [10.0]}).to_parquet(path, index=False)

    service = MarketDataService(parquet_path=str(path))
    assert service.get_supported_assets() == []
    assert service.get_data_coverage().source == "unavailable"
    assert any("missing required columns" in w for w in service.get_data_coverage().warnings)


def test_unsupported_asset_raises(parquet_path):
    service = MarketDataService(parquet_path=parquet_path)
    with pytest.raises(AssetNotFoundError):
        service.get_historical_df("NOT_REAL")


def test_unknown_symbol_is_not_supported(parquet_path):
    service = MarketDataService(parquet_path=parquet_path)
    assert service.is_asset_supported("AAA") is True
    assert service.is_asset_supported("ZZZ") is False


def test_short_history_rejected_by_window_validation(tmp_path):
    path = tmp_path / "short.parquet"
    _frame(_series("AAA", days=10)).to_parquet(path, index=False)
    service = MarketDataService(parquet_path=str(path))

    with pytest.raises(InsufficientDataError):
        service.validate_window("AAA", lookback=120)


def test_frozen_tail_is_flagged_in_metadata(tmp_path):
    path = tmp_path / "frozen.parquet"
    rows = _series("AAA", days=40)
    frozen_date = pd.bdate_range("2023-01-02", periods=40)[-6:]
    for d in frozen_date:
        rows.append(("AAA", d.strftime("%Y-%m-%d"), 50, 50, 50, 50.0, 50.0, 0))
    _frame(rows).drop_duplicates(subset=["ticker", "date"], keep="last").to_parquet(path, index=False)

    service = MarketDataService(parquet_path=str(path))
    metadata = service.get_supported_assets()[0]
    assert metadata.dataQualityAudit.verificationStatus == "WARNING"


def test_staleness_and_coverage_are_explicit(parquet_path):
    service = MarketDataService(parquet_path=parquet_path, stale_after_days=7)
    coverage = service.get_data_coverage()

    assert coverage.datasetPath == parquet_path
    assert coverage.databaseConfigured is False
    assert coverage.databaseReachable is False
    assert coverage.assetCount == 2
    assert coverage.isStale is True
    assert any("not live market prices" in w for w in coverage.warnings)


def test_bundled_dataset_is_valid_and_loads():
    assert os.path.exists(DEFAULT_PARQUET_PATH)
    service = MarketDataService()
    assets = service.get_supported_assets()

    assert len(assets) >= 15
    assert service.is_asset_supported("SPY")
    symbols = {a.symbol for a in assets}
    assert {"SPY", "AAPL", "BTC-USD"} <= symbols
    for asset in assets:
        assert asset.observationCount >= 30
        assert asset.historicalStart < asset.historicalEnd
