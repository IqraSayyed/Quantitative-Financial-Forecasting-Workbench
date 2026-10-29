"""
Unit tests for MarketDataValidator.
"""

import numpy as np
import pandas as pd
import pytest
from feature_engineering.data_validator import MarketDataValidator


def test_validator_clean_series():
    validator = MarketDataValidator(min_context_length=120)
    rets = np.random.normal(0.0005, 0.015, 130)
    result = validator.validate_returns(rets, ticker="TEST")
    assert result.is_valid
    assert result.valid_observations == 130
    assert result.frozen_tail_count == 0
    assert not result.trimmed_tail
    assert len(result.errors) == 0


def test_validator_detects_nans_and_infs():
    validator = MarketDataValidator()
    rets = np.random.normal(0.0005, 0.015, 130)
    rets[10] = np.nan
    result = validator.validate_returns(rets, ticker="TEST_NAN")
    assert not result.is_valid
    assert any("non-finite" in e for e in result.errors)

    rets[10] = np.inf
    result_inf = validator.validate_returns(rets, ticker="TEST_INF")
    assert not result_inf.is_valid
    assert any("non-finite" in e for e in result_inf.errors)


def test_validator_detects_and_trims_frozen_tail():
    validator = MarketDataValidator(min_context_length=120, max_flat_streak=3, auto_trim_frozen_tail=True)
    clean_part = np.random.normal(0.0005, 0.015, 140)
    # Add 10 trailing zero returns
    corrupted = np.concatenate([clean_part, np.zeros(10)])
    result = validator.validate_returns(corrupted, ticker="AAPL_FREEZE")
    assert result.is_valid
    assert result.frozen_tail_count == 10
    assert result.trimmed_tail
    assert result.valid_observations == 140
    assert len(result.clean_series) == 140


def test_validator_rejects_insufficient_history():
    validator = MarketDataValidator(min_context_length=120)
    short_series = np.random.normal(0.0005, 0.015, 50)
    result = validator.validate_returns(short_series, ticker="SHORT")
    assert not result.is_valid
    assert any("less than required minimum context length" in e for e in result.errors)


def test_validator_rejects_all_zero_series():
    validator = MarketDataValidator(min_context_length=120, auto_trim_frozen_tail=True)
    all_zeros = np.zeros(150)
    result = validator.validate_returns(all_zeros, ticker="NVDA_FLAT")
    assert not result.is_valid
    assert any("consists entirely of flat zero returns" in e for e in result.errors)


def test_validator_price_checks():
    validator = MarketDataValidator(min_context_length=120)
    # Negative price
    bad_prices = np.full(130, 100.0)
    bad_prices[5] = -10.0
    result = validator.validate_prices(bad_prices, ticker="NEG_PRICE")
    assert not result.is_valid
    assert any("non-positive prices" in e for e in result.errors)
