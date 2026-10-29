"""
Unit tests for ModelManager and base TimesFM inference.
"""

import numpy as np
import pytest

pytest.importorskip("torch", reason="requires PyTorch and the production TimesFM stack")
pytestmark = pytest.mark.live_model

import torch
from models.model_manager import ModelManager
from models import config


@pytest.fixture(scope="module")
def base_manager():
    """Shared base TimesFM model manager on CPU."""
    mgr = ModelManager(device="cpu", load_adapters=False)
    # Trigger initialization
    mgr._init_tfm()
    return mgr


def test_base_model_initialization(base_manager):
    assert base_manager.tfm is not None
    assert base_manager.load_adapters is False
    # Verify no adapters are forced
    assert len(base_manager.get_loaded_adapters()) == 0


def test_valid_forecast_execution(base_manager):
    context = np.random.normal(0.0005, 0.015, 120).astype(np.float32)
    forecast = base_manager.forecast(context, horizon=20)
    assert isinstance(forecast, np.ndarray)
    assert forecast.shape == (20,)
    assert np.all(np.isfinite(forecast))


def test_forecast_with_shrinkage(base_manager):
    context = np.random.normal(0.0005, 0.015, 120).astype(np.float32)
    raw_pred = base_manager.forecast(context, horizon=20, shrinkage=None)
    shrunk_pred = base_manager.forecast(context, horizon=20, shrinkage=0.1)
    np.testing.assert_allclose(shrunk_pred, raw_pred * 0.1, rtol=1e-5)


def test_context_validation_rejects_none(base_manager):
    with pytest.raises(ValueError, match="Context cannot be None"):
        base_manager.forecast(None)


def test_context_validation_rejects_empty(base_manager):
    with pytest.raises(ValueError, match="Context is empty"):
        base_manager.forecast([])


def test_context_validation_rejects_nans(base_manager):
    bad_ctx = np.random.normal(0, 1, 120)
    bad_ctx[10] = np.nan
    with pytest.raises(ValueError, match="non-finite values"):
        base_manager.forecast(bad_ctx)


def test_context_validation_rejects_short_length(base_manager):
    short_ctx = np.random.normal(0, 1, 10)
    with pytest.raises(ValueError, match="below minimum required length"):
        base_manager.forecast(short_ctx)


def test_horizon_validation(base_manager):
    ctx = np.random.normal(0, 1, 120)
    with pytest.raises(ValueError, match="Horizon must be a positive integer"):
        base_manager.forecast(ctx, horizon=0)

    with pytest.raises(ValueError, match="exceeds maximum supported horizon"):
        base_manager.forecast(ctx, horizon=200)


def test_compounded_return_calculation():
    rets = np.array([0.01, 0.02, -0.01])
    # prod(1.01 * 1.02 * 0.99) - 1 = 1.019898 - 1 = 0.019898
    expected = (1.01 * 1.02 * 0.99) - 1.0
    calc = ModelManager.compounded_return(rets)
    assert np.isclose(calc, expected, atol=1e-6)


def test_returns_to_price_path():
    last_price = 100.0
    rets = np.array([0.05, -0.02, 0.01])
    prices = ModelManager.returns_to_price_path(last_price, rets)
    assert len(prices) == 3
    assert np.isclose(prices[0], 105.0)
    assert np.isclose(prices[1], 105.0 * 0.98)
    assert np.isclose(prices[2], 105.0 * 0.98 * 1.01)

    with pytest.raises(ValueError, match="strictly positive"):
        ModelManager.returns_to_price_path(-10.0, rets)
