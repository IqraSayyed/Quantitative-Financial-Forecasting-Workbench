"""
Unit tests for the unified ModelLayerService.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch", reason="requires PyTorch and the production TimesFM stack")
pytestmark = pytest.mark.live_model

from models.service import ModelLayerService, ModelLayerOutput


@pytest.fixture(scope="module")
def service():
    return ModelLayerService()


def test_model_layer_service_clean_asset(service):
    # 150 days of simulated returns and realistic prices
    daily_rets = np.random.normal(0.0008, 0.012, 150)
    prices = 150.0 * np.cumprod(1.0 + daily_rets)
    df = pd.DataFrame({
        "AAPL_daily_return": daily_rets,
        "AAPL_close": prices,
    })

    output = service.process_asset("AAPL", df, horizon=20, last_price=prices[-1])

    assert isinstance(output, ModelLayerOutput)
    assert output.asset == "AAPL"
    assert output.is_valid is True
    assert output.errors == []

    # 1. Forecast payload
    assert output.forecast is not None
    assert output.forecast.horizon_days == 20
    assert len(output.forecast.raw_daily_forecast) == 20
    assert len(output.forecast.shrunk_daily_forecast) == 20
    assert output.forecast.projected_prices is not None
    assert len(output.forecast.projected_prices) == 20
    assert np.all(np.isfinite(output.forecast.raw_daily_forecast))

    # 2. Regime payload
    assert output.regime is not None
    assert 0 <= output.regime.dominant_state < 4
    assert 0.0 <= output.regime.confidence <= 1.0
    assert len(output.regime.state_probabilities) == 4
    assert np.isclose(sum(output.regime.state_probabilities.values()), 1.0, atol=1e-5)

    # 3. Historical Risk payload
    assert output.historical_risk is not None
    assert output.historical_risk.realized_volatility_20d > 0.0
    assert output.historical_risk.historical_es_99 > output.historical_risk.historical_var_99
    assert output.historical_risk.basel_zone_99 in ["Green", "Yellow", "Red"]

    # 4. Forecast-Conditioned Risk payload (FHS)
    assert output.forecast_conditioned_risk is not None
    assert output.forecast_conditioned_risk.fhs_es_99 > output.forecast_conditioned_risk.fhs_var_99
    assert output.forecast_conditioned_risk.num_simulated_paths == 5000
    assert output.forecast_conditioned_risk.is_calibrated is False

    # 5. Provenance
    assert output.provenance["peft_lora_active"] is False
    assert output.provenance["moe_routing_active"] is False
    assert output.provenance["regime_model_version"] == "v2_leakage_free"

    # 6. Serialization
    d = output.to_dict()
    assert isinstance(d, dict)
    assert d["asset"] == "AAPL"


def test_model_layer_service_handles_frozen_tail(service):
    # Series with 140 genuine days followed by 10 trailing zeros
    clean_rets = np.random.normal(0.0005, 0.015, 140)
    corrupted_rets = np.concatenate([clean_rets, np.zeros(10)])
    df = pd.DataFrame({"MSFT_daily_return": corrupted_rets})

    output = service.process_asset("MSFT", df, horizon=20)
    assert output.is_valid is True
    assert output.data_summary["trimmed_tail"] is True
    assert output.data_summary["frozen_tail_count"] == 10
    assert any("frozen tail" in w for w in output.warnings)


def test_model_layer_service_rejects_all_zero_series(service):
    all_zeros = np.zeros(150)
    df = pd.DataFrame({"NVDA_daily_return": all_zeros})

    output = service.process_asset("NVDA", df, horizon=20)
    assert output.is_valid is False
    assert output.forecast is None
    assert any("flat zero returns" in e for e in output.errors)
