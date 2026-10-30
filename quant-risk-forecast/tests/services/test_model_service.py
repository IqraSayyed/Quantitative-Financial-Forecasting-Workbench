"""Unit tests for the forecasting boundary in ModelService."""

import numpy as np
import pytest

from services.model_service import (
    HistoricalMeanBaseline,
    ModelService,
    TestDoubleForecastModel,
    TimesFMForecastAdapter,
    ZeroReturnBaseline,
    _as_forecast_vector,
)


class FakeModelManager:
    """Stands in for models.model_manager.ModelManager's real interface."""

    def __init__(self, output):
        self.output = output
        self.calls = []

    def forecast(
        self,
        context,
        horizon=20,
        adapter_name=None,
        use_adapter=False,
        shrinkage=None,
    ):
        """Mirrors models.model_manager.ModelManager.forecast."""
        self.calls.append({
            "shape": np.asarray(context).shape,
            "horizon": horizon,
            "adapter_name": adapter_name,
            "use_adapter": use_adapter,
        })
        return self.output


def test_baselines_are_finite_and_horizon_exact():
    context = np.array([0.01, -0.02, 0.005, 0.0])
    for model in (ZeroReturnBaseline(), HistoricalMeanBaseline(), TestDoubleForecastModel()):
        out = model.predict(context, 7)
        assert out.shape == (7,)
        assert np.all(np.isfinite(out))


def test_adapter_uses_base_model_without_adapters():
    manager = FakeModelManager(np.linspace(0.001, 0.002, 5))
    adapter = TimesFMForecastAdapter(manager)

    out = adapter.predict(np.zeros(120), 5)

    assert out.shape == (5,)
    assert manager.calls[0]["horizon"] == 5  # horizon forwarded
    # Production inference path never enables a LoRA expert adapter.
    assert manager.calls[0]["adapter_name"] is None
    assert manager.calls[0]["use_adapter"] is False


def test_boundary_rejects_wrong_length_and_non_finite():
    with pytest.raises(RuntimeError, match="expected 10"):
        _as_forecast_vector(np.zeros(3), 10, "m")

    with pytest.raises(RuntimeError, match="non-finite"):
        _as_forecast_vector(np.array([0.1, np.nan]), 2, "m")


def test_registered_models_match_reported_availability():
    service = ModelService()
    available = service.get_available_model_ids()

    assert "zero-baseline" in available
    assert "hist-mean-baseline" in available
    assert "timesfm-shrunk-0.2" in available
    for model_id in available:
        assert service.is_model_available(model_id)
        # Every registered model satisfies the typed boundary.
        assert hasattr(service._active_models[model_id], "predict")

    # Availability is reported truthfully: neural ids appear only when loaded.
    if not service.is_timesfm_loaded:
        assert "timesfm-base" not in available
    # No MoE routing / per-regime expert models are registered.
    assert not any("lora" in model_id or "regime-routed" in model_id for model_id in available)


def test_capabilities_only_mark_timesfm_available_when_loaded():
    service = ModelService()
    capabilities = service.get_capabilities()
    statuses = {m.id: m.status for m in capabilities}

    expected = "available" if service.is_timesfm_loaded else "not_available"
    assert statuses["timesfm-base"] == expected
    assert statuses["zero-baseline"] == "available"
    assert statuses["timesfm-shrunk-0.2"] == "available"

    # No MoE expert or routing models are advertised.
    ids = [m.id for m in capabilities]
    assert not any("lora" in model_id or "regime-routed" in model_id for model_id in ids)
    assert {m.methodKind for m in capabilities} == {"neural", "baseline", "shrinkage"}


def test_neural_requests_fail_explicitly_when_loading_is_disabled():
    service = ModelService()
    if service.is_timesfm_loaded or service.model_loading_enabled:
        pytest.skip("neural loading is enabled in this environment")

    from services.model_service import ModelNotReadyError

    with pytest.raises(ModelNotReadyError, match="TimesFM"):
        service._resolve_model("timesfm-base", allow_simulated=False)


def test_simulation_requires_explicit_opt_in():
    service = ModelService()
    instance, simulated = service._resolve_model("test-double", allow_simulated=True)
    assert simulated is True
    assert instance.id == "test-double"

    from services.model_service import ModelNotReadyError

    with pytest.raises(ModelNotReadyError):
        service._resolve_model("unknown-model", allow_simulated=False)
