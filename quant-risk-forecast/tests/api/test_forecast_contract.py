"""Forecast contract: labels, explicit simulation, and horizon handling."""

BASE = {
    "asset": "AAPL",
    "historicalStart": "2023-01-01",
    "historicalEnd": "2024-03-28",
    "horizonDays": 20,
    "modelId": "zero-baseline",
}


def test_forecast_returns_labelled_method_metadata(client):
    response = client.post("/api/forecast", json=BASE)
    assert response.status_code == 200
    data = response.json()["data"]

    assert data["methodKind"] == "baseline"
    assert data["isSimulated"] is False
    assert data["modelId"] == "zero-baseline"
    assert data["warnings"] in (None, [])
    assert len(data["forecastPoints"]) == BASE["horizonDays"]
    assert data["asset"] == "AAPL"


def test_live_mode_does_not_fall_back_to_a_test_double(client):
    payload = {**BASE, "modelId": "timesfm-base"}
    response = client.post("/api/forecast", json=payload)

    # No TimesFM weights in the test environment: the API must say so rather
    # than return simulated values.
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_available"


def test_simulation_requires_explicit_opt_in(client):
    payload = {**BASE, "modelId": "timesfm-base", "allowSimulatedFallback": True}
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 200

    data = response.json()["data"]
    assert data["isSimulated"] is True
    assert data["methodKind"] == "simulated"
    assert data["warnings"] and "SIMULATED" in data["warnings"][0]


def test_unknown_model_is_reported_not_simulated(client):
    payload = {**BASE, "modelId": "timesfm-regime-routed"}
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 503
    assert "not registered" in response.json()["error"]["message"]


def test_horizon_above_maximum_is_rejected(client):
    payload = {**BASE, "horizonDays": 91}
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_confidence_intervals_can_be_disabled(client):
    payload = {**BASE, "includeConfidenceIntervals": False}
    data = client.post("/api/forecast", json=payload).json()["data"]
    assert all(point["lower95"] is None for point in data["forecastPoints"])


def test_ground_truth_optional_indicator(client):
    payload = {
        **BASE,
        "historicalEnd": "2023-06-01",
        "includeBacktestGroundTruth": True,
    }
    data = client.post("/api/forecast", json=payload).json()["data"]
    assert data["actualPoints"] is not None
    assert len(data["actualPoints"]) > 0
