def test_forecast_baseline_success(client):
    payload = {
        "asset": "SPY",
        "historicalStart": "2023-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 20,
        "modelId": "zero-baseline",
        "includeConfidenceIntervals": True,
        "includeBacktestGroundTruth": False,
    }
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 200
    res = response.json()

    assert res["success"] is True
    data = res["data"]
    assert data["asset"] == "SPY"
    assert data["modelId"] == "zero-baseline"
    assert len(data["forecastPoints"]) == 20
    assert data["lastObservedValue"] > 0
    assert data["forecastEndpoint"] > 0
    assert len(data["historicalPoints"]) > 0

    # Verify confidence intervals
    pt0 = data["forecastPoints"][0]
    assert "lower80" in pt0 and pt0["lower80"] is not None
    assert "upper80" in pt0 and pt0["upper80"] is not None
    assert pt0["lower80"] <= pt0["mean"] <= pt0["upper80"]


def test_forecast_shrunk_model(client):
    payload = {
        "asset": "AAPL",
        "historicalStart": "2023-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 14,
        "modelId": "timesfm-shrunk-0.2",
    }
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert len(res["data"]["forecastPoints"]) == 14


def test_forecast_with_ground_truth_past_period(client):
    payload = {
        "asset": "AAPL",
        "historicalStart": "2022-01-01",
        "historicalEnd": "2023-06-01",
        "horizonDays": 10,
        "modelId": "zero-baseline",
        "includeBacktestGroundTruth": True,
    }
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert res["data"]["actualPoints"] is not None
    assert len(res["data"]["actualPoints"]) > 0


def test_forecast_unsupported_asset_returns_404(client):
    payload = {
        "asset": "UNKNOWN_TICKER_XYZ",
        "historicalStart": "2023-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 20,
        "modelId": "zero-baseline",
    }
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 404


def test_forecast_invalid_horizon_returns_422(client):
    payload = {
        "asset": "SPY",
        "historicalStart": "2023-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 0,  # Invalid: ge=1
        "modelId": "zero-baseline",
    }
    response = client.post("/api/forecast", json=payload)
    assert response.status_code == 422
