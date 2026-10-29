def test_compare_models_multiple_baselines(client):
    payload = {
        "asset": "SPY",
        "historicalStart": "2023-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 30,
        "modelIds": ["zero-baseline", "hist-mean-baseline", "timesfm-shrunk-0.2"],
    }
    response = client.post("/api/forecast/compare", json=payload)
    assert response.status_code == 200
    res = response.json()

    assert res["success"] is True
    data = res["data"]
    assert data["asset"] == "SPY"
    assert data["horizonDays"] == 30
    assert len(data["models"]) == 3

    for m in data["models"]:
        assert m["status"] in ["completed", "simulated"]
        assert len(m["forecastPoints"]) == 30
        assert m["endpointValue"] is not None
        assert m["color"].startswith("#")


def test_compare_unknown_asset_returns_404(client):
    payload = {
        "asset": "NON_EXISTENT_ASSET",
        "historicalStart": "2023-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 30,
        "modelIds": ["zero-baseline"],
    }
    response = client.post("/api/forecast/compare", json=payload)
    assert response.status_code == 404
