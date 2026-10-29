def test_capabilities_returns_verified_assets(client):
    response = client.get("/api/forecast/capabilities")
    assert response.status_code == 200
    data = response.json()

    assert "models" in data
    assert "supportedAssets" in data
    assert data["defaultAsset"] == "SPY"
    assert data["maxHorizonDays"] >= 30
    assert data["environment"] == "live"

    # Verify key supported assets exist
    symbols = [a["symbol"] for a in data["supportedAssets"]]
    assert "SPY" in symbols
    assert "AAPL" in symbols
    assert "MSFT" in symbols
    assert "NVDA" in symbols

    # Check asset metadata fields
    spy_meta = next(a for a in data["supportedAssets"] if a["symbol"] == "SPY")
    assert spy_meta["assetClass"] == "Equities"
    assert spy_meta["currency"] == "USD"
    assert spy_meta["observationCount"] > 500
    assert spy_meta["lastClose"] > 0
    assert "dataQualityAudit" in spy_meta

    # Provenance and freshness must be explicit, not implied.
    coverage = data["dataCoverage"]
    assert coverage["source"] in ["postgres", "local_parquet"]
    assert coverage["asOf"] >= spy_meta["historicalEnd"]
    assert coverage["assetCount"] == len(data["supportedAssets"])
    assert isinstance(coverage["isStale"], bool)
    assert isinstance(coverage["databaseReachable"], bool)


def test_capabilities_models_list(client):
    response = client.get("/api/forecast/capabilities")
    data = response.json()
    model_ids = [m["id"] for m in data["models"]]

    assert "timesfm-base" in model_ids
    assert "zero-baseline" in model_ids
    assert "hist-mean-baseline" in model_ids
    assert "timesfm-shrunk-0.2" in model_ids
