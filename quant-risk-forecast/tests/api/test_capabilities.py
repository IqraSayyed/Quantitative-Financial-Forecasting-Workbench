def test_capabilities_returns_verified_assets(client):
    response = client.get("/api/forecast/capabilities")
    assert response.status_code == 200
    data = response.json()

    assert "models" in data
    assert "supportedAssets" in data
    assert data["maxHorizonDays"] >= 30
    assert data["environment"] == "live"

    # The default asset must be a genuinely supported symbol, never an invented one.
    symbols = [a["symbol"] for a in data["supportedAssets"]]
    assert symbols, "the verified asset universe must not be empty"
    assert data["defaultAsset"] in symbols

    # Check asset metadata fields on whichever asset is first in the universe.
    first = data["supportedAssets"][0]
    assert first["assetClass"] in ["Equities", "Index", "Crypto", "Commodity", "Unknown"]
    assert first["currency"] == "USD"
    assert first["observationCount"] > 500
    assert first["lastClose"] > 0
    assert "dataQualityAudit" in first
    assert first["historicalStart"] <= first["historicalEnd"]

    # Provenance and freshness must be explicit, not implied.
    coverage = data["dataCoverage"]
    assert coverage["source"] in ["postgres", "local_parquet"]
    assert coverage["asOf"] >= first["historicalEnd"]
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

    # Obsolete MoE routing / per-regime LoRA expert entries are gone.
    assert not any("lora" in m or "regime-routed" in m for m in model_ids)
    for model in data["models"]:
        assert model["category"] in ["Foundation", "Baseline", "Shrinkage"]
        assert model["methodKind"] in ["neural", "baseline", "shrinkage"]
        assert "loraRank" not in model


def test_assets_endpoint_is_the_authoritative_universe(client):
    assets_response = client.get("/api/assets")
    assert assets_response.status_code == 200
    assets_payload = assets_response.json()
    symbols = [a["symbol"] for a in assets_payload["assets"]]

    assert assets_payload["count"] == len(symbols)
    assert assets_payload["defaultAsset"] in symbols
    assert len(symbols) == len(set(symbols)), "asset symbols must be unique"

    capabilities = client.get("/api/forecast/capabilities").json()
    assert [a["symbol"] for a in capabilities["supportedAssets"]] == symbols
    assert capabilities["defaultAsset"] == assets_payload["defaultAsset"]


def test_assets_endpoint_rejects_nothing_but_reports_coverage(client):
    payload = client.get("/api/assets").json()
    coverage = payload["dataCoverage"]
    assert coverage["source"] in ["postgres", "local_parquet"]
    assert coverage["assetCount"] == payload["count"]
    assert coverage["observationCount"] > 0
