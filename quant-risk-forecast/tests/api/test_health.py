def test_health_endpoint_structure(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] in ["ok", "degraded"]
    assert "version" in data
    assert "backend" in data
    assert isinstance(data["databaseConnected"], bool)
    assert data["databaseMode"] in ["postgres", "in_memory_fallback"]
    # Connectivity may only be claimed when PostgreSQL is actually in use.
    if data["databaseMode"] == "in_memory_fallback":
        assert data["databaseConnected"] is False
    assert isinstance(data["timesfmModelLoaded"], bool)
    assert isinstance(data["modelLoadingEnabled"], bool)
    assert isinstance(data["availableModels"], list)
    assert data["dataSource"] in ["postgres", "local_parquet", "unavailable"]

    # Per-service readiness is explicit and uses known names only.
    services = {s["name"]: s for s in data["services"]}
    assert set(services) == {"market_data", "forecasting", "regimes", "risk", "assistant"}
    for service in services.values():
        assert service["status"] in ["ready", "degraded", "unavailable"]
        assert isinstance(service["detail"], str) and service["detail"]
    assert services["market_data"]["status"] == "ready"
    assert services["risk"]["status"] == "ready"

    assert "serverTime" in data
    assert data["serverTime"].endswith("Z") or "+00:00" in data["serverTime"]


def test_health_reports_truthful_model_status(client):
    response = client.get("/api/health")
    data = response.json()

    # A model id may only be advertised as available when it is registered.
    for model_id in data["availableModels"]:
        assert model_id in {
            "timesfm-base",
            "zero-baseline",
            "hist-mean-baseline",
            "timesfm-shrunk-0.2",
        }
    if not data["timesfmModelLoaded"]:
        assert "timesfm-base" not in data["availableModels"]


def test_readiness_endpoint_reports_each_service(client):
    response = client.get("/api/readiness")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] in ["ready", "degraded"]
    services = {s["name"]: s for s in data["services"]}
    assert "market_data" in services and "regimes" in services
    if data["status"] == "ready":
        assert all(s["status"] == "ready" for s in data["services"])
    else:
        assert any(s["status"] != "ready" for s in data["services"])
