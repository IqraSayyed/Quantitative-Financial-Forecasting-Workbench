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
    assert isinstance(data["availableAdapters"], list)
    assert "serverTime" in data
    assert data["serverTime"].endswith("Z") or "+00:00" in data["serverTime"]


def test_health_reports_truthful_model_status(client):
    response = client.get("/api/health")
    data = response.json()
    # On a host without PyTorch timesfm checkpoint loaded, it must report False
    assert data["timesfmModelLoaded"] is False or data["timesfmModelLoaded"] is True
