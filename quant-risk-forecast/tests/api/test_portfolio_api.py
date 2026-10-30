"""Portfolio and report API contract tests (offline: local dataset, SQLite storage)."""

import math

import pytest


def _default_portfolio_id(client) -> int:
    response = client.get("/api/portfolios")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["count"] >= 1
    return body["defaultPortfolioId"]


def test_list_portfolios_seeds_the_predefined_paper_portfolio(client):
    response = client.get("/api/portfolios")
    assert response.status_code == 200
    body = response.json()

    assert body["count"] >= 1
    default = next(p for p in body["portfolios"] if p["id"] == body["defaultPortfolioId"])
    assert default["isDefault"] is True
    assert default["holdingsCount"] >= 1
    assert default["initialCapital"] > 0
    # The universe is served by the backend, never hardcoded by the client.
    assert "SPY" in body["supportedAssets"]


def test_default_portfolio_analytics_are_valued_from_observed_prices(client):
    portfolio_id = _default_portfolio_id(client)
    response = client.get(f"/api/portfolios/{portfolio_id}/analytics")
    assert response.status_code == 200
    data = response.json()["data"]

    performance = data["performance"]
    assert performance["totalValue"] > 0
    assert performance["initialCapital"] > 0
    assert performance["priceBasis"] == "adjusted_close_total_return"
    assert performance["inceptionDate"] < performance["valuationDate"]
    assert performance["observationCount"] > 30

    assert len(data["holdings"]) >= 1
    assert sum(h["weight"] for h in data["holdings"]) == pytest.approx(1.0, abs=1e-5)
    assert sum(h["marketValue"] for h in data["holdings"]) == pytest.approx(
        performance["totalValue"], abs=0.05
    )
    for holding in data["holdings"]:
        assert holding["quantity"] > 0
        assert holding["valuationPrice"] > 0
        assert holding["priceDate"] == performance["valuationDate"]
        assert math.isfinite(holding["marketValue"])

    assert len(data["series"]) > 30
    assert data["series"][0]["cumulativeReturnPct"] == pytest.approx(0.0, abs=1e-9)
    assert data["isSimulated"] is False
    assert data["warnings"]


def test_portfolio_risk_uses_the_risk_engine_conventions(client):
    portfolio_id = _default_portfolio_id(client)
    response = client.get(f"/api/portfolios/{portfolio_id}/risk")
    assert response.status_code == 200
    data = response.json()["data"]

    assert data["valueUnit"] == "percent"
    assert data["lossSign"] == "negative_return"
    assert data["horizonDays"] == 1
    assert data["var95"] < 0
    assert data["var99"] <= data["var95"]
    assert data["cvar95"] <= data["var95"]
    assert data["cvar99"] <= data["var99"]
    assert data["maxDrawdownPct"] <= 0
    assert data["realizedVol252d"] > 0
    assert data["samplePeriod"]
    assert data["distribution"]["bins"]

    method_status = {method["id"]: method["status"] for method in data["methods"]}
    assert method_status["historical_var"] == "computed"
    assert "var_backtest" in method_status


def test_create_update_analytics_and_delete_portfolio(client):
    supported = client.get("/api/portfolios").json()["supportedAssets"]
    first, second = supported[0], supported[1]

    created = client.post(
        "/api/portfolios",
        json={
            "name": "API Custom Portfolio",
            "initialCapital": 50000,
            "allocationMode": "weight",
            "holdings": [
                {"symbol": first, "weight": 0.6},
                {"symbol": second, "weight": 0.3},
            ],
        },
    )
    assert created.status_code == 201
    summary = created.json()["data"]
    assert summary["holdingsCount"] == 2
    portfolio_id = summary["id"]

    analytics = client.get(f"/api/portfolios/{portfolio_id}/analytics")
    assert analytics.status_code == 200
    data = analytics.json()["data"]
    assert [h["symbol"] for h in data["holdings"]] == sorted([first, second])
    # 10% unallocated capital is cash, not silently invested.
    assert data["performance"]["cashBalance"] == pytest.approx(5_000.0, rel=1e-6)

    renamed = client.patch(f"/api/portfolios/{portfolio_id}", json={"name": "API Renamed"})
    assert renamed.status_code == 200
    assert renamed.json()["data"]["name"] == "API Renamed"

    edited = client.patch(
        f"/api/portfolios/{portfolio_id}",
        json={
            "allocationMode": "weight",
            "holdings": [
                {"symbol": first, "weight": 0.5},
                {"symbol": second, "weight": 0.5},
            ],
        },
    )
    assert edited.status_code == 200
    refreshed = client.get(f"/api/portfolios/{portfolio_id}/analytics").json()["data"]
    assert refreshed["performance"]["cashBalance"] == pytest.approx(0.0)
    assert sum(h["weight"] for h in refreshed["holdings"]) == pytest.approx(1.0, abs=1e-5)

    deleted = client.delete(f"/api/portfolios/{portfolio_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deletedId"] == portfolio_id

    after = client.get(f"/api/portfolios/{portfolio_id}")
    assert after.status_code == 404
    assert after.json()["error"]["code"] == "portfolio_not_found"


def test_quantity_portfolio_creation(client):
    supported = client.get("/api/portfolios").json()["supportedAssets"]
    symbol = supported[0]

    response = client.post(
        "/api/portfolios",
        json={
            "name": "API Quantity Portfolio",
            "initialCapital": 1000000,
            "allocationMode": "quantity",
            "holdings": [{"symbol": symbol, "quantity": 100}],
        },
    )
    assert response.status_code == 201
    portfolio_id = response.json()["data"]["id"]

    data = client.get(f"/api/portfolios/{portfolio_id}/analytics").json()["data"]
    assert data["holdings"][0]["quantity"] == pytest.approx(100.0)
    assert data["portfolio"]["allocationMode"] == "quantity"

    client.delete(f"/api/portfolios/{portfolio_id}")


def test_portfolio_error_contract(client):
    # Unknown portfolio.
    missing = client.get("/api/portfolios/999999/analytics")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "portfolio_not_found"

    # Unsupported asset.
    unsupported = client.post(
        "/api/portfolios",
        json={
            "name": "Bad Asset",
            "initialCapital": 1000,
            "holdings": [{"symbol": "NOT_REAL", "weight": 1.0}],
        },
    )
    assert unsupported.status_code == 404
    assert unsupported.json()["error"]["code"] == "asset_not_found"

    # Weights over 100%.
    oversized = client.post(
        "/api/portfolios",
        json={
            "name": "Overweight",
            "initialCapital": 1000,
            "holdings": [
                {"symbol": "SPY", "weight": 0.9},
                {"symbol": "QQQ", "weight": 0.9},
            ],
        },
    )
    assert oversized.status_code == 422
    assert oversized.json()["error"]["code"] == "invalid_request"

    # Negative quantity is a validation error, not a silent clamp.
    negative = client.post(
        "/api/portfolios",
        json={
            "name": "Negative",
            "initialCapital": 1000,
            "allocationMode": "quantity",
            "holdings": [{"symbol": "SPY", "quantity": -3}],
        },
    )
    assert negative.status_code == 422

    # The predefined portfolio must not be deletable.
    default_id = _default_portfolio_id(client)
    protected = client.delete(f"/api/portfolios/{default_id}")
    assert protected.status_code == 400
    assert protected.json()["error"]["code"] == "invalid_request"

    # Duplicate name conflicts.
    supported = client.get("/api/portfolios").json()["supportedAssets"]
    payload = {
        "name": "Conflict Name",
        "initialCapital": 1000,
        "holdings": [{"symbol": supported[0], "weight": 1.0}],
    }
    created = client.post("/api/portfolios", json=payload)
    assert created.status_code == 201
    duplicate = client.post("/api/portfolios", json=payload)
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "portfolio_conflict"
    client.delete(f"/api/portfolios/{created.json()['data']['id']}")


def test_portfolio_storage_outage_is_reported_as_a_named_service(client):
    """A database outage must be a 503 naming the storage service, not a 500."""
    from sqlalchemy import create_engine

    from services.portfolio_service import portfolio_service

    original_engine = portfolio_service._engine
    original_schema_ready = portfolio_service._schema_ready
    portfolio_service._engine = create_engine(
        "postgresql+psycopg2://nobody:nobody@127.0.0.1:1/missing", future=True
    )
    portfolio_service._schema_ready = True
    try:
        response = client.get("/api/portfolios")
    finally:
        portfolio_service._engine = original_engine
        portfolio_service._schema_ready = original_schema_ready

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "service_unavailable"
    assert "portfolio storage" in error["message"].lower()
    assert error["details"]["service"] == "portfolio_storage"


def test_report_is_composed_from_real_results_and_discloses_unavailable_models(client):
    portfolio_id = _default_portfolio_id(client)
    response = client.get(f"/api/reports/{portfolio_id}?horizonDays=21")
    assert response.status_code == 200

    document = response.json()["data"]
    assert document["reportId"].startswith("report_")
    assert document["title"].startswith("Portfolio Report")
    assert document["portfolio"]["performance"]["totalValue"] > 0
    assert document["risk"] is not None

    # The test suite pins MODEL_LOADING_ENABLED=false: the report must fall back to
    # a labelled deterministic method and say why, never present a neural number.
    forecast = document["forecast"]
    assert forecast["available"] is True
    assert forecast["modelId"] != "timesfm-base"
    assert forecast["methodKind"] in {"baseline", "shrinkage"}
    assert forecast["fallbackReason"]
    assert "timesfm-base" in forecast["fallbackReason"]

    assert document["regime"]["available"] is True
    assert document["regime"]["currentRegime"] in {"Bull", "Bear", "Crisis", "Unverified"}

    assert document["comparison"]["available"] is True
    assert document["comparison"]["evaluationMode"] == "held_out_tail"
    statuses = {row["modelId"]: row for row in document["comparison"]["models"]}
    # An unavailable model is listed with its true status and reason.
    if "timesfm-base" in statuses:
        assert statuses["timesfm-base"]["status"] == "not_available"
        assert statuses["timesfm-base"]["unavailableReason"]

    completed = [row for row in document["comparison"]["models"] if row["status"] == "completed"]
    assert completed
    for row in completed:
        metrics = row["metrics"]
        assert metrics["observations"] > 0
        assert metrics["evaluation"] == "held_out_tail"
        assert metrics["mae"] >= 0
        assert math.isfinite(metrics["rmse"])

    assert document["provenance"]["dataSource"] in {"local_parquet", "postgres"}
    assert document["provenance"]["dataAsOf"]
    assert document["limitations"]
    assert any("no investment recommendation" in item for item in document["limitations"])
