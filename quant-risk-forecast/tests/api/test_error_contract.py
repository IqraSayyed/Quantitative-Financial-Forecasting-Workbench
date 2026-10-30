"""Every non-2xx response must use the same safe error envelope."""

import pytest

FORBIDDEN_FRAGMENTS = ("Traceback", "C:\\\\", "/home/", "password", "postgresql+")


def _assert_error_shape(response, expected_status, expected_code):
    assert response.status_code == expected_status
    body = response.json()
    assert set(body) == {"error"}, body
    error = body["error"]
    assert set(error) <= {"code", "message", "details"}
    assert error["code"] == expected_code
    assert isinstance(error["message"], str) and error["message"]

    raw = response.text
    for fragment in FORBIDDEN_FRAGMENTS:
        assert fragment not in raw, f"error response leaked {fragment!r}"


def test_unknown_asset_uses_error_contract(client):
    response = client.post(
        "/api/forecast",
        json={
            "asset": "NOT_A_REAL_TICKER",
            "historicalStart": "2023-01-01",
            "historicalEnd": "2024-01-01",
            "horizonDays": 10,
            "modelId": "zero-baseline",
        },
    )
    _assert_error_shape(response, 404, "asset_not_found")


def test_validation_error_uses_error_contract(client):
    response = client.post(
        "/api/forecast",
        json={
            "asset": "AAPL",
            "historicalStart": "2023-01-01",
            "historicalEnd": "2024-01-01",
            "horizonDays": 0,
            "modelId": "zero-baseline",
        },
    )
    _assert_error_shape(response, 422, "invalid_request")


def test_inverted_window_uses_error_contract(client):
    response = client.post(
        "/api/forecast",
        json={
            "asset": "AAPL",
            "historicalStart": "2024-01-01",
            "historicalEnd": "2023-01-01",
            "horizonDays": 10,
            "modelId": "zero-baseline",
        },
    )
    _assert_error_shape(response, 422, "invalid_request")


def test_unavailable_neural_model_uses_error_contract(client):
    response = client.post(
        "/api/forecast",
        json={
            "asset": "AAPL",
            "historicalStart": "2023-01-01",
            "historicalEnd": "2024-01-01",
            "horizonDays": 10,
            "modelId": "timesfm-base",
        },
    )
    _assert_error_shape(response, 503, "model_not_available")


def test_insufficient_history_uses_error_contract(client):
    response = client.post(
        "/api/forecast",
        json={
            "asset": "AAPL",
            "historicalStart": "2024-03-01",
            "historicalEnd": "2024-03-10",
            "horizonDays": 5,
            "modelId": "zero-baseline",
        },
    )
    _assert_error_shape(response, 400, "insufficient_data")


def test_analysis_unknown_asset_uses_error_contract(client):
    for path in ("/api/analysis/regimes", "/api/analysis/risk"):
        response = client.get(f"{path}?asset=NOT_A_REAL_TICKER")
        _assert_error_shape(response, 404, "asset_not_found")


def test_unknown_endpoint_uses_error_contract(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "invalid_request"
