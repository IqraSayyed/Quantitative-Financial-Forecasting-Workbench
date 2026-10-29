import json
import math
def test_cors_headers_present(client):
    headers = {
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
    }
    response = client.options("/api/forecast", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") in ["http://localhost:5173", "*"]


def test_all_endpoints_return_valid_json_without_nan(client):
    endpoints = [
        ("GET", "/api/health", None),
        ("GET", "/api/forecast/capabilities", None),
        ("GET", "/api/analysis/regimes?asset=AAPL", None),
        ("GET", "/api/analysis/risk?asset=AAPL", None),
        ("POST", "/api/forecast", {
            "asset": "AAPL",
            "historicalStart": "2023-01-01",
            "historicalEnd": "2024-03-28",
            "horizonDays": 10,
            "modelId": "zero-baseline",
        }),
        ("POST", "/api/forecast/compare", {
            "asset": "AAPL",
            "historicalStart": "2023-01-01",
            "historicalEnd": "2024-03-28",
            "horizonDays": 10,
            "modelIds": ["zero-baseline", "hist-mean-baseline"],
        }),
    ]

    for method, path, body in endpoints:
        if method == "GET":
            res = client.get(path)
        else:
            res = client.post(path, json=body)

        assert res.status_code == 200, f"Failed on {path}: {res.text}"
        raw_text = res.text
        # Strict JSON check: 'NaN', 'Infinity', '-Infinity' are forbidden in RFC 8259 JSON
        assert "NaN" not in raw_text, f"NaN detected in {path}"
        assert "Infinity" not in raw_text, f"Infinity detected in {path}"

        parsed = json.loads(raw_text)
        assert parsed is not None
