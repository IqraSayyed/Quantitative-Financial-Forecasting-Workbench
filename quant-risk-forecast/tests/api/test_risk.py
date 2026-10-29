import math
def test_risk_analysis_endpoint(client):
    response = client.get("/api/analysis/risk?asset=SPY")
    assert response.status_code == 200
    res = response.json()

    assert res["success"] is True
    data = res["data"]
    assert data["asset"] == "SPY"

    # Volatilities
    assert data["realizedVol20d"] > 0
    assert data["realizedVol60d"] > 0
    assert data["realizedVol252d"] > 0

    # Drawdowns (negative percentages)
    assert data["maxDrawdown"] <= 0
    assert data["currentDrawdown"] <= 0

    # VaR and Expected Shortfall
    assert data["var95"] < 0
    assert data["var99"] <= data["var95"]  # 99% VaR is more severe loss
    assert data["cvar95"] <= data["var95"]  # CVaR is tail average, worse than VaR
    assert data["cvar99"] <= data["var99"]

    # Series
    assert len(data["volatilitySeries"]) > 0
    assert len(data["drawdownSeries"]) > 0
    assert data["observationCount"] > 500

    # Ensure no NaN or Inf
    for pt in data["volatilitySeries"]:
        assert math.isfinite(pt["vol20d"])
        assert math.isfinite(pt["vol60d"])

    for pt in data["drawdownSeries"]:
        assert math.isfinite(pt["drawdown"])
        assert math.isfinite(pt["peak"])


def test_risk_analysis_unsupported_asset(client):
    response = client.get("/api/analysis/risk?asset=UNKNOWN_XYZ")
    assert response.status_code == 404
