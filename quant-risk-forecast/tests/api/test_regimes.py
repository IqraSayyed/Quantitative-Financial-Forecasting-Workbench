import pytest


def test_regime_analysis_endpoint(client):
    response = client.get("/api/analysis/regimes?asset=SPY")
    assert response.status_code == 200
    res = response.json()

    assert res["success"] is True
    data = res["data"]
    assert data["asset"] == "SPY"
    assert data["currentRegime"] in ["Bull", "Bear", "Crisis", "Unverified"]

    probs = data["probabilities"]
    assert 0.0 <= probs["bull"] <= 1.0
    assert 0.0 <= probs["bear"] <= 1.0
    assert 0.0 <= probs["crisis"] <= 1.0
    assert pytest.approx(probs["bull"] + probs["bear"] + probs["crisis"], rel=1e-3) == 1.0

    # Historical timeline spans
    assert len(data["historicalTimeline"]) > 0
    span0 = data["historicalTimeline"][0]
    assert span0["regime"] in ["Bull", "Bear", "Crisis"]
    assert span0["durationDays"] > 0
    assert "startDate" in span0
    assert "endDate" in span0

    # Transition matrix
    trans = data["transitionMatrix"]
    assert trans["labels"] == ["Bull", "Bear", "Crisis"]
    assert len(trans["matrix"]) == 3
    for row in trans["matrix"]:
        assert len(row) == 3
        assert pytest.approx(sum(row), rel=1e-2) == 1.0


def test_regime_analysis_unsupported_asset(client):
    response = client.get("/api/analysis/regimes?asset=FAKE_ASSET")
    assert response.status_code == 404
