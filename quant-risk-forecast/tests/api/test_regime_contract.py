"""Regime contract: computed timeline, model provenance, explicit unavailability."""

import pytest


@pytest.fixture(scope="module")
def regime_payload(client):
    response = client.get("/api/analysis/regimes?asset=AAPL")
    assert response.status_code == 200, response.text
    return response.json()["data"]


def test_probabilities_and_states_are_consistent(regime_payload):
    probabilities = regime_payload["probabilities"]
    total = probabilities["bull"] + probabilities["bear"] + probabilities["crisis"]
    assert total == pytest.approx(1.0, abs=1e-3)

    states = regime_payload["states"]
    assert len(states) == 4
    assert sum(state["probability"] for state in states) == pytest.approx(1.0, abs=1e-3)

    expected = max(probabilities, key=probabilities.get)
    assert regime_payload["currentRegime"].lower() == expected
    assert regime_payload["confidence"] == pytest.approx(
        max(state["probability"] for state in states), abs=1e-3
    )
    assert regime_payload["currentStateId"] in {state["id"] for state in states}


def test_model_provenance_is_reported(regime_payload):
    assert regime_payload["isLeakageFree"] is True
    assert regime_payload["modelVersion"] == "v2_leakage_free"
    assert "HMM" in regime_payload["modelType"]
    assert regime_payload["evaluationWindowObservations"] > 0
    assert regime_payload["trainingPeriod"]


def test_timeline_is_derived_from_observations(regime_payload):
    timeline = regime_payload["historicalTimeline"]
    assert timeline, "computed timeline must not be empty"

    previous_end = None
    for span in timeline:
        assert span["regime"] in {"Bull", "Bear", "Crisis"}
        assert span["startDate"] <= span["endDate"]
        assert span["durationDays"] > 0
        assert span["stateId"] in {0, 1, 2, 3}
        # Span statistics are real decimals, not the previous hardcoded values.
        # Short spans annualize noisily, so only boundedness is asserted.
        assert -50.0 <= span["meanAnnualizedReturn"] <= 50.0
        assert 0.0 <= span["volatilityAnnualized"] <= 5.0
        if previous_end is not None:
            assert span["startDate"] > previous_end
        previous_end = span["endDate"]

    # The legacy implementation returned fixed 2021-2023 spans for every asset.
    assert timeline[0]["startDate"] != "2021-01-04"
    assert timeline[0]["endDate"] != "2021-12-31"

    # Current state duration matches the final span.
    assert regime_payload["durationDays"] == timeline[-1]["durationDays"]
    assert regime_payload["dataTimestamp"].startswith(timeline[-1]["endDate"])


def test_transition_matrix_is_a_distribution(regime_payload):
    matrix = regime_payload["transitionMatrix"]
    assert matrix["labels"] == ["Bull", "Bear", "Crisis"]
    assert len(matrix["matrix"]) == 3
    for row in matrix["matrix"]:
        assert len(row) == 3
        assert sum(row) == pytest.approx(1.0, abs=1e-3)
        assert all(0.0 <= value <= 1.0 for value in row)


def test_warnings_disclose_limitations(regime_payload):
    warnings = " ".join(regime_payload["warnings"] or [])
    assert "not trading signals" in warnings
    assert "out-of-sample" in warnings
    assert "proxy" in warnings


def test_regime_endpoint_defaults_to_supported_asset(client):
    assets = client.get("/api/assets").json()
    default_asset = assets["defaultAsset"]

    response = client.get("/api/analysis/regimes")
    assert response.status_code == 200
    assert response.json()["data"]["asset"] == default_asset


def test_unavailable_regime_engine_returns_503(client, monkeypatch):
    from services.regime_service import regime_service

    monkeypatch.setattr(regime_service, "_hmm_service", None)
    monkeypatch.setattr(
        regime_service, "_unavailable_reason", "HMM artifacts missing for test."
    )

    response = client.get("/api/analysis/regimes?asset=AAPL")
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "service_unavailable"
    assert "HMM artifacts missing" in body["error"]["message"]
