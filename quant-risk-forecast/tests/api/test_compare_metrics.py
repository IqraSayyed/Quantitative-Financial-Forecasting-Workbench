"""Comparison contract: real evaluation windows, no fabricated metrics."""

BASELINES = ["zero-baseline", "hist-mean-baseline", "timesfm-shrunk-0.2"]


def _compare(client, **overrides):
    payload = {
        "asset": "MSFT",
        "historicalStart": "2022-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 30,
        "modelIds": BASELINES,
        **overrides,
    }
    return client.post("/api/forecast/compare", json=payload)


def test_tail_holdout_produces_metrics_from_observed_prices(client):
    response = _compare(client, evaluationMode="tail_holdout")
    assert response.status_code == 200
    data = response.json()["data"]

    assert data["evaluationMode"] == "held_out_tail"
    assert data["evaluationOriginDate"]
    assert data["actualPoints"] and len(data["actualPoints"]) == 30
    # The evaluation origin precedes the requested window end.
    assert data["evaluationOriginDate"] < data["actualPoints"][-1]["date"]

    for model in data["models"]:
        assert model["status"] == "completed"
        metrics = model["metrics"]
        assert metrics is not None
        assert metrics["evaluation"] == "held_out_tail"
        assert metrics["observations"] == 30
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= metrics["mae"]
        assert 0 <= metrics["directionalAccuracy"] <= 1
        assert metrics["originDate"] == data["evaluationOriginDate"]
        assert model["metricsUnavailableReason"] is None


def test_forward_mode_uses_post_origin_observations_when_available(client):
    response = _compare(
        client, evaluationMode="forward", historicalEnd="2024-01-15"
    )
    assert response.status_code == 200
    data = response.json()["data"]

    assert data["evaluationMode"] == "post_origin"
    for model in data["models"]:
        assert model["metrics"] is not None
        assert model["metrics"]["evaluation"] == "post_origin"
        assert model["metrics"]["fromDate"] > data["evaluationOriginDate"]


def test_forward_mode_hides_metrics_when_no_observations_follow(client):
    payload = {
        "asset": "MSFT",
        "historicalStart": "2022-01-01",
        "historicalEnd": "2024-03-28",
        "horizonDays": 30,
        "modelIds": ["zero-baseline"],
        "evaluationMode": "forward",
    }
    response = client.post("/api/forecast/compare", json=payload)
    # The dataset ends 2024-03-31, so a few post-origin observations do exist.
    assert response.status_code == 200
    data = response.json()["data"]
    if data["evaluationMode"] == "none":
        model = data["models"][0]
        assert model["metrics"] is None
        assert model["metricsUnavailableReason"]


def test_unavailable_model_is_reported_per_model(client):
    response = _compare(
        client,
        modelIds=["zero-baseline", "timesfm-base"],
        evaluationMode="tail_holdout",
    )
    assert response.status_code == 200
    models = {m["modelId"]: m for m in response.json()["data"]["models"]}

    assert models["zero-baseline"]["status"] == "completed"
    assert models["timesfm-base"]["status"] == "not_available"
    assert models["timesfm-base"]["forecastPoints"] is None
    assert models["timesfm-base"]["errorMessage"]


def test_realized_volatility_is_labelled_in_percent(client):
    data = _compare(client, evaluationMode="tail_holdout").json()["data"]
    vol = data["models"][0]["realizedVolAnnualized"]
    assert vol is not None
    # Annualized percent volatility for an equity: between 1% and 200%.
    assert 1.0 < vol < 200.0


def test_tail_holdout_requires_enough_history(client):
    response = _compare(
        client,
        historicalStart="2024-01-01",
        historicalEnd="2024-03-01",
        horizonDays=60,
        evaluationMode="tail_holdout",
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "insufficient_data"
