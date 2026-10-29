def test_assistant_chat_deterministic_reply(client):
    payload = {
        "message": "What is the risk outlook for this asset?",
        "context": {
            "asset": "SPY",
            "modelId": "zero-baseline",
            "horizonDays": 30,
            "currentRegime": "Bull",
            "lastPrice": 521.28,
            "forecastEndpoint": 521.28,
            "percentChange": 0.0,
        },
        "conversationHistory": [],
    }
    response = client.post("/api/assistant/chat", json=payload)
    assert response.status_code == 200
    res = response.json()

    assert res["success"] is True
    assert len(res["reply"]) > 20
    assert "SPY" in res["reply"]
    assert "suggestions" in res and len(res["suggestions"]) > 0
    assert isinstance(res["isSimulated"], bool)
