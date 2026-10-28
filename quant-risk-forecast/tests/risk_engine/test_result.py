"""
Unit Tests for Module 6: Result Schema & Machine-Readable Output.
"""

import pytest
import json
import numpy as np
import pandas as pd
from datetime import datetime

from risk_engine.result import RiskEngineResult, ENGINE_VERSION


class TestRiskEngineResult:
    def test_json_serialization_roundtrip(self):
        metrics = {
            "var_95": np.float64(0.0245),
            "es_95": np.float64(0.0312),
            "exceptions": np.int64(12),
            "series": pd.Series([0.01, 0.02]),
        }
        provenance = {
            "tickers": ["AAPL", "MSFT"],
            "model": "TimesFM-2.5-General",
            "weights": {"AAPL": 0.6, "MSFT": 0.4},
        }

        res = RiskEngineResult(
            method="filtered_historical_simulation",
            confidence_levels=[0.95, 0.99],
            metrics=metrics,
            provenance=provenance,
            data_type="synthetic",
        )

        json_str = res.to_json()
        assert isinstance(json_str, str)

        # Deserialize back
        data = json.loads(json_str)
        assert data["method"] == "filtered_historical_simulation"
        assert data["confidence_levels"] == [0.95, 0.99]
        assert data["metrics"]["var_95"] == pytest.approx(0.0245, 1e-6)
        assert data["metrics"]["exceptions"] == 12
        assert data["engine_version"] == ENGINE_VERSION

        # Verify ISO 8601 timestamp
        ts = datetime.fromisoformat(data["calculation_timestamp"])
        assert ts is not None

        # Verify synthetic disclaimer was injected
        assert any("SYNTHETIC DATA DISCLAIMER" in d for d in data["disclaimers"])

    def test_from_dict_and_from_json(self):
        res = RiskEngineResult(
            method="historical_simulation",
            confidence_levels=[0.95],
            metrics={"var_95": 0.02},
            provenance={"source": "test_data"},
            data_type="real_market",
        )

        json_str = res.to_json()
        recovered = RiskEngineResult.from_json(json_str)

        assert recovered.method == "historical_simulation"
        assert recovered.data_type == "real_market"
        assert recovered.metrics["var_95"] == 0.02
