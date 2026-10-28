"""
Risk Engine — Module 6: Machine-Readable Result Schema & Provenance Tracking.

Architectural Principles:
1. Strict Machine-Readable Output:
   - All risk computations can be bundled into a canonical, JSON-serializable dataclass
     `RiskEngineResult`.
   - Every result is timestamped in ISO 8601 UTC format.
   - Encapsulates exact method names, confidence levels, parameters, and input provenance.

2. Provenance and Synthetic Data Transparency:
   - Explicit distinction between real-market data and synthetic/simulation data.
   - Mandatory rule: Synthetic results are NEVER described or reported as real-market performance.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd


ENGINE_VERSION = "1.0.0"


def _convert_for_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas types to standard JSON-serializable Python types."""
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if not (np.isnan(obj) or np.isinf(obj)) else None
    if isinstance(obj, (np.ndarray, list, tuple)):
        return [_convert_for_json(x) for x in obj]
    if isinstance(obj, (pd.Series, pd.Index)):
        return _convert_for_json(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return _convert_for_json(obj.to_dict(orient="records"))
    if isinstance(obj, dict):
        return {str(k): _convert_for_json(v) for k, v in obj.items()}
    if hasattr(obj, "__dataclass_fields__"):
        return _convert_for_json(asdict(obj))
    return str(obj)


@dataclass
class RiskEngineResult:
    """
    Standard machine-readable container for risk engine computations.

    Attributes:
        calculation_timestamp: ISO 8601 timestamp in UTC.
        engine_version: Version string of the Risk Engine.
        method: Method name (e.g. 'historical_simulation', 'filtered_historical_simulation').
        confidence_levels: List of confidence levels evaluated (e.g. [0.95, 0.99]).
        metrics: Dictionary of computed quantitative metrics (VaR, ES, volatility, etc.).
        provenance: Metadata detailing data source, tickers, dates, model name, weights.
        data_type: 'real_market' or 'synthetic'.
        disclaimers: Explicit regulatory, methodological, or synthetic disclaimers.
        warnings: Econometric, sample size, or horizon warnings.
    """
    method: str
    confidence_levels: List[float]
    metrics: Dict[str, Any]
    provenance: Dict[str, Any]
    data_type: str = "synthetic"  # 'real_market' or 'synthetic'
    engine_version: str = ENGINE_VERSION
    calculation_timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    disclaimers: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.data_type.lower() == "synthetic":
            synthetic_disclaimer = (
                "SYNTHETIC DATA DISCLAIMER: Results were produced using synthetic or simulated data. "
                "These metrics do NOT represent real-market performance or realized portfolio risk."
            )
            if synthetic_disclaimer not in self.disclaimers:
                self.disclaimers.append(synthetic_disclaimer)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result container to a standard Python dictionary."""
        return _convert_for_json(asdict(self))

    def to_json(self, indent: int = 2) -> str:
        """Serialize result container to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RiskEngineResult":
        """Reconstruct RiskEngineResult from a dictionary."""
        return cls(
            method=data.get("method", "unknown"),
            confidence_levels=data.get("confidence_levels", []),
            metrics=data.get("metrics", {}),
            provenance=data.get("provenance", {}),
            data_type=data.get("data_type", "synthetic"),
            engine_version=data.get("engine_version", ENGINE_VERSION),
            calculation_timestamp=data.get(
                "calculation_timestamp", datetime.now(timezone.utc).isoformat()
            ),
            disclaimers=data.get("disclaimers", []),
            warnings=data.get("warnings", []),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "RiskEngineResult":
        """Deserialize RiskEngineResult from a JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)
