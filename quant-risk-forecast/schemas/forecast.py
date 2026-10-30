from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

# Single source of truth for the maximum supported forecast horizon.
MAX_HORIZON_DAYS = 90
SUPPORTED_HORIZONS = [7, 14, 30, 60, 90]


class TimeSeriesPoint(BaseModel):
    date: str
    value: float
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    volume: Optional[float] = None


class ForecastPoint(BaseModel):
    date: str
    mean: float
    lower80: Optional[float] = None
    upper80: Optional[float] = None
    lower95: Optional[float] = None
    upper95: Optional[float] = None


class ForecastRequest(BaseModel):
    asset: str = Field(..., min_length=1, max_length=32)
    historicalStart: str
    historicalEnd: str
    horizonDays: int = Field(..., ge=1, le=MAX_HORIZON_DAYS)
    modelId: str = Field(..., min_length=1)
    includeConfidenceIntervals: Optional[bool] = True
    includeBacktestGroundTruth: Optional[bool] = False
    # Live mode must never substitute simulated values implicitly. The deterministic
    # test double is only reachable when the caller explicitly opts in.
    allowSimulatedFallback: bool = False

    @model_validator(mode="after")
    def _validate_window(self) -> "ForecastRequest":
        if self.historicalStart > self.historicalEnd:
            raise ValueError("historicalStart must be earlier than historicalEnd")
        return self


class ForecastResult(BaseModel):
    runId: str
    asset: str
    modelId: str
    modelName: str
    methodKind: Literal["neural", "baseline", "shrinkage", "simulated"] = "baseline"
    historicalStart: str
    historicalEnd: str
    horizonDays: int
    historicalPoints: List[TimeSeriesPoint]
    forecastPoints: List[ForecastPoint]
    actualPoints: Optional[List[TimeSeriesPoint]] = None
    lastObservedValue: float
    forecastEndpoint: float
    percentChange: float
    regimeAtOrigin: Optional[str] = None
    isSimulated: bool = False
    status: Literal["completed", "failed"] = "completed"
    executionTimeMs: float
    runTimestamp: str
    warnings: Optional[List[str]] = None
    notes: Optional[str] = None


class ForecastResponse(BaseModel):
    success: bool
    data: Optional[ForecastResult] = None
    error: Optional[str] = None
    message: Optional[str] = None
