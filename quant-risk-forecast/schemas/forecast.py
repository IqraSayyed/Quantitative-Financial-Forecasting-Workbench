from typing import List, Optional, Literal
from pydantic import BaseModel, Field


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
    asset: str
    historicalStart: str
    historicalEnd: str
    horizonDays: int = Field(..., ge=1, le=180)
    modelId: str
    includeConfidenceIntervals: Optional[bool] = True
    includeBacktestGroundTruth: Optional[bool] = False


class ForecastResult(BaseModel):
    runId: str
    asset: str
    modelId: str
    modelName: str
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
