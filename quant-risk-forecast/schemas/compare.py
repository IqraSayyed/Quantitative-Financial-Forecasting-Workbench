from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from schemas.forecast import ForecastPoint, TimeSeriesPoint


class SingleModelComparison(BaseModel):
    modelId: str
    modelName: str
    status: Literal["completed", "simulated", "failed", "not_available"]
    forecastPoints: Optional[List[ForecastPoint]] = None
    endpointValue: Optional[float] = None
    percentChange: Optional[float] = None
    predictedVolAnnualized: Optional[float] = None
    errorMessage: Optional[str] = None
    color: str


class MultiModelCompareRequest(BaseModel):
    asset: str
    historicalStart: str
    historicalEnd: str
    horizonDays: int = Field(30, ge=1, le=90)
    modelIds: List[str]


class MultiModelComparisonResult(BaseModel):
    runId: str
    asset: str
    horizonDays: int
    models: List[SingleModelComparison]
    historicalPoints: List[TimeSeriesPoint]
    lastObservedValue: float
    isSimulated: bool = False
    timestamp: str


class MultiModelCompareResponse(BaseModel):
    success: bool
    data: Optional[MultiModelComparisonResult] = None
    error: Optional[str] = None
