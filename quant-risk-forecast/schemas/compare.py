from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from schemas.forecast import ForecastPoint, TimeSeriesPoint

EvaluationKind = Literal["held_out_tail", "post_origin", "none"]


class EvaluationMetrics(BaseModel):
    """Metrics computed only from predictions and genuinely matching observations."""

    evaluation: Literal["held_out_tail", "post_origin"]
    originDate: str
    fromDate: str
    toDate: str
    horizonDays: int
    observations: int
    mae: float
    rmse: float
    mape: Optional[float] = None
    directionalAccuracy: Optional[float] = None


class SingleModelComparison(BaseModel):
    modelId: str
    modelName: str
    methodKind: Literal["neural", "baseline", "shrinkage", "simulated"] = "baseline"
    status: Literal["completed", "simulated", "failed", "not_available"]
    forecastPoints: Optional[List[ForecastPoint]] = None
    endpointValue: Optional[float] = None
    percentChange: Optional[float] = None
    realizedVolAnnualized: Optional[float] = Field(
        default=None,
        description="Annualized volatility of the model's input window, in percent",
    )
    metrics: Optional[EvaluationMetrics] = None
    metricsUnavailableReason: Optional[str] = None
    errorMessage: Optional[str] = None
    color: str


class MultiModelCompareRequest(BaseModel):
    asset: str = Field(..., min_length=1, max_length=32)
    historicalStart: str
    historicalEnd: str
    horizonDays: int = Field(30, ge=1, le=90)
    modelIds: List[str] = Field(..., min_length=1, max_length=10)
    # forward: forecast from historicalEnd exactly as requested.
    # tail_holdout: use the last `horizonDays` observations of the window as a
    # held-out evaluation tail and forecast from the observation before it.
    evaluationMode: Literal["forward", "tail_holdout"] = "forward"
    allowSimulatedFallback: bool = False


class MultiModelComparisonResult(BaseModel):
    runId: str
    asset: str
    horizonDays: int
    models: List[SingleModelComparison]
    historicalPoints: List[TimeSeriesPoint]
    actualPoints: Optional[List[TimeSeriesPoint]] = None
    evaluationMode: EvaluationKind = "none"
    evaluationOriginDate: Optional[str] = None
    lastObservedValue: float
    isSimulated: bool = False
    timestamp: str
    warnings: Optional[List[str]] = None


class MultiModelCompareResponse(BaseModel):
    success: bool
    data: Optional[MultiModelComparisonResult] = None
    error: Optional[str] = None
