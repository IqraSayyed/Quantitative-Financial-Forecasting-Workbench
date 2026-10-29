from typing import List, Optional, Literal
from pydantic import BaseModel, Field

RegimeType = Literal["Bull", "Bear", "Crisis", "Unverified"]


class RegimeProbabilities(BaseModel):
    bull: float
    bear: float
    crisis: float


class RegimeTimelineSpan(BaseModel):
    id: str
    startDate: str
    endDate: str
    regime: RegimeType
    durationDays: int
    meanAnnualizedReturn: float
    volatilityAnnualized: float


class TransitionMatrix(BaseModel):
    labels: List[RegimeType]
    matrix: List[List[float]]


class RegimeAnalysis(BaseModel):
    asset: str
    currentRegime: RegimeType
    probabilities: RegimeProbabilities
    durationDays: int
    historicalTimeline: List[RegimeTimelineSpan]
    transitionMatrix: TransitionMatrix
    modelType: str
    lastUpdated: str
    dataTimestamp: str
    warnings: Optional[List[str]] = None


class RegimeAnalysisResponse(BaseModel):
    success: bool
    data: Optional[RegimeAnalysis] = None
    error: Optional[str] = None
