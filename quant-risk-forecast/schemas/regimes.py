from typing import List, Literal, Optional

from pydantic import BaseModel, Field

RegimeType = Literal["Bull", "Bear", "Crisis", "Unverified"]


class RegimeProbabilities(BaseModel):
    bull: float
    bear: float
    crisis: float


class RegimeState(BaseModel):
    """A latent HMM state and its filtered probability at the current step."""

    id: int
    label: str
    description: str
    probability: float
    meanVolatility: Optional[float] = None
    meanDrawdown: Optional[float] = None


class RegimeTimelineSpan(BaseModel):
    id: str
    startDate: str
    endDate: str
    regime: RegimeType
    stateId: int
    durationDays: int
    meanAnnualizedReturn: float
    volatilityAnnualized: float


class TransitionMatrix(BaseModel):
    labels: List[RegimeType]
    matrix: List[List[float]]


class RegimeAnalysis(BaseModel):
    asset: str
    currentRegime: RegimeType
    currentStateId: Optional[int] = None
    currentStateLabel: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: RegimeProbabilities
    states: List[RegimeState] = Field(default_factory=list)
    durationDays: int
    historicalTimeline: List[RegimeTimelineSpan]
    timelineTruncated: bool = False
    transitionMatrix: TransitionMatrix
    modelType: str
    modelVersion: Optional[str] = None
    isLeakageFree: Optional[bool] = None
    trainingPeriod: Optional[str] = None
    evaluationWindowObservations: Optional[int] = None
    lastUpdated: str
    dataTimestamp: str
    warnings: Optional[List[str]] = None


class RegimeAnalysisResponse(BaseModel):
    success: bool
    data: Optional[RegimeAnalysis] = None
    error: Optional[str] = None
