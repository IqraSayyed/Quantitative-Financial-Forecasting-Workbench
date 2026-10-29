from typing import List, Optional
from pydantic import BaseModel


class VolatilityPoint(BaseModel):
    date: str
    vol20d: float
    vol60d: float


class DrawdownPoint(BaseModel):
    date: str
    drawdown: float
    peak: float


class RiskAnalysis(BaseModel):
    asset: str
    realizedVol20d: float
    realizedVol60d: float
    realizedVol252d: float
    maxDrawdown: float
    currentDrawdown: float
    var95: float
    var99: float
    cvar95: float
    cvar99: float
    volatilitySeries: List[VolatilityPoint]
    drawdownSeries: List[DrawdownPoint]
    isSimulated: bool = False
    calculationDate: str
    observationCount: int
    warnings: Optional[List[str]] = None


class RiskAnalysisResponse(BaseModel):
    success: bool
    data: Optional[RiskAnalysis] = None
    error: Optional[str] = None
