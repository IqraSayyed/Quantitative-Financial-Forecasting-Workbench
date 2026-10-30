from typing import List, Literal, Optional

from pydantic import BaseModel, Field

MethodStatus = Literal["computed", "unavailable"]


class RiskConventions(BaseModel):
    """Explicit units and sign conventions so the frontend cannot misread values."""

    valueUnit: Literal["percent"] = "percent"
    lossSign: Literal["negative_return"] = "negative_return"
    horizonDays: int = 1
    annualizationDays: int = 252
    returnType: Literal["simple"] = "simple"
    confidenceLevels: List[float] = Field(default_factory=lambda: [0.95, 0.99])
    samplePeriod: Optional[str] = None
    observationCount: int = 0
    note: str = (
        "VaR/ES are 1-day loss thresholds expressed as negative return percentages: "
        "-2.5 means a 2.5% loss. Drawdowns are negative percentages."
    )


class VolatilityPoint(BaseModel):
    date: str
    vol20d: Optional[float] = None
    vol60d: Optional[float] = None


class DrawdownPoint(BaseModel):
    date: str
    drawdown: float
    peak: float


class RollingRiskPoint(BaseModel):
    date: str
    var95: Optional[float] = None
    es95: Optional[float] = None


class ParametricRisk(BaseModel):
    var95: float
    var99: float
    cvar95: float
    cvar99: float


class GarchSummary(BaseModel):
    alpha: float
    beta: float
    persistence: float
    unconditionalVolAnnualized: float
    currentConditionalVolAnnualized: float
    logLikelihood: float
    converged: bool


class VarBacktestSummary(BaseModel):
    confidenceLevel: float
    observations: int
    exceptions: int
    expectedExceptions: float
    observedRate: float
    kupiecPValue: float
    christoffersenPValue: float
    baselZone: str
    window: int
    warnings: List[str] = Field(default_factory=list)


class RiskMethodStatus(BaseModel):
    id: str
    name: str
    status: MethodStatus
    reason: Optional[str] = None


class RiskAnalysis(BaseModel):
    asset: str
    calculationDate: str
    observationCount: int
    conventions: RiskConventions

    realizedVol20d: Optional[float] = None
    realizedVol60d: Optional[float] = None
    realizedVol252d: Optional[float] = None
    ewmaVolAnnualized: Optional[float] = None
    maxDrawdown: float
    currentDrawdown: float

    # Historical simulation (negative percentages, 1-day horizon).
    var95: float
    var99: float
    cvar95: float
    cvar99: float

    parametricNormal: Optional[ParametricRisk] = None
    parametricStudentT: Optional[ParametricRisk] = None
    garch: Optional[GarchSummary] = None
    backtest: Optional[VarBacktestSummary] = None

    volatilitySeries: List[VolatilityPoint]
    drawdownSeries: List[DrawdownPoint]
    rollingRiskSeries: List[RollingRiskPoint] = Field(default_factory=list)

    methods: List[RiskMethodStatus] = Field(default_factory=list)
    isSimulated: bool = False
    warnings: Optional[List[str]] = None


class RiskAnalysisResponse(BaseModel):
    success: bool
    data: Optional[RiskAnalysis] = None
    error: Optional[str] = None
