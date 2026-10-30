"""Report contracts.

A report is a composition of results already produced by the application:
portfolio analytics, portfolio risk, a live forecast, the current HMM regime and
model-comparison metrics. Nothing is recomputed differently for reporting, and a
section that cannot be produced is reported as unavailable with its reason
instead of being filled with placeholder values.
"""

from typing import List, Optional

from pydantic import BaseModel, Field

from schemas.compare import EvaluationMetrics
from schemas.portfolio import PortfolioAnalytics, PortfolioRiskAnalysis


class ReportProvenance(BaseModel):
    dataSource: str
    dataAsOf: Optional[str] = None
    isStale: bool = False
    databaseConfigured: bool = False
    observationCount: int = 0
    assetCount: int = 0
    marketDataWarnings: List[str] = Field(default_factory=list)


class ReportForecastSection(BaseModel):
    available: bool
    reason: Optional[str] = None
    fallbackReason: Optional[str] = Field(
        default=None,
        description=(
            "Set when the preferred neural model could not run and a labelled "
            "deterministic method was used instead."
        ),
    )
    asset: Optional[str] = None
    modelId: Optional[str] = None
    modelName: Optional[str] = None
    methodKind: Optional[str] = None
    horizonDays: Optional[int] = None
    lastObservedValue: Optional[float] = None
    forecastEndpoint: Optional[float] = None
    percentChange: Optional[float] = None
    historicalStart: Optional[str] = None
    historicalEnd: Optional[str] = None
    runTimestamp: Optional[str] = None
    isSimulated: bool = False
    warnings: List[str] = Field(default_factory=list)


class ReportRegimeSection(BaseModel):
    available: bool
    reason: Optional[str] = None
    asset: Optional[str] = None
    currentRegime: Optional[str] = None
    currentStateLabel: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Optional[dict] = None
    durationDays: Optional[int] = None
    modelVersion: Optional[str] = None
    trainingPeriod: Optional[str] = None
    dataTimestamp: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class ReportModelRow(BaseModel):
    modelId: str
    modelName: str
    status: str
    metrics: Optional[EvaluationMetrics] = None
    unavailableReason: Optional[str] = None


class ReportComparisonSection(BaseModel):
    available: bool
    reason: Optional[str] = None
    asset: Optional[str] = None
    evaluationMode: Optional[str] = None
    evaluationOriginDate: Optional[str] = None
    horizonDays: Optional[int] = None
    models: List[ReportModelRow] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class ReportDocument(BaseModel):
    reportId: str
    generatedAt: str
    title: str
    portfolio: PortfolioAnalytics
    risk: Optional[PortfolioRiskAnalysis] = None
    riskUnavailableReason: Optional[str] = None
    forecast: ReportForecastSection
    regime: ReportRegimeSection
    comparison: ReportComparisonSection
    provenance: ReportProvenance
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class ReportResponse(BaseModel):
    success: bool = True
    data: ReportDocument
