"""Portfolio request/response contracts.

Conventions (documented on every response that can be misread):

* weights are fractions in ``[0, 1]``; the UI renders them as percentages.
* monetary values are in the portfolio currency (USD) and are unrounded in the
  backend except for display fields.
* performance is computed from corporate-action-adjusted closes, i.e. a total
  return (price + distributions) basis. ``priceBasis`` states this explicitly.
* risk metrics use the Risk Engine convention: negative percentages where a
  value of -2.5 means a 2.5% loss.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

AllocationMode = Literal["weight", "quantity"]


class HoldingInput(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=24)
    # Exactly one of weight / quantity is required, depending on the mode.
    weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    quantity: Optional[float] = Field(default=None, ge=0.0)


class PortfolioCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    currency: str = Field(default="USD", min_length=3, max_length=8)
    initialCapital: float = Field(..., gt=0.0, description="Starting capital in the portfolio currency")
    allocationMode: AllocationMode = "weight"
    inceptionDate: Optional[str] = Field(
        default=None,
        description=(
            "First date used to size holdings. Defaults to three years before the "
            "latest common observation date."
        ),
    )
    holdings: List[HoldingInput] = Field(..., min_length=1, max_length=50)

    @model_validator(mode="after")
    def _validate_holdings(self) -> "PortfolioCreateRequest":
        if not self.holdings:
            raise ValueError("At least one holding is required.")

        symbols = [h.symbol.strip().upper() for h in self.holdings]
        if len(symbols) != len(set(symbols)):
            raise ValueError(
                "Duplicate holdings are not allowed; combine them before saving."
            )

        if self.allocationMode == "weight":
            missing = [h.symbol for h in self.holdings if h.weight is None]
            if missing:
                raise ValueError(
                    f"Weight allocation mode requires a weight for every holding: {missing}"
                )
            total = sum(float(h.weight or 0.0) for h in self.holdings)
            if total <= 0:
                raise ValueError("Allocation weights must sum to a value greater than zero.")
            if total > 1.0 + 1e-9:
                raise ValueError(
                    f"Allocation weights must not exceed 100% (received {total * 100:.2f}%)."
                )
        else:
            missing = [h.symbol for h in self.holdings if h.quantity is None]
            if missing:
                raise ValueError(
                    f"Quantity allocation mode requires a quantity for every holding: {missing}"
                )
            if sum(float(h.quantity or 0.0) for h in self.holdings) <= 0:
                raise ValueError("Quantities must sum to a value greater than zero.")
        return self


class PortfolioUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    initialCapital: Optional[float] = Field(default=None, gt=0.0)
    allocationMode: Optional[AllocationMode] = None
    inceptionDate: Optional[str] = None
    holdings: Optional[List[HoldingInput]] = Field(default=None, min_length=1, max_length=50)

    @model_validator(mode="after")
    def _validate_weights(self) -> "PortfolioUpdateRequest":
        if self.holdings is None:
            return self
        symbols = [h.symbol.strip().upper() for h in self.holdings]
        if len(symbols) != len(set(symbols)):
            raise ValueError("Duplicate holdings are not allowed; combine them before saving.")
        if self.allocationMode in (None, "weight"):
            total = sum(float(h.weight or 0.0) for h in self.holdings)
            if self.allocationMode == "weight":
                if any(h.weight is None for h in self.holdings):
                    raise ValueError("Weight mode requires a weight for every holding.")
                if total <= 0 or total > 1.0 + 1e-9:
                    raise ValueError("Allocation weights must be in (0, 100%].")
        return self


class Holding(BaseModel):
    symbol: str
    name: str
    assetClass: str
    currency: str
    quantity: float
    weight: float = Field(..., description="Current portfolio weight as a fraction")
    targetWeight: Optional[float] = Field(
        default=None, description="Saved allocation weight for weight-mode portfolios"
    )
    price: float = Field(..., description="Latest raw close, display price")
    valuationPrice: float = Field(
        ..., description="Adjusted close used for valuation (corporate actions removed)"
    )
    marketValue: float
    priceDate: Optional[str] = None
    dataStatus: Optional[str] = None


class PortfolioSummary(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    currency: str
    initialCapital: float
    allocationMode: AllocationMode
    inceptionDate: Optional[str] = None
    isDefault: bool
    holdingsCount: int
    createdAt: str
    updatedAt: str


class PortfolioValuePoint(BaseModel):
    date: str
    value: float
    cumulativeReturnPct: float


class PortfolioPerformance(BaseModel):
    priceBasis: Literal["adjusted_close_total_return"] = "adjusted_close_total_return"
    returnType: Literal["simple_daily"] = "simple_daily"
    initialCapital: float
    cashBalance: float
    totalValue: float
    investedValue: float
    totalReturnPct: float
    annualizedReturnPct: Optional[float] = None
    annualizedVolatilityPct: Optional[float] = None
    maxDrawdownPct: Optional[float] = None
    bestDayPct: Optional[float] = None
    worstDayPct: Optional[float] = None
    inceptionDate: str
    valuationDate: str
    observationCount: int
    seriesTruncated: bool = False


class PortfolioAnalytics(BaseModel):
    portfolio: PortfolioSummary
    holdings: List[Holding]
    performance: PortfolioPerformance
    series: List[PortfolioValuePoint]
    dataSource: str
    dataAsOf: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    isSimulated: bool = False


class ReturnDistribution(BaseModel):
    minPct: float
    maxPct: float
    meanPct: float
    medianPct: float
    skew: Optional[float] = None
    excessKurtosis: Optional[float] = None
    positiveDays: int
    negativeDays: int
    zeroDays: int
    bins: List[float] = Field(default_factory=list)
    counts: List[int] = Field(default_factory=list)


class DiversificationSummary(BaseModel):
    averagePairwiseCorrelation: Optional[float] = None
    weightedAverageAssetVolPct: Optional[float] = None
    diversificationBenefitPct: Optional[float] = None
    weightedStandaloneVar95: Optional[float] = Field(
        default=None, description="Sum of w_i * standalone VaR_i (positive decimal loss)"
    )
    portfolioVar95: Optional[float] = Field(
        default=None, description="Portfolio VaR at 95% (positive decimal loss)"
    )
    diversificationBenefitVar95: Optional[float] = Field(
        default=None, description="weightedStandaloneVar95 - portfolioVar95, per Risk Engine"
    )
    largestWeight: Optional[float] = None
    herfindahlIndex: Optional[float] = None
    method: str = (
        "Risk Engine PortfolioRiskCalculator.calculate_portfolio_risk at 95%: the "
        "diversification benefit is the weighted sum of standalone asset VaRs minus the "
        "portfolio VaR. Correlation and volatility figures are computed over the same "
        "daily return window (pairwise Pearson / annualized sample stdev)."
    )


class PortfolioRiskAnalysis(BaseModel):
    portfolioId: int
    portfolioName: str
    calculationDate: str
    currency: str
    observationCount: int
    # Same explicit conventions as the per-asset risk endpoint.
    valueUnit: Literal["percent"] = "percent"
    lossSign: Literal["negative_return"] = "negative_return"
    horizonDays: int = 1
    annualizationDays: int = 252
    returnType: Literal["simple"] = "simple"
    returnBasis: Literal["adjusted_close_total_return"] = "adjusted_close_total_return"
    confidenceLevels: List[float] = Field(default_factory=lambda: [0.95, 0.99])
    samplePeriod: Optional[str] = None
    note: str = (
        "VaR/ES are 1-day loss thresholds of the portfolio value, expressed as "
        "negative return percentages: -2.5 means a 2.5% loss."
    )

    realizedVol20d: Optional[float] = None
    realizedVol60d: Optional[float] = None
    realizedVol252d: Optional[float] = None
    ewmaVolAnnualized: Optional[float] = None
    maxDrawdownPct: Optional[float] = None
    currentDrawdownPct: Optional[float] = None

    var95: Optional[float] = None
    var99: Optional[float] = None
    cvar95: Optional[float] = None
    cvar99: Optional[float] = None

    parametricNormal: Optional[dict] = None
    parametricStudentT: Optional[dict] = None
    garch: Optional[dict] = None
    backtest: Optional[dict] = None
    distribution: Optional[ReturnDistribution] = None
    diversification: Optional[DiversificationSummary] = None
    rollingRiskSeries: List[dict] = Field(default_factory=list)
    methods: List[dict] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class PortfolioListResponse(BaseModel):
    success: bool = True
    portfolios: List[PortfolioSummary]
    defaultPortfolioId: Optional[int] = None
    count: int = 0
    supportedAssets: List[str] = Field(default_factory=list)


class PortfolioResponse(BaseModel):
    success: bool = True
    data: Optional[PortfolioSummary] = None
    warnings: List[str] = Field(default_factory=list)


class PortfolioAnalyticsResponse(BaseModel):
    success: bool = True
    data: Optional[PortfolioAnalytics] = None


class PortfolioRiskResponse(BaseModel):
    success: bool = True
    data: Optional[PortfolioRiskAnalysis] = None


class DeletePortfolioResponse(BaseModel):
    success: bool = True
    deletedId: int
