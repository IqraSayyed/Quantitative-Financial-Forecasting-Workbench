// Single source of truth for frontend domain and API types.
//
// These mirror the Pydantic schemas in the backend (`schemas/*.py`). Requests
// and responses use camelCase on both sides; units are documented per field.
// There is deliberately no second copy of these definitions elsewhere.

export type RegimeType = 'Bull' | 'Bear' | 'Crisis' | 'Unverified';
export type MethodKind = 'neural' | 'baseline' | 'shrinkage' | 'simulated';
export type ModelStatus = 'available' | 'simulated' | 'unverified' | 'not_available';
export type WorkspaceTab = 'portfolio' | 'research' | 'models' | 'regimes-risk' | 'reports';

// ---------------------------------------------------------------------------
// Health / readiness
// ---------------------------------------------------------------------------

export type ComponentStatus = 'ready' | 'degraded' | 'unavailable';

export interface ServiceStatus {
  name: string;
  status: ComponentStatus;
  detail: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  version: string;
  backend: string;
  databaseConnected: boolean;
  databaseConfigured: boolean;
  databaseMode: 'postgres' | 'in_memory_fallback';
  dataSource: 'postgres' | 'local_parquet' | 'unavailable';
  timesfmModelLoaded: boolean;
  modelLoadingEnabled: boolean;
  availableModels: string[];
  services: ServiceStatus[];
  serverTime: string;
}

export interface ReadinessResponse {
  status: 'ready' | 'degraded';
  services: ServiceStatus[];
  serverTime: string;
}

// ---------------------------------------------------------------------------
// Assets / capabilities
// ---------------------------------------------------------------------------

export interface DataQualityAudit {
  missingBars: number;
  splitAdjusted: boolean;
  dividendAdjusted: boolean;
  verificationStatus: 'VERIFIED' | 'WARNING' | 'UNVERIFIED';
  notes?: string[];
}

export interface AssetMetadata {
  symbol: string;
  name: string;
  assetClass: 'Equities' | 'Index' | 'Crypto' | 'Commodity' | 'Unknown';
  historicalStart: string;
  historicalEnd: string;
  observationCount: number;
  frequency: string;
  lastClose: number;
  currency: string;
  dataQualityAudit: DataQualityAudit;
}

export interface DataCoverage {
  source: 'postgres' | 'local_parquet' | 'unavailable';
  datasetPath?: string | null;
  databaseConfigured: boolean;
  databaseReachable: boolean;
  asOf?: string | null;
  staleAfterDays: number;
  isStale: boolean;
  assetCount: number;
  observationCount: number;
  warnings: string[];
}

export interface ModelCapability {
  id: string;
  name: string;
  shortName: string;
  category: 'Foundation' | 'Baseline' | 'Shrinkage';
  methodKind: MethodKind;
  description: string;
  status: ModelStatus;
  supportedHorizons: number[];
  trainWindow?: string | null;
  availabilityNote?: string | null;
}

export interface AssetsResponse {
  assets: AssetMetadata[];
  defaultAsset: string | null;
  count: number;
  dataCoverage: DataCoverage;
}

export interface CapabilitiesResponse {
  models: ModelCapability[];
  supportedAssets: AssetMetadata[];
  defaultAsset: string;
  maxHorizonDays: number;
  environment: 'live' | 'mock';
  dataCoverage?: DataCoverage | null;
}

// ---------------------------------------------------------------------------
// Forecast
// ---------------------------------------------------------------------------

export interface TimeSeriesPoint {
  date: string;
  value: number;
  open?: number | null;
  high?: number | null;
  low?: number | null;
  close?: number | null;
  volume?: number | null;
}

export interface ForecastPoint {
  date: string;
  mean: number;
  lower80?: number | null;
  upper80?: number | null;
  lower95?: number | null;
  upper95?: number | null;
}

export interface ForecastRequest {
  asset: string;
  historicalStart: string;
  historicalEnd: string;
  horizonDays: number;
  modelId: string;
  includeConfidenceIntervals?: boolean;
  includeBacktestGroundTruth?: boolean;
  allowSimulatedFallback?: boolean;
}

export interface ForecastResult {
  runId: string;
  asset: string;
  modelId: string;
  modelName: string;
  methodKind: MethodKind;
  historicalStart: string;
  historicalEnd: string;
  horizonDays: number;
  historicalPoints: TimeSeriesPoint[];
  forecastPoints: ForecastPoint[];
  actualPoints?: TimeSeriesPoint[] | null;
  lastObservedValue: number;
  forecastEndpoint: number;
  percentChange: number;
  regimeAtOrigin?: RegimeType | null;
  isSimulated: boolean;
  status: 'completed' | 'failed';
  executionTimeMs: number;
  runTimestamp: string;
  warnings?: string[] | null;
  notes?: string | null;
}

export interface ForecastResponse {
  success: boolean;
  data?: ForecastResult;
  error?: string;
  message?: string;
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

export interface EvaluationMetrics {
  evaluation: 'held_out_tail' | 'post_origin';
  originDate: string;
  fromDate: string;
  toDate: string;
  horizonDays: number;
  observations: number;
  mae: number;
  rmse: number;
  mape?: number | null;
  directionalAccuracy?: number | null;
}

export interface SingleModelComparison {
  modelId: string;
  modelName: string;
  methodKind: MethodKind;
  status: 'completed' | 'simulated' | 'failed' | 'not_available';
  forecastPoints?: ForecastPoint[] | null;
  endpointValue?: number | null;
  percentChange?: number | null;
  /** Annualized volatility of the input window, in percent (not a forecast). */
  realizedVolAnnualized?: number | null;
  metrics?: EvaluationMetrics | null;
  metricsUnavailableReason?: string | null;
  errorMessage?: string | null;
  color: string;
}

export interface MultiModelCompareRequest {
  asset: string;
  historicalStart: string;
  historicalEnd: string;
  horizonDays: number;
  modelIds: string[];
  evaluationMode?: 'forward' | 'tail_holdout';
  allowSimulatedFallback?: boolean;
}

export interface MultiModelComparisonResult {
  runId: string;
  asset: string;
  horizonDays: number;
  models: SingleModelComparison[];
  historicalPoints: TimeSeriesPoint[];
  actualPoints?: TimeSeriesPoint[] | null;
  evaluationMode: 'held_out_tail' | 'post_origin' | 'none';
  evaluationOriginDate?: string | null;
  lastObservedValue: number;
  isSimulated: boolean;
  timestamp: string;
  warnings?: string[] | null;
}

export interface MultiModelCompareResponse {
  success: boolean;
  data?: MultiModelComparisonResult;
  error?: string;
}

// ---------------------------------------------------------------------------
// Regimes
// ---------------------------------------------------------------------------

export interface RegimeState {
  id: number;
  label: string;
  description: string;
  probability: number;
  meanVolatility?: number | null;
  meanDrawdown?: number | null;
}

export interface RegimeTimelineSpan {
  id: string;
  startDate: string;
  endDate: string;
  regime: RegimeType;
  stateId: number;
  durationDays: number;
  meanAnnualizedReturn: number;
  volatilityAnnualized: number;
}

export interface RegimeAnalysis {
  asset: string;
  currentRegime: RegimeType;
  currentStateId?: number | null;
  currentStateLabel?: string | null;
  confidence?: number | null;
  probabilities: { bull: number; bear: number; crisis: number };
  states: RegimeState[];
  durationDays: number;
  historicalTimeline: RegimeTimelineSpan[];
  timelineTruncated: boolean;
  transitionMatrix: { labels: RegimeType[]; matrix: number[][] };
  modelType: string;
  modelVersion?: string | null;
  isLeakageFree?: boolean | null;
  trainingPeriod?: string | null;
  evaluationWindowObservations?: number | null;
  lastUpdated: string;
  dataTimestamp: string;
  warnings?: string[] | null;
}

export interface RegimeAnalysisResponse {
  success: boolean;
  data?: RegimeAnalysis;
  error?: string;
}

// ---------------------------------------------------------------------------
// Risk
// ---------------------------------------------------------------------------

export interface RiskConventions {
  valueUnit: 'percent';
  lossSign: 'negative_return';
  horizonDays: number;
  annualizationDays: number;
  returnType: 'simple';
  confidenceLevels: number[];
  samplePeriod?: string | null;
  observationCount: number;
  note: string;
}

export interface VolatilityPoint {
  date: string;
  vol20d: number | null;
  vol60d: number | null;
}

export interface DrawdownPoint {
  date: string;
  drawdown: number;
  peak: number;
}

export interface RollingRiskPoint {
  date: string;
  var95: number | null;
  es95: number | null;
}

export interface ParametricRisk {
  var95: number;
  var99: number;
  cvar95: number;
  cvar99: number;
}

export interface GarchSummary {
  alpha: number;
  beta: number;
  persistence: number;
  unconditionalVolAnnualized: number;
  currentConditionalVolAnnualized: number;
  logLikelihood: number;
  converged: boolean;
}

export interface VarBacktestSummary {
  confidenceLevel: number;
  observations: number;
  exceptions: number;
  expectedExceptions: number;
  observedRate: number;
  kupiecPValue: number;
  christoffersenPValue: number;
  baselZone: string;
  window: number;
  warnings: string[];
}

export interface RiskMethodStatus {
  id: string;
  name: string;
  status: 'computed' | 'unavailable';
  reason?: string | null;
}

export interface RiskAnalysis {
  asset: string;
  calculationDate: string;
  observationCount: number;
  conventions: RiskConventions;
  realizedVol20d: number | null;
  realizedVol60d: number | null;
  realizedVol252d: number | null;
  ewmaVolAnnualized: number | null;
  maxDrawdown: number;
  currentDrawdown: number;
  var95: number;
  var99: number;
  cvar95: number;
  cvar99: number;
  parametricNormal?: ParametricRisk | null;
  parametricStudentT?: ParametricRisk | null;
  garch?: GarchSummary | null;
  backtest?: VarBacktestSummary | null;
  volatilitySeries: VolatilityPoint[];
  drawdownSeries: DrawdownPoint[];
  rollingRiskSeries: RollingRiskPoint[];
  methods: RiskMethodStatus[];
  isSimulated: boolean;
  warnings?: string[] | null;
}

export interface RiskAnalysisResponse {
  success: boolean;
  data?: RiskAnalysis;
  error?: string;
}

// ---------------------------------------------------------------------------
// Portfolio
//
// Weights are fractions in [0, 1] on both sides of the wire. Monetary values
// are USD. Performance is computed from corporate-action-adjusted closes, i.e.
// a total-return basis (``priceBasis`` states this on every response).
// ---------------------------------------------------------------------------

export type AllocationMode = 'weight' | 'quantity';

export interface PortfolioSummary {
  id: number;
  name: string;
  description?: string | null;
  currency: string;
  initialCapital: number;
  allocationMode: AllocationMode;
  inceptionDate?: string | null;
  isDefault: boolean;
  holdingsCount: number;
  createdAt: string;
  updatedAt: string;
}

export interface PortfolioHolding {
  symbol: string;
  name: string;
  assetClass: string;
  currency: string;
  quantity: number;
  /** Current weight as a fraction (drifts with prices, never rebalanced). */
  weight: number;
  targetWeight?: number | null;
  /** Latest raw close, for display. */
  price: number;
  /** Adjusted close actually used for valuation. */
  valuationPrice: number;
  marketValue: number;
  priceDate?: string | null;
  dataStatus?: string | null;
}

export interface PortfolioValuePoint {
  date: string;
  value: number;
  cumulativeReturnPct: number;
}

export interface PortfolioPerformance {
  priceBasis: 'adjusted_close_total_return';
  returnType: 'simple_daily';
  initialCapital: number;
  cashBalance: number;
  totalValue: number;
  investedValue: number;
  totalReturnPct: number;
  annualizedReturnPct?: number | null;
  annualizedVolatilityPct?: number | null;
  maxDrawdownPct?: number | null;
  bestDayPct?: number | null;
  worstDayPct?: number | null;
  inceptionDate: string;
  valuationDate: string;
  observationCount: number;
  seriesTruncated: boolean;
}

export interface PortfolioAnalytics {
  portfolio: PortfolioSummary;
  holdings: PortfolioHolding[];
  performance: PortfolioPerformance;
  series: PortfolioValuePoint[];
  dataSource: string;
  dataAsOf?: string | null;
  warnings: string[];
  isSimulated: boolean;
}

export interface ReturnDistribution {
  minPct: number;
  maxPct: number;
  meanPct: number;
  medianPct: number;
  skew?: number | null;
  excessKurtosis?: number | null;
  positiveDays: number;
  negativeDays: number;
  zeroDays: number;
  bins: number[];
  counts: number[];
}

export interface DiversificationSummary {
  averagePairwiseCorrelation?: number | null;
  weightedAverageAssetVolPct?: number | null;
  diversificationBenefitPct?: number | null;
  /** Positive decimal losses, as returned by the Risk Engine. */
  weightedStandaloneVar95?: number | null;
  portfolioVar95?: number | null;
  diversificationBenefitVar95?: number | null;
  largestWeight?: number | null;
  herfindahlIndex?: number | null;
  method: string;
}

export interface PortfolioRiskAnalysis {
  portfolioId: number;
  portfolioName: string;
  calculationDate: string;
  currency: string;
  observationCount: number;
  valueUnit: 'percent';
  lossSign: 'negative_return';
  horizonDays: number;
  annualizationDays: number;
  returnType: 'simple';
  returnBasis: 'adjusted_close_total_return';
  confidenceLevels: number[];
  samplePeriod?: string | null;
  note: string;
  realizedVol20d?: number | null;
  realizedVol60d?: number | null;
  realizedVol252d?: number | null;
  ewmaVolAnnualized?: number | null;
  maxDrawdownPct?: number | null;
  currentDrawdownPct?: number | null;
  var95?: number | null;
  var99?: number | null;
  cvar95?: number | null;
  cvar99?: number | null;
  parametricNormal?: ParametricRisk | null;
  parametricStudentT?: ParametricRisk | null;
  garch?: GarchSummary | null;
  backtest?: VarBacktestSummary | null;
  distribution?: ReturnDistribution | null;
  diversification?: DiversificationSummary | null;
  rollingRiskSeries: RollingRiskPoint[];
  methods: RiskMethodStatus[];
  warnings: string[];
}

export interface HoldingInput {
  symbol: string;
  weight?: number;
  quantity?: number;
}

export interface PortfolioCreateRequest {
  name: string;
  description?: string;
  currency?: string;
  initialCapital: number;
  allocationMode: AllocationMode;
  inceptionDate?: string;
  holdings: HoldingInput[];
}

export interface PortfolioUpdateRequest {
  name?: string;
  description?: string;
  initialCapital?: number;
  allocationMode?: AllocationMode;
  inceptionDate?: string;
  holdings?: HoldingInput[];
}

export interface PortfolioListResponse {
  success: boolean;
  portfolios: PortfolioSummary[];
  defaultPortfolioId?: number | null;
  count: number;
  supportedAssets: string[];
}

export interface PortfolioResponse {
  success: boolean;
  data?: PortfolioSummary | null;
  warnings: string[];
}

export interface PortfolioAnalyticsResponse {
  success: boolean;
  data?: PortfolioAnalytics | null;
}

export interface PortfolioRiskResponse {
  success: boolean;
  data?: PortfolioRiskAnalysis | null;
}

export interface DeletePortfolioResponse {
  success: boolean;
  deletedId: number;
}

// ---------------------------------------------------------------------------
// Reports
//
// A report is a composition of results the application already produced. Any
// section that could not be produced carries ``available: false`` and a reason
// instead of placeholder values.
// ---------------------------------------------------------------------------

export interface ReportProvenance {
  dataSource: string;
  dataAsOf?: string | null;
  isStale: boolean;
  databaseConfigured: boolean;
  observationCount: number;
  assetCount: number;
  marketDataWarnings: string[];
}

export interface ReportForecastSection {
  available: boolean;
  reason?: string | null;
  fallbackReason?: string | null;
  asset?: string | null;
  modelId?: string | null;
  modelName?: string | null;
  methodKind?: string | null;
  horizonDays?: number | null;
  lastObservedValue?: number | null;
  forecastEndpoint?: number | null;
  percentChange?: number | null;
  historicalStart?: string | null;
  historicalEnd?: string | null;
  runTimestamp?: string | null;
  isSimulated: boolean;
  warnings: string[];
}

export interface ReportRegimeSection {
  available: boolean;
  reason?: string | null;
  asset?: string | null;
  currentRegime?: RegimeType | null;
  currentStateLabel?: string | null;
  confidence?: number | null;
  probabilities?: { bull: number; bear: number; crisis: number } | null;
  durationDays?: number | null;
  modelVersion?: string | null;
  trainingPeriod?: string | null;
  dataTimestamp?: string | null;
  warnings: string[];
}

export interface ReportModelRow {
  modelId: string;
  modelName: string;
  status: string;
  metrics?: EvaluationMetrics | null;
  unavailableReason?: string | null;
}

export interface ReportComparisonSection {
  available: boolean;
  reason?: string | null;
  asset?: string | null;
  evaluationMode?: string | null;
  evaluationOriginDate?: string | null;
  horizonDays?: number | null;
  models: ReportModelRow[];
  warnings: string[];
}

export interface ReportDocument {
  reportId: string;
  generatedAt: string;
  title: string;
  portfolio: PortfolioAnalytics;
  risk?: PortfolioRiskAnalysis | null;
  riskUnavailableReason?: string | null;
  forecast: ReportForecastSection;
  regime: ReportRegimeSection;
  comparison: ReportComparisonSection;
  provenance: ReportProvenance;
  warnings: string[];
  limitations: string[];
}

export interface ReportResponse {
  success: boolean;
  data: ReportDocument;
}

// ---------------------------------------------------------------------------
// Assistant (internal endpoint; the user-facing workspace is Reports)
// ---------------------------------------------------------------------------

export interface AssistantChatRequest {
  message: string;
  context: {
    asset: string;
    modelId: string;
    horizonDays: number;
    currentRegime?: string;
    lastPrice?: number;
    forecastEndpoint?: number;
    percentChange?: number;
  };
  conversationHistory: Array<{ role: 'user' | 'assistant'; content: string }>;
}

export interface AssistantChatResponse {
  success: boolean;
  reply: string;
  suggestions?: string[];
  isSimulated: boolean;
  error?: string;
}

export interface AssistantMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: string;
  isSimulated?: boolean;
  contextAsset?: string;
  contextModel?: string;
  suggestions?: string[];
}

// ---------------------------------------------------------------------------
// Errors (unified backend envelope)
// ---------------------------------------------------------------------------

export interface ApiErrorDetail {
  code: string;
  message: string;
  details?: unknown;
}

export interface ApiErrorBody {
  error: ApiErrorDetail;
}
