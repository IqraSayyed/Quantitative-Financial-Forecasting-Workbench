// Core Domain Types for Regime-Aware Forecasting & Risk Analytics

export type RegimeType = 'Bull' | 'Bear' | 'Crisis' | 'Unverified';

export interface TimeSeriesPoint {
  date: string;
  value: number;
  open?: number;
  high?: number;
  low?: number;
  close?: number;
  volume?: number;
}

export interface ForecastPoint {
  date: string;
  mean: number;
  lower80?: number;
  upper80?: number;
  lower95?: number;
  upper95?: number;
}

export interface AssetMetadata {
  symbol: string;
  name: string;
  assetClass: 'Equities' | 'Index' | 'Crypto' | 'Commodity';
  historicalStart: string;
  historicalEnd: string;
  observationCount: number;
  frequency: string;
  lastClose: number;
  currency: string;
  dataQualityAudit: {
    missingBars: number;
    splitAdjusted: boolean;
    dividendAdjusted: boolean;
    verificationStatus: 'VERIFIED' | 'WARNING' | 'UNVERIFIED';
  };
}

export type ModelStatus = 'available' | 'simulated' | 'unverified' | 'not_available';

export interface ModelCapability {
  id: string;
  name: string;
  shortName: string;
  category: 'Foundation' | 'General Fine-Tune' | 'Regime Expert' | 'Ensemble Mixture';
  description: string;
  status: ModelStatus;
  adapterIdentifier?: string;
  loraRank?: number;
  loraAlpha?: number;
  supportedHorizons: number[];
  trainWindow?: string;
  expertTargetRegime?: RegimeType;
}

export interface ForecastResult {
  runId: string;
  asset: string;
  modelId: string;
  modelName: string;
  historicalStart: string;
  historicalEnd: string;
  horizonDays: number;
  historicalPoints: TimeSeriesPoint[];
  forecastPoints: ForecastPoint[];
  actualPoints?: TimeSeriesPoint[]; // Backtesting validation ground truth if evaluating past period
  lastObservedValue: number;
  forecastEndpoint: number;
  percentChange: number;
  regimeAtOrigin?: RegimeType;
  isSimulated: boolean;
  status: 'completed' | 'failed';
  executionTimeMs: number;
  runTimestamp: string;
  warnings?: string[];
  notes?: string;
}

export interface SingleModelComparison {
  modelId: string;
  modelName: string;
  status: 'completed' | 'simulated' | 'failed' | 'not_available';
  forecastPoints?: ForecastPoint[];
  endpointValue?: number;
  percentChange?: number;
  predictedVolAnnualized?: number;
  errorMessage?: string;
  color: string;
}

export interface MultiModelComparisonResult {
  runId: string;
  asset: string;
  horizonDays: number;
  models: SingleModelComparison[];
  historicalPoints: TimeSeriesPoint[];
  lastObservedValue: number;
  isSimulated: boolean;
  timestamp: string;
}

export interface RegimeTimelineSpan {
  id: string;
  startDate: string;
  endDate: string;
  regime: RegimeType;
  durationDays: number;
  meanAnnualizedReturn: number;
  volatilityAnnualized: number;
}

export interface RegimeAnalysis {
  asset: string;
  currentRegime: RegimeType;
  probabilities: {
    bull: number;
    bear: number;
    crisis: number;
  };
  durationDays: number;
  historicalTimeline: RegimeTimelineSpan[];
  transitionMatrix: {
    labels: RegimeType[];
    matrix: number[][]; // [from][to]
  };
  modelType: string;
  lastUpdated: string;
  dataTimestamp: string;
  warnings?: string[];
}

export interface RiskAnalysis {
  asset: string;
  realizedVol20d: number;
  realizedVol60d: number;
  realizedVol252d: number;
  maxDrawdown: number;
  currentDrawdown: number;
  var95: number;
  var99: number;
  cvar95: number;
  cvar99: number;
  volatilitySeries: Array<{ date: string; vol20d: number; vol60d: number }>;
  drawdownSeries: Array<{ date: string; drawdown: number; peak: number }>;
  isSimulated: boolean;
  calculationDate: string;
  observationCount: number;
  warnings?: string[];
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

export type WorkspaceTab = 'research' | 'models' | 'regimes-risk';
