import type {
  ForecastResult,
  ModelCapability,
  MultiModelComparisonResult,
  RegimeAnalysis,
  RiskAnalysis,
  AssetMetadata
} from '../types';

// API Request and Response Schemas matching the proposed integration contract

export interface HealthResponse {
  status: 'ok' | 'degraded';
  version: string;
  backend: string;
  databaseConnected: boolean;
  timesfmModelLoaded: boolean;
  availableAdapters: string[];
  serverTime: string;
}

export interface CapabilitiesResponse {
  models: ModelCapability[];
  supportedAssets: AssetMetadata[];
  defaultAsset: string;
  maxHorizonDays: number;
  environment: 'live' | 'mock';
}

export interface ForecastRequest {
  asset: string;
  historicalStart: string;
  historicalEnd: string;
  horizonDays: number;
  modelId: string;
  includeConfidenceIntervals?: boolean;
  includeBacktestGroundTruth?: boolean;
}

export interface ForecastResponse {
  success: boolean;
  data?: ForecastResult;
  error?: string;
  message?: string;
}

export interface MultiModelCompareRequest {
  asset: string;
  historicalStart: string;
  historicalEnd: string;
  horizonDays: number;
  modelIds: string[];
}

export interface MultiModelCompareResponse {
  success: boolean;
  data?: MultiModelComparisonResult;
  error?: string;
}

export interface RegimeAnalysisResponse {
  success: boolean;
  data?: RegimeAnalysis;
  error?: string;
}

export interface RiskAnalysisResponse {
  success: boolean;
  data?: RiskAnalysis;
  error?: string;
}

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
