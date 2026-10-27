import type {
  CapabilitiesResponse,
  ForecastRequest,
  ForecastResponse,
  HealthResponse,
  MultiModelCompareRequest,
  MultiModelCompareResponse,
  RegimeAnalysisResponse,
  RiskAnalysisResponse,
  AssistantChatRequest,
  AssistantChatResponse
} from './types';
import {
  SUPPORTED_ASSETS,
  SUPPORTED_MODELS,
  generateForecastResult,
  generateMultiModelComparison,
  generateRegimeAnalysis,
  generateRiskAnalysis,
  generateAssistantReply
} from './mockData';

export type AppDataMode = 'mock' | 'live';

export interface ApiClientConfig {
  baseUrl: string;
  mode: AppDataMode;
  simulatedLatencyMs: number;
}

class ApiClient {
  private config: ApiClientConfig = {
    baseUrl: 'http://localhost:8000',
    mode: 'mock',
    simulatedLatencyMs: 250
  };

  constructor() {
    const savedMode = localStorage.getItem('quant_data_mode') as AppDataMode | null;
    const savedBaseUrl = localStorage.getItem('quant_backend_url');
    if (savedMode === 'live' || savedMode === 'mock') {
      this.config.mode = savedMode;
    }
    if (savedBaseUrl) {
      this.config.baseUrl = savedBaseUrl;
    }
  }

  public getConfig(): ApiClientConfig {
    return { ...this.config };
  }

  public setMode(mode: AppDataMode) {
    this.config.mode = mode;
    localStorage.setItem('quant_data_mode', mode);
  }

  public setBaseUrl(url: string) {
    this.config.baseUrl = url.replace(/\/+$/, '');
    localStorage.setItem('quant_backend_url', this.config.baseUrl);
  }

  public setSimulatedLatency(ms: number) {
    this.config.simulatedLatencyMs = ms;
  }

  private async delay(): Promise<void> {
    if (this.config.simulatedLatencyMs > 0) {
      await new Promise(resolve => setTimeout(resolve, this.config.simulatedLatencyMs));
    }
  }

  /**
   * Health Check: Actual verification of backend connectivity
   */
  public async checkHealth(): Promise<HealthResponse> {
    if (this.config.mode === 'mock') {
      await this.delay();
      return {
        status: 'ok',
        version: '1.0.0-mock',
        backend: 'Deterministic In-Browser Research Engine',
        databaseConnected: false,
        timesfmModelLoaded: false,
        availableAdapters: ['general', 'bull', 'bear', 'crisis', 'moe_router'],
        serverTime: new Date().toISOString()
      };
    }

    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 4000);
      const res = await fetch(`${this.config.baseUrl}/api/health`, {
        signal: controller.signal
      });
      clearTimeout(timeoutId);

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}: ${res.statusText}`);
      }
      return await res.json();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Connection failed';
      throw new Error(`Backend connection error: ${msg}. Is the FastAPI server running at ${this.config.baseUrl}?`);
    }
  }

  /**
   * GET /api/forecast/capabilities
   */
  public async getCapabilities(): Promise<CapabilitiesResponse> {
    if (this.config.mode === 'mock') {
      await this.delay();
      return {
        models: SUPPORTED_MODELS,
        supportedAssets: SUPPORTED_ASSETS,
        defaultAsset: 'SPY',
        maxHorizonDays: 90,
        environment: 'mock'
      };
    }

    try {
      const res = await fetch(`${this.config.baseUrl}/api/forecast/capabilities`);
      if (!res.ok) throw new Error(`Capabilities request failed: ${res.statusText}`);
      return await res.json();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Unknown error';
      throw new Error(`Failed to fetch model capabilities from live backend: ${msg}`);
    }
  }

  /**
   * POST /api/forecast
   */
  public async runForecast(req: ForecastRequest): Promise<ForecastResponse> {
    if (this.config.mode === 'mock') {
      await this.delay();
      try {
        const result = generateForecastResult(
          req.asset,
          req.modelId,
          req.horizonDays,
          req.historicalStart,
          req.historicalEnd
        );
        return { success: true, data: result };
      } catch (err: unknown) {
        return {
          success: false,
          error: err instanceof Error ? err.message : 'Mock forecast calculation failed'
        };
      }
    }

    try {
      const res = await fetch(`${this.config.baseUrl}/api/forecast`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req)
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
      }
      return await res.json();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Forecast request failed';
      // In live mode, NEVER silently switch to mock data!
      return {
        success: false,
        error: `Live forecast execution error: ${msg}`
      };
    }
  }

  /**
   * POST /api/forecast/compare
   */
  public async compareModels(req: MultiModelCompareRequest): Promise<MultiModelCompareResponse> {
    if (this.config.mode === 'mock') {
      await this.delay();
      try {
        const data = generateMultiModelComparison(
          req.asset,
          req.modelIds,
          req.horizonDays,
          req.historicalStart,
          req.historicalEnd
        );
        return { success: true, data };
      } catch (err: unknown) {
        return {
          success: false,
          error: err instanceof Error ? err.message : 'Comparison calculation failed'
        };
      }
    }

    try {
      const res = await fetch(`${this.config.baseUrl}/api/forecast/compare`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req)
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
      }
      return await res.json();
    } catch (err: unknown) {
      return {
        success: false,
        error: `Live comparison failed: ${err instanceof Error ? err.message : 'Error'}`
      };
    }
  }

  /**
   * GET /api/analysis/regimes?asset={asset}
   */
  public async getRegimeAnalysis(asset: string): Promise<RegimeAnalysisResponse> {
    if (this.config.mode === 'mock') {
      await this.delay();
      try {
        const data = generateRegimeAnalysis(asset);
        return { success: true, data };
      } catch (err: unknown) {
        return {
          success: false,
          error: err instanceof Error ? err.message : 'Regime analysis failed'
        };
      }
    }

    try {
      const res = await fetch(`${this.config.baseUrl}/api/analysis/regimes?asset=${encodeURIComponent(asset)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
      return await res.json();
    } catch (err: unknown) {
      return {
        success: false,
        error: `Failed to load regime analysis from live backend: ${err instanceof Error ? err.message : 'Error'}`
      };
    }
  }

  /**
   * GET /api/analysis/risk?asset={asset}
   */
  public async getRiskAnalysis(asset: string): Promise<RiskAnalysisResponse> {
    if (this.config.mode === 'mock') {
      await this.delay();
      try {
        const data = generateRiskAnalysis(asset);
        return { success: true, data };
      } catch (err: unknown) {
        return {
          success: false,
          error: err instanceof Error ? err.message : 'Risk analysis failed'
        };
      }
    }

    try {
      const res = await fetch(`${this.config.baseUrl}/api/analysis/risk?asset=${encodeURIComponent(asset)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
      return await res.json();
    } catch (err: unknown) {
      return {
        success: false,
        error: `Failed to load risk analysis from live backend: ${err instanceof Error ? err.message : 'Error'}`
      };
    }
  }

  /**
   * POST /api/assistant/chat
   */
  public async sendAssistantMessage(req: AssistantChatRequest): Promise<AssistantChatResponse> {
    if (this.config.mode === 'mock') {
      await this.delay();
      const res = generateAssistantReply(req.message, req.context);
      return {
        success: true,
        reply: res.reply,
        suggestions: res.suggestions,
        isSimulated: true
      };
    }

    try {
      const res = await fetch(`${this.config.baseUrl}/api/assistant/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req)
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
      return await res.json();
    } catch (err: unknown) {
      return {
        success: false,
        reply: '',
        isSimulated: false,
        error: `Assistant live request failed: ${err instanceof Error ? err.message : 'Unknown error'}`
      };
    }
  }
}

export const apiClient = new ApiClient();
