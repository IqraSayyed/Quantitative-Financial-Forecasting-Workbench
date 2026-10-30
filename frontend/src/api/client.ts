import type {
  AssetsResponse,
  AssistantChatRequest,
  AssistantChatResponse,
  CapabilitiesResponse,
  DeletePortfolioResponse,
  ForecastRequest,
  ForecastResult,
  HealthResponse,
  MultiModelCompareRequest,
  MultiModelComparisonResult,
  PortfolioAnalyticsResponse,
  PortfolioCreateRequest,
  PortfolioListResponse,
  PortfolioResponse,
  PortfolioRiskResponse,
  PortfolioUpdateRequest,
  ReadinessResponse,
  RegimeAnalysis,
  ReportResponse,
  RiskAnalysis,
} from '../types';

// The client talks to the FastAPI backend and nothing else. There is no mock
// mode: when the backend or a model is unavailable, the resulting error is
// surfaced to the UI. Synthetic fixtures live in test files only.

export interface ApiClientConfig {
  baseUrl: string;
  timeoutMs: number;
}

/** Error raised for every failed request; safe to display in the UI. */
export class ApiClientError extends Error {
  readonly code: string;
  readonly status: number | null;
  readonly details?: unknown;

  constructor(message: string, code = 'request_failed', status: number | null = null, details?: unknown) {
    super(message);
    this.name = 'ApiClientError';
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

// `import.meta.env` is provided by Vite; guard so the module can also be
// imported by the Vitest runner without a bundler transform.
const ENV: Record<string, string | undefined> =
  (import.meta as ImportMeta & { env?: Record<string, string | undefined> }).env ?? {};

const DEFAULT_BASE_URL = ENV.VITE_API_BASE_URL?.trim() || 'http://localhost:8000';
const DEFAULT_TIMEOUT_MS = Number(ENV.VITE_API_TIMEOUT_MS ?? 20000);

const BASE_URL_STORAGE_KEY = 'quant_backend_url';

function readStorage(key: string): string | null {
  try {
    return globalThis.localStorage?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    globalThis.localStorage?.setItem(key, value);
  } catch {
    // Storage can be unavailable (private mode); configuration still applies
    // to the in-memory client instance.
  }
}

function stripTrailingSlash(value: string): string {
  return value.replace(/\/+$/, '');
}

class ApiClient {
  private config: ApiClientConfig = {
    baseUrl: DEFAULT_BASE_URL,
    timeoutMs: Number.isFinite(DEFAULT_TIMEOUT_MS) ? DEFAULT_TIMEOUT_MS : 20000,
  };

  constructor() {
    const savedBaseUrl = readStorage(BASE_URL_STORAGE_KEY);
    if (savedBaseUrl) {
      this.config.baseUrl = stripTrailingSlash(savedBaseUrl);
    }
  }

  public getConfig(): ApiClientConfig {
    return { ...this.config };
  }

  public setBaseUrl(url: string): void {
    this.config.baseUrl = stripTrailingSlash(url.trim());
    writeStorage(BASE_URL_STORAGE_KEY, this.config.baseUrl);
  }

  public setTimeoutMs(timeoutMs: number): void {
    this.config.timeoutMs = Math.max(100, timeoutMs);
  }

  public getBaseUrlSource(): 'env' | 'localStorage' {
    return readStorage(BASE_URL_STORAGE_KEY) ? 'localStorage' : 'env';
  }

  // -------------------------------------------------------------------
  // Transport
  // -------------------------------------------------------------------

  private async request<T>(path: string, init: RequestInit = {}, externalSignal?: AbortSignal): Promise<T> {
    const controller = new AbortController();
    const timeout = globalThis.setTimeout(() => controller.abort(), this.config.timeoutMs);

    const onExternalAbort = () => controller.abort();
    if (externalSignal?.aborted) controller.abort();
    externalSignal?.addEventListener('abort', onExternalAbort);

    try {
      const response = await fetch(`${this.config.baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
        headers: {
          Accept: 'application/json',
          ...(init.body ? { 'Content-Type': 'application/json' } : {}),
          ...(init.headers ?? {}),
        },
      });

      const raw = await response.text();
      let parsed: unknown = null;
      if (raw) {
        try {
          parsed = JSON.parse(raw);
        } catch {
          throw new ApiClientError(
            'The backend returned a response that is not valid JSON.',
            'invalid_json',
            response.status,
          );
        }
      }

      if (!response.ok) {
        const envelope = parsed as { error?: { code?: string; message?: string; details?: unknown } } | null;
        throw new ApiClientError(
          envelope?.error?.message || `Request failed with HTTP ${response.status}.`,
          envelope?.error?.code || `http_${response.status}`,
          response.status,
          envelope?.error?.details,
        );
      }

      if (parsed === null) {
        throw new ApiClientError('The backend returned an empty response.', 'empty_response', response.status);
      }
      return parsed as T;
    } catch (error) {
      if (error instanceof ApiClientError) throw error;
      if (error instanceof DOMException && error.name === 'AbortError') {
        if (externalSignal?.aborted) {
          throw new ApiClientError('Request cancelled.', 'aborted', null);
        }
        throw new ApiClientError(
          `The backend did not respond within ${this.config.timeoutMs} ms.`,
          'timeout',
          null,
        );
      }
      throw new ApiClientError(
        `Cannot reach the backend at ${this.config.baseUrl}. Is the FastAPI server running?`,
        'network_error',
        null,
      );
    } finally {
      globalThis.clearTimeout(timeout);
      externalSignal?.removeEventListener('abort', onExternalAbort);
    }
  }

  /** Unwraps the `{success, data}` envelope every domain endpoint returns. */
  private unwrap<T>(response: { success?: boolean; data?: T | null; error?: string }, fallback: string): T {
    if (!response.success || !response.data) {
      throw new ApiClientError(response.error || fallback, 'empty_result', 200);
    }
    return response.data;
  }

  // -------------------------------------------------------------------
  // System
  // -------------------------------------------------------------------

  public async getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    return this.request<HealthResponse>('/api/health', {}, signal);
  }

  public async getReadiness(signal?: AbortSignal): Promise<ReadinessResponse> {
    return this.request<ReadinessResponse>('/api/readiness', {}, signal);
  }

  public async getAssets(signal?: AbortSignal): Promise<AssetsResponse> {
    return this.request<AssetsResponse>('/api/assets', {}, signal);
  }

  public async getCapabilities(signal?: AbortSignal): Promise<CapabilitiesResponse> {
    return this.request<CapabilitiesResponse>('/api/forecast/capabilities', {}, signal);
  }

  // -------------------------------------------------------------------
  // Portfolio
  // -------------------------------------------------------------------

  public async listPortfolios(signal?: AbortSignal): Promise<PortfolioListResponse> {
    return this.request<PortfolioListResponse>('/api/portfolios', {}, signal);
  }

  public async createPortfolio(
    req: PortfolioCreateRequest,
    signal?: AbortSignal,
  ): Promise<PortfolioResponse> {
    return this.request<PortfolioResponse>(
      '/api/portfolios',
      { method: 'POST', body: JSON.stringify(req) },
      signal,
    );
  }

  public async updatePortfolio(
    portfolioId: number,
    req: PortfolioUpdateRequest,
    signal?: AbortSignal,
  ): Promise<PortfolioResponse> {
    return this.request<PortfolioResponse>(
      `/api/portfolios/${portfolioId}`,
      { method: 'PATCH', body: JSON.stringify(req) },
      signal,
    );
  }

  public async deletePortfolio(
    portfolioId: number,
    signal?: AbortSignal,
  ): Promise<DeletePortfolioResponse> {
    return this.request<DeletePortfolioResponse>(
      `/api/portfolios/${portfolioId}`,
      { method: 'DELETE' },
      signal,
    );
  }

  public async getPortfolioAnalytics(
    portfolioId: number,
    signal?: AbortSignal,
  ): Promise<PortfolioAnalyticsResponse> {
    return this.request<PortfolioAnalyticsResponse>(
      `/api/portfolios/${portfolioId}/analytics`,
      {},
      signal,
    );
  }

  public async getPortfolioRisk(
    portfolioId: number,
    signal?: AbortSignal,
  ): Promise<PortfolioRiskResponse> {
    return this.request<PortfolioRiskResponse>(`/api/portfolios/${portfolioId}/risk`, {}, signal);
  }

  // -------------------------------------------------------------------
  // Research
  // -------------------------------------------------------------------

  public async runForecast(req: ForecastRequest, signal?: AbortSignal): Promise<ForecastResult> {
    const response = await this.request<{ success: boolean; data?: ForecastResult; error?: string }>(
      '/api/forecast',
      { method: 'POST', body: JSON.stringify(req) },
      signal,
    );
    return this.unwrap<ForecastResult>(response, 'Forecast execution failed.');
  }

  public async compareModels(
    req: MultiModelCompareRequest,
    signal?: AbortSignal,
  ): Promise<MultiModelComparisonResult> {
    const response = await this.request<{
      success: boolean;
      data?: MultiModelComparisonResult;
      error?: string;
    }>('/api/forecast/compare', { method: 'POST', body: JSON.stringify(req) }, signal);
    return this.unwrap<MultiModelComparisonResult>(response, 'Model comparison failed.');
  }

  public async getRegimeAnalysis(asset: string, signal?: AbortSignal): Promise<RegimeAnalysis> {
    const response = await this.request<{ success: boolean; data?: RegimeAnalysis; error?: string }>(
      `/api/analysis/regimes?asset=${encodeURIComponent(asset)}`,
      {},
      signal,
    );
    return this.unwrap<RegimeAnalysis>(response, 'Regime analysis failed.');
  }

  public async getRiskAnalysis(asset: string, signal?: AbortSignal): Promise<RiskAnalysis> {
    const response = await this.request<{ success: boolean; data?: RiskAnalysis; error?: string }>(
      `/api/analysis/risk?asset=${encodeURIComponent(asset)}`,
      {},
      signal,
    );
    return this.unwrap<RiskAnalysis>(response, 'Risk analysis failed.');
  }

  // -------------------------------------------------------------------
  // Reports
  // -------------------------------------------------------------------

  public async getReport(
    portfolioId: number,
    horizonDays = 30,
    signal?: AbortSignal,
  ): Promise<ReportResponse> {
    return this.request<ReportResponse>(
      `/api/reports/${portfolioId}?horizonDays=${encodeURIComponent(horizonDays)}`,
      {},
      signal,
    );
  }

  // -------------------------------------------------------------------
  // Assistant (retained internal endpoint; not a workspace)
  // -------------------------------------------------------------------

  public async sendAssistantMessage(
    req: AssistantChatRequest,
    signal?: AbortSignal,
  ): Promise<AssistantChatResponse> {
    return this.request<AssistantChatResponse>(
      '/api/assistant/chat',
      { method: 'POST', body: JSON.stringify(req) },
      signal,
    );
  }
}

export const apiClient = new ApiClient();

/** Human-readable helper used by every panel's error state. */
export function describeError(error: unknown): string {
  if (error instanceof ApiClientError) return error.message;
  if (error instanceof Error) return error.message;
  return 'Unexpected error.';
}
