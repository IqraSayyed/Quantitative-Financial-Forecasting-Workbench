import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiClientError, apiClient, describeError } from './client';
import { installBackend, installOfflineBackend, jsonResponse, ok, failure } from '../test/backend';
import {
  TEST_PORTFOLIO_ANALYTICS,
  TEST_PORTFOLIO_RISK,
  TEST_PORTFOLIOS,
  TEST_REPORT,
} from '../test/fixtures';

const BASE = 'http://api.test';

const assetsPayload = {
  assets: [
    {
      symbol: 'AAPL',
      name: 'Apple Inc.',
      assetClass: 'Equities',
      historicalStart: '2020-01-01',
      historicalEnd: '2024-03-28',
      observationCount: 1000,
      frequency: '1D (Daily Close)',
      lastClose: 170.5,
      currency: 'USD',
      dataQualityAudit: {
        missingBars: 0,
        splitAdjusted: true,
        dividendAdjusted: true,
        verificationStatus: 'VERIFIED',
        notes: [],
      },
    },
  ],
  defaultAsset: 'AAPL',
  count: 1,
  dataCoverage: {
    source: 'postgres',
    databaseConfigured: true,
    databaseReachable: true,
    asOf: '2024-03-28',
    staleAfterDays: 7,
    isStale: false,
    assetCount: 1,
    observationCount: 1000,
    warnings: [],
  },
};

beforeEach(() => {
  apiClient.setBaseUrl(BASE);
  apiClient.setTimeoutMs(2000);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('transport', () => {
  it('parses a successful response and calls the configured base URL', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(assetsPayload));
    vi.stubGlobal('fetch', fetchMock);

    const result = await apiClient.getAssets();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(`${BASE}/api/assets`);
    expect(result.defaultAsset).toBe('AAPL');
    expect(result.assets[0].symbol).toBe('AAPL');
  });

  it('surfaces the backend error envelope as a typed error', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(() =>
        Promise.resolve(
          jsonResponse(
            {
              error: {
                code: 'asset_not_found',
                message: "Asset 'XYZ' is not in the supported asset universe.",
                details: { asset: 'XYZ' },
              },
            },
            404,
          ),
        ),
      ),
    );

    await expect(apiClient.getRegimeAnalysis('XYZ')).rejects.toMatchObject({
      name: 'ApiClientError',
      code: 'asset_not_found',
      status: 404,
    });

    try {
      await apiClient.getRegimeAnalysis('XYZ');
    } catch (error) {
      expect(describeError(error)).toContain('not in the supported asset universe');
    }
  });

  it('rejects non-JSON bodies instead of guessing', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('<html>oops</html>', { status: 200 })));

    await expect(apiClient.getHealth()).rejects.toMatchObject({ code: 'invalid_json' });
  });

  it('reports unreachable backends with a useful message', async () => {
    installOfflineBackend();

    await expect(apiClient.getHealth()).rejects.toBeInstanceOf(ApiClientError);
    try {
      await apiClient.getHealth();
    } catch (error) {
      expect(describeError(error)).toContain(BASE);
    }
  });

  it('times out rather than hanging', async () => {
    apiClient.setTimeoutMs(50);
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
          }),
      ),
    );

    await expect(apiClient.getAssets()).rejects.toMatchObject({ code: 'timeout' });
  });

  it('honours an external abort signal', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
          }),
      ),
    );

    const controller = new AbortController();
    const request = apiClient.getRiskAnalysis('AAPL', controller.signal);
    controller.abort();

    await expect(request).rejects.toMatchObject({ code: 'aborted' });
  });

  it('never substitutes synthetic values when the backend fails', async () => {
    installBackend({
      'POST /api/forecast': failure('model_not_available', 'TimesFM weights are not loaded.', 503),
    });

    await expect(
      apiClient.runForecast({
        asset: 'AAPL',
        historicalStart: '2023-01-01',
        historicalEnd: '2024-01-01',
        horizonDays: 10,
        modelId: 'timesfm-base',
      }),
    ).rejects.toMatchObject({ code: 'model_not_available' });
  });

  it('rejects an empty success envelope instead of returning undefined data', async () => {
    installBackend({ 'GET /api/analysis/regimes': ok({ success: true, data: null }) });

    await expect(apiClient.getRegimeAnalysis('AAPL')).rejects.toMatchObject({ code: 'empty_result' });
  });
});

describe('portfolio endpoints', () => {
  it('lists portfolios with the predefined default id', async () => {
    const { calls } = installBackend({ 'GET /api/portfolios': ok(TEST_PORTFOLIOS) });

    const response = await apiClient.listPortfolios();

    expect(calls[0]).toMatchObject({ method: 'GET', path: '/api/portfolios' });
    expect(response.defaultPortfolioId).toBe(1);
    expect(response.portfolios[0].name).toBe('Core Growth Paper Portfolio');
    expect(response.supportedAssets).toContain('SPY');
  });

  it('creates a portfolio with weights as fractions', async () => {
    const { calls } = installBackend({
      'POST /api/portfolios': ok({
        success: true,
        data: { ...TEST_PORTFOLIOS.portfolios[1], name: 'New Book' },
        warnings: [],
      }),
    });

    const created = await apiClient.createPortfolio({
      name: 'New Book',
      initialCapital: 50000,
      allocationMode: 'weight',
      holdings: [{ symbol: 'SPY', weight: 0.7 }],
    });

    expect(created.data?.name).toBe('New Book');
    expect(calls[0].method).toBe('POST');
    expect(calls[0].body).toMatchObject({
      name: 'New Book',
      initialCapital: 50000,
      allocationMode: 'weight',
      holdings: [{ symbol: 'SPY', weight: 0.7 }],
    });
  });

  it('patches holdings and deletes portfolios', async () => {
    const { calls } = installBackend({
      'PATCH /api/portfolios/2': ok({ success: true, data: TEST_PORTFOLIOS.portfolios[1], warnings: [] }),
      'DELETE /api/portfolios/2': ok({ success: true, deletedId: 2 }),
    });

    await apiClient.updatePortfolio(2, { holdings: [{ symbol: 'AAPL', weight: 1 }] });
    const deleted = await apiClient.deletePortfolio(2);

    expect(calls[0]).toMatchObject({ method: 'PATCH', path: '/api/portfolios/2' });
    expect(calls[0].body).toEqual({ holdings: [{ symbol: 'AAPL', weight: 1 }] });
    expect(deleted.deletedId).toBe(2);
  });

  it('fetches analytics and portfolio risk for an id', async () => {
    const { calls } = installBackend({
      'GET /api/portfolios/1/analytics': ok({ success: true, data: TEST_PORTFOLIO_ANALYTICS }),
      'GET /api/portfolios/1/risk': ok({ success: true, data: TEST_PORTFOLIO_RISK }),
    });

    const analytics = await apiClient.getPortfolioAnalytics(1);
    const risk = await apiClient.getPortfolioRisk(1);

    expect(calls.map((call) => call.path)).toEqual(['/api/portfolios/1/analytics', '/api/portfolios/1/risk']);
    expect(analytics.data?.performance.totalValue).toBe(83973);
    expect(risk.data?.var95).toBe(-1.42);
  });

  it('requests the report with an explicit horizon and propagates failures', async () => {
    const { calls } = installBackend({ 'GET /api/reports/1': ok({ success: true, data: TEST_REPORT }) });

    const report = await apiClient.getReport(1, 30);
    expect(report.data.reportId).toBe(TEST_REPORT.reportId);
    expect(calls[0].path).toBe('/api/reports/1');

    installBackend({ 'GET /api/reports/1': failure('insufficient_data', 'Not enough history.', 422) });
    await expect(apiClient.getReport(1, 30)).rejects.toMatchObject({
      code: 'insufficient_data',
      status: 422,
    });
  });
});
