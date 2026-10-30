import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';

import { ReportsWorkspace } from './ReportsWorkspace';
import { failure, installBackend, installOfflineBackend, ok } from '../../test/backend';
import { TEST_REPORT } from '../../test/fixtures';

const REPORT_ROUTE = { 'GET /api/reports/1': ok({ success: true, data: TEST_REPORT }) };

let capturedCsv: string[] = [];

beforeEach(() => {
  capturedCsv = [];
  // jsdom does not implement object URLs, and its Blob cannot be read back as
  // text, so the exported payload is captured as it is constructed.
  Object.defineProperty(URL, 'createObjectURL', {
    configurable: true,
    value: vi.fn(() => 'blob:report'),
  });
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() });
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);

  const RealBlob = globalThis.Blob;
  vi.stubGlobal(
    'Blob',
    class extends RealBlob {
      constructor(parts: BlobPart[], options?: BlobPropertyBag) {
        super(parts, options);
        capturedCsv.push(parts.map((part) => String(part)).join(''));
      }
    },
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('ReportsWorkspace', () => {
  it('renders the composed report from backend values', async () => {
    installBackend(REPORT_ROUTE);
    render(<ReportsWorkspace portfolioId={1} />);

    expect(await screen.findByText('Core Growth Paper Portfolio — report')).toBeTruthy();
    // Portfolio overview
    expect(screen.getAllByText('$83,973.00').length).toBeGreaterThan(0);
    // Risk metrics keep the Risk Engine sign convention (negative = loss).
    expect(screen.getByText('-1.42%')).toBeTruthy();
    expect(screen.getByText('-2.05%')).toBeTruthy();
    // Forecast section names the actual model and method.
    expect(screen.getAllByText('TimesFM 200M (base)').length).toBeGreaterThan(0);
    expect(screen.getByText('$618.90')).toBeTruthy();
    // Regime section
    expect(screen.getByText('Bull')).toBeTruthy();
    // Model comparison shows out-of-sample metrics.
    expect(screen.getByText('4.2100')).toBeTruthy();
    expect(screen.getByText('Yellow')).toBeTruthy();
    // Limitations are always present.
    expect(screen.getByText(/not trading recommendations/)).toBeTruthy();
  });

  it('states why a section is unavailable instead of showing zeros', async () => {
    installBackend({
      'GET /api/reports/1': ok({
        success: true,
        data: {
          ...TEST_REPORT,
          risk: null,
          riskUnavailableReason: 'Portfolio has only 12 return observations; 30 are required.',
          forecast: {
            ...TEST_REPORT.forecast,
            available: false,
            reason: 'TimesFM weights are not loaded and no deterministic method was requested.',
          },
          regime: { ...TEST_REPORT.regime, available: false, reason: 'HMM has insufficient history.' },
          comparison: { ...TEST_REPORT.comparison, available: false, reason: 'No comparable methods ran.' },
        },
      }),
    });
    render(<ReportsWorkspace portfolioId={1} />);

    expect(await screen.findByText('Core Growth Paper Portfolio — report')).toBeTruthy();
    expect(screen.getByText(/only 12 return observations/)).toBeTruthy();
    expect(screen.getByText(/TimesFM weights are not loaded/)).toBeTruthy();
    expect(screen.getByText('HMM has insufficient history.')).toBeTruthy();
    expect(screen.getByText('No comparable methods ran.')).toBeTruthy();
    // A missing VaR is never rendered as 0.00%.
    expect(screen.queryByText('0.00%')).toBeNull();
  });

  it('reports a failed report request with the backend message', async () => {
    installBackend({
      'GET /api/reports/1': failure('portfolio_not_found', 'Portfolio 1 does not exist.', 404),
    });
    render(<ReportsWorkspace portfolioId={1} />);

    expect(await screen.findByText('Report unavailable')).toBeTruthy();
    expect(screen.getByText('Portfolio 1 does not exist.')).toBeTruthy();
  });

  it('surfaces an offline backend rather than inventing a report', async () => {
    installOfflineBackend();
    render(<ReportsWorkspace portfolioId={1} />);

    expect(await screen.findByText('Report unavailable')).toBeTruthy();
    expect(screen.getByText(/Cannot reach the backend/)).toBeTruthy();
  });

  it('exports the report values as CSV', async () => {
    installBackend(REPORT_ROUTE);
    render(<ReportsWorkspace portfolioId={1} />);

    await screen.findByText('Core Growth Paper Portfolio — report');
    fireEvent.click(screen.getByText('Export CSV'));

    expect(capturedCsv).toHaveLength(1);
    const csv = capturedCsv[0];
    expect(csv).toContain('"Portfolio","Total value","83973","USD"');
    expect(csv).toContain('"Risk","VaR 95 (1-day)","-1.42"');
    expect(csv).toContain('"Report","Report ID","report-p1-20261030"');
    expect(csv).toContain('"Models","TimesFM 200M (base)"');
  });
});
