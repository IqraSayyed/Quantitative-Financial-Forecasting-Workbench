import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';

import { PortfolioWorkspace } from './PortfolioWorkspace';
import { failure, installBackend, installOfflineBackend, ok } from '../../test/backend';
import { TEST_ASSETS, TEST_PORTFOLIOS, TEST_PORTFOLIO_ANALYTICS } from '../../test/fixtures';

const LIST = { 'GET /api/portfolios': ok(TEST_PORTFOLIOS) };
const ANALYTICS = {
  'GET /api/portfolios/1/analytics': ok({ success: true, data: TEST_PORTFOLIO_ANALYTICS }),
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function renderWorkspace(portfolioId: number | null = 1, onPortfolioChange = vi.fn()) {
  render(
    <PortfolioWorkspace
      assets={TEST_ASSETS}
      portfolioId={portfolioId}
      onPortfolioChange={onPortfolioChange}
    />,
  );
  return { onPortfolioChange };
}

describe('PortfolioWorkspace', () => {
  it('opens with the predefined portfolio valued from market data', async () => {
    installBackend({ ...LIST, ...ANALYTICS });
    renderWorkspace();

    expect(await screen.findByText('Core Growth Paper Portfolio')).toBeTruthy();
    expect(await screen.findByText('$83,973.00')).toBeTruthy();
    // Holdings come from the analytics payload, not from client-side arithmetic.
    const table = screen.getByText('CURRENT HOLDINGS & ALLOCATION').parentElement as HTMLElement;
    expect(table.textContent).toContain('SPY');
    expect(table.textContent).toContain('AAPL');
    expect(table.textContent).toContain('60.00%');
    // Performance is labelled with its return basis.
    expect(screen.getByText('CALCULATION NOTES').parentElement?.textContent).toContain('not rebalanced');
  });

  it('shows the saved configuration and a real error when valuation fails', async () => {
    installBackend({
      ...LIST,
      'GET /api/portfolios/1/analytics': failure(
        'insufficient_data',
        "Asset 'GLD' has only 12 observations; 60 are required.",
        422,
      ),
    });
    renderWorkspace();

    expect(await screen.findByText('Portfolio valuation unavailable')).toBeTruthy();
    expect(screen.getByText(/only 12 observations/)).toBeTruthy();
    // No fabricated numbers are rendered in place of the failure.
    expect(screen.queryByText('$0.00')).toBeNull();
    expect(screen.queryByText('TOTAL MARKET VALUE')).toBeNull();
  });

  it('reports portfolio storage as unavailable when the backend is offline', async () => {
    installOfflineBackend();
    renderWorkspace();

    expect(await screen.findByText('Portfolio storage unavailable')).toBeTruthy();
    // Both the storage and valuation panels report the transport failure verbatim.
    expect(screen.getAllByText(/Cannot reach the backend/).length).toBeGreaterThan(0);
  });

  it('rejects allocations above 100% before calling the backend', async () => {
    const { calls } = installBackend({
      ...LIST,
      ...ANALYTICS,
      'PATCH /api/portfolios/1': ok({ success: true, data: TEST_PORTFOLIOS.portfolios[0], warnings: [] }),
    });
    renderWorkspace();

    await screen.findByText('$83,973.00');
    const firstWeight = screen.getByLabelText('Holding 1 amount') as HTMLInputElement;
    fireEvent.change(firstWeight, { target: { value: '80' } });
    fireEvent.change(screen.getByLabelText('Holding 2 amount'), { target: { value: '40' } });
    fireEvent.click(screen.getByText('SAVE CHANGES'));

    expect(await screen.findByText(/cannot exceed 100%/)).toBeTruthy();
    expect(calls.some((call) => call.method === 'PATCH')).toBe(false);
  });

  it('persists edited weights as fractions and refreshes the valuation', async () => {
    const { calls } = installBackend({
      ...LIST,
      ...ANALYTICS,
      'PATCH /api/portfolios/1': ok({ success: true, data: TEST_PORTFOLIOS.portfolios[0], warnings: [] }),
    });
    renderWorkspace();

    await screen.findByText('$83,973.00');
    fireEvent.change(screen.getByLabelText('Holding 1 amount'), { target: { value: '70' } });
    fireEvent.change(screen.getByLabelText('Holding 2 amount'), { target: { value: '30' } });
    fireEvent.click(screen.getByText('SAVE CHANGES'));

    await waitFor(() => expect(calls.some((call) => call.method === 'PATCH')).toBe(true));
    const patch = calls.find((call) => call.method === 'PATCH');
    expect(patch?.path).toBe('/api/portfolios/1');
    expect(patch?.body).toMatchObject({
      allocationMode: 'weight',
      holdings: [
        { symbol: 'SPY', weight: 0.7 },
        { symbol: 'AAPL', weight: 0.3 },
      ],
    });
    expect(await screen.findByText(/Portfolio saved/)).toBeTruthy();
    // The valuation is re-requested after the mutation.
    expect(calls.filter((call) => call.path === '/api/portfolios/1/analytics').length).toBeGreaterThan(1);
  });

  it('creates a custom portfolio from the editor', async () => {
    const { calls } = installBackend({
      ...LIST,
      ...ANALYTICS,
      'POST /api/portfolios': ok({
        success: true,
        data: { ...TEST_PORTFOLIOS.portfolios[1], id: 7, name: 'My Book' },
        warnings: [],
      }),
    });
    const { onPortfolioChange } = renderWorkspace();

    await screen.findByText('$83,973.00');
    fireEvent.click(screen.getByText('+ NEW PORTFOLIO'));

    fireEvent.change(screen.getByLabelText('Portfolio name'), { target: { value: 'My Book' } });
    fireEvent.change(screen.getByLabelText('Initial capital'), { target: { value: '25000' } });
    fireEvent.change(screen.getByLabelText('Holding 1 asset'), { target: { value: 'AAPL' } });
    fireEvent.change(screen.getByLabelText('Holding 1 amount'), { target: { value: '60' } });

    fireEvent.click(screen.getByRole('button', { name: 'CREATE PORTFOLIO' }));

    await waitFor(() => expect(calls.some((call) => call.method === 'POST')).toBe(true));
    const post = calls.find((call) => call.method === 'POST');
    expect(post?.body).toMatchObject({
      name: 'My Book',
      allocationMode: 'weight',
      holdings: [{ symbol: 'AAPL', weight: 0.6 }],
    });
    await waitFor(() => expect(onPortfolioChange).toHaveBeenCalledWith(7));
  });
});
