import React, { useCallback, useEffect, useMemo, useState } from 'react';
import type {
  AllocationMode,
  AssetMetadata,
  PortfolioAnalytics,
  PortfolioCreateRequest,
  PortfolioSummary,
  PortfolioUpdateRequest,
} from '../../types';
import { apiClient, describeError } from '../../api/client';

interface PortfolioWorkspaceProps {
  assets: AssetMetadata[];
  portfolioId: number | null;
  onPortfolioChange: (portfolioId: number) => void;
}

interface HoldingDraft {
  symbol: string;
  /** Percent of capital in weight mode, or a share count in quantity mode. */
  amount: string;
}

const cardStyle: React.CSSProperties = {
  backgroundColor: '#0a1711',
  border: '1px solid #26362e',
  borderRadius: '4px',
  padding: '18px',
};

const labelStyle: React.CSSProperties = {
  fontFamily: 'var(--font-mono)',
  fontSize: '10px',
  letterSpacing: '0.08em',
  textTransform: 'uppercase',
  color: '#8f9a92',
};

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '6px 9px',
  backgroundColor: '#06110c',
  border: '1px solid #26362e',
  borderRadius: '3px',
  color: '#f1eae1',
  fontFamily: 'var(--font-mono)',
  fontSize: '12px',
};

const money = (value: number | null | undefined, currency = 'USD'): string =>
  value == null || !Number.isFinite(value)
    ? '—'
    : `${currency === 'USD' ? '$' : ''}${value.toLocaleString(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })}${currency === 'USD' ? '' : ` ${currency}`}`;

const pct = (value: number | null | undefined, digits = 2): string =>
  value == null || !Number.isFinite(value) ? '—' : `${value.toFixed(digits)}%`;

const signedColor = (value: number | null | undefined): string =>
  value == null || !Number.isFinite(value) ? '#8f9a92' : value >= 0 ? '#66b895' : '#a31c1b';

function emptyDraft(mode: AllocationMode): HoldingDraft[] {
  return mode === 'weight'
    ? [
        { symbol: '', amount: '50' },
        { symbol: '', amount: '50' },
      ]
    : [
        { symbol: '', amount: '10' },
        { symbol: '', amount: '5' },
      ];
}

export const PortfolioWorkspace: React.FC<PortfolioWorkspaceProps> = ({
  assets,
  portfolioId,
  onPortfolioChange,
}) => {
  const [portfolios, setPortfolios] = useState<PortfolioSummary[]>([]);
  const [supportedSymbols, setSupportedSymbols] = useState<string[]>([]);
  const [analytics, setAnalytics] = useState<PortfolioAnalytics | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [analyticsError, setAnalyticsError] = useState<string | null>(null);
  const [isLoadingAnalytics, setIsLoadingAnalytics] = useState<boolean>(portfolioId != null);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState<number>(0);

  // Editor state: the current portfolio's settings plus the create form.
  const [isCreating, setIsCreating] = useState<boolean>(false);
  const [name, setName] = useState<string>('');
  const [initialCapital, setInitialCapital] = useState<string>('100000');
  const [mode, setMode] = useState<AllocationMode>('weight');
  const [drafts, setDrafts] = useState<HoldingDraft[]>(() => emptyDraft('weight'));
  const [inceptionDate, setInceptionDate] = useState<string>('');
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);

  const symbolOptions = useMemo(() => {
    const fromUniverse = assets.map((asset) => asset.symbol);
    const merged = [...supportedSymbols, ...fromUniverse];
    return Array.from(new Set(merged)).sort();
  }, [assets, supportedSymbols]);

  const selectedPortfolio = useMemo(
    () => portfolios.find((portfolio) => portfolio.id === portfolioId) ?? null,
    [portfolios, portfolioId],
  );

  // -------------------------------------------------------------------
  // Portfolio list
  // -------------------------------------------------------------------
  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .listPortfolios(controller.signal)
      .then((response) => {
        setPortfolios(response.portfolios);
        setSupportedSymbols(response.supportedAssets);
        setListError(null);
        if (response.portfolios.length > 0) {
          const target =
            portfolioId != null && response.portfolios.some((p) => p.id === portfolioId)
              ? portfolioId
              : response.defaultPortfolioId ?? response.portfolios[0].id;
          if (target !== portfolioId) onPortfolioChange(target);
        }
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        setListError(describeError(error));
      });
    return () => controller.abort();
  }, [portfolioId, onPortfolioChange, reloadToken]);

  // -------------------------------------------------------------------
  // Analytics for the selected portfolio
  // -------------------------------------------------------------------
  useEffect(() => {
    if (portfolioId == null) return;
    const controller = new AbortController();
    setAnalytics(null);
    setAnalyticsError(null);
    setIsLoadingAnalytics(true);

    apiClient
      .getPortfolioAnalytics(portfolioId, controller.signal)
      .then((response) => {
        if (controller.signal.aborted) return;
        if (!response.data) {
          setAnalyticsError('The backend returned no valuation for this portfolio.');
          return;
        }
        setAnalytics(response.data);
      })
      .catch((error) => {
        if (controller.signal.aborted) return;
        setAnalyticsError(describeError(error));
      })
      .finally(() => {
        if (!controller.signal.aborted) setIsLoadingAnalytics(false);
      });

    return () => controller.abort();
  }, [portfolioId, reloadToken]);

  // Load the saved configuration into the editor when the selection changes.
  useEffect(() => {
    if (!analytics) return;
    setName(analytics.portfolio.name);
    setInitialCapital(String(analytics.portfolio.initialCapital));
    setMode(analytics.portfolio.allocationMode);
    setInceptionDate(analytics.portfolio.inceptionDate ?? '');
    setDrafts(
      analytics.holdings.map((holding) => ({
        symbol: holding.symbol,
        amount:
          analytics.portfolio.allocationMode === 'weight'
            ? ((holding.targetWeight ?? holding.weight) * 100).toFixed(2)
            : holding.quantity.toFixed(4),
      })),
    );
    setIsCreating(false);
    setConfirmDelete(false);
    setSaveError(null);
  }, [analytics]);

  const refresh = useCallback(() => setReloadToken((token) => token + 1), []);

  // -------------------------------------------------------------------
  // Editor helpers
  // -------------------------------------------------------------------
  const updateDraft = (index: number, patch: Partial<HoldingDraft>) => {
    setDrafts((current) => current.map((row, i) => (i === index ? { ...row, ...patch } : row)));
  };

  const addRow = () => setDrafts((current) => [...current, { symbol: '', amount: '' }]);
  const removeRow = (index: number) =>
    setDrafts((current) => (current.length === 1 ? current : current.filter((_, i) => i !== index)));

  // Only rows with an asset are counted, matching what will be saved.
  const weightTotalPct = useMemo(
    () =>
      drafts.reduce((total, row) => {
        if (row.symbol.trim().length === 0) return total;
        const parsed = Number(row.amount);
        return total + (Number.isFinite(parsed) ? parsed : 0);
      }, 0),
    [drafts],
  );

  const validateDrafts = (): string | null => {
    // Rows without an asset are treated as not yet filled in and ignored.
    const rows = drafts.filter((row) => row.symbol.trim().length > 0);
    if (rows.length === 0) return 'Select at least one asset to hold.';
    const symbols = rows.map((row) => row.symbol.trim().toUpperCase());
    if (new Set(symbols).size !== symbols.length) {
      return 'Duplicate holdings are not allowed; combine them into one row.';
    }
    const unknown = symbols.filter((symbol) => symbolOptions.length > 0 && !symbolOptions.includes(symbol));
    if (unknown.length > 0) {
      return `Unsupported asset(s): ${unknown.join(', ')}. Only assets with verified history can be held.`;
    }
    for (const row of rows) {
      const parsed = Number(row.amount);
      if (!Number.isFinite(parsed) || parsed < 0) {
        return `Invalid ${mode === 'weight' ? 'weight' : 'quantity'} for ${row.symbol}.`;
      }
    }
    if (mode === 'weight') {
      if (weightTotalPct <= 0) return 'Allocations must sum to more than 0%.';
      if (weightTotalPct > 100.0001) {
        return `Allocations sum to ${weightTotalPct.toFixed(2)}%; they cannot exceed 100% (the remainder is cash).`;
      }
    } else if (rows.every((row) => Number(row.amount) === 0)) {
      return 'Quantities must sum to more than zero.';
    }
    const capital = Number(initialCapital);
    if (!Number.isFinite(capital) || capital <= 0) return 'Initial capital must be greater than zero.';
    return null;
  };

  const buildHoldings = () =>
    drafts
      .filter((row) => row.symbol.trim().length > 0)
      .map((row) =>
        mode === 'weight'
          ? { symbol: row.symbol.trim().toUpperCase(), weight: Number(row.amount) / 100 }
          : { symbol: row.symbol.trim().toUpperCase(), quantity: Number(row.amount) },
      );

  const handleCreate = async () => {
    const validationError = validateDrafts();
    if (validationError) {
      setSaveError(validationError);
      return;
    }
    if (!name.trim()) {
      setSaveError('A portfolio name is required.');
      return;
    }

    setIsSaving(true);
    setSaveError(null);
    try {
      const request: PortfolioCreateRequest = {
        name: name.trim(),
        initialCapital: Number(initialCapital),
        allocationMode: mode,
        holdings: buildHoldings(),
        ...(inceptionDate ? { inceptionDate } : {}),
      };
      const created = await apiClient.createPortfolio(request);
      if (!created.data) throw new Error('The backend did not return the created portfolio.');
      setNotice(`Created portfolio “${created.data.name}”.`);
      setIsCreating(false);
      onPortfolioChange(created.data.id);
      refresh();
    } catch (error) {
      setSaveError(describeError(error));
    } finally {
      setIsSaving(false);
    }
  };

  const handleUpdate = async () => {
    if (!selectedPortfolio) return;
    const validationError = validateDrafts();
    if (validationError) {
      setSaveError(validationError);
      return;
    }

    setIsSaving(true);
    setSaveError(null);
    try {
      const request: PortfolioUpdateRequest = {
        name: name.trim() || selectedPortfolio.name,
        initialCapital: Number(initialCapital),
        allocationMode: mode,
        holdings: buildHoldings(),
        ...(inceptionDate ? { inceptionDate } : {}),
      };
      await apiClient.updatePortfolio(selectedPortfolio.id, request);
      setNotice('Portfolio saved. Dependent analytics were recalculated from market data.');
      refresh();
    } catch (error) {
      setSaveError(describeError(error));
    } finally {
      setIsSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!selectedPortfolio) return;
    setIsSaving(true);
    setSaveError(null);
    try {
      await apiClient.deletePortfolio(selectedPortfolio.id);
      setNotice(`Deleted “${selectedPortfolio.name}”.`);
      setConfirmDelete(false);
      const fallback = portfolios.find((portfolio) => portfolio.id !== selectedPortfolio.id);
      if (fallback) onPortfolioChange(fallback.id);
      refresh();
    } catch (error) {
      setSaveError(describeError(error));
    } finally {
      setIsSaving(false);
    }
  };

  // -------------------------------------------------------------------
  // Value chart geometry
  // -------------------------------------------------------------------
  const chart = useMemo(() => {
    const points = analytics?.series ?? [];
    if (points.length < 2) return null;
    const values = points.map((point) => point.value);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const x = (index: number) => (index / (points.length - 1)) * 900;
    const y = (value: number) => 180 - ((value - min) / span) * 150;
    const line = points.map((point, index) => `${index === 0 ? 'M' : 'L'} ${x(index)} ${y(point.value)}`).join(' ');
    return {
      line,
      area: `${line} L 900 180 L 0 180 Z`,
      min,
      max,
      firstDate: points[0].date,
      lastDate: points[points.length - 1].date,
    };
  }, [analytics]);

  const performance = analytics?.performance;
  const currency = analytics?.portfolio.currency ?? 'USD';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px', paddingBottom: '40px' }}>
      {/* Header */}
      <div style={{ borderBottom: '1px solid #26362e', paddingBottom: '20px' }}>
        <div style={{ ...labelStyle, letterSpacing: '0.14em', marginBottom: '6px' }}>
          PORTFOLIO VALUATION & PERFORMANCE
        </div>
        <h1
          style={{
            fontFamily: 'var(--font-display)',
            fontSize: '2.5rem',
            fontWeight: 500,
            color: '#f1eae1',
            letterSpacing: '-0.02em',
            marginBottom: '8px',
          }}
        >
          {selectedPortfolio ? selectedPortfolio.name : 'Portfolio workspace'}
        </h1>
        <p style={{ fontSize: '0.9375rem', color: '#a9bdb1', maxWidth: '820px', lineHeight: 1.45 }}>
          Holdings are sized from the saved allocation at inception and valued at the latest observed
          adjusted close. Weights drift with prices; nothing is rebalanced automatically.
        </p>

        <div style={{ marginTop: '16px', display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
          <span style={{ ...labelStyle }}>PORTFOLIO:</span>
          <select
            value={portfolioId ?? ''}
            onChange={(event) => onPortfolioChange(Number(event.target.value))}
            style={{ ...inputStyle, width: 'auto', minWidth: '240px' }}
          >
            {portfolios.length === 0 && <option value="">No portfolios available</option>}
            {portfolios.map((portfolio) => (
              <option key={portfolio.id} value={portfolio.id}>
                {portfolio.name}
                {portfolio.isDefault ? ' (predefined)' : ''}
              </option>
            ))}
          </select>
          <button
            onClick={() => {
              setIsCreating(true);
              setSaveError(null);
              setNotice(null);
              setName('');
              setInitialCapital('100000');
              setInceptionDate('');
              setDrafts(emptyDraft(mode));
            }}
            style={{
              padding: '6px 12px',
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              backgroundColor: '#a31c1b',
              color: '#f1eae1',
              border: 'none',
              borderRadius: '3px',
              cursor: 'pointer',
            }}
          >
            + NEW PORTFOLIO
          </button>
          <button
            onClick={refresh}
            style={{
              padding: '6px 12px',
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              backgroundColor: '#06110c',
              border: '1px solid #26362e',
              color: '#a9bdb1',
              borderRadius: '3px',
              cursor: 'pointer',
            }}
          >
            Refresh
          </button>
          {analytics && (
            <span style={{ ...labelStyle }}>
              {analytics.dataSource} · VALUED {performance?.valuationDate ?? '—'}
            </span>
          )}
        </div>
      </div>

      {listError && (
        <div style={{ ...cardStyle, borderColor: '#a31c1b' }}>
          <div style={{ color: '#a31c1b', fontWeight: 600, marginBottom: '6px' }}>Portfolio storage unavailable</div>
          <div style={{ fontSize: '12px', color: '#8f9a92' }}>{listError}</div>
          <button onClick={refresh} style={{ marginTop: '10px', ...inputStyle, width: 'auto', cursor: 'pointer' }}>
            Retry
          </button>
        </div>
      )}

      {notice && (
        <div
          style={{
            padding: '8px 12px',
            backgroundColor: 'rgba(102, 184, 149, 0.12)',
            border: '1px solid rgba(102, 184, 149, 0.35)',
            borderRadius: '3px',
            color: '#66b895',
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
          }}
        >
          {notice}
        </div>
      )}

      {isLoadingAnalytics && (
        <div style={{ ...cardStyle, padding: '40px', textAlign: 'center', ...labelStyle }}>
          VALUING PORTFOLIO FROM OBSERVED MARKET PRICES...
        </div>
      )}

      {!isLoadingAnalytics && analyticsError && (
        <div style={{ ...cardStyle, borderColor: '#a31c1b' }}>
          <div style={{ color: '#a31c1b', fontWeight: 600, marginBottom: '6px' }}>Portfolio valuation unavailable</div>
          <div style={{ fontSize: '12px', color: '#8f9a92', lineHeight: 1.5 }}>{analyticsError}</div>
          <div style={{ fontSize: '11px', color: '#8f9a92', marginTop: '8px' }}>
            The saved portfolio configuration is still shown below; no inferred or synthetic value is displayed
            in its place.
          </div>
          <button onClick={refresh} style={{ marginTop: '10px', ...inputStyle, width: 'auto', cursor: 'pointer' }}>
            Retry
          </button>
        </div>
      )}

      {/* KPI strip */}
      {analytics && performance && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '12px' }}>
          {[
            { label: 'TOTAL MARKET VALUE', value: money(performance.totalValue, currency), color: '#f1eae1' },
            {
              label: 'TOTAL RETURN',
              value: pct(performance.totalReturnPct),
              color: signedColor(performance.totalReturnPct),
            },
            {
              label: 'ANNUALISED RETURN',
              value: pct(performance.annualizedReturnPct),
              color: signedColor(performance.annualizedReturnPct),
            },
            { label: 'ANNUALISED VOL', value: pct(performance.annualizedVolatilityPct), color: '#c9a15a' },
            { label: 'MAX DRAWDOWN', value: pct(performance.maxDrawdownPct), color: '#a31c1b' },
            {
              label: 'CASH (0% INTEREST)',
              value: money(performance.cashBalance, currency),
              color: performance.cashBalance > 0 ? '#c9a15a' : '#8f9a92',
            },
          ].map((item) => (
            <div key={item.label} style={cardStyle}>
              <div style={{ ...labelStyle, marginBottom: '6px' }}>{item.label}</div>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '18px', fontWeight: 600, color: item.color }}>
                {item.value}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Chart + holdings */}
      {analytics && performance && (
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(320px, 1.1fr) minmax(360px, 1fr)', gap: '20px' }}>
          <div style={cardStyle}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '10px' }}>
              <span style={labelStyle}>PORTFOLIO VALUE (ADJUSTED CLOSE, USD)</span>
              <span style={{ ...labelStyle }}>
                {performance.inceptionDate} → {performance.valuationDate}
              </span>
            </div>
            {chart ? (
              <>
                <svg viewBox="0 0 900 180" width="100%" height="180" preserveAspectRatio="none">
                  <defs>
                    <linearGradient id="portfolioFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="rgba(102, 184, 149, 0.35)" />
                      <stop offset="100%" stopColor="rgba(102, 184, 149, 0)" />
                    </linearGradient>
                  </defs>
                  <path d={chart.area} fill="url(#portfolioFill)" />
                  <path d={chart.line} fill="none" stroke="#66b895" strokeWidth="1.5" />
                </svg>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '8px', ...labelStyle }}>
                  <span>{chart.firstDate}</span>
                  <span>
                    {money(performance.initialCapital, currency)} → {money(performance.totalValue, currency)}
                  </span>
                  <span>{chart.lastDate}</span>
                </div>
                <div style={{ ...labelStyle, marginTop: '8px' }}>
                  {performance.observationCount.toLocaleString()} daily observations
                  {performance.seriesTruncated ? ' (chart shows the most recent 1,000)' : ''}
                </div>
              </>
            ) : (
              <div style={{ ...labelStyle, padding: '40px 0', textAlign: 'center' }}>
                NO VALUE SERIES AVAILABLE FOR THIS PORTFOLIO
              </div>
            )}
          </div>

          <div style={cardStyle}>
            <div style={{ ...labelStyle, marginBottom: '10px' }}>CURRENT HOLDINGS & ALLOCATION</div>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
              <thead>
                <tr style={{ color: '#8f9a92', textAlign: 'left' }}>
                  <th style={{ paddingBottom: '6px' }}>ASSET</th>
                  <th style={{ paddingBottom: '6px', textAlign: 'right' }}>WEIGHT</th>
                  <th style={{ paddingBottom: '6px', textAlign: 'right' }}>QTY</th>
                  <th style={{ paddingBottom: '6px', textAlign: 'right' }}>LAST CLOSE</th>
                  <th style={{ paddingBottom: '6px', textAlign: 'right' }}>VALUE</th>
                </tr>
              </thead>
              <tbody>
                {analytics.holdings.map((holding) => (
                  <tr key={holding.symbol} style={{ borderTop: '1px solid #1c2b23' }}>
                    <td style={{ padding: '6px 0', color: '#f1eae1' }}>
                      {holding.symbol}
                      <span style={{ color: '#8f9a92' }}> · {holding.assetClass}</span>
                    </td>
                    <td style={{ textAlign: 'right', color: '#a9bdb1' }}>{(holding.weight * 100).toFixed(2)}%</td>
                    <td style={{ textAlign: 'right', color: '#a9bdb1' }}>{holding.quantity.toFixed(2)}</td>
                    <td style={{ textAlign: 'right', color: '#a9bdb1' }}>{money(holding.price, currency)}</td>
                    <td style={{ textAlign: 'right', color: '#f1eae1' }}>{money(holding.marketValue, currency)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {performance.cashBalance > 0 && (
              <div style={{ ...labelStyle, marginTop: '10px', color: '#c9a15a' }}>
                {money(performance.cashBalance, currency)} held as unallocated cash
              </div>
            )}
          </div>
        </div>
      )}

      {/* Warnings from the backend */}
      {analytics && analytics.warnings.length > 0 && (
        <div style={{ ...cardStyle, borderColor: '#26362e' }}>
          <div style={{ ...labelStyle, marginBottom: '8px' }}>CALCULATION NOTES</div>
          <ul style={{ paddingLeft: '18px', margin: 0, fontSize: '11px', color: '#8f9a92', lineHeight: 1.6 }}>
            {analytics.warnings.map((warning, index) => (
              <li key={index}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Editor */}
      {(isCreating || (selectedPortfolio && analytics)) && (
        <div style={{ ...cardStyle, display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={labelStyle}>
              {isCreating ? 'CREATE PORTFOLIO' : `EDIT “${selectedPortfolio?.name ?? ''}”`}
            </span>
            {isCreating ? (
              <button
                onClick={() => {
                  setIsCreating(false);
                  setSaveError(null);
                }}
                style={{ ...labelStyle, background: 'none', border: 'none', cursor: 'pointer' }}
              >
                CANCEL
              </button>
            ) : (
              <span style={{ ...labelStyle }}>
                {selectedPortfolio?.isDefault ? 'PREDEFINED PORTFOLIO' : `ID ${selectedPortfolio?.id}`}
              </span>
            )}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '12px' }}>
            <div>
              <div style={{ ...labelStyle, marginBottom: '4px' }}>NAME</div>
              <input
                aria-label="Portfolio name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                style={inputStyle}
              />
            </div>
            <div>
              <div style={{ ...labelStyle, marginBottom: '4px' }}>INITIAL CAPITAL (USD)</div>
              <input
                aria-label="Initial capital"
                type="number"
                min="1"
                value={initialCapital}
                onChange={(event) => setInitialCapital(event.target.value)}
                style={inputStyle}
              />
            </div>
            <div>
              <div style={{ ...labelStyle, marginBottom: '4px' }}>ALLOCATION MODE</div>
              <select
                value={mode}
                onChange={(event) => {
                  const next = event.target.value as AllocationMode;
                  setMode(next);
                  setDrafts(emptyDraft(next));
                }}
                style={inputStyle}
              >
                <option value="weight">Target weights (%)</option>
                <option value="quantity">Share quantities</option>
              </select>
            </div>
            <div>
              <div style={{ ...labelStyle, marginBottom: '4px' }}>INCEPTION DATE (OPTIONAL)</div>
              <input
                aria-label="Inception date"
                type="date"
                value={inceptionDate}
                onChange={(event) => setInceptionDate(event.target.value)}
                style={inputStyle}
              />
            </div>
          </div>

          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px' }}>
              <span style={labelStyle}>
                HOLDINGS ({mode === 'weight' ? 'TARGET % OF CAPITAL' : 'SHARES'})
              </span>
              <span style={{ ...labelStyle, color: mode === 'weight' && weightTotalPct > 100 ? '#a31c1b' : '#8f9a92' }}>
                {mode === 'weight'
                  ? `ALLOCATED ${weightTotalPct.toFixed(2)}% · CASH ${(100 - weightTotalPct).toFixed(2)}%`
                  : 'QUANTITIES ARE PRICED AT INCEPTION'}
              </span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {drafts.map((row, index) => (
                <div key={index} style={{ display: 'grid', gridTemplateColumns: '2fr 1fr auto', gap: '8px' }}>
                  <select
                    value={row.symbol}
                    onChange={(event) => updateDraft(index, { symbol: event.target.value })}
                    style={inputStyle}
                    aria-label={`Holding ${index + 1} asset`}
                  >
                    <option value="">Select asset…</option>
                    {symbolOptions.map((symbol) => (
                      <option key={symbol} value={symbol}>
                        {symbol}
                      </option>
                    ))}
                  </select>
                  <input
                    type="number"
                    min="0"
                    step="0.01"
                    value={row.amount}
                    aria-label={`Holding ${index + 1} amount`}
                    onChange={(event) => updateDraft(index, { amount: event.target.value })}
                    style={inputStyle}
                  />
                  <button
                    onClick={() => removeRow(index)}
                    disabled={drafts.length === 1}
                    style={{
                      padding: '0 10px',
                      backgroundColor: 'transparent',
                      border: '1px solid #26362e',
                      color: drafts.length === 1 ? '#4a5750' : '#a9bdb1',
                      borderRadius: '3px',
                      cursor: drafts.length === 1 ? 'default' : 'pointer',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '11px',
                    }}
                  >
                    REMOVE
                  </button>
                </div>
              ))}
            </div>
            <button
              onClick={addRow}
              style={{
                marginTop: '8px',
                padding: '5px 10px',
                backgroundColor: 'transparent',
                border: '1px dashed #26362e',
                color: '#a9bdb1',
                borderRadius: '3px',
                fontFamily: 'var(--font-mono)',
                fontSize: '11px',
                cursor: 'pointer',
              }}
            >
              + ADD HOLDING
            </button>
          </div>

          {saveError && (
            <div
              style={{
                padding: '8px 12px',
                border: '1px solid #a31c1b',
                backgroundColor: 'rgba(163, 28, 27, 0.12)',
                borderRadius: '3px',
                color: '#f1eae1',
                fontSize: '12px',
              }}
            >
              {saveError}
            </div>
          )}

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '12px' }}>
            <div style={{ display: 'flex', gap: '8px' }}>
              <button
                onClick={isCreating ? handleCreate : handleUpdate}
                disabled={isSaving}
                style={{
                  padding: '8px 18px',
                  backgroundColor: isSaving ? '#4a5750' : '#a31c1b',
                  color: '#f1eae1',
                  border: 'none',
                  borderRadius: '3px',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '12px',
                  fontWeight: 600,
                  cursor: isSaving ? 'default' : 'pointer',
                }}
              >
                {isSaving ? 'SAVING...' : isCreating ? 'CREATE PORTFOLIO' : 'SAVE CHANGES'}
              </button>
              {!isCreating && selectedPortfolio && !selectedPortfolio.isDefault && (
                <button
                  onClick={() => setConfirmDelete(true)}
                  style={{
                    padding: '8px 14px',
                    backgroundColor: 'transparent',
                    border: '1px solid #a31c1b',
                    color: '#a31c1b',
                    borderRadius: '3px',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '12px',
                    cursor: 'pointer',
                  }}
                >
                  DELETE
                </button>
              )}
            </div>
            <span style={{ ...labelStyle }}>SAVING RECALCULATES ALL DEPENDENT ANALYTICS</span>
          </div>

          {confirmDelete && selectedPortfolio && (
            <div
              style={{
                padding: '12px',
                border: '1px solid #a31c1b',
                borderRadius: '4px',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: '12px',
              }}
            >
              <span style={{ fontSize: '12px', color: '#f1eae1' }}>
                Delete “{selectedPortfolio.name}” and its holdings permanently?
              </span>
              <div style={{ display: 'flex', gap: '8px' }}>
                <button
                  onClick={() => setConfirmDelete(false)}
                  style={{ ...inputStyle, width: 'auto', cursor: 'pointer' }}
                >
                  Cancel
                </button>
                <button
                  onClick={handleDelete}
                  style={{
                    padding: '6px 14px',
                    backgroundColor: '#a31c1b',
                    border: 'none',
                    color: '#f1eae1',
                    borderRadius: '3px',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '11px',
                    cursor: 'pointer',
                  }}
                >
                  Confirm delete
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
