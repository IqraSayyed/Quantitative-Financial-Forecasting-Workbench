import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  AssetMetadata,
  ModelCapability,
  MultiModelComparisonResult,
} from '../../types';
import { apiClient, describeError } from '../../api/client';

interface ModelsWorkspaceProps {
  assets: AssetMetadata[];
  models: ModelCapability[];
  selectedAsset: string;
  onAssetChange: (asset: string) => void;
}

type EvaluationMode = 'tail_holdout' | 'forward';

export const ModelsWorkspace: React.FC<ModelsWorkspaceProps> = ({
  assets,
  models,
  selectedAsset,
  onAssetChange,
}) => {
  const availableModels = useMemo(
    () => models.filter((model) => model.status !== 'not_available'),
    [models],
  );
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>([]);
  const [horizonDays, setHorizonDays] = useState<number>(30);
  const [evaluationMode, setEvaluationMode] = useState<EvaluationMode>('tail_holdout');
  const [comparisonResult, setComparisonResult] = useState<MultiModelComparisonResult | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const chartRef = useRef<HTMLDivElement>(null);
  const [chartWidth, setChartWidth] = useState<number>(860);

  useEffect(() => {
    if (!chartRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) setChartWidth(Math.max(480, entry.contentRect.width));
      }
    });
    observer.observe(chartRef.current);
    return () => observer.disconnect();
  }, []);

  // Default selection follows the backend's executable methods.
  useEffect(() => {
    setSelectedModelIds((current) => {
      const stillValid = current.filter((id) => availableModels.some((model) => model.id === id));
      if (stillValid.length > 0) return stillValid;
      return availableModels.slice(0, 3).map((model) => model.id);
    });
  }, [availableModels]);

  const activeAssetMeta = assets.find((asset) => asset.symbol === selectedAsset) ?? assets[0];

  const runComparison = useCallback(async () => {
    if (!activeAssetMeta || selectedModelIds.length === 0) {
      setError('Select at least one available method to compare.');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsLoading(true);
    setError(null);

    const end = activeAssetMeta.historicalEnd;
    const twoYearsEarlier = new Date(`${end}T00:00:00Z`);
    twoYearsEarlier.setUTCFullYear(twoYearsEarlier.getUTCFullYear() - 2);
    const start =
      twoYearsEarlier.toISOString().slice(0, 10) < activeAssetMeta.historicalStart
        ? activeAssetMeta.historicalStart
        : twoYearsEarlier.toISOString().slice(0, 10);

    try {
      const result = await apiClient.compareModels(
        {
          asset: selectedAsset,
          historicalStart: start,
          historicalEnd: end,
          horizonDays,
          modelIds: selectedModelIds,
          evaluationMode,
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setComparisonResult(result);
    } catch (requestError) {
      if (controller.signal.aborted) return;
      setComparisonResult(null);
      setError(describeError(requestError));
    } finally {
      if (!controller.signal.aborted) setIsLoading(false);
    }
  }, [activeAssetMeta, selectedAsset, selectedModelIds, horizonDays, evaluationMode]);

  useEffect(() => {
    void runComparison();
  }, [runComparison]);

  const toggleModelSelection = (id: string) => {
    setSelectedModelIds((current) => {
      if (current.includes(id)) {
        return current.length === 1 ? current : current.filter((modelId) => modelId !== id);
      }
      return [...current, id];
    });
  };

  // -------------------------------------------------------------------
  // Chart geometry
  // -------------------------------------------------------------------
  const chartHeight = 360;
  const margin = { top: 30, right: 80, bottom: 40, left: 24 };
  const plotWidth = Math.max(100, chartWidth - margin.left - margin.right);
  const plotHeight = Math.max(100, chartHeight - margin.top - margin.bottom);

  let minY = Infinity;
  let maxY = -Infinity;

  if (comparisonResult) {
    comparisonResult.historicalPoints.forEach((point) => {
      minY = Math.min(minY, point.value);
      maxY = Math.max(maxY, point.value);
    });
    comparisonResult.actualPoints?.forEach((point) => {
      minY = Math.min(minY, point.value);
      maxY = Math.max(maxY, point.value);
    });
    comparisonResult.models.forEach((model) => {
      model.forecastPoints?.forEach((point) => {
        minY = Math.min(minY, point.mean);
        maxY = Math.max(maxY, point.mean);
      });
    });
    if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
      minY = comparisonResult.lastObservedValue * 0.9;
      maxY = comparisonResult.lastObservedValue * 1.1;
    }
    const pad = (maxY - minY) * 0.08 || 10;
    minY -= pad;
    maxY += pad;
  }

  const hist = comparisonResult?.historicalPoints ?? [];
  const actuals = comparisonResult?.actualPoints ?? [];
  const totalCount = hist.length + Math.max(horizonDays, actuals.length);
  const getX = (index: number) => margin.left + (index / Math.max(1, totalCount - 1)) * plotWidth;
  const getY = (value: number) =>
    margin.top + plotHeight - ((value - minY) / Math.max(1e-9, maxY - minY)) * plotHeight;
  const originX = hist.length > 0 ? getX(hist.length - 1) : margin.left;

  const histPath = hist
    .map((point, index) => `${index === 0 ? 'M' : 'L'} ${getX(index)} ${getY(point.value)}`)
    .join(' ');

  const actualsPath =
    actuals.length > 0 && hist.length > 0
      ? `M ${originX} ${getY(hist[hist.length - 1].value)} ` +
        actuals.map((point, index) => `L ${getX(hist.length + index)} ${getY(point.value)}`).join(' ')
      : '';

  const hasMetrics = comparisonResult?.models.some((model) => model.metrics) ?? false;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '28px', paddingBottom: '40px' }}>
      <div style={{ borderBottom: '1px solid #26362e', paddingBottom: '20px' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.14em', textTransform: 'uppercase', color: '#8f9a92', marginBottom: '6px' }}>
          FORECAST METHOD COMPARISON
        </div>
        <h1 style={{ fontFamily: 'var(--font-display)', fontSize: '2.5rem', fontWeight: 500, color: '#f1eae1', letterSpacing: '-0.02em', marginBottom: '8px' }}>
          Compare forecasting methods
        </h1>
        <p style={{ fontFamily: 'var(--font-sans)', fontSize: '0.9375rem', color: '#a9bdb1', maxWidth: '760px', lineHeight: 1.45 }}>
          Every method runs over the same window and the same evaluation origin. Error metrics are computed
          only when observed prices exist for the evaluation window; otherwise the table says so instead of
          showing a placeholder score.
        </p>
      </div>

      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
            AVAILABLE METHODS ({availableModels.length})
          </div>
          <span style={{ fontSize: '11px', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
            Served by GET /api/forecast/capabilities
          </span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px' }}>
          {models.map((model) => {
            const isSelectable = model.status !== 'not_available';
            const isSelected = selectedModelIds.includes(model.id);
            return (
              <div
                key={model.id}
                onClick={() => isSelectable && toggleModelSelection(model.id)}
                title={model.availabilityNote ?? model.description}
                style={{
                  backgroundColor: isSelected ? '#0d1d16' : '#0a1711',
                  border: '1px solid',
                  borderColor: isSelected ? '#a31c1b' : '#26362e',
                  borderRadius: '4px',
                  padding: '16px',
                  cursor: isSelectable ? 'pointer' : 'not-allowed',
                  opacity: isSelectable ? 1 : 0.55,
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                  gap: '12px',
                }}
              >
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '8px' }}>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', letterSpacing: '0.06em', textTransform: 'uppercase', color: '#8f9a92' }}>
                      {model.category} · {model.methodKind}
                    </span>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '9px',
                        padding: '2px 5px',
                        borderRadius: '2px',
                        backgroundColor: model.status === 'available' ? 'rgba(102, 184, 149, 0.15)' : 'rgba(201, 161, 90, 0.12)',
                        color: model.status === 'available' ? '#66b895' : '#c9a15a',
                        border: `1px solid ${model.status === 'available' ? 'rgba(102, 184, 149, 0.3)' : 'rgba(201, 161, 90, 0.3)'}`,
                      }}
                    >
                      {model.status.toUpperCase()}
                    </span>
                  </div>

                  <h3 style={{ fontSize: '16px', color: '#f1eae1', fontWeight: 600, marginBottom: '6px' }}>{model.name}</h3>
                  <p style={{ fontSize: '12px', color: '#a9bdb1', lineHeight: '1.4' }}>{model.description}</p>
                  {!isSelectable && model.availabilityNote && (
                    <p style={{ fontSize: '11px', color: '#c9a15a', lineHeight: '1.4', marginTop: '6px' }}>
                      {model.availabilityNote}
                    </p>
                  )}
                </div>

                <div style={{ borderTop: '1px solid #1c2b23', paddingTop: '10px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>
                  <span>Horizons: {model.supportedHorizons.join('/')}d</span>
                  <span style={{ color: isSelected ? '#a31c1b' : '#4a5750', fontWeight: 600 }}>
                    {isSelectable ? (isSelected ? '✓ In comparison' : '+ Add') : 'Unavailable'}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div
        style={{
          backgroundColor: '#0a1711',
          border: '1px solid #26362e',
          borderRadius: '4px',
          padding: '20px',
          display: 'flex',
          flexDirection: 'column',
          gap: '16px',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
              COMPARISON CONTROLS
            </div>
            <div style={{ fontSize: '13px', color: '#a9bdb1' }}>
              {selectedModelIds.length} of {availableModels.length} methods · {horizonDays}-day horizon ·{' '}
              {evaluationMode === 'tail_holdout' ? 'held-out tail evaluation' : 'forward projection'}
            </div>
          </div>

          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              onClick={() => setSelectedModelIds(availableModels.map((model) => model.id))}
              style={{ padding: '4px 10px', fontSize: '11px', fontFamily: 'var(--font-mono)', backgroundColor: '#06110c', border: '1px solid #26362e', color: '#a9bdb1', borderRadius: '2px' }}
            >
              Select all
            </button>
            <button
              onClick={() => void runComparison()}
              disabled={isLoading}
              style={{ padding: '6px 16px', fontSize: '11px', fontFamily: 'var(--font-mono)', backgroundColor: '#a31c1b', border: '1px solid #a31c1b', color: '#f1eae1', fontWeight: 600, borderRadius: '2px', cursor: isLoading ? 'not-allowed' : 'pointer' }}
            >
              {isLoading ? 'Running…' : 'Re-run comparison'}
            </button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px' }}>
          <div>
            <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
              ASSET UNDER TEST
            </label>
            <select
              value={selectedAsset}
              onChange={(event) => onAssetChange(event.target.value)}
              style={{ width: '100%', padding: '8px 10px', backgroundColor: '#06110c', border: '1px solid #26362e', color: '#f1eae1', borderRadius: '3px', fontFamily: 'var(--font-mono)', fontSize: '13px' }}
            >
              {assets.map((asset) => (
                <option key={asset.symbol} value={asset.symbol}>
                  {asset.symbol} — {asset.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
              UNIFIED HORIZON
            </label>
            <div style={{ display: 'flex', gap: '6px' }}>
              {[7, 14, 30, 60].map((horizon) => (
                <button
                  key={horizon}
                  onClick={() => setHorizonDays(horizon)}
                  style={{
                    flex: 1,
                    padding: '8px',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '12px',
                    borderRadius: '3px',
                    border: '1px solid',
                    borderColor: horizonDays === horizon ? '#a31c1b' : '#26362e',
                    backgroundColor: horizonDays === horizon ? 'rgba(163, 28, 27, 0.2)' : '#06110c',
                    color: horizonDays === horizon ? '#f1eae1' : '#8f9a92',
                    fontWeight: horizonDays === horizon ? 600 : 400,
                  }}
                >
                  {horizon}D
                </button>
              ))}
            </div>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
              EVALUATION WINDOW
            </label>
            <div style={{ display: 'flex', gap: '6px' }}>
              {([
                { id: 'tail_holdout', label: 'Held-out tail' },
                { id: 'forward', label: 'Forward' },
              ] as const).map((mode) => (
                <button
                  key={mode.id}
                  onClick={() => setEvaluationMode(mode.id)}
                  style={{
                    flex: 1,
                    padding: '8px 6px',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '11px',
                    borderRadius: '3px',
                    border: '1px solid',
                    borderColor: evaluationMode === mode.id ? '#a31c1b' : '#26362e',
                    backgroundColor: evaluationMode === mode.id ? 'rgba(163, 28, 27, 0.2)' : '#06110c',
                    color: evaluationMode === mode.id ? '#f1eae1' : '#8f9a92',
                  }}
                >
                  {mode.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {error && (
          <div style={{ padding: '10px 14px', backgroundColor: '#170c0c', border: '1px solid #a31c1b', borderRadius: '3px', color: '#f1eae1', fontSize: '11px', fontFamily: 'var(--font-mono)' }}>
            ⚠ {error}
            <button onClick={() => void runComparison()} style={{ marginLeft: '12px', textDecoration: 'underline', color: '#f1eae1', fontSize: '11px' }}>
              Retry
            </button>
          </div>
        )}

        {comparisonResult?.warnings?.map((warning) => (
          <div key={warning} style={{ fontSize: '11px', color: '#c9a15a', fontFamily: 'var(--font-mono)' }}>
            {warning}
          </div>
        ))}
      </div>

      <div ref={chartRef} style={{ backgroundColor: '#06110c', border: '1px solid #26362e', borderRadius: '4px', overflow: 'hidden' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 16px', borderBottom: '1px solid #1c2b23', backgroundColor: '#0a1711' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
              OVERLAY FORECAST TRAJECTORIES
            </span>
            <span style={{ color: '#26362e' }}>|</span>
            <span style={{ fontSize: '13px', color: '#f1eae1', fontWeight: 500 }}>
              {selectedAsset} · {horizonDays}-Day
            </span>
          </div>

          {comparisonResult?.isSimulated && (
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', padding: '2px 6px', borderRadius: '2px', backgroundColor: 'rgba(201, 161, 90, 0.12)', color: '#c9a15a', border: '1px solid rgba(201, 161, 90, 0.3)' }}>
              SIMULATED / DEMO
            </span>
          )}
        </div>

        <div style={{ position: 'relative', width: '100%', height: `${chartHeight}px` }}>
          {isLoading && (
            <div style={{ position: 'absolute', inset: 0, backgroundColor: 'rgba(6, 17, 12, 0.85)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 10 }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: '12px', color: '#a9bdb1' }}>RUNNING COMPARISON…</span>
            </div>
          )}

          {!isLoading && !comparisonResult && !error && (
            <div style={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#8f9a92', fontSize: '12px' }}>
              No comparison available.
            </div>
          )}

          {comparisonResult && (
            <svg width={chartWidth} height={chartHeight} style={{ display: 'block' }}>
              {[0, 0.25, 0.5, 0.75, 1].map((fraction, index) => {
                const value = minY + fraction * (maxY - minY);
                const y = getY(value);
                return (
                  <g key={index}>
                    <line x1={margin.left} y1={y} x2={margin.left + plotWidth} y2={y} stroke="#1c2b23" strokeWidth="1" strokeDasharray="3 3" />
                    <text x={margin.left + plotWidth + 8} y={y + 4} fill="#8f9a92" fontSize="10" fontFamily="var(--font-mono)">
                      ${value.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              <path d={histPath} fill="none" stroke="#a9bdb1" strokeWidth="1.6" />
              {actualsPath && <path d={actualsPath} fill="none" stroke="#c9a15a" strokeWidth="1.4" strokeDasharray="4 3" />}

              <line x1={originX} y1={margin.top} x2={originX} y2={margin.top + plotHeight} stroke="#a31c1b" strokeWidth="1.2" strokeDasharray="4 4" />
              <text x={originX} y={margin.top - 8} fill="#f1eae1" fontSize="9" fontFamily="var(--font-mono)" textAnchor="middle">
                ORIGIN
              </text>

              {comparisonResult.models.map((model) => {
                if (!model.forecastPoints || model.status === 'failed' || model.status === 'not_available') return null;
                const lastHist = hist[hist.length - 1];
                if (!lastHist) return null;
                const path =
                  `M ${originX} ${getY(lastHist.value)} ` +
                  model.forecastPoints.map((point, index) => `L ${getX(hist.length + index)} ${getY(point.mean)}`).join(' ');
                return (
                  <path
                    key={model.modelId}
                    d={path}
                    fill="none"
                    stroke={model.color}
                    strokeWidth="1.8"
                    strokeDasharray={model.status === 'simulated' ? '5 3' : 'none'}
                  />
                );
              })}
            </svg>
          )}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '16px', padding: '10px 16px', borderTop: '1px solid #1c2b23', backgroundColor: '#0a1711' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
            <span style={{ width: '12px', height: '2px', backgroundColor: '#a9bdb1', display: 'inline-block' }} />
            <span>Observed history</span>
          </div>
          {actuals.length > 0 && (
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
              <span style={{ width: '12px', height: '2px', backgroundColor: '#c9a15a', display: 'inline-block' }} />
              <span>Held-out actuals</span>
            </div>
          )}
          {comparisonResult?.models.map((model) => (
            <div key={model.modelId} style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#f1eae1' }}>
              <span style={{ width: '12px', height: '2.5px', backgroundColor: model.color, display: 'inline-block' }} />
              <span>{model.modelName}</span>
            </div>
          ))}
        </div>
      </div>

      <div style={{ backgroundColor: '#0a1711', border: '1px solid #26362e', borderRadius: '4px', overflow: 'hidden' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid #1c2b23', fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
          EVALUATION TABLE{' '}
          {comparisonResult?.evaluationMode === 'held_out_tail' && '· HELD-OUT TAIL'}
          {comparisonResult?.evaluationMode === 'post_origin' && '· POST-ORIGIN'}
          {comparisonResult?.evaluationMode === 'none' && '· NO OBSERVED WINDOW'}
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '12px' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid #1c2b23', backgroundColor: '#06110c', color: '#8f9a92', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                <th style={{ padding: '10px 16px' }}>METHOD</th>
                <th style={{ padding: '10px 16px' }}>STATUS</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>ENDPOINT</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>Δ%</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>INPUT VOL (ANN.)</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>MAE</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>RMSE</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>MAPE</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>DIR. ACC.</th>
              </tr>
            </thead>
            <tbody>
              {comparisonResult?.models.map((model) => {
                const isPositive = (model.percentChange ?? 0) >= 0;
                const metrics = model.metrics;
                return (
                  <tr key={model.modelId} style={{ borderBottom: '1px solid #16241c' }}>
                    <td style={{ padding: '12px 16px', fontWeight: 600, color: '#f1eae1' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: model.color }} />
                        {model.modelName}
                      </div>
                      <div style={{ fontSize: '10px', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
                        {model.modelId} · {model.methodKind}
                      </div>
                    </td>
                    <td style={{ padding: '12px 16px' }} title={model.errorMessage ?? model.metricsUnavailableReason ?? undefined}>
                      <span
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: '10px',
                          padding: '2px 6px',
                          borderRadius: '2px',
                          backgroundColor: model.status === 'failed' || model.status === 'not_available' ? 'rgba(163, 28, 27, 0.2)' : 'rgba(201, 161, 90, 0.12)',
                          color: model.status === 'failed' || model.status === 'not_available' ? '#a31c1b' : '#c9a15a',
                          border: `1px solid ${model.status === 'failed' || model.status === 'not_available' ? 'rgba(163, 28, 27, 0.4)' : 'rgba(201, 161, 90, 0.3)'}`,
                        }}
                      >
                        {model.status.toUpperCase()}
                      </span>
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: '#f1eae1', fontWeight: 600 }}>
                      {model.endpointValue != null ? `$${model.endpointValue.toFixed(2)}` : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', fontWeight: 600, color: model.percentChange != null ? (isPositive ? '#66b895' : '#a31c1b') : '#8f9a92' }}>
                      {model.percentChange != null ? `${isPositive ? '+' : ''}${model.percentChange.toFixed(2)}%` : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
                      {model.realizedVolAnnualized != null ? `${model.realizedVolAnnualized.toFixed(1)}%` : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: metrics ? '#f1eae1' : '#8f9a92' }}>
                      {metrics ? metrics.mae.toFixed(2) : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: metrics ? '#f1eae1' : '#8f9a92' }}>
                      {metrics ? metrics.rmse.toFixed(2) : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: metrics?.mape != null ? '#f1eae1' : '#8f9a92' }}>
                      {metrics?.mape != null ? `${metrics.mape.toFixed(2)}%` : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: metrics?.directionalAccuracy != null ? '#f1eae1' : '#8f9a92' }}>
                      {metrics?.directionalAccuracy != null ? `${(metrics.directionalAccuracy * 100).toFixed(1)}%` : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div style={{ padding: '10px 16px', fontSize: '11px', color: '#8f9a92', fontStyle: 'italic', borderTop: '1px solid #1c2b23', backgroundColor: '#06110c' }}>
          {hasMetrics
            ? `Metrics are computed against observed closes from ${comparisonResult?.evaluationOriginDate ?? 'the origin'} onward. Input volatility is measured, not forecast.`
            : 'No metrics are shown because no observed prices exist for the evaluation window. Values are never imputed.'}
        </div>
      </div>
    </div>
  );
};
