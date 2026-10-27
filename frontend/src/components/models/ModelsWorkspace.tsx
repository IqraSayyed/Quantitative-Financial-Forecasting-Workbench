import React, { useState, useEffect, useRef } from 'react';
import type { AssetMetadata, ModelCapability, MultiModelComparisonResult } from '../../types';
import { apiClient } from '../../api/client';

interface ModelsWorkspaceProps {
  assets: AssetMetadata[];
  models: ModelCapability[];
  selectedAsset: string;
  onAssetChange: (asset: string) => void;
}

export const ModelsWorkspace: React.FC<ModelsWorkspaceProps> = ({
  assets,
  models,
  selectedAsset,
  onAssetChange
}) => {
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>([
    'timesfm-base',
    'timesfm-lora-general',
    'timesfm-lora-bull',
    'timesfm-lora-bear',
    'timesfm-lora-crisis',
    'timesfm-regime-routed'
  ]);
  const [horizonDays, setHorizonDays] = useState<number>(30);
  const [comparisonResult, setComparisonResult] = useState<MultiModelComparisonResult | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const chartRef = useRef<HTMLDivElement>(null);
  const [chartWidth, setChartWidth] = useState<number>(860);

  // Resize observer for comparison chart
  useEffect(() => {
    if (!chartRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          setChartWidth(Math.max(480, entry.contentRect.width));
        }
      }
    });
    observer.observe(chartRef.current);
    return () => observer.disconnect();
  }, []);

  // Run comparison on mount or asset change
  const runComparison = React.useCallback(async () => {
    if (selectedModelIds.length === 0) {
      setError('Please select at least one model to run comparison.');
      return;
    }

    setIsLoading(true);
    setError(null);

    const assetMeta = assets.find(a => a.symbol === selectedAsset) || assets[0];
    const end = assetMeta.historicalEnd;
    const d = new Date(end);
    d.setFullYear(d.getFullYear() - 1);
    const start = d.toISOString().split('T')[0];

    try {
      const res = await apiClient.compareModels({
        asset: selectedAsset,
        historicalStart: start,
        historicalEnd: end,
        horizonDays,
        modelIds: selectedModelIds
      });

      if (res.success && res.data) {
        setComparisonResult(res.data);
      } else {
        setError(res.error || 'Failed to generate model comparison');
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Comparison request failed');
    } finally {
      setIsLoading(false);
    }
  }, [selectedAsset, horizonDays, selectedModelIds, assets]);

  useEffect(() => {
    runComparison();
  }, [runComparison]);

  const toggleModelSelection = (id: string) => {
    if (selectedModelIds.includes(id)) {
      if (selectedModelIds.length === 1) return; // keep at least one
      setSelectedModelIds(selectedModelIds.filter(m => m !== id));
    } else {
      setSelectedModelIds([...selectedModelIds, id]);
    }
  };

  const selectAll = () => {
    setSelectedModelIds(models.map(m => m.id));
  };

  // SVG Chart Calculations for Overlay
  const chartHeight = 360;
  const margin = { top: 30, right: 80, bottom: 40, left: 24 };
  const plotWidth = Math.max(100, chartWidth - margin.left - margin.right);
  const plotHeight = Math.max(100, chartHeight - margin.top - margin.bottom);

  let minY = Infinity;
  let maxY = -Infinity;

  if (comparisonResult) {
    comparisonResult.historicalPoints.forEach(p => {
      if (p.value < minY) minY = p.value;
      if (p.value > maxY) maxY = p.value;
    });

    comparisonResult.models.forEach(m => {
      if (m.forecastPoints) {
        m.forecastPoints.forEach(p => {
          if (p.mean < minY) minY = p.mean;
          if (p.mean > maxY) maxY = p.mean;
        });
      }
    });

    if (minY === Infinity || maxY === -Infinity) {
      minY = comparisonResult.lastObservedValue * 0.9;
      maxY = comparisonResult.lastObservedValue * 1.1;
    }

    const yPad = (maxY - minY) * 0.08 || 10;
    minY -= yPad;
    maxY += yPad;
  }

  const hist = comparisonResult?.historicalPoints || [];
  const totalCount = hist.length + horizonDays;
  const getX = (index: number) => margin.left + (index / Math.max(1, totalCount - 1)) * plotWidth;
  const getY = (val: number) => margin.top + plotHeight - ((val - minY) / (maxY - minY)) * plotHeight;
  const originX = hist.length > 0 ? getX(hist.length - 1) : margin.left;

  const histPath = hist.reduce((acc, p, i) => {
    const x = getX(i);
    const y = getY(p.value);
    return i === 0 ? `M ${x} ${y}` : `${acc} L ${x} ${y}`;
  }, '');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '28px', paddingBottom: '40px' }}>
      {/* Editorial Header */}
      <div style={{ borderBottom: '1px solid #26362e', paddingBottom: '20px' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.14em', textTransform: 'uppercase', color: '#8f9a92', marginBottom: '6px' }}>
          MODEL ARCHITECTURE & COMPARISON BENCH
        </div>
        <h1 style={{ fontFamily: 'var(--font-display)', fontSize: '2.5rem', fontWeight: 500, color: '#f1eae1', letterSpacing: '-0.02em', marginBottom: '8px' }}>
          TimesFM Foundation & Specialized LoRA Experts
        </h1>
        <p style={{ fontFamily: 'var(--font-sans)', fontSize: '0.9375rem', color: '#a9bdb1', maxWidth: '720px', lineHeight: 1.45 }}>
          Inspect the 6 quantitative model configurations. Compare zero-shot generalization against regime-specialized Low-Rank Adaptations and mixture-of-experts dynamic routing.
        </p>
      </div>

      {/* Model Cards Grid */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
            INTENDED MODEL CONFIGURATIONS (6 ARCHITECTURES)
          </div>
          <span style={{ fontSize: '11px', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
            Google TimesFM 200M Backbone
          </span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '16px' }}>
          {models.map(m => {
            const isSelected = selectedModelIds.includes(m.id);
            return (
              <div
                key={m.id}
                onClick={() => toggleModelSelection(m.id)}
                style={{
                  backgroundColor: isSelected ? '#0d1d16' : '#0a1711',
                  border: '1px solid',
                  borderColor: isSelected ? '#a31c1b' : '#26362e',
                  borderRadius: '4px',
                  padding: '16px',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                  gap: '12px',
                  transition: 'all 0.15s ease'
                }}
              >
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '8px' }}>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '10px',
                        letterSpacing: '0.06em',
                        textTransform: 'uppercase',
                        color: '#8f9a92'
                      }}
                    >
                      {m.category}
                    </span>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '9px',
                        padding: '2px 5px',
                        borderRadius: '2px',
                        backgroundColor: m.status === 'available' ? 'rgba(102, 184, 149, 0.15)' : 'rgba(201, 161, 90, 0.12)',
                        color: m.status === 'available' ? '#66b895' : '#c9a15a',
                        border: `1px solid ${m.status === 'available' ? 'rgba(102, 184, 149, 0.3)' : 'rgba(201, 161, 90, 0.3)'}`
                      }}
                    >
                      {m.status.toUpperCase()}
                    </span>
                  </div>

                  <h3 style={{ fontSize: '16px', color: '#f1eae1', fontWeight: 600, marginBottom: '6px' }}>
                    {m.name}
                  </h3>
                  <p style={{ fontSize: '12px', color: '#a9bdb1', lineHeight: '1.4' }}>
                    {m.description}
                  </p>
                </div>

                <div style={{ borderTop: '1px solid #1c2b23', paddingTop: '10px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>
                  <span>
                    {m.loraRank ? `LoRA Rank: r=${m.loraRank}` : 'Zero-Shot Weights'}
                  </span>
                  <span style={{ color: isSelected ? '#a31c1b' : '#4a5750', fontWeight: 600 }}>
                    {isSelected ? '✓ Selected in Comparison' : '+ Click to Compare'}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Comparison Controls Studio */}
      <div
        style={{
          backgroundColor: '#0a1711',
          border: '1px solid #26362e',
          borderRadius: '4px',
          padding: '20px',
          display: 'flex',
          flexDirection: 'column',
          gap: '16px'
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
              CROSS-MODEL COMPARISON CONTROLS
            </div>
            <div style={{ fontSize: '13px', color: '#a9bdb1' }}>
              Comparing {selectedModelIds.length} of {models.length} models across {horizonDays}-day horizon
            </div>
          </div>

          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              onClick={selectAll}
              style={{
                padding: '4px 10px',
                fontSize: '11px',
                fontFamily: 'var(--font-mono)',
                backgroundColor: '#06110c',
                border: '1px solid #26362e',
                color: '#a9bdb1',
                borderRadius: '2px'
              }}
            >
              Select All 6 Models
            </button>
            <button
              onClick={runComparison}
              disabled={isLoading}
              style={{
                padding: '6px 16px',
                fontSize: '11px',
                fontFamily: 'var(--font-mono)',
                backgroundColor: '#a31c1b',
                border: '1px solid #a31c1b',
                color: '#f1eae1',
                fontWeight: 600,
                borderRadius: '2px',
                cursor: isLoading ? 'not-allowed' : 'pointer'
              }}
            >
              {isLoading ? 'Running Comparison...' : 'Re-Run Comparison'}
            </button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '16px' }}>
          <div>
            <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
              ASSET UNDER TEST
            </label>
            <select
              value={selectedAsset}
              onChange={(e) => onAssetChange(e.target.value)}
              style={{
                width: '100%',
                padding: '8px 10px',
                backgroundColor: '#06110c',
                border: '1px solid #26362e',
                color: '#f1eae1',
                borderRadius: '3px',
                fontFamily: 'var(--font-mono)',
                fontSize: '13px'
              }}
            >
              {assets.map(a => (
                <option key={a.symbol} value={a.symbol}>
                  {a.symbol} — {a.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
              UNIFIED FORECAST HORIZON
            </label>
            <div style={{ display: 'flex', gap: '6px' }}>
              {[7, 14, 30, 60].map(h => (
                <button
                  key={h}
                  onClick={() => setHorizonDays(h)}
                  style={{
                    flex: 1,
                    padding: '8px',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '12px',
                    borderRadius: '3px',
                    border: '1px solid',
                    borderColor: horizonDays === h ? '#a31c1b' : '#26362e',
                    backgroundColor: horizonDays === h ? 'rgba(163, 28, 27, 0.2)' : '#06110c',
                    color: horizonDays === h ? '#f1eae1' : '#8f9a92',
                    fontWeight: horizonDays === h ? 600 : 400
                  }}
                >
                  {h}D
                </button>
              ))}
            </div>
          </div>
        </div>

        {error && (
          <div style={{ padding: '10px 14px', backgroundColor: '#170c0c', border: '1px solid #a31c1b', borderRadius: '3px', color: '#f1eae1', fontSize: '11px', fontFamily: 'var(--font-mono)' }}>
            ⚠ {error}
          </div>
        )}
      </div>

      {/* Comparison Overlay Chart */}
      <div
        ref={chartRef}
        style={{
          backgroundColor: '#06110c',
          border: '1px solid #26362e',
          borderRadius: '4px',
          overflow: 'hidden'
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 16px', borderBottom: '1px solid #1c2b23', backgroundColor: '#0a1711' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
              OVERLAY FORECAST TRAJECTORIES
            </span>
            <span style={{ color: '#26362e' }}>|</span>
            <span style={{ fontSize: '13px', color: '#f1eae1', fontWeight: 500 }}>
              {selectedAsset} · {horizonDays}-Day Comparison
            </span>
          </div>

          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              padding: '2px 6px',
              borderRadius: '2px',
              backgroundColor: 'rgba(201, 161, 90, 0.12)',
              color: '#c9a15a',
              border: '1px solid rgba(201, 161, 90, 0.3)'
            }}
          >
            SIMULATED BENCHMARK
          </span>
        </div>

        {/* SVG Plot */}
        <div style={{ position: 'relative', width: '100%', height: `${chartHeight}px` }}>
          {isLoading && (
            <div style={{ position: 'absolute', inset: 0, backgroundColor: 'rgba(6, 17, 12, 0.85)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 10 }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: '12px', color: '#a9bdb1' }}>
                GENERATING MULTI-MODEL TRAJECTORIES...
              </span>
            </div>
          )}

          {comparisonResult && (
            <svg width={chartWidth} height={chartHeight} style={{ display: 'block' }}>
              {/* Y Ticks */}
              {[0, 0.25, 0.5, 0.75, 1.0].map((pct, idx) => {
                const val = minY + pct * (maxY - minY);
                const y = getY(val);
                return (
                  <g key={idx}>
                    <line x1={margin.left} y1={y} x2={margin.left + plotWidth} y2={y} stroke="#1c2b23" strokeWidth="1" strokeDasharray="3 3" />
                    <text x={margin.left + plotWidth + 8} y={y + 4} fill="#8f9a92" fontSize="10" fontFamily="var(--font-mono)">
                      ${val.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {/* Historical Path */}
              <path d={histPath} fill="none" stroke="#a9bdb1" strokeWidth="1.6" />

              {/* Origin Line */}
              <line x1={originX} y1={margin.top} x2={originX} y2={margin.top + plotHeight} stroke="#a31c1b" strokeWidth="1.2" strokeDasharray="4 4" />
              <text x={originX} y={margin.top - 8} fill="#f1eae1" fontSize="9" fontFamily="var(--font-mono)" textAnchor="middle">
                T₀
              </text>

              {/* Overlaid Model Forecast Paths */}
              {comparisonResult.models.map(m => {
                if (!m.forecastPoints || m.status === 'failed' || m.status === 'not_available') return null;
                const lastHist = hist[hist.length - 1];
                if (!lastHist) return null;

                const pathD = `M ${originX} ${getY(lastHist.value)}` +
                  m.forecastPoints.map((p, i) => ` L ${getX(hist.length + i)} ${getY(p.mean)}`).join('');

                return (
                  <path
                    key={m.modelId}
                    d={pathD}
                    fill="none"
                    stroke={m.color}
                    strokeWidth={m.modelId === 'timesfm-regime-routed' ? '2.4' : '1.8'}
                    strokeDasharray={m.modelId === 'timesfm-base' ? '4 3' : 'none'}
                  />
                );
              })}
            </svg>
          )}
        </div>

        {/* Legend */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '16px', padding: '10px 16px', borderTop: '1px solid #1c2b23', backgroundColor: '#0a1711' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
            <span style={{ width: '12px', height: '2px', backgroundColor: '#a9bdb1', display: 'inline-block' }} />
            <span>Observed History</span>
          </div>

          {comparisonResult?.models.map(m => (
            <div key={m.modelId} style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#f1eae1' }}>
              <span style={{ width: '12px', height: '2.5px', backgroundColor: m.color, display: 'inline-block' }} />
              <span>{m.modelName}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Comparison Summary Table */}
      <div
        style={{
          backgroundColor: '#0a1711',
          border: '1px solid #26362e',
          borderRadius: '4px',
          overflow: 'hidden'
        }}
      >
        <div style={{ padding: '12px 16px', borderBottom: '1px solid #1c2b23', fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
          MODEL EVALUATION & ENDPOINT COMPARISON TABLE
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '12px' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid #1c2b23', backgroundColor: '#06110c', color: '#8f9a92', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                <th style={{ padding: '10px 16px' }}>MODEL ARCHITECTURE</th>
                <th style={{ padding: '10px 16px' }}>CATEGORY</th>
                <th style={{ padding: '10px 16px' }}>STATUS</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>ENDPOINT ($T₊ₕ)</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>PREDICTED Δ%</th>
                <th style={{ padding: '10px 16px', textAlign: 'right' }}>IMPLIED VOLATILITY</th>
              </tr>
            </thead>
            <tbody>
              {comparisonResult?.models.map(m => {
                const meta = models.find(mod => mod.id === m.modelId);
                const isPos = (m.percentChange ?? 0) >= 0;

                return (
                  <tr key={m.modelId} style={{ borderBottom: '1px solid #16241c' }}>
                    <td style={{ padding: '12px 16px', fontWeight: 600, color: '#f1eae1', display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: m.color }} />
                      {m.modelName}
                    </td>
                    <td style={{ padding: '12px 16px', color: '#8f9a92', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                      {meta?.category || 'Expert'}
                    </td>
                    <td style={{ padding: '12px 16px' }}>
                      <span
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: '10px',
                          padding: '2px 6px',
                          borderRadius: '2px',
                          backgroundColor: m.status === 'failed' ? 'rgba(163, 28, 27, 0.2)' : 'rgba(201, 161, 90, 0.12)',
                          color: m.status === 'failed' ? '#a31c1b' : '#c9a15a',
                          border: `1px solid ${m.status === 'failed' ? 'rgba(163, 28, 27, 0.4)' : 'rgba(201, 161, 90, 0.3)'}`
                        }}
                      >
                        {m.status.toUpperCase()}
                      </span>
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: '#f1eae1', fontWeight: 600 }}>
                      {m.endpointValue ? `$${m.endpointValue.toFixed(2)}` : 'N/A'}
                    </td>
                    <td
                      style={{
                        padding: '12px 16px',
                        textAlign: 'right',
                        fontFamily: 'var(--font-mono)',
                        fontWeight: 600,
                        color: m.percentChange !== undefined ? (isPos ? '#66b895' : '#a31c1b') : '#8f9a92'
                      }}
                    >
                      {m.percentChange !== undefined ? `${isPos ? '+' : ''}${m.percentChange.toFixed(2)}%` : 'N/A'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right', fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
                      {m.predictedVolAnnualized ? `${(m.predictedVolAnnualized * 100).toFixed(1)}%` : 'N/A'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div style={{ padding: '10px 16px', fontSize: '11px', color: '#8f9a92', fontStyle: 'italic', borderTop: '1px solid #1c2b23', backgroundColor: '#06110c' }}>
          * Multi-model comparison executes each model in an isolated boundary; independent failures do not disrupt remaining inferences. Evaluation metrics (MAE/RMSE) are withheld until valid historical validation observations are supplied.
        </div>
      </div>
    </div>
  );
};
