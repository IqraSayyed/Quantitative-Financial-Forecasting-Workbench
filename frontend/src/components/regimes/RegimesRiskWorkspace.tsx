import React, { useState, useEffect } from 'react';
import type { AssetMetadata, RegimeAnalysis, RegimeType, RiskAnalysis } from '../../types';
import { apiClient } from '../../api/client';

interface RegimesRiskWorkspaceProps {
  assets: AssetMetadata[];
  selectedAsset: string;
  onAssetChange: (asset: string) => void;
}

export const RegimesRiskWorkspace: React.FC<RegimesRiskWorkspaceProps> = ({
  assets,
  selectedAsset,
  onAssetChange
}) => {
  const [regimeData, setRegimeData] = useState<RegimeAnalysis | null>(null);
  const [riskData, setRiskData] = useState<RiskAnalysis | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);

  useEffect(() => {
    let isMounted = true;
    const fetchData = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const [regimeRes, riskRes] = await Promise.all([
          apiClient.getRegimeAnalysis(selectedAsset),
          apiClient.getRiskAnalysis(selectedAsset)
        ]);

        if (!isMounted) return;

        if (regimeRes.success && regimeRes.data) {
          setRegimeData(regimeRes.data);
          if (regimeRes.data.historicalTimeline.length > 0) {
            setSelectedSpanId(regimeRes.data.historicalTimeline[regimeRes.data.historicalTimeline.length - 1].id);
          }
        } else {
          setError(regimeRes.error || 'Failed to load regime analytics');
        }

        if (riskRes.success && riskRes.data) {
          setRiskData(riskRes.data);
        }
      } catch (err: unknown) {
        if (!isMounted) return;
        setError(err instanceof Error ? err.message : 'Analysis failed');
      } finally {
        if (isMounted) setIsLoading(false);
      }
    };

    fetchData();
    return () => { isMounted = false; };
  }, [selectedAsset]);

  const getRegimeColor = (regime: RegimeType) => {
    switch (regime) {
      case 'Bull': return '#66b895';
      case 'Bear': return '#a31c1b';
      case 'Crisis': return '#800e0d';
      case 'Unverified':
      default: return '#c9a15a';
    }
  };

  const selectedSpan = regimeData?.historicalTimeline.find(s => s.id === selectedSpanId);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', paddingBottom: '40px' }}>
      {/* Editorial Header */}
      <div style={{ borderBottom: '1px solid #26362e', paddingBottom: '20px' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.14em', textTransform: 'uppercase', color: '#8f9a92', marginBottom: '6px' }}>
          REGIME-AWARE ECONOMETRICS & RISK PROFILING
        </div>
        <h1 style={{ fontFamily: 'var(--font-display)', fontSize: '2.5rem', fontWeight: 500, color: '#f1eae1', letterSpacing: '-0.02em', marginBottom: '8px' }}>
          Market Regimes & Tail-Risk Analytics
        </h1>
        <p style={{ fontFamily: 'var(--font-sans)', fontSize: '0.9375rem', color: '#a9bdb1', maxWidth: '720px', lineHeight: 1.45 }}>
          Hidden Markov Models (HMM) uncover latent non-stationary market states (Bull, Bear, Crisis). Realised volatility and drawdown analytics benchmark portfolio vulnerability before dispatching regime-specialized LoRA experts.
        </p>

        {/* Asset Selector */}
        <div style={{ marginTop: '16px', display: 'flex', alignItems: 'center', gap: '12px' }}>
          <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>SELECT ASSET:</span>
          <select
            value={selectedAsset}
            onChange={(e) => onAssetChange(e.target.value)}
            style={{
              padding: '6px 12px',
              backgroundColor: '#0a1711',
              border: '1px solid #26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontFamily: 'var(--font-mono)',
              fontSize: '12px'
            }}
          >
            {assets.map(a => (
              <option key={a.symbol} value={a.symbol}>
                {a.symbol} — {a.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {isLoading && (
        <div style={{ padding: '60px', textAlign: 'center', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
          LOADING HMM REGIME POSTERIOR DISTRIBUTIONS & RISK TIME-SERIES...
        </div>
      )}

      {error && !isLoading && (
        <div style={{ padding: '24px', backgroundColor: '#170c0c', border: '1px solid #a31c1b', borderRadius: '4px', color: '#f1eae1' }}>
          <div style={{ color: '#a31c1b', fontWeight: 600, marginBottom: '6px' }}>Diagnostics Alert</div>
          <div style={{ fontSize: '12px', color: '#8f9a92' }}>{error}</div>
        </div>
      )}

      {!isLoading && regimeData && riskData && (
        <>
          {/* SECTION 1: REGIME EXPLORER */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
                1. LATENT REGIME CLASSIFIER (HMM 3-STATE ESTIMATION)
              </div>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: '#8f9a92' }}>
                Updated: {regimeData.dataTimestamp}
              </span>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'minmax(280px, 1fr) minmax(360px, 1.4fr)', gap: '20px' }}>
              {/* Current Regime State Card */}
              <div
                style={{
                  backgroundColor: '#0a1711',
                  border: '1px solid #26362e',
                  borderRadius: '4px',
                  padding: '20px',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                  gap: '16px'
                }}
              >
                <div>
                  <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: '8px' }}>
                    CURRENT ESTIMATED REGIME
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '8px' }}>
                    <span
                      style={{
                        padding: '4px 12px',
                        fontSize: '16px',
                        fontWeight: 700,
                        fontFamily: 'var(--font-mono)',
                        borderRadius: '3px',
                        backgroundColor: `${getRegimeColor(regimeData.currentRegime)}20`,
                        color: getRegimeColor(regimeData.currentRegime),
                        border: `1px solid ${getRegimeColor(regimeData.currentRegime)}`
                      }}
                    >
                      {regimeData.currentRegime.toUpperCase()}
                    </span>
                    <span style={{ fontSize: '12px', color: '#a9bdb1', fontFamily: 'var(--font-mono)' }}>
                      Active for {regimeData.durationDays} trading sessions
                    </span>
                  </div>
                  <p style={{ fontSize: '12px', color: '#8f9a92', lineHeight: '1.45' }}>
                    Latent statistical regime identified via Gaussian HMM. Reflects sustained low volatility and positive momentum with high persistence probability.
                  </p>
                </div>

                {/* Posterior State Probabilities */}
                <div>
                  <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', marginBottom: '8px' }}>
                    POSTERIOR STATE PROBABILITIES P(Sₜ = k | Y₁:ₜ)
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {/* Bull */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', fontFamily: 'var(--font-mono)', marginBottom: '3px' }}>
                        <span style={{ color: '#66b895' }}>Bull State (Low Vol Drift)</span>
                        <span style={{ color: '#f1eae1' }}>{(regimeData.probabilities.bull * 100).toFixed(1)}%</span>
                      </div>
                      <div style={{ width: '100%', height: '6px', backgroundColor: '#06110c', borderRadius: '2px', overflow: 'hidden' }}>
                        <div style={{ width: `${regimeData.probabilities.bull * 100}%`, height: '100%', backgroundColor: '#66b895' }} />
                      </div>
                    </div>

                    {/* Bear */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', fontFamily: 'var(--font-mono)', marginBottom: '3px' }}>
                        <span style={{ color: '#a31c1b' }}>Bear State (Elevated Volatility)</span>
                        <span style={{ color: '#f1eae1' }}>{(regimeData.probabilities.bear * 100).toFixed(1)}%</span>
                      </div>
                      <div style={{ width: '100%', height: '6px', backgroundColor: '#06110c', borderRadius: '2px', overflow: 'hidden' }}>
                        <div style={{ width: `${regimeData.probabilities.bear * 100}%`, height: '100%', backgroundColor: '#a31c1b' }} />
                      </div>
                    </div>

                    {/* Crisis */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', fontFamily: 'var(--font-mono)', marginBottom: '3px' }}>
                        <span style={{ color: '#800e0d' }}>Crisis & Tail Risk (Negative Jump)</span>
                        <span style={{ color: '#f1eae1' }}>{(regimeData.probabilities.crisis * 100).toFixed(1)}%</span>
                      </div>
                      <div style={{ width: '100%', height: '6px', backgroundColor: '#06110c', borderRadius: '2px', overflow: 'hidden' }}>
                        <div style={{ width: `${regimeData.probabilities.crisis * 100}%`, height: '100%', backgroundColor: '#800e0d' }} />
                      </div>
                    </div>
                  </div>
                </div>

                <div style={{ fontSize: '10px', color: '#8f9a92', fontStyle: 'italic', borderTop: '1px solid #1c2b23', paddingTop: '8px' }}>
                  * Probabilities are latent econometric estimations and should not be treated as deterministic ground truth.
                </div>
              </div>

              {/* Markov Transition Matrix Table */}
              <div
                style={{
                  backgroundColor: '#0a1711',
                  border: '1px solid #26362e',
                  borderRadius: '4px',
                  padding: '20px',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                  gap: '14px'
                }}
              >
                <div>
                  <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: '4px' }}>
                    MARKOV REGIME TRANSITION MATRIX P(Sₜ₊₁ | Sₜ)
                  </div>
                  <p style={{ fontSize: '12px', color: '#a9bdb1', marginBottom: '12px' }}>
                    Probability of transitioning from state $i$ (row) to state $j$ (column) in the next trading session.
                  </p>

                  <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'center', fontSize: '12px', fontFamily: 'var(--font-mono)' }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid #26362e', color: '#8f9a92' }}>
                        <th style={{ padding: '8px', textAlign: 'left' }}>FROM \ TO</th>
                        <th style={{ padding: '8px', color: '#66b895' }}>BULL</th>
                        <th style={{ padding: '8px', color: '#a31c1b' }}>BEAR</th>
                        <th style={{ padding: '8px', color: '#800e0d' }}>CRISIS</th>
                      </tr>
                    </thead>
                    <tbody>
                      {regimeData.transitionMatrix.labels.map((rowLabel, rIdx) => (
                        <tr key={rowLabel} style={{ borderBottom: '1px solid #16241c' }}>
                          <td style={{ padding: '10px 8px', textAlign: 'left', fontWeight: 600, color: getRegimeColor(rowLabel) }}>
                            {rowLabel.toUpperCase()}
                          </td>
                          {regimeData.transitionMatrix.matrix[rIdx].map((prob, cIdx) => {
                            const isDiagonal = rIdx === cIdx;
                            return (
                              <td
                                key={cIdx}
                                style={{
                                  padding: '10px 8px',
                                  color: isDiagonal ? '#f1eae1' : '#a9bdb1',
                                  fontWeight: isDiagonal ? 700 : 400,
                                  backgroundColor: isDiagonal ? 'rgba(38, 54, 46, 0.4)' : 'transparent'
                                }}
                              >
                                {(prob * 100).toFixed(1)}%
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div style={{ fontSize: '11px', color: '#a9bdb1', borderTop: '1px solid #1c2b23', paddingTop: '8px' }}>
                  Diagonal values highlight regime persistence: Bull regimes exhibit 94.2% daily retention stability.
                </div>
              </div>
            </div>

            {/* Historical Regime Timeline Bar */}
            <div
              style={{
                backgroundColor: '#0a1711',
                border: '1px solid #26362e',
                borderRadius: '4px',
                padding: '20px'
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  HISTORICAL REGIME TIMELINE (2021 – 2024)
                </div>
                <span style={{ fontSize: '11px', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
                  Click span to inspect regime characteristics
                </span>
              </div>

              {/* Segmented Timeline */}
              <div style={{ display: 'flex', height: '36px', borderRadius: '4px', overflow: 'hidden', border: '1px solid #26362e', marginBottom: '14px' }}>
                {regimeData.historicalTimeline.map((span) => {
                  const isSelected = span.id === selectedSpanId;
                  const totalDays = regimeData.historicalTimeline.reduce((acc, s) => acc + s.durationDays, 0);
                  const flexBasis = `${(span.durationDays / totalDays) * 100}%`;

                  return (
                    <div
                      key={span.id}
                      onClick={() => setSelectedSpanId(span.id)}
                      title={`${span.regime} (${span.startDate} to ${span.endDate})`}
                      style={{
                        flexBasis,
                        backgroundColor: getRegimeColor(span.regime),
                        opacity: isSelected ? 1 : 0.65,
                        cursor: 'pointer',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        color: '#f1eae1',
                        fontSize: '11px',
                        fontFamily: 'var(--font-mono)',
                        fontWeight: 600,
                        borderRight: '1px solid #06110c',
                        transition: 'opacity 0.15s ease'
                      }}
                    >
                      {span.durationDays > 60 ? span.regime.toUpperCase() : ''}
                    </div>
                  );
                })}
              </div>

              {/* Selected Span Details */}
              {selectedSpan && (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '12px', padding: '12px', backgroundColor: '#06110c', borderRadius: '3px', border: '1px solid #1c2b23' }}>
                  <div>
                    <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>SELECTED SPAN</div>
                    <div style={{ fontSize: '13px', fontWeight: 600, color: getRegimeColor(selectedSpan.regime), fontFamily: 'var(--font-mono)' }}>
                      {selectedSpan.regime.toUpperCase()} ({selectedSpan.durationDays} Days)
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>SPAN WINDOW</div>
                    <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                      {selectedSpan.startDate} → {selectedSpan.endDate}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>ANNUALIZED RETURN</div>
                    <div style={{ fontSize: '13px', fontWeight: 600, color: selectedSpan.meanAnnualizedReturn >= 0 ? '#66b895' : '#a31c1b', fontFamily: 'var(--font-mono)' }}>
                      {(selectedSpan.meanAnnualizedReturn * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>ANNUALIZED VOLATILITY</div>
                    <div style={{ fontSize: '13px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                      {(selectedSpan.volatilityAnnualized * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* SECTION 2: RISK ANALYSIS */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
                2. HISTORICAL REALISED RISK & TAIL METRICS
              </div>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: '#8f9a92' }}>
                Separate Realised Historical vs Forward Predicted
              </span>
            </div>

            {/* Risk Metrics Tiles */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '16px' }}>
              {/* 20D Realized Vol */}
              <div style={{ backgroundColor: '#0a1711', border: '1px solid #26362e', borderRadius: '4px', padding: '16px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>REALISED VOL (20D)</div>
                <div style={{ fontSize: '20px', fontWeight: 700, color: '#f1eae1', fontFamily: 'var(--font-mono)', margin: '4px 0' }}>
                  {riskData.realizedVol20d.toFixed(1)}%
                </div>
                <div style={{ fontSize: '11px', color: '#8f9a92' }}>Annualized Standard Deviation</div>
              </div>

              {/* 60D Realized Vol */}
              <div style={{ backgroundColor: '#0a1711', border: '1px solid #26362e', borderRadius: '4px', padding: '16px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>REALISED VOL (60D)</div>
                <div style={{ fontSize: '20px', fontWeight: 700, color: '#f1eae1', fontFamily: 'var(--font-mono)', margin: '4px 0' }}>
                  {riskData.realizedVol60d.toFixed(1)}%
                </div>
                <div style={{ fontSize: '11px', color: '#8f9a92' }}>Medium-Term Volatility</div>
              </div>

              {/* Maximum Drawdown */}
              <div style={{ backgroundColor: '#0a1711', border: '1px solid #26362e', borderRadius: '4px', padding: '16px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>MAX DRAWDOWN (MDD)</div>
                <div style={{ fontSize: '20px', fontWeight: 700, color: '#a31c1b', fontFamily: 'var(--font-mono)', margin: '4px 0' }}>
                  {riskData.maxDrawdown.toFixed(1)}%
                </div>
                <div style={{ fontSize: '11px', color: '#8f9a92' }}>3-Year Peak-to-Trough</div>
              </div>

              {/* 1D VaR 95% */}
              <div style={{ backgroundColor: '#0a1711', border: '1px solid #26362e', borderRadius: '4px', padding: '16px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>VALUE-AT-RISK (95%)</div>
                <div style={{ fontSize: '20px', fontWeight: 700, color: '#a31c1b', fontFamily: 'var(--font-mono)', margin: '4px 0' }}>
                  {riskData.var95.toFixed(2)}%
                </div>
                <div style={{ fontSize: '11px', color: '#8f9a92' }}>1-Day 19/20 Loss Limit</div>
              </div>

              {/* Expected Shortfall (CVaR) */}
              <div style={{ backgroundColor: '#0a1711', border: '1px solid #26362e', borderRadius: '4px', padding: '16px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>EXPECTED SHORTFALL (95%)</div>
                <div style={{ fontSize: '20px', fontWeight: 700, color: '#800e0d', fontFamily: 'var(--font-mono)', margin: '4px 0' }}>
                  {riskData.cvar95.toFixed(2)}%
                </div>
                <div style={{ fontSize: '11px', color: '#8f9a92' }}>Conditional Tail Expectation</div>
              </div>
            </div>

            {/* Historical Drawdown Underwater Curve */}
            <div
              style={{
                backgroundColor: '#0a1711',
                border: '1px solid #26362e',
                borderRadius: '4px',
                padding: '20px'
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  HISTORICAL UNDERWATER DRAWDOWN CURVE (LAST 180 DAYS)
                </div>
                <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#a31c1b' }}>
                  Current Drawdown: {riskData.currentDrawdown.toFixed(2)}%
                </span>
              </div>

              {/* SVG Drawdown Chart */}
              <div style={{ width: '100%', height: '160px', position: 'relative' }}>
                <svg width="100%" height="160" viewBox="0 0 800 160" preserveAspectRatio="none" style={{ display: 'block' }}>
                  <line x1="0" y1="20" x2="800" y2="20" stroke="#26362e" strokeWidth="1" />
                  <line x1="0" y1="80" x2="800" y2="80" stroke="#1b2822" strokeWidth="1" strokeDasharray="3 3" />
                  <line x1="0" y1="140" x2="800" y2="140" stroke="#1b2822" strokeWidth="1" strokeDasharray="3 3" />

                  {/* Drawdown area path */}
                  {riskData.drawdownSeries.length > 0 && (() => {
                    const pts = riskData.drawdownSeries;
                    const minDD = Math.min(-20, ...pts.map(p => p.drawdown));
                    const getY = (dd: number) => 20 + (Math.abs(dd) / Math.abs(minDD)) * 120;
                    const pathD = pts.map((p, idx) => {
                      const x = (idx / (pts.length - 1)) * 800;
                      const y = getY(p.drawdown);
                      return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`;
                    }).join(' ');

                    const areaD = `${pathD} L 800 20 L 0 20 Z`;

                    return (
                      <>
                        <path d={areaD} fill="rgba(163, 28, 27, 0.18)" />
                        <path d={pathD} fill="none" stroke="#a31c1b" strokeWidth="1.6" />
                      </>
                    );
                  })()}
                </svg>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginTop: '6px' }}>
                <span>0% Peak</span>
                <span>-10% Drawdown Threshold</span>
                <span>Max Drawdown Floor</span>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
