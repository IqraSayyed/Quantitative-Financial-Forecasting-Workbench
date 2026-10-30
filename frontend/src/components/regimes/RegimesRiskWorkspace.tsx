import React, { useCallback, useEffect, useMemo, useState } from 'react';
import type {
  AssetMetadata,
  RegimeAnalysis,
  RegimeType,
  RiskAnalysis,
} from '../../types';
import { apiClient, describeError } from '../../api/client';

interface RegimesRiskWorkspaceProps {
  assets: AssetMetadata[];
  selectedAsset: string;
  onAssetChange: (asset: string) => void;
}

const regimeColor = (regime: RegimeType): string => {
  switch (regime) {
    case 'Bull':
      return '#66b895';
    case 'Bear':
      return '#a31c1b';
    case 'Crisis':
      return '#800e0d';
    default:
      return '#c9a15a';
  }
};

const formatPercent = (value: number | null | undefined, digits = 1): string =>
  value == null || !Number.isFinite(value) ? '—' : `${value.toFixed(digits)}%`;

const cardStyle: React.CSSProperties = {
  backgroundColor: '#0a1711',
  border: '1px solid #26362e',
  borderRadius: '4px',
  padding: '18px',
};

export const RegimesRiskWorkspace: React.FC<RegimesRiskWorkspaceProps> = ({
  assets,
  selectedAsset,
  onAssetChange,
}) => {
  const [regimeData, setRegimeData] = useState<RegimeAnalysis | null>(null);
  const [riskData, setRiskData] = useState<RiskAnalysis | null>(null);
  const [regimeError, setRegimeError] = useState<string | null>(null);
  const [riskError, setRiskError] = useState<string | null>(null);
  const [isLoadingRegime, setIsLoadingRegime] = useState<boolean>(true);
  const [isLoadingRisk, setIsLoadingRisk] = useState<boolean>(true);
  const [reloadToken, setReloadToken] = useState<number>(0);
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);

  const retry = useCallback(() => setReloadToken((token) => token + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    setRegimeData(null);
    setRiskData(null);
    setRegimeError(null);
    setRiskError(null);
    setIsLoadingRegime(true);
    setIsLoadingRisk(true);

    apiClient
      .getRegimeAnalysis(selectedAsset, controller.signal)
      .then((data) => {
        if (!active) return;
        setRegimeData(data);
        const lastSpan = data.historicalTimeline[data.historicalTimeline.length - 1];
        setSelectedSpanId(lastSpan?.id ?? null);
      })
      .catch((error) => {
        if (!active || controller.signal.aborted) return;
        setRegimeError(describeError(error));
      })
      .finally(() => {
        if (active) setIsLoadingRegime(false);
      });

    apiClient
      .getRiskAnalysis(selectedAsset, controller.signal)
      .then((data) => {
        if (active) setRiskData(data);
      })
      .catch((error) => {
        if (!active || controller.signal.aborted) return;
        setRiskError(describeError(error));
      })
      .finally(() => {
        if (active) setIsLoadingRisk(false);
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [selectedAsset, reloadToken]);

  const selectedSpan = useMemo(
    () => regimeData?.historicalTimeline.find((span) => span.id === selectedSpanId),
    [regimeData, selectedSpanId],
  );

  const timelineRange = useMemo(() => {
    const timeline = regimeData?.historicalTimeline ?? [];
    if (timeline.length === 0) return null;
    return `${timeline[0].startDate} → ${timeline[timeline.length - 1].endDate}`;
  }, [regimeData]);

  const drawdownPath = useMemo(() => {
    const points = riskData?.drawdownSeries ?? [];
    if (points.length < 2) return null;
    const floor = Math.min(-1, ...points.map((point) => point.drawdown));
    const y = (drawdown: number) => 20 + (Math.abs(drawdown) / Math.abs(floor)) * 120;
    const x = (index: number) => (index / (points.length - 1)) * 800;
    const line = points.map((point, index) => `${index === 0 ? 'M' : 'L'} ${x(index)} ${y(point.drawdown)}`).join(' ');
    return { line, area: `${line} L 800 20 L 0 20 Z` };
  }, [riskData]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '32px', paddingBottom: '40px' }}>
      <div style={{ borderBottom: '1px solid #26362e', paddingBottom: '20px' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.14em', textTransform: 'uppercase', color: '#8f9a92', marginBottom: '6px' }}>
          REGIME ANALYTICS & HISTORICAL RISK
        </div>
        <h1 style={{ fontFamily: 'var(--font-display)', fontSize: '2.5rem', fontWeight: 500, color: '#f1eae1', letterSpacing: '-0.02em', marginBottom: '8px' }}>
          Market regimes & tail risk
        </h1>
        <p style={{ fontFamily: 'var(--font-sans)', fontSize: '0.9375rem', color: '#a9bdb1', maxWidth: '760px', lineHeight: 1.45 }}>
          A Gaussian HMM classifies latent market states with causal filtering. Separately, the Risk Engine
          computes realised volatility, Value-at-Risk, Expected Shortfall and backtest diagnostics from
          observed returns. Neither service drives the forecasting model.
        </p>

        <div style={{ marginTop: '16px', display: 'flex', alignItems: 'center', gap: '12px' }}>
          <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>SELECT ASSET:</span>
          <select
            value={selectedAsset}
            onChange={(event) => onAssetChange(event.target.value)}
            style={{ padding: '6px 12px', backgroundColor: '#0a1711', border: '1px solid #26362e', color: '#f1eae1', borderRadius: '3px', fontFamily: 'var(--font-mono)', fontSize: '12px' }}
          >
            {assets.map((asset) => (
              <option key={asset.symbol} value={asset.symbol}>
                {asset.symbol} — {asset.name}
              </option>
            ))}
          </select>
          <button
            onClick={retry}
            style={{ padding: '5px 12px', fontSize: '11px', fontFamily: 'var(--font-mono)', backgroundColor: '#06110c', border: '1px solid #26362e', color: '#a9bdb1', borderRadius: '3px' }}
          >
            Refresh
          </button>
        </div>
      </div>

      {/* ------------------------------------------------------------------ */}
      {/* 1. REGIMES                                                          */}
      {/* ------------------------------------------------------------------ */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
            1. LATENT REGIME CLASSIFIER
          </div>
          {regimeData && (
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: '#8f9a92' }}>
              {regimeData.modelType} · {regimeData.dataTimestamp}
            </span>
          )}
        </div>

        {isLoadingRegime && (
          <div style={{ padding: '40px', textAlign: 'center', color: '#8f9a92', fontFamily: 'var(--font-mono)', ...cardStyle }}>
            COMPUTING HMM FILTERED POSTERIORS...
          </div>
        )}

        {!isLoadingRegime && regimeError && (
          <div style={{ ...cardStyle, borderColor: '#a31c1b' }}>
            <div style={{ color: '#a31c1b', fontWeight: 600, marginBottom: '6px' }}>Regime analytics unavailable</div>
            <div style={{ fontSize: '12px', color: '#8f9a92' }}>{regimeError}</div>
            <button onClick={retry} style={{ marginTop: '10px', padding: '5px 12px', fontSize: '11px', fontFamily: 'var(--font-mono)', backgroundColor: '#a31c1b', color: '#f1eae1', borderRadius: '3px' }}>
              Retry
            </button>
          </div>
        )}

        {!isLoadingRegime && !regimeError && regimeData && (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: 'minmax(300px, 1fr) minmax(360px, 1.4fr)', gap: '20px' }}>
              <div style={{ ...cardStyle, display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div>
                  <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: '8px' }}>
                    CURRENT ESTIMATED STATE
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '8px', flexWrap: 'wrap' }}>
                    <span
                      style={{
                        padding: '4px 12px',
                        fontSize: '15px',
                        fontWeight: 700,
                        fontFamily: 'var(--font-mono)',
                        borderRadius: '3px',
                        backgroundColor: `${regimeColor(regimeData.currentRegime)}20`,
                        color: regimeColor(regimeData.currentRegime),
                        border: `1px solid ${regimeColor(regimeData.currentRegime)}`,
                      }}
                    >
                      {regimeData.currentRegime.toUpperCase()}
                    </span>
                    <span style={{ fontSize: '12px', color: '#a9bdb1', fontFamily: 'var(--font-mono)' }}>
                      {regimeData.currentStateLabel ?? `State ${regimeData.currentStateId ?? '—'}`}
                    </span>
                  </div>
                  <p style={{ fontSize: '12px', color: '#8f9a92', lineHeight: '1.45' }}>
                    Active for {regimeData.durationDays} trading sessions · filtered confidence{' '}
                    {formatPercent((regimeData.confidence ?? 0) * 100, 1)}
                  </p>
                </div>

                <div>
                  <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', marginBottom: '8px' }}>
                    POSTERIOR STATE PROBABILITIES P(Sₜ | Y₁:ₜ)
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {[...regimeData.states]
                      .sort((a, b) => b.probability - a.probability)
                      .map((state) => (
                        <div key={state.id}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', fontFamily: 'var(--font-mono)', marginBottom: '3px', gap: '8px' }}>
                            <span style={{ color: '#a9bdb1' }} title={state.description}>
                              [{state.id}] {state.label}
                            </span>
                            <span style={{ color: '#f1eae1' }}>{(state.probability * 100).toFixed(1)}%</span>
                          </div>
                          <div style={{ width: '100%', height: '6px', backgroundColor: '#06110c', borderRadius: '2px', overflow: 'hidden' }}>
                            <div style={{ width: `${state.probability * 100}%`, height: '100%', backgroundColor: '#66b895' }} />
                          </div>
                        </div>
                      ))}
                  </div>
                </div>

                <div style={{ fontSize: '10px', color: '#8f9a92', fontStyle: 'italic', borderTop: '1px solid #1c2b23', paddingTop: '8px' }}>
                  Probabilities are latent econometric estimates, not deterministic trading signals.
                </div>
              </div>

              <div style={{ ...cardStyle, display: 'flex', flexDirection: 'column', gap: '14px' }}>
                <div>
                  <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: '4px' }}>
                    MARKOV TRANSITION MATRIX P(Sₜ₊₁ | Sₜ)
                  </div>
                  <p style={{ fontSize: '12px', color: '#a9bdb1', marginBottom: '12px' }}>
                    Aggregated from the 4-state HMM transition matrix: Bull = {'{'}0, 2{'}'}, Bear = {'{'}1{'}'}, Crisis = {'{'}3{'}'}.
                  </p>

                  <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'center', fontSize: '12px', fontFamily: 'var(--font-mono)' }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid #26362e', color: '#8f9a92' }}>
                        <th style={{ padding: '8px', textAlign: 'left' }}>FROM \ TO</th>
                        {regimeData.transitionMatrix.labels.map((label) => (
                          <th key={label} style={{ padding: '8px', color: regimeColor(label) }}>
                            {label.toUpperCase()}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {regimeData.transitionMatrix.labels.map((rowLabel, rowIndex) => (
                        <tr key={rowLabel} style={{ borderBottom: '1px solid #16241c' }}>
                          <td style={{ padding: '10px 8px', textAlign: 'left', fontWeight: 600, color: regimeColor(rowLabel) }}>
                            {rowLabel.toUpperCase()}
                          </td>
                          {(regimeData.transitionMatrix.matrix[rowIndex] ?? []).map((probability, columnIndex) => (
                            <td
                              key={columnIndex}
                              style={{
                                padding: '10px 8px',
                                color: rowIndex === columnIndex ? '#f1eae1' : '#a9bdb1',
                                fontWeight: rowIndex === columnIndex ? 700 : 400,
                                backgroundColor: rowIndex === columnIndex ? 'rgba(38, 54, 46, 0.4)' : 'transparent',
                              }}
                            >
                              {(probability * 100).toFixed(1)}%
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div style={{ fontSize: '11px', color: '#a9bdb1', borderTop: '1px solid #1c2b23', paddingTop: '8px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                  <span>
                    Model: {regimeData.modelVersion ?? 'unknown'} · leakage-free:{' '}
                    {regimeData.isLeakageFree == null ? 'unknown' : regimeData.isLeakageFree ? 'yes' : 'no'}
                  </span>
                  <span>Training period: {regimeData.trainingPeriod ?? 'not reported'}</span>
                  <span>Filtered observations: {regimeData.evaluationWindowObservations ?? '—'}</span>
                </div>
              </div>
            </div>

            <div style={{ ...cardStyle }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  HISTORICAL REGIME TIMELINE {timelineRange ? `(${timelineRange})` : ''}
                  {regimeData.timelineTruncated ? ' · RECENT SPANS ONLY' : ''}
                </div>
                <span style={{ fontSize: '11px', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
                  Click a span to inspect it
                </span>
              </div>

              {regimeData.historicalTimeline.length === 0 ? (
                <div style={{ padding: '20px', color: '#8f9a92', fontSize: '12px' }}>
                  No regime spans could be computed for this window.
                </div>
              ) : (
                <>
                  <div style={{ display: 'flex', height: '36px', borderRadius: '4px', overflow: 'hidden', border: '1px solid #26362e', marginBottom: '14px' }}>
                    {regimeData.historicalTimeline.map((span) => {
                      const totalDays = regimeData.historicalTimeline.reduce((sum, item) => sum + item.durationDays, 0) || 1;
                      return (
                        <div
                          key={span.id}
                          onClick={() => setSelectedSpanId(span.id)}
                          title={`${span.regime} (${span.startDate} → ${span.endDate})`}
                          style={{
                            flexBasis: `${(span.durationDays / totalDays) * 100}%`,
                            backgroundColor: regimeColor(span.regime),
                            opacity: span.id === selectedSpanId ? 1 : 0.65,
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            color: '#f1eae1',
                            fontSize: '11px',
                            fontFamily: 'var(--font-mono)',
                            fontWeight: 600,
                            borderRight: '1px solid #06110c',
                          }}
                        >
                          {span.durationDays > 60 ? span.regime.toUpperCase() : ''}
                        </div>
                      );
                    })}
                  </div>

                  {selectedSpan && (
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '12px', padding: '12px', backgroundColor: '#06110c', borderRadius: '3px', border: '1px solid #1c2b23' }}>
                      <div>
                        <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>SELECTED SPAN</div>
                        <div style={{ fontSize: '13px', fontWeight: 600, color: regimeColor(selectedSpan.regime), fontFamily: 'var(--font-mono)' }}>
                          {selectedSpan.regime.toUpperCase()} ({selectedSpan.durationDays} obs)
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
                </>
              )}
            </div>

            {regimeData.warnings && regimeData.warnings.length > 0 && (
              <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '11px', color: '#c9a15a', lineHeight: 1.6 }}>
                {regimeData.warnings.map((warning, index) => (
                  <li key={index}>{warning}</li>
                ))}
              </ul>
            )}
          </>
        )}
      </section>

      {/* ------------------------------------------------------------------ */}
      {/* 2. RISK                                                             */}
      {/* ------------------------------------------------------------------ */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
            2. HISTORICAL RISK & TAIL METRICS
          </div>
          {riskData && (
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: '#8f9a92' }}>
              {riskData.observationCount.toLocaleString()} observations · through {riskData.calculationDate}
            </span>
          )}
        </div>

        {isLoadingRisk && (
          <div style={{ padding: '40px', textAlign: 'center', color: '#8f9a92', fontFamily: 'var(--font-mono)', ...cardStyle }}>
            COMPUTING RISK ENGINE METRICS...
          </div>
        )}

        {!isLoadingRisk && riskError && (
          <div style={{ ...cardStyle, borderColor: '#a31c1b' }}>
            <div style={{ color: '#a31c1b', fontWeight: 600, marginBottom: '6px' }}>Risk analytics unavailable</div>
            <div style={{ fontSize: '12px', color: '#8f9a92' }}>{riskError}</div>
            <button onClick={retry} style={{ marginTop: '10px', padding: '5px 12px', fontSize: '11px', fontFamily: 'var(--font-mono)', backgroundColor: '#a31c1b', color: '#f1eae1', borderRadius: '3px' }}>
              Retry
            </button>
          </div>
        )}

        {!isLoadingRisk && !riskError && riskData && (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '16px' }}>
              {[
                { label: 'REALISED VOL (20D)', value: formatPercent(riskData.realizedVol20d), hint: 'Annualized standard deviation' },
                { label: 'REALISED VOL (60D)', value: formatPercent(riskData.realizedVol60d), hint: 'Medium-term volatility' },
                { label: 'MAX DRAWDOWN', value: formatPercent(riskData.maxDrawdown), hint: 'Peak to trough, full sample', color: '#a31c1b' },
                { label: `VaR (${(riskData.conventions.confidenceLevels[0] * 100).toFixed(0)}%)`, value: formatPercent(riskData.var95, 2), hint: '1-day historical loss threshold', color: '#a31c1b' },
                { label: `ES (${(riskData.conventions.confidenceLevels[0] * 100).toFixed(0)}%)`, value: formatPercent(riskData.cvar95, 2), hint: 'Mean loss beyond VaR', color: '#800e0d' },
                { label: 'EWMA VOL (λ=0.94)', value: formatPercent(riskData.ewmaVolAnnualized), hint: 'RiskMetrics conditional volatility' },
              ].map((tile) => (
                <div key={tile.label} style={cardStyle}>
                  <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>{tile.label}</div>
                  <div style={{ fontSize: '20px', fontWeight: 700, color: tile.color ?? '#f1eae1', fontFamily: 'var(--font-mono)', margin: '4px 0' }}>
                    {tile.value}
                  </div>
                  <div style={{ fontSize: '11px', color: '#8f9a92' }}>{tile.hint}</div>
                </div>
              ))}
            </div>

            <div style={{ ...cardStyle, padding: '10px 16px', fontSize: '11px', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
              Convention: {riskData.conventions.lossSign} · unit {riskData.conventions.valueUnit} · {riskData.conventions.horizonDays}-day horizon ·{' '}
              {riskData.conventions.annualizationDays} trading days/year · sample {riskData.conventions.observationCount.toLocaleString()} returns
              {riskData.conventions.samplePeriod ? ` (${riskData.conventions.samplePeriod})` : ''}.
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '16px' }}>
              <div style={cardStyle}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', marginBottom: '10px' }}>
                  PARAMETRIC TAIL RISK
                </div>
                {riskData.parametricNormal ? (
                  <div style={{ fontSize: '12px', fontFamily: 'var(--font-mono)', color: '#a9bdb1', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                    <span>Gaussian VaR95/99: {formatPercent(riskData.parametricNormal.var95, 2)} / {formatPercent(riskData.parametricNormal.var99, 2)}</span>
                    <span>Gaussian ES95/99: {formatPercent(riskData.parametricNormal.cvar95, 2)} / {formatPercent(riskData.parametricNormal.cvar99, 2)}</span>
                    {riskData.parametricStudentT ? (
                      <span>Student-t VaR95/99: {formatPercent(riskData.parametricStudentT.var95, 2)} / {formatPercent(riskData.parametricStudentT.var99, 2)}</span>
                    ) : (
                      <span style={{ color: '#c9a15a' }}>Student-t fit unavailable for this sample.</span>
                    )}
                  </div>
                ) : (
                  <div style={{ fontSize: '12px', color: '#c9a15a' }}>Parametric estimates unavailable.</div>
                )}
              </div>

              <div style={cardStyle}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', marginBottom: '10px' }}>
                  GARCH(1,1) CONDITIONAL VOLATILITY
                </div>
                {riskData.garch ? (
                  <div style={{ fontSize: '12px', fontFamily: 'var(--font-mono)', color: '#a9bdb1', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                    <span>Current: {formatPercent(riskData.garch.currentConditionalVolAnnualized)}</span>
                    <span>Long-run: {formatPercent(riskData.garch.unconditionalVolAnnualized)}</span>
                    <span>α={riskData.garch.alpha.toFixed(3)} · β={riskData.garch.beta.toFixed(3)} · persistence={riskData.garch.persistence.toFixed(3)}</span>
                    <span style={{ color: riskData.garch.converged ? '#66b895' : '#c9a15a' }}>
                      {riskData.garch.converged ? 'Optimizer converged' : 'Optimizer did not converge'}
                    </span>
                  </div>
                ) : (
                  <div style={{ fontSize: '12px', color: '#c9a15a' }}>GARCH fit unavailable for this sample.</div>
                )}
              </div>

              <div style={cardStyle}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', marginBottom: '10px' }}>
                  VaR BACKTEST (KUPIEC / CHRISTOFFERSEN)
                </div>
                {riskData.backtest ? (
                  <div style={{ fontSize: '12px', fontFamily: 'var(--font-mono)', color: '#a9bdb1', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                    <span>
                      Exceptions: {riskData.backtest.exceptions} / {riskData.backtest.observations} (expected{' '}
                      {riskData.backtest.expectedExceptions.toFixed(1)})
                    </span>
                    <span>Kupiec p-value: {riskData.backtest.kupiecPValue.toFixed(3)}</span>
                    <span>Christoffersen p-value: {riskData.backtest.christoffersenPValue.toFixed(3)}</span>
                    <span style={{ color: riskData.backtest.baselZone === 'GREEN' ? '#66b895' : riskData.backtest.baselZone === 'YELLOW' ? '#c9a15a' : '#a31c1b' }}>
                      Basel zone: {riskData.backtest.baselZone} · rolling window {riskData.backtest.window}d
                    </span>
                  </div>
                ) : (
                  <div style={{ fontSize: '12px', color: '#c9a15a' }}>
                    Backtest unavailable: not enough overlapping rolling-VaR observations.
                  </div>
                )}
              </div>
            </div>

            <div style={{ ...cardStyle }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px', flexWrap: 'wrap', gap: '8px' }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  HISTORICAL UNDERWATER DRAWDOWN CURVE (LAST {riskData.drawdownSeries.length} OBS)
                </div>
                <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#a31c1b' }}>
                  Current drawdown: {formatPercent(riskData.currentDrawdown, 2)}
                </span>
              </div>

              {drawdownPath ? (
                <div style={{ width: '100%', height: '160px' }}>
                  <svg width="100%" height="160" viewBox="0 0 800 160" preserveAspectRatio="none" style={{ display: 'block' }}>
                    <line x1="0" y1="20" x2="800" y2="20" stroke="#26362e" strokeWidth="1" />
                    <line x1="0" y1="80" x2="800" y2="80" stroke="#1b2822" strokeWidth="1" strokeDasharray="3 3" />
                    <line x1="0" y1="140" x2="800" y2="140" stroke="#1b2822" strokeWidth="1" strokeDasharray="3 3" />
                    <path d={drawdownPath.area} fill="rgba(163, 28, 27, 0.18)" />
                    <path d={drawdownPath.line} fill="none" stroke="#a31c1b" strokeWidth="1.6" />
                  </svg>
                </div>
              ) : (
                <div style={{ padding: '20px', fontSize: '12px', color: '#8f9a92' }}>
                  No drawdown series available for this asset.
                </div>
              )}
            </div>

            {riskData.volatilitySeries.length > 0 && (
              <div style={{ ...cardStyle }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: '10px' }}>
                  ROLLING VOLATILITY SERIES (NULLS ARE UNAVAILABLE WINDOWS, NOT ZERO)
                </div>
                <div style={{ overflowX: 'auto' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '11px', fontFamily: 'var(--font-mono)' }}>
                    <thead>
                      <tr style={{ color: '#8f9a92', borderBottom: '1px solid #26362e' }}>
                        <th style={{ textAlign: 'left', padding: '6px 8px' }}>DATE</th>
                        <th style={{ textAlign: 'right', padding: '6px 8px' }}>VOL 20D</th>
                        <th style={{ textAlign: 'right', padding: '6px 8px' }}>VOL 60D</th>
                      </tr>
                    </thead>
                    <tbody>
                      {riskData.volatilitySeries
                        .filter((_, index) => index % Math.max(1, Math.floor(riskData.volatilitySeries.length / 8)) === 0)
                        .map((point) => (
                          <tr key={point.date} style={{ borderBottom: '1px solid #16241c', color: '#a9bdb1' }}>
                            <td style={{ padding: '6px 8px' }}>{point.date}</td>
                            <td style={{ padding: '6px 8px', textAlign: 'right' }}>{formatPercent(point.vol20d)}</td>
                            <td style={{ padding: '6px 8px', textAlign: 'right' }}>{formatPercent(point.vol60d)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {riskData.methods.length > 0 && (
              <div style={{ ...cardStyle }}>
                <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: '10px' }}>
                  ENGINE METHOD AVAILABILITY
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
                  {riskData.methods.map((method) => (
                    <span
                      key={method.id}
                      title={method.reason ?? method.name}
                      style={{
                        fontSize: '10px',
                        fontFamily: 'var(--font-mono)',
                        padding: '3px 8px',
                        borderRadius: '2px',
                        backgroundColor: method.status === 'computed' ? 'rgba(102, 184, 149, 0.12)' : 'rgba(201, 161, 90, 0.12)',
                        color: method.status === 'computed' ? '#66b895' : '#c9a15a',
                        border: `1px solid ${method.status === 'computed' ? 'rgba(102, 184, 149, 0.3)' : 'rgba(201, 161, 90, 0.3)'}`,
                      }}
                    >
                      {method.name}: {method.status.toUpperCase()}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {riskData.warnings && riskData.warnings.length > 0 && (
              <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '11px', color: '#c9a15a', lineHeight: 1.6 }}>
                {riskData.warnings.map((warning, index) => (
                  <li key={index}>{warning}</li>
                ))}
              </ul>
            )}
          </>
        )}
      </section>
    </div>
  );
};
