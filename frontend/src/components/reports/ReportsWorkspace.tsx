import React, { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReportDocument } from '../../types';
import { apiClient, describeError } from '../../api/client';

interface ReportsWorkspaceProps {
  portfolioId: number | null;
  portfolioName?: string | null;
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

const money = (value: number | null | undefined, currency = 'USD'): string =>
  value == null || !Number.isFinite(value)
    ? '—'
    : `${currency === 'USD' ? '$' : ''}${value.toLocaleString(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })}`;

const pct = (value: number | null | undefined, digits = 2): string =>
  value == null || !Number.isFinite(value) ? '—' : `${value.toFixed(digits)}%`;

const num = (value: number | null | undefined, digits = 4): string =>
  value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits);

/** Builds a CSV from the report's real values. Unavailable metrics stay empty. */
function toCsv(report: ReportDocument): string {
  const rows: string[][] = [];
  const add = (...cells: string[]) => rows.push(cells);

  add('Section', 'Field', 'Value', 'Unit');
  add('Report', 'Title', report.title, '');
  add('Report', 'Report ID', report.reportId, '');
  add('Report', 'Generated at', report.generatedAt, 'ISO-8601');
  add('Report', 'Data source', report.provenance.dataSource, '');
  add('Report', 'Data as of', report.provenance.dataAsOf ?? '', 'date');

  const perf = report.portfolio.performance;
  add('Portfolio', 'Name', report.portfolio.portfolio.name, '');
  add('Portfolio', 'Currency', report.portfolio.portfolio.currency, '');
  add('Portfolio', 'Initial capital', String(perf.initialCapital), 'USD');
  add('Portfolio', 'Total value', String(perf.totalValue), 'USD');
  add('Portfolio', 'Cash balance', String(perf.cashBalance), 'USD');
  add('Portfolio', 'Total return', String(perf.totalReturnPct), '%');
  add('Portfolio', 'Annualised return', perf.annualizedReturnPct == null ? '' : String(perf.annualizedReturnPct), '%');
  add('Portfolio', 'Annualised volatility', perf.annualizedVolatilityPct == null ? '' : String(perf.annualizedVolatilityPct), '%');
  add('Portfolio', 'Max drawdown', perf.maxDrawdownPct == null ? '' : String(perf.maxDrawdownPct), '%');
  add('Portfolio', 'Inception date', perf.inceptionDate, 'date');
  add('Portfolio', 'Valuation date', perf.valuationDate, 'date');
  add('Portfolio', 'Return basis', perf.priceBasis, '');

  add('Allocation', 'Asset', 'Weight', '');
  report.portfolio.holdings.forEach((holding) => {
    add('Allocation', holding.symbol, `${(holding.weight * 100).toFixed(4)}%`, '');
    add('Allocation', `${holding.symbol} market value`, String(holding.marketValue), 'USD');
  });

  const risk = report.risk;
  if (risk) {
    add('Risk', 'Sample period', risk.samplePeriod ?? '', '');
    add('Risk', 'Observations', String(risk.observationCount), 'days');
    add('Risk', 'VaR 95 (1-day)', risk.var95 == null ? '' : String(risk.var95), '% (negative = loss)');
    add('Risk', 'VaR 99 (1-day)', risk.var99 == null ? '' : String(risk.var99), '% (negative = loss)');
    add('Risk', 'ES 95 (1-day)', risk.cvar95 == null ? '' : String(risk.cvar95), '% (negative = loss)');
    add('Risk', 'ES 99 (1-day)', risk.cvar99 == null ? '' : String(risk.cvar99), '% (negative = loss)');
    add('Risk', 'Vol 20d annualised', risk.realizedVol20d == null ? '' : String(risk.realizedVol20d), '%');
    add('Risk', 'EWMA vol annualised', risk.ewmaVolAnnualized == null ? '' : String(risk.ewmaVolAnnualized), '%');
    add('Risk', 'GARCH conditional vol', risk.garch ? String(risk.garch.currentConditionalVolAnnualized) : '', '%');
    add('Risk', 'Max drawdown', risk.maxDrawdownPct == null ? '' : String(risk.maxDrawdownPct), '%');
    add('Risk', 'Backtest exceptions', risk.backtest ? String(risk.backtest.exceptions) : '', '')
    add('Risk', 'Kupiec p-value', risk.backtest ? String(risk.backtest.kupiecPValue) : '', '');
    add('Risk', 'Christoffersen p-value', risk.backtest ? String(risk.backtest.christoffersenPValue) : '', '');
    add('Risk', 'Basel zone', risk.backtest ? risk.backtest.baselZone : '', '');
  }

  add('Forecast', 'Available', report.forecast.available ? 'yes' : 'no', '');
  if (report.forecast.available) {
    add('Forecast', 'Asset', report.forecast.asset ?? '', '');
    add('Forecast', 'Model', report.forecast.modelName ?? '', '');
    add('Forecast', 'Model id', report.forecast.modelId ?? '', '');
    add('Forecast', 'Method', report.forecast.methodKind ?? '', '');
    add('Forecast', 'Horizon', String(report.forecast.horizonDays ?? ''), 'trading days');
    add('Forecast', 'Last observed', String(report.forecast.lastObservedValue ?? ''), 'USD');
    add('Forecast', 'Forecast endpoint', String(report.forecast.forecastEndpoint ?? ''), 'USD');
    add('Forecast', 'Percent change', String(report.forecast.percentChange ?? ''), '%');
    add('Forecast', 'History window', `${report.forecast.historicalStart} to ${report.forecast.historicalEnd}`, '');
  } else {
    add('Forecast', 'Unavailable reason', report.forecast.reason ?? '', '');
  }

  add('Regime', 'Available', report.regime.available ? 'yes' : 'no', '');
  if (report.regime.available) {
    add('Regime', 'Asset', report.regime.asset ?? '', '');
    add('Regime', 'Current regime', report.regime.currentRegime ?? '', '');
    add('Regime', 'State label', report.regime.currentStateLabel ?? '', '');
    add('Regime', 'Filtered probability', String(report.regime.confidence ?? ''), '');
    add('Regime', 'Training period', report.regime.trainingPeriod ?? '', '');
    add('Regime', 'Data timestamp', report.regime.dataTimestamp ?? '', '');
  } else {
    add('Regime', 'Unavailable reason', report.regime.reason ?? '', '');
  }

  add('Models', 'Available', report.comparison.available ? 'yes' : 'no', '');
  report.comparison.models.forEach((row) => {
    add(
      'Models',
      row.modelName,
      row.metrics
        ? `MAE=${num(row.metrics.mae)}; RMSE=${num(row.metrics.rmse)}; dir=${pct(
            row.metrics.directionalAccuracy == null ? null : row.metrics.directionalAccuracy * 100,
          )}; n=${row.metrics.observations}`
        : row.unavailableReason ?? row.status,
      '',
    );
  });

  report.warnings.forEach((warning) => add('Warnings', 'Warning', warning, ''));
  report.limitations.forEach((limitation) => add('Limitations', 'Limitation', limitation, ''));

  return rows
    .map((cells) => cells.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(','))
    .join('\r\n');
}

const Section: React.FC<{
  index: number;
  title: string;
  meta?: string;
  children: React.ReactNode;
}> = ({ index, title, meta, children }) => (
  <section style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
      <div style={labelStyle}>
        {index}. {title}
      </div>
      {meta && <span style={{ ...labelStyle, letterSpacing: 0 }}>{meta}</span>}
    </div>
    {children}
  </section>
);

const Metric: React.FC<{ label: string; value: string; color?: string; note?: string }> = ({
  label,
  value,
  color = '#f1eae1',
  note,
}) => (
  <div>
    <div style={{ ...labelStyle, marginBottom: '3px' }}>{label}</div>
    <div style={{ fontFamily: 'var(--font-mono)', fontSize: '15px', fontWeight: 600, color }}>{value}</div>
    {note && <div style={{ fontSize: '10px', color: '#8f9a92', marginTop: '2px' }}>{note}</div>}
  </div>
);

export const ReportsWorkspace: React.FC<ReportsWorkspaceProps> = ({ portfolioId, portfolioName }) => {
  const [report, setReport] = useState<ReportDocument | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(portfolioId != null);
  const [horizonDays, setHorizonDays] = useState<number>(30);
  const [reloadToken, setReloadToken] = useState<number>(0);

  useEffect(() => {
    if (portfolioId == null) return;
    const controller = new AbortController();
    setIsLoading(true);
    setError(null);

    apiClient
      .getReport(portfolioId, horizonDays, controller.signal)
      .then((response) => {
        if (controller.signal.aborted) return;
        setReport(response.data);
      })
      .catch((requestError) => {
        if (controller.signal.aborted) return;
        setReport(null);
        setError(describeError(requestError));
      })
      .finally(() => {
        if (!controller.signal.aborted) setIsLoading(false);
      });

    return () => controller.abort();
  }, [portfolioId, horizonDays, reloadToken]);

  const downloadCsv = useCallback(() => {
    if (!report) return;
    const blob = new Blob([toCsv(report)], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${report.reportId}.csv`;
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);
  }, [report]);

  const risk = report?.risk ?? null;
  const performance = report?.portfolio.performance;
  const currency = report?.portfolio.portfolio.currency ?? 'USD';

  const regimeTone = useMemo(() => {
    switch (report?.regime.currentRegime) {
      case 'Bull':
        return '#66b895';
      case 'Bear':
        return '#a31c1b';
      case 'Crisis':
        return '#800e0d';
      default:
        return '#c9a15a';
    }
  }, [report?.regime.currentRegime]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '28px', paddingBottom: '40px' }}>
      <div style={{ borderBottom: '1px solid #26362e', paddingBottom: '20px' }}>
        <div style={{ ...labelStyle, letterSpacing: '0.14em', marginBottom: '6px' }}>
          GENERATED ANALYTICS REPORT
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
          {report?.portfolio.portfolio.name ?? portfolioName ?? 'Portfolio'} — report
        </h1>
        <p style={{ fontSize: '0.9375rem', color: '#a9bdb1', maxWidth: '820px', lineHeight: 1.45 }}>
          Every figure below is produced by the application's own services for this portfolio. Sections that
          could not be produced state why instead of showing placeholder values. The report is descriptive and
          does not constitute investment advice.
        </p>

        <div style={{ marginTop: '16px', display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
          <span style={labelStyle}>FORECAST HORIZON:</span>
          <select
            value={horizonDays}
            onChange={(event) => setHorizonDays(Number(event.target.value))}
            style={{
              padding: '5px 10px',
              backgroundColor: '#0a1711',
              border: '1px solid #26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontFamily: 'var(--font-mono)',
              fontSize: '12px',
            }}
          >
            {[7, 14, 30, 60, 90].map((option) => (
              <option key={option} value={option}>
                {option} trading days
              </option>
            ))}
          </select>
          <button
            onClick={() => setReloadToken((token) => token + 1)}
            style={{
              padding: '5px 12px',
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              backgroundColor: '#06110c',
              border: '1px solid #26362e',
              color: '#a9bdb1',
              borderRadius: '3px',
              cursor: 'pointer',
            }}
          >
            Regenerate
          </button>
          <button
            onClick={downloadCsv}
            disabled={!report}
            style={{
              padding: '5px 12px',
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              backgroundColor: report ? '#a31c1b' : '#26362e',
              border: 'none',
              color: report ? '#f1eae1' : '#8f9a92',
              borderRadius: '3px',
              cursor: report ? 'pointer' : 'default',
            }}
          >
            Export CSV
          </button>
          <button
            onClick={() => window.print()}
            disabled={!report}
            style={{
              padding: '5px 12px',
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              backgroundColor: '#06110c',
              border: '1px solid #26362e',
              color: report ? '#a9bdb1' : '#4a5750',
              borderRadius: '3px',
              cursor: report ? 'pointer' : 'default',
            }}
          >
            Print / Save as PDF
          </button>
        </div>
      </div>

      {portfolioId == null && (
        <div style={{ ...cardStyle, padding: '40px', textAlign: 'center', ...labelStyle }}>
          SELECT OR CREATE A PORTFOLIO TO GENERATE A REPORT
        </div>
      )}

      {isLoading && (
        <div style={{ ...cardStyle, padding: '40px', textAlign: 'center', ...labelStyle }}>
          COMPOSING REPORT FROM PORTFOLIO, FORECAST, REGIME AND RISK SERVICES...
        </div>
      )}

      {!isLoading && error && (
        <div style={{ ...cardStyle, borderColor: '#a31c1b' }}>
          <div style={{ color: '#a31c1b', fontWeight: 600, marginBottom: '6px' }}>Report unavailable</div>
          <div style={{ fontSize: '12px', color: '#8f9a92', lineHeight: 1.5 }}>{error}</div>
          <button
            onClick={() => setReloadToken((token) => token + 1)}
            style={{ marginTop: '10px', padding: '5px 12px', fontFamily: 'var(--font-mono)', fontSize: '11px' }}
          >
            Retry
          </button>
        </div>
      )}

      {!isLoading && !error && report && performance && (
        <>
          <div style={{ ...labelStyle, display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '12px' }}>
            <span>
              {report.reportId} · GENERATED {new Date(report.generatedAt).toUTCString()}
            </span>
            <span>
              DATA: {report.provenance.dataSource.toUpperCase()} · AS OF {report.provenance.dataAsOf ?? 'unknown'}
              {report.provenance.isStale ? ' (SNAPSHOT)' : ''}
            </span>
          </div>

          <Section index={1} title="PORTFOLIO OVERVIEW">
            <div style={{ ...cardStyle, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '16px' }}>
              <Metric label="TOTAL VALUE" value={money(performance.totalValue, currency)} />
              <Metric label="INITIAL CAPITAL" value={money(performance.initialCapital, currency)} />
              <Metric
                label="TOTAL RETURN"
                value={pct(performance.totalReturnPct)}
                color={performance.totalReturnPct >= 0 ? '#66b895' : '#a31c1b'}
              />
              <Metric label="ANNUALISED RETURN" value={pct(performance.annualizedReturnPct)} />
              <Metric label="ANNUALISED VOL" value={pct(performance.annualizedVolatilityPct)} color="#c9a15a" />
              <Metric label="MAX DRAWDOWN" value={pct(performance.maxDrawdownPct)} color="#a31c1b" />
              <Metric label="CASH" value={money(performance.cashBalance, currency)} />
              <Metric
                label="PERIOD"
                value={`${performance.inceptionDate} → ${performance.valuationDate}`}
                color="#a9bdb1"
              />
            </div>
          </Section>

          <Section
            index={2}
            title="ASSET ALLOCATION"
            meta={`${report.portfolio.holdings.length} HOLDINGS · ${performance.observationCount} DAILY OBSERVATIONS`}
          >
            <div style={cardStyle}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                <thead>
                  <tr style={{ color: '#8f9a92', textAlign: 'left' }}>
                    <th style={{ paddingBottom: '6px' }}>ASSET</th>
                    <th style={{ paddingBottom: '6px', textAlign: 'right' }}>WEIGHT</th>
                    <th style={{ paddingBottom: '6px', textAlign: 'right' }}>QUANTITY</th>
                    <th style={{ paddingBottom: '6px', textAlign: 'right' }}>MARKET VALUE</th>
                    <th style={{ paddingBottom: '6px', textAlign: 'right' }}>PRICE DATE</th>
                  </tr>
                </thead>
                <tbody>
                  {report.portfolio.holdings.map((holding) => (
                    <tr key={holding.symbol} style={{ borderTop: '1px solid #1c2b23' }}>
                      <td style={{ padding: '6px 0', color: '#f1eae1' }}>
                        {holding.symbol}
                        <span style={{ color: '#8f9a92' }}> · {holding.name}</span>
                      </td>
                      <td style={{ textAlign: 'right', color: '#a9bdb1' }}>{(holding.weight * 100).toFixed(2)}%</td>
                      <td style={{ textAlign: 'right', color: '#a9bdb1' }}>{holding.quantity.toFixed(2)}</td>
                      <td style={{ textAlign: 'right', color: '#f1eae1' }}>{money(holding.marketValue, currency)}</td>
                      <td style={{ textAlign: 'right', color: '#8f9a92' }}>{holding.priceDate ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>

          <Section index={3} title="RISK METRICS" meta={risk ? `${risk.samplePeriod} · ${risk.observationCount} OBSERVATIONS` : 'UNAVAILABLE'}>
            {risk ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ ...cardStyle, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '16px' }}>
                  <Metric label="VaR 95 (1-DAY)" value={pct(risk.var95)} color="#a31c1b" note="loss threshold" />
                  <Metric label="VaR 99 (1-DAY)" value={pct(risk.var99)} color="#800e0d" note="loss threshold" />
                  <Metric label="ES 95 (1-DAY)" value={pct(risk.cvar95)} color="#a31c1b" note="mean tail loss" />
                  <Metric label="ES 99 (1-DAY)" value={pct(risk.cvar99)} color="#800e0d" note="mean tail loss" />
                  <Metric label="VOL 20D" value={pct(risk.realizedVol20d)} note="annualised" />
                  <Metric label="VOL 60D" value={pct(risk.realizedVol60d)} note="annualised" />
                  <Metric label="EWMA VOL" value={pct(risk.ewmaVolAnnualized)} note="λ=0.94, annualised" />
                  <Metric
                    label="GARCH(1,1) VOL"
                    value={risk.garch ? pct(risk.garch.currentConditionalVolAnnualized) : 'Unavailable'}
                    note={risk.garch ? 'current conditional, annualised' : 'fit did not converge'}
                  />
                  <Metric label="CURRENT DRAWDOWN" value={pct(risk.currentDrawdownPct)} color="#a31c1b" />
                  <Metric label="MAX DRAWDOWN" value={pct(risk.maxDrawdownPct)} color="#a31c1b" />
                </div>

                <div style={{ ...cardStyle, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px' }}>
                  <div>
                    <div style={{ ...labelStyle, marginBottom: '6px' }}>VaR / ES INTERPRETATION</div>
                    <p style={{ fontSize: '11px', color: '#a9bdb1', lineHeight: 1.6 }}>{risk.note}</p>
                    <p style={{ fontSize: '11px', color: '#8f9a92', lineHeight: 1.6, marginTop: '6px' }}>
                      Historical VaR is the empirical {risk.confidenceLevels[0] * 100}% /{' '}
                      {(risk.confidenceLevels[1] ?? 0.99) * 100}% quantile of {risk.observationCount} observed
                      daily portfolio returns on a {risk.returnBasis.replace(/_/g, ' ')} basis. It is conditional
                      on the sample period, not a maximum loss.
                    </p>
                  </div>
                  <div>
                    <div style={{ ...labelStyle, marginBottom: '6px' }}>PARAMETRIC CROSS-CHECK</div>
                    {risk.parametricNormal ? (
                      <div style={{ fontSize: '11px', color: '#a9bdb1', lineHeight: 1.7 }}>
                        Gaussian VaR95 {pct(risk.parametricNormal.var95)} · ES95 {pct(risk.parametricNormal.cvar95)}
                        <br />
                        Student-t VaR95 {risk.parametricStudentT ? pct(risk.parametricStudentT.var95) : '—'} · ES95{' '}
                        {risk.parametricStudentT ? pct(risk.parametricStudentT.cvar95) : '—'}
                      </div>
                    ) : (
                      <div style={{ fontSize: '11px', color: '#8f9a92' }}>Not computed.</div>
                    )}
                  </div>
                  <div>
                    <div style={{ ...labelStyle, marginBottom: '6px' }}>VaR BACKTEST (95%)</div>
                    {risk.backtest ? (
                      <div style={{ fontSize: '11px', color: '#a9bdb1', lineHeight: 1.7 }}>
                        {risk.backtest.exceptions} exceptions vs {risk.backtest.expectedExceptions} expected
                        <br />
                        Kupiec p={num(risk.backtest.kupiecPValue)} · Christoffersen p=
                        {num(risk.backtest.christoffersenPValue)}
                        <br />
                        Basel zone: <span style={{ color: '#f1eae1' }}>{risk.backtest.baselZone}</span>
                      </div>
                    ) : (
                      <div style={{ fontSize: '11px', color: '#8f9a92' }}>Insufficient history for a rolling backtest.</div>
                    )}
                  </div>
                  {risk.diversification && (
                    <div>
                      <div style={{ ...labelStyle, marginBottom: '6px' }}>DIVERSIFICATION</div>
                      <div style={{ fontSize: '11px', color: '#a9bdb1', lineHeight: 1.7 }}>
                        Average pairwise correlation {num(risk.diversification.averagePairwiseCorrelation, 2)}
                        <br />
                        Weighted asset vol {pct(risk.diversification.weightedAverageAssetVolPct)} vs portfolio{' '}
                        {pct(performance.annualizedVolatilityPct)}
                        <br />
                        Diversification benefit{' '}
                        {risk.diversification.diversificationBenefitVar95 == null
                          ? '—'
                          : pct(risk.diversification.diversificationBenefitVar95 * 100)}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <div style={{ ...cardStyle, color: '#8f9a92', fontSize: '12px' }}>
                {report.riskUnavailableReason ?? 'Portfolio risk could not be computed for this portfolio.'}
              </div>
            )}
          </Section>

          <Section
            index={4}
            title="FORECAST SUMMARY"
            meta={report.forecast.available ? `${report.forecast.modelName} · ${report.forecast.horizonDays}D` : 'UNAVAILABLE'}
          >
            {report.forecast.available ? (
              <div style={{ ...cardStyle, display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '16px' }}>
                  <Metric label="ASSET" value={report.forecast.asset ?? '—'} />
                  <Metric label="MODEL" value={report.forecast.modelName ?? '—'} color="#a9bdb1" />
                  <Metric
                    label="METHOD"
                    value={report.forecast.methodKind ?? '—'}
                    color={report.forecast.methodKind === 'neural' ? '#66b895' : '#c9a15a'}
                  />
                  <Metric label="LAST OBSERVED" value={money(report.forecast.lastObservedValue)} />
                  <Metric label="FORECAST ENDPOINT" value={money(report.forecast.forecastEndpoint)} />
                  <Metric
                    label="CHANGE OVER HORIZON"
                    value={pct(report.forecast.percentChange)}
                    color={(report.forecast.percentChange ?? 0) >= 0 ? '#66b895' : '#a31c1b'}
                  />
                  <Metric
                    label="HISTORY WINDOW"
                    value={`${report.forecast.historicalStart} → ${report.forecast.historicalEnd}`}
                    color="#a9bdb1"
                  />
                  <Metric label="RUN AT" value={report.forecast.runTimestamp ?? '—'} color="#a9bdb1" />
                </div>
                {report.forecast.fallbackReason && (
                  <div style={{ fontSize: '11px', color: '#c9a15a' }}>{report.forecast.fallbackReason}</div>
                )}
                {report.forecast.warnings.map((warning, index) => (
                  <div key={index} style={{ fontSize: '11px', color: '#8f9a92' }}>
                    {warning}
                  </div>
                ))}
              </div>
            ) : (
              <div style={{ ...cardStyle, color: '#8f9a92', fontSize: '12px' }}>
                {report.forecast.reason ?? 'No forecast is available for this portfolio.'}
              </div>
            )}
          </Section>

          <Section
            index={5}
            title="MODEL COMPARISON"
            meta={report.comparison.available ? `${report.comparison.evaluationMode} · ${report.comparison.asset}` : 'UNAVAILABLE'}
          >
            {report.comparison.available ? (
              <div style={cardStyle}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                  <thead>
                    <tr style={{ color: '#8f9a92', textAlign: 'left' }}>
                      <th style={{ paddingBottom: '6px' }}>METHOD</th>
                      <th style={{ paddingBottom: '6px' }}>STATUS</th>
                      <th style={{ paddingBottom: '6px', textAlign: 'right' }}>MAE</th>
                      <th style={{ paddingBottom: '6px', textAlign: 'right' }}>RMSE</th>
                      <th style={{ paddingBottom: '6px', textAlign: 'right' }}>DIRECTION</th>
                      <th style={{ paddingBottom: '6px', textAlign: 'right' }}>OBS</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.comparison.models.map((row) => (
                      <tr key={row.modelId} style={{ borderTop: '1px solid #1c2b23' }}>
                        <td style={{ padding: '6px 0', color: '#f1eae1' }}>{row.modelName}</td>
                        <td style={{ color: '#a9bdb1' }}>{row.status}</td>
                        <td style={{ textAlign: 'right', color: '#a9bdb1' }}>{num(row.metrics?.mae)}</td>
                        <td style={{ textAlign: 'right', color: '#a9bdb1' }}>{num(row.metrics?.rmse)}</td>
                        <td style={{ textAlign: 'right', color: '#a9bdb1' }}>
                          {row.metrics?.directionalAccuracy == null
                            ? row.unavailableReason ?? '—'
                            : pct(row.metrics.directionalAccuracy * 100)}
                        </td>
                        <td style={{ textAlign: 'right', color: '#8f9a92' }}>{row.metrics?.observations ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div style={{ ...labelStyle, marginTop: '10px' }}>
                  OUT-OF-SAMPLE EVALUATION AGAINST THE OBSERVED PRICE PATH
                </div>
              </div>
            ) : (
              <div style={{ ...cardStyle, color: '#8f9a92', fontSize: '12px' }}>
                {report.comparison.reason ?? 'Model comparison could not be produced.'}
              </div>
            )}
          </Section>

          <Section
            index={6}
            title="MARKET REGIME"
            meta={report.regime.available ? `${report.regime.modelVersion ?? 'HMM'} · ${report.regime.dataTimestamp}` : 'UNAVAILABLE'}
          >
            {report.regime.available ? (
              <div style={{ ...cardStyle, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '16px' }}>
                <Metric label="CURRENT REGIME" value={report.regime.currentRegime ?? '—'} color={regimeTone} />
                <Metric label="STATE LABEL" value={report.regime.currentStateLabel ?? '—'} color="#a9bdb1" />
                <Metric
                  label="FILTERED PROBABILITY"
                  value={report.regime.confidence == null ? '—' : pct(report.regime.confidence * 100, 1)}
                  note="causal, no look-ahead"
                />
                <Metric label="REGIME DURATION" value={report.regime.durationDays == null ? '—' : `${report.regime.durationDays} days`} />
                <Metric label="ASSET" value={report.regime.asset ?? '—'} />
                <Metric label="TRAINING PERIOD" value={report.regime.trainingPeriod ?? '—'} color="#a9bdb1" />
                {report.regime.probabilities && (
                  <Metric
                    label="PROBABILITIES (B/B/C)"
                    value={`${(report.regime.probabilities.bull * 100).toFixed(1)} / ${(
                      report.regime.probabilities.bear * 100
                    ).toFixed(1)} / ${(report.regime.probabilities.crisis * 100).toFixed(1)}`}
                    color="#a9bdb1"
                  />
                )}
              </div>
            ) : (
              <div style={{ ...cardStyle, color: '#8f9a92', fontSize: '12px' }}>
                {report.regime.reason ?? 'Regime estimation is unavailable.'}
              </div>
            )}
          </Section>

          <Section index={7} title="PROVENANCE, WARNINGS & LIMITATIONS">
            <div style={{ ...cardStyle, display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '11px', color: '#8f9a92' }}>
              <div style={{ fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
                DATA: {report.provenance.dataSource} · AS OF {report.provenance.dataAsOf ?? 'unknown'} ·{' '}
                {report.provenance.assetCount} ASSETS · {report.provenance.observationCount.toLocaleString()} OBSERVATIONS
                · DATABASE {report.provenance.databaseConfigured ? 'CONFIGURED' : 'NOT CONFIGURED'}
              </div>
              {report.provenance.marketDataWarnings.map((warning, index) => (
                <div key={`md-${index}`}>· {warning}</div>
              ))}
              {report.warnings.map((warning, index) => (
                <div key={`w-${index}`}>· {warning}</div>
              ))}
              <div style={{ borderTop: '1px solid #1c2b23', paddingTop: '10px' }}>
                <div style={{ ...labelStyle, marginBottom: '6px' }}>LIMITATIONS</div>
                <ul style={{ paddingLeft: '16px', margin: 0, lineHeight: 1.6 }}>
                  {report.limitations.map((limitation, index) => (
                    <li key={index}>{limitation}</li>
                  ))}
                </ul>
              </div>
            </div>
          </Section>
        </>
      )}
    </div>
  );
};
