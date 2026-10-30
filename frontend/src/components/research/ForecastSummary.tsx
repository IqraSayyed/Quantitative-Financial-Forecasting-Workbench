import React from 'react';
import type { ForecastResult } from '../../types';

interface ForecastSummaryProps {
  data: ForecastResult | null;
}

export const ForecastSummary: React.FC<ForecastSummaryProps> = ({ data }) => {
  if (!data) return null;

  const isPositive = data.percentChange >= 0;
  const changeFormatted = `${isPositive ? '+' : ''}${data.percentChange.toFixed(2)}%`;

  return (
    <div
      style={{
        backgroundColor: '#0a1711',
        border: '1px solid #26362e',
        borderRadius: '4px',
        padding: '18px 20px',
        display: 'flex',
        flexDirection: 'column',
        gap: '14px',
        boxShadow: 'var(--shadow-subtle)'
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
          FORECAST SUMMARY METRICS
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          {data.isSimulated && (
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
              SIMULATED / DEMO OUTPUT
            </span>
          )}
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              padding: '2px 6px',
              borderRadius: '2px',
              backgroundColor: 'rgba(102, 184, 149, 0.12)',
              color: '#66b895',
              border: '1px solid rgba(102, 184, 149, 0.3)'
            }}
          >
            STATUS: {data.status.toUpperCase()}
          </span>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '16px' }}>
        {/* Horizon */}
        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>HORIZON</div>
          <div style={{ fontSize: '16px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            {data.horizonDays} Days
          </div>
          <div style={{ fontSize: '11px', color: '#8f9a92' }}>Trading Sessions</div>
        </div>

        {/* T0 Price */}
        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>LAST OBSERVED (T₀)</div>
          <div style={{ fontSize: '16px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            ${data.lastObservedValue.toFixed(2)}
          </div>
          <div style={{ fontSize: '11px', color: '#8f9a92' }}>{data.historicalEnd}</div>
        </div>

        {/* Forecast Endpoint */}
        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>PROJECTED ENDPOINT (T₊ₕ)</div>
          <div style={{ fontSize: '16px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            ${data.forecastEndpoint.toFixed(2)}
          </div>
          <div style={{ fontSize: '11px', color: '#8f9a92' }}>
            {data.forecastPoints[data.forecastPoints.length - 1]?.date}
          </div>
        </div>

        {/* Predicted Delta % */}
        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>PREDICTED RETURN (Δ%)</div>
          <div
            style={{
              fontSize: '18px',
              fontWeight: 700,
              fontFamily: 'var(--font-mono)',
              color: isPositive ? '#66b895' : '#a31c1b'
            }}
          >
            {changeFormatted}
          </div>
          <div style={{ fontSize: '11px', color: '#8f9a92' }}>Expected Point Delta</div>
        </div>

        {/* Model ID */}
        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>SELECTED METHOD</div>
          <div style={{ fontSize: '13px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            {data.modelName}
          </div>
          <div style={{ fontSize: '11px', color: '#8f9a92' }}>
            {data.modelId} · {data.methodKind}
          </div>
        </div>
      </div>

      {/* Disclaimers */}
      <div style={{ borderTop: '1px solid #1c2b23', paddingTop: '8px', fontSize: '11px', color: '#8f9a92', fontStyle: 'italic' }}>
        * Point forecasts are conditional paths from the selected method. Accuracy metrics are only reported where genuinely observed prices exist after the origin (see the Models tab).
      </div>
    </div>
  );
};
