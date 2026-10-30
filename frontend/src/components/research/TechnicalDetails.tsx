import React, { useState } from 'react';
import type { ForecastResult } from '../../types';

interface TechnicalDetailsProps {
  data: ForecastResult | null;
}

export const TechnicalDetails: React.FC<TechnicalDetailsProps> = ({ data }) => {
  const [isOpen, setIsOpen] = useState(false);

  if (!data) return null;

  return (
    <div
      style={{
        backgroundColor: '#06110c',
        border: '1px solid #26362e',
        borderRadius: '4px',
        overflow: 'hidden',
        boxShadow: 'var(--shadow-subtle)'
      }}
    >
      <button
        onClick={() => setIsOpen(!isOpen)}
        style={{
          width: '100%',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '12px 18px',
          backgroundColor: '#0a1711',
          borderBottom: isOpen ? '1px solid #26362e' : 'none',
          color: '#f1eae1',
          cursor: 'pointer'
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
            TECHNICAL RUN AUDIT & METADATA
          </span>
          <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
            [{data.runId}]
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>
            {data.executionTimeMs}ms
          </span>
          <span style={{ fontSize: '12px', color: '#a9bdb1' }}>
            {isOpen ? '▲ Collapse' : '▼ Expand Diagnostics'}
          </span>
        </div>
      </button>

      {isOpen && (
        <div style={{ padding: '16px 20px', display: 'flex', flexDirection: 'column', gap: '14px', backgroundColor: '#07130e' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '14px' }}>
            <div>
              <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>RUN IDENTIFIER</div>
              <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                {data.runId}
              </div>
            </div>

            <div>
              <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>METHOD</div>
              <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                {data.modelName} ({data.modelId} · {data.methodKind})
              </div>
            </div>

            <div>
              <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>OBSERVATIONS PROCESSED</div>
              <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                {data.historicalPoints.length} Daily Bars ({data.historicalStart} → {data.historicalEnd})
              </div>
            </div>

            <div>
              <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>DETECTED REGIME AT T₀</div>
              <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                {data.regimeAtOrigin || 'Unverified (not computed for this origin)'}
              </div>
            </div>

            <div>
              <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>TIMESTAMP</div>
              <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                {data.runTimestamp}
              </div>
            </div>

            <div>
              <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>EXECUTION LATENCY</div>
              <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                {data.executionTimeMs} ms
              </div>
            </div>
          </div>

          {/* Audit Warnings */}
          {data.warnings && data.warnings.length > 0 && (
            <div style={{ borderTop: '1px solid #1c2b23', paddingTop: '10px' }}>
              <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#c9a15a', marginBottom: '4px' }}>
                SYSTEM AUDIT NOTICES & WARNINGS:
              </div>
              <ul style={{ paddingLeft: '16px', fontSize: '11px', color: '#8f9a92', lineHeight: '1.5' }}>
                {data.warnings.map((w, idx) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {data.notes && (
            <div style={{ fontSize: '11px', color: '#a9bdb1', fontFamily: 'var(--font-mono)' }}>
              Note: {data.notes}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
