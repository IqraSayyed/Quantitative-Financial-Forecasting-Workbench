import React from 'react';
import type { AssetMetadata, RegimeType } from '../../types';

interface EditorialHeaderProps {
  asset: AssetMetadata;
  currentRegime?: RegimeType;
}

export const EditorialHeader: React.FC<EditorialHeaderProps> = ({ asset, currentRegime }) => {
  const regimeLabel = currentRegime ?? 'Unverified';
  const regimeColor = getRegimeColor(regimeLabel);
  function getRegimeColor(regime: RegimeType | undefined): string {
    switch (regime) {
      case 'Bull': return '#66b895';
      case 'Bear': return '#a31c1b';
      case 'Crisis': return '#d62828';
      default: return '#c9a15a';
    }
  }

  return (
    <div
      style={{
        borderBottom: '1px solid #26362e',
        padding: '24px 0 20px 0',
        marginBottom: '24px'
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '16px' }}>
        <div>
          <div
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              letterSpacing: '0.14em',
              textTransform: 'uppercase',
              color: '#8f9a92',
              marginBottom: '6px'
            }}
          >
            MARKET RESEARCH // TIME-SERIES LAB
          </div>
          <h1
            style={{
              fontFamily: 'var(--font-display)',
              fontSize: '2.5rem',
              fontWeight: 500,
              color: '#f1eae1',
              letterSpacing: '-0.02em',
              lineHeight: 1.15,
              marginBottom: '8px'
            }}
          >
            Understand the regime. Explore the forecast.
          </h1>
          <p
            style={{
              fontFamily: 'var(--font-sans)',
              fontSize: '0.9375rem',
              color: '#a9bdb1',
              maxWidth: '680px',
              lineHeight: 1.45
            }}
          >
            A quantitative workbench uniting TimesFM forecasting, independent Gaussian HMM regime analytics and historical risk measurement for non-stationary markets.
          </p>
        </div>

        {/* Live Context Card */}
        <div
          style={{
            backgroundColor: '#0a1711',
            border: '1px solid #26362e',
            borderRadius: '4px',
            padding: '12px 18px',
            display: 'flex',
            alignItems: 'center',
            gap: '24px',
            boxShadow: 'var(--shadow-subtle)'
          }}
        >
          <div>
            <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
              ACTIVE INSTRUMENT
            </div>
            <div style={{ fontSize: '16px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
              {asset.symbol} <span style={{ fontSize: '12px', color: '#a9bdb1', fontWeight: 400 }}>${asset.lastClose.toFixed(2)}</span>
            </div>
          </div>

          <div style={{ width: '1px', height: '28px', backgroundColor: '#26362e' }} />

          <div>
            <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
              LATENT REGIME
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <span
                style={{
                  width: '7px',
                  height: '7px',
                  borderRadius: '50%',
                  backgroundColor: regimeColor
                }}
              />
              <span
                title={currentRegime ? 'Regime at the forecast origin' : 'Regime not available for this run'}
                style={{
                  fontSize: '13px',
                  fontWeight: 600,
                  fontFamily: 'var(--font-mono)',
                  color: regimeColor
                }}
              >
                {regimeLabel.toUpperCase()}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
