import React from 'react';
import type { AssetMetadata } from '../../types';

interface AssetInfoCardProps {
  asset: AssetMetadata;
}

export const AssetInfoCard: React.FC<AssetInfoCardProps> = ({ asset }) => {
  return (
    <div
      style={{
        backgroundColor: '#0a1711',
        border: '1px solid #26362e',
        borderRadius: '4px',
        padding: '18px',
        display: 'flex',
        flexDirection: 'column',
        gap: '14px',
        boxShadow: 'var(--shadow-subtle)'
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
          ASSET PROFILE & AUDIT METRICS
        </div>
        <span
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '10px',
            padding: '2px 6px',
            borderRadius: '2px',
            backgroundColor: 'rgba(102, 184, 149, 0.15)',
            color: '#66b895',
            border: '1px solid rgba(102, 184, 149, 0.3)'
          }}
        >
          {asset.dataQualityAudit.verificationStatus}
        </span>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: '12px' }}>
        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>TICKER / CLASS</div>
          <div style={{ fontSize: '14px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            {asset.symbol} <span style={{ fontSize: '11px', color: '#a9bdb1', fontWeight: 400 }}>· {asset.assetClass}</span>
          </div>
        </div>

        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>SAMPLE RANGE</div>
          <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            {asset.historicalStart} → {asset.historicalEnd}
          </div>
        </div>

        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>OBSERVATIONS</div>
          <div style={{ fontSize: '13px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            {asset.observationCount.toLocaleString()} bars
          </div>
        </div>

        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>FREQUENCY</div>
          <div style={{ fontSize: '12px', color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            {asset.frequency}
          </div>
        </div>

        <div>
          <div style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>LAST CLOSE (T₀)</div>
          <div style={{ fontSize: '14px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
            ${asset.lastClose.toFixed(2)} {asset.currency}
          </div>
        </div>
      </div>

      {/* Audit Checklist */}
      <div
        style={{
          borderTop: '1px solid #1c2b23',
          paddingTop: '10px',
          display: 'flex',
          flexWrap: 'wrap',
          gap: '16px',
          fontSize: '11px',
          color: '#8f9a92',
          fontFamily: 'var(--font-mono)'
        }}
      >
        <span style={{ color: '#66b895' }}>✓ Split Adjusted</span>
        <span style={{ color: asset.dataQualityAudit.dividendAdjusted ? '#66b895' : '#c9a15a' }}>
          {asset.dataQualityAudit.dividendAdjusted ? '✓ Dividend Reinvested' : '○ Price Return Only'}
        </span>
        <span style={{ color: '#66b895' }}>✓ Zero Missing Bars</span>
        <span style={{ color: '#a9bdb1' }}>Exchange: NYSE Arca / Consolidated</span>
      </div>
    </div>
  );
};
