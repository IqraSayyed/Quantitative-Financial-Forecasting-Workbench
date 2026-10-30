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
            backgroundColor:
              asset.dataQualityAudit.verificationStatus === 'VERIFIED'
                ? 'rgba(102, 184, 149, 0.15)'
                : 'rgba(201, 161, 90, 0.15)',
            color: asset.dataQualityAudit.verificationStatus === 'VERIFIED' ? '#66b895' : '#c9a15a',
            border: `1px solid ${
              asset.dataQualityAudit.verificationStatus === 'VERIFIED'
                ? 'rgba(102, 184, 149, 0.3)'
                : 'rgba(201, 161, 90, 0.3)'
            }`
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

      {/* Audit Checklist — only claims the backend actually reports */}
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
        <span style={{ color: asset.dataQualityAudit.splitAdjusted ? '#66b895' : '#c9a15a' }}>
          {asset.dataQualityAudit.splitAdjusted ? '✓ Adjusted prices available' : '○ Raw close only'}
        </span>
        <span style={{ color: asset.dataQualityAudit.dividendAdjusted ? '#66b895' : '#c9a15a' }}>
          {asset.dataQualityAudit.dividendAdjusted ? '✓ Dividend-adjusted series present' : '○ Price return only'}
        </span>
        <span style={{ color: asset.dataQualityAudit.missingBars === 0 ? '#66b895' : '#c9a15a' }}>
          {asset.dataQualityAudit.missingBars === 0
            ? '✓ No missing closes'
            : `${asset.dataQualityAudit.missingBars} missing closes`}
        </span>
      </div>

      {asset.dataQualityAudit.notes && asset.dataQualityAudit.notes.length > 0 && (
        <ul style={{ paddingLeft: '16px', margin: 0, fontSize: '10px', color: '#8f9a92', lineHeight: 1.5 }}>
          {asset.dataQualityAudit.notes.map((note, index) => (
            <li key={index}>{note}</li>
          ))}
        </ul>
      )}
    </div>
  );
};
