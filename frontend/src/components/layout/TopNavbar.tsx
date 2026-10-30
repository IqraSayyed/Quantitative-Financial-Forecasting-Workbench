import React from 'react';
import type { DataCoverage, HealthResponse, WorkspaceTab } from '../../types';

interface TopNavbarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  selectedAsset: string;
  backendHealth: HealthResponse | null;
  healthError: string | null;
  dataCoverage: DataCoverage | null;
  onOpenSettings: () => void;
}

const TABS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'portfolio', label: '1. Portfolio' },
  { id: 'research', label: '2. Research' },
  { id: 'models', label: '3. Models' },
  { id: 'regimes-risk', label: '4. Regimes & Risk' },
  { id: 'reports', label: '5. Reports' },
];

export const TopNavbar: React.FC<TopNavbarProps> = ({
  activeTab,
  onTabChange,
  selectedAsset,
  backendHealth,
  healthError,
  dataCoverage,
  onOpenSettings
}) => {
  const isOffline = !backendHealth;
  const statusLabel = isOffline ? 'BACKEND OFFLINE' : 'BACKEND ONLINE';
  const statusColor = isOffline ? '#a31c1b' : '#66b895';

  return (
    <header
      style={{
        backgroundColor: '#171717', // Charcoal Black
        borderBottom: '1px solid #26362e',
        height: 'var(--nav-height)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '0 24px',
        position: 'sticky',
        top: 0,
        zIndex: 500,
        boxShadow: 'var(--shadow-panel)'
      }}
    >
      {/* Brand Identity */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div
            style={{
              width: '14px',
              height: '14px',
              backgroundColor: '#a31c1b', // Crimson Red
              borderRadius: '2px',
              boxShadow: '0 0 10px rgba(163, 28, 27, 0.45)'
            }}
          />
          <div style={{ display: 'flex', flexDirection: 'column' }}>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '12px',
                fontWeight: 700,
                letterSpacing: '0.12em',
                color: '#f1eae1' // Warm Ivory
              }}
            >
              QUANT RESEARCH
            </span>
            <span
              style={{
                fontSize: '9px',
                fontFamily: 'var(--font-mono)',
                letterSpacing: '0.06em',
                color: '#8f9a92'
              }}
            >
              FORECAST · REGIME · RISK WORKBENCH
            </span>
          </div>
        </div>

        <div style={{ width: '1px', height: '24px', backgroundColor: '#26362e' }} />

        {/* Persistent Workspace Navigation Tabs */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          {TABS.map(({ id: tab, label }) => {
            const isActive = activeTab === tab;
            return (
              <button
                key={tab}
                onClick={() => onTabChange(tab)}
                style={{
                  padding: '8px 16px',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '12px',
                  fontWeight: isActive ? 600 : 400,
                  letterSpacing: '0.04em',
                  color: isActive ? '#f1eae1' : '#8f9a92',
                  backgroundColor: isActive ? 'rgba(163, 28, 27, 0.15)' : 'transparent',
                  borderBottom: isActive ? '2px solid #a31c1b' : '2px solid transparent',
                  borderRadius: '3px 3px 0 0',
                  cursor: 'pointer',
                  transition: 'all 0.15s ease'
                }}
              >
                {label}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Right Toolbar Metadata & Actions */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        {/* Selected Asset Pill (Research/Models/Regimes context) */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            padding: '3px 9px',
            backgroundColor: '#0a1711',
            border: '1px solid #26362e',
            borderRadius: '3px',
            fontSize: '11px',
            fontFamily: 'var(--font-mono)',
            color: '#a9bdb1'
          }}
        >
          <span style={{ color: '#8f9a92' }}>ASSET:</span>
          <strong style={{ color: '#f1eae1' }}>{selectedAsset}</strong>
        </div>

        {/* Data Provenance */}
        {dataCoverage && (
          <div
            title={`${dataCoverage.observationCount.toLocaleString()} observations from ${dataCoverage.source}`}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '5px',
              padding: '3px 8px',
              borderRadius: '2px',
              backgroundColor: '#0a1711',
              border: '1px solid #26362e',
              color: dataCoverage.isStale ? '#c9a15a' : '#a9bdb1',
              fontFamily: 'var(--font-mono)',
              fontSize: '10px'
            }}
          >
            <span>DATA:</span>
            <span>{dataCoverage.isStale ? `SNAPSHOT ${dataCoverage.asOf ?? ''}` : 'CURRENT'}</span>
          </div>
        )}

        {/* Backend Connection Health Badge */}
        <div
          onClick={onOpenSettings}
          title={healthError || 'Backend Connection Status'}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            fontSize: '11px',
            fontFamily: 'var(--font-mono)',
            color: statusColor,
            cursor: 'pointer'
          }}
        >
          <span
            style={{
              width: '6px',
              height: '6px',
              borderRadius: '50%',
              backgroundColor: statusColor,
              boxShadow: `0 0 6px ${statusColor}`
            }}
          />
          <span style={{ fontSize: '10px', color: statusColor }}>{statusLabel}</span>
        </div>

        {/* Settings Button */}
        <button
          onClick={onOpenSettings}
          title="System Settings"
          style={{
            padding: '5px 9px',
            backgroundColor: '#0a1711',
            border: '1px solid #26362e',
            borderRadius: '3px',
            color: '#a9bdb1',
            fontSize: '12px',
            cursor: 'pointer'
          }}
        >
          ⚙
        </button>
      </div>
    </header>
  );
};
