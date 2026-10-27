import React from 'react';
import type { WorkspaceTab } from '../../types';
import type { AppDataMode } from '../../api/client';
import type { HealthResponse } from '../../api/types';

interface TopNavbarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  selectedAsset: string;
  dataMode: AppDataMode;
  backendHealth: HealthResponse | null;
  healthError: string | null;
  onOpenSettings: () => void;
  onToggleAssistant: () => void;
  isAssistantOpen: boolean;
}

export const TopNavbar: React.FC<TopNavbarProps> = ({
  activeTab,
  onTabChange,
  selectedAsset,
  dataMode,
  backendHealth,
  healthError,
  onOpenSettings,
  onToggleAssistant,
  isAssistantOpen
}) => {
  const getTabLabel = (tab: WorkspaceTab) => {
    switch (tab) {
      case 'research': return '1. Research';
      case 'models': return '2. Models';
      case 'regimes-risk': return '3. Regimes & Risk';
    }
  };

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
              TIMESFM + LORA WORKBENCH
            </span>
          </div>
        </div>

        <div style={{ width: '1px', height: '24px', backgroundColor: '#26362e' }} />

        {/* Persistent Workspace Navigation Tabs */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          {(['research', 'models', 'regimes-risk'] as const).map(tab => {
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
                {getTabLabel(tab)}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Right Toolbar Metadata & Actions */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        {/* Selected Asset Pill */}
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

        {/* Data Mode Indicator */}
        <div
          onClick={onOpenSettings}
          title="Click to toggle Data Mode in Settings"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '5px',
            padding: '3px 8px',
            borderRadius: '2px',
            backgroundColor: dataMode === 'live' ? 'rgba(102, 184, 149, 0.15)' : 'rgba(201, 161, 90, 0.15)',
            border: `1px solid ${dataMode === 'live' ? 'rgba(102, 184, 149, 0.35)' : 'rgba(201, 161, 90, 0.35)'}`,
            color: dataMode === 'live' ? '#66b895' : '#c9a15a',
            fontFamily: 'var(--font-mono)',
            fontSize: '10px',
            fontWeight: 600,
            cursor: 'pointer'
          }}
        >
          <span>MODE:</span>
          <span>{dataMode.toUpperCase()}</span>
        </div>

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
            color: backendHealth?.status === 'ok' ? '#66b895' : '#a31c1b',
            cursor: 'pointer'
          }}
        >
          <span
            style={{
              width: '6px',
              height: '6px',
              borderRadius: '50%',
              backgroundColor: backendHealth?.status === 'ok' ? '#66b895' : '#a31c1b',
              boxShadow: backendHealth?.status === 'ok' ? '0 0 6px #66b895' : '0 0 6px #a31c1b'
            }}
          />
          <span style={{ fontSize: '10px' }}>
            {backendHealth?.status === 'ok'
              ? (dataMode === 'mock' ? 'MOCK ENGINE' : 'BACKEND ONLINE')
              : 'OFFLINE (MOCK ACTIVE)'}
          </span>
        </div>

        {/* Assistant Drawer Trigger */}
        <button
          onClick={onToggleAssistant}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            padding: '5px 10px',
            backgroundColor: isAssistantOpen ? 'rgba(163, 28, 27, 0.25)' : '#0a1711',
            border: '1px solid',
            borderColor: isAssistantOpen ? '#a31c1b' : '#26362e',
            color: isAssistantOpen ? '#f1eae1' : '#a9bdb1',
            borderRadius: '3px',
            fontSize: '11px',
            fontFamily: 'var(--font-mono)',
            cursor: 'pointer'
          }}
        >
          <span>◈</span>
          <span>COPILOT</span>
        </button>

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
