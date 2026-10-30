import React, { useState } from 'react';
import { apiClient } from '../../api/client';
import type { DataCoverage, HealthResponse } from '../../types';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  backendHealth: HealthResponse | null;
  healthError: string | null;
  dataCoverage: DataCoverage | null;
  onCheckHealth: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  backendHealth,
  healthError,
  dataCoverage,
  onCheckHealth
}) => {
  const [backendUrl, setBackendUrl] = useState(() => apiClient.getConfig().baseUrl);
  const [saveNotice, setSaveNotice] = useState(false);

  if (!isOpen) return null;

  const handleSave = () => {
    apiClient.setBaseUrl(backendUrl);
    onCheckHealth();
    setSaveNotice(true);
    setTimeout(() => setSaveNotice(false), 2000);
  };

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        backgroundColor: 'rgba(0, 0, 0, 0.75)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 2000,
        padding: '20px'
      }}
      onClick={onClose}
    >
      <div
        style={{
          width: '540px',
          maxWidth: '100%',
          backgroundColor: '#0a1711',
          border: '1px solid #26362e',
          borderRadius: '6px',
          padding: '24px',
          boxShadow: '0 20px 50px rgba(0, 0, 0, 0.8)',
          display: 'flex',
          flexDirection: 'column',
          gap: '20px'
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid #1c2b23', paddingBottom: '12px' }}>
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', letterSpacing: '0.12em', color: '#8f9a92', textTransform: 'uppercase' }}>
              SYSTEM CONFIGURATION
            </div>
            <h2 style={{ fontSize: '18px', color: '#f1eae1', fontWeight: 600 }}>
              Environment & Data Provider
            </h2>
          </div>
          <button onClick={onClose} style={{ fontSize: '18px', color: '#8f9a92', cursor: 'pointer' }}>
            ✕
          </button>
        </div>

        {/* Data provenance: every value in this application comes from the backend */}
        <div
          style={{
            padding: '12px',
            backgroundColor: '#06110c',
            border: '1px solid #1c2b23',
            borderRadius: '4px',
            fontSize: '11px',
            color: '#a9bdb1',
            lineHeight: 1.5
          }}
        >
          All workspaces query the FastAPI backend for verified market data, TimesFM inference, HMM regimes
          and Risk Engine metrics. There is no demo mode: an unavailable service is reported as unavailable
          rather than replaced with synthetic values.
        </div>

        {/* Backend Connection */}
        <div>
          <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
            BACKEND REST SERVICE URL
          </label>
          <div style={{ display: 'flex', gap: '8px' }}>
            <input
              type="text"
              value={backendUrl}
              onChange={(e) => setBackendUrl(e.target.value)}
              placeholder="http://localhost:8000"
              style={{
                flex: 1,
                padding: '8px 12px',
                backgroundColor: '#06110c',
                border: '1px solid #26362e',
                color: '#f1eae1',
                borderRadius: '3px',
                fontFamily: 'var(--font-mono)',
                fontSize: '13px'
              }}
            />
            <button
              onClick={onCheckHealth}
              style={{
                padding: '8px 14px',
                backgroundColor: '#06110c',
                border: '1px solid #26362e',
                color: '#a9bdb1',
                borderRadius: '3px',
                fontSize: '11px',
                fontFamily: 'var(--font-mono)',
                cursor: 'pointer'
              }}
            >
              Probe Health
            </button>
          </div>
        </div>

        {/* Health Verification Panel */}
        <div style={{ padding: '12px', backgroundColor: '#06110c', borderRadius: '4px', border: '1px solid #1c2b23', fontSize: '11px', fontFamily: 'var(--font-mono)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px' }}>
            <span style={{ color: '#8f9a92' }}>CONNECTION STATUS:</span>
            {backendHealth ? (
              <span style={{ color: backendHealth.status === 'ok' ? '#66b895' : '#c9a15a', fontWeight: 600 }}>
                ● {backendHealth.status.toUpperCase()} ({backendHealth.backend})
              </span>
            ) : healthError ? (
              <span style={{ color: '#a31c1b', fontWeight: 600 }}>
                ✕ OFFLINE / UNREACHABLE
              </span>
            ) : (
              <span style={{ color: '#8f9a92' }}>CHECKING...</span>
            )}
          </div>
          {healthError && (
            <div style={{ color: '#8f9a92', fontSize: '10px', marginTop: '4px' }}>
              {healthError}
            </div>
          )}

          {backendHealth && (
            <div style={{ marginTop: '10px', borderTop: '1px solid #1c2b23', paddingTop: '8px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#8f9a92' }}>DATA SOURCE:</span>
                <span style={{ color: '#f1eae1' }}>{backendHealth.dataSource}</span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#8f9a92' }}>TIMESFM WEIGHTS:</span>
                <span style={{ color: backendHealth.timesfmModelLoaded ? '#66b895' : '#c9a15a' }}>
                  {backendHealth.timesfmModelLoaded ? 'LOADED' : backendHealth.modelLoadingEnabled ? 'LAZY LOAD ENABLED' : 'NOT LOADED'}
                </span>
              </div>
              {backendHealth.services.map((service) => (
                <div key={service.name} style={{ display: 'flex', justifyContent: 'space-between', gap: '12px' }}>
                  <span style={{ color: '#8f9a92' }}>{service.name.toUpperCase()}:</span>
                  <span
                    title={service.detail}
                    style={{
                      color: service.status === 'ready' ? '#66b895' : service.status === 'degraded' ? '#c9a15a' : '#a31c1b',
                      textAlign: 'right',
                      maxWidth: '320px',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap'
                    }}
                  >
                    {service.status.toUpperCase()}
                  </span>
                </div>
              ))}
              {dataCoverage && (
                <div style={{ color: dataCoverage.isStale ? '#c9a15a' : '#8f9a92', marginTop: '4px' }}>
                  {dataCoverage.isStale
                    ? `Historical snapshot ending ${dataCoverage.asOf ?? 'unknown'}; not live prices.`
                    : `Coverage as of ${dataCoverage.asOf ?? 'unknown'}.`}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderTop: '1px solid #1c2b23', paddingTop: '16px' }}>
          <span style={{ fontSize: '11px', color: '#66b895', fontFamily: 'var(--font-mono)' }}>
            {saveNotice ? '✓ Configuration Applied' : ''}
          </span>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              onClick={onClose}
              style={{
                padding: '8px 16px',
                backgroundColor: '#06110c',
                border: '1px solid #26362e',
                color: '#a9bdb1',
                borderRadius: '3px',
                fontSize: '12px'
              }}
            >
              Close
            </button>
            <button
              onClick={handleSave}
              style={{
                padding: '8px 20px',
                backgroundColor: '#a31c1b',
                color: '#f1eae1',
                borderRadius: '3px',
                fontSize: '12px',
                fontFamily: 'var(--font-mono)',
                fontWeight: 600
              }}
            >
              Apply Settings
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
