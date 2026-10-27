import React, { useState } from 'react';
import { apiClient, type AppDataMode } from '../../api/client';
import type { HealthResponse } from '../../api/types';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  dataMode: AppDataMode;
  onModeChange: (mode: AppDataMode) => void;
  backendHealth: HealthResponse | null;
  healthError: string | null;
  onCheckHealth: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  dataMode,
  onModeChange,
  backendHealth,
  healthError,
  onCheckHealth
}) => {
  const [backendUrl, setBackendUrl] = useState(() => apiClient.getConfig().baseUrl);
  const [latency, setLatency] = useState(() => apiClient.getConfig().simulatedLatencyMs);
  const [saveNotice, setSaveNotice] = useState(false);

  if (!isOpen) return null;

  const handleSave = () => {
    apiClient.setBaseUrl(backendUrl);
    apiClient.setSimulatedLatency(latency);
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

        {/* Data Mode Selector */}
        <div>
          <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '8px' }}>
            DATA ACQUISITION MODE
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
            <button
              onClick={() => onModeChange('mock')}
              style={{
                padding: '12px',
                borderRadius: '4px',
                border: '1px solid',
                borderColor: dataMode === 'mock' ? '#a31c1b' : '#26362e',
                backgroundColor: dataMode === 'mock' ? 'rgba(163, 28, 27, 0.15)' : '#06110c',
                color: '#f1eae1',
                textAlign: 'left'
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                <span style={{ fontWeight: 600, fontSize: '13px' }}>Deterministic Mock</span>
                {dataMode === 'mock' && <span style={{ color: '#a31c1b', fontSize: '10px', fontFamily: 'var(--font-mono)' }}>ACTIVE</span>}
              </div>
              <div style={{ fontSize: '11px', color: '#8f9a92', lineHeight: '1.4' }}>
                High-fidelity simulated time-series, HMM states, and LoRA paths running locally.
              </div>
            </button>

            <button
              onClick={() => onModeChange('live')}
              style={{
                padding: '12px',
                borderRadius: '4px',
                border: '1px solid',
                borderColor: dataMode === 'live' ? '#66b895' : '#26362e',
                backgroundColor: dataMode === 'live' ? 'rgba(102, 184, 149, 0.15)' : '#06110c',
                color: '#f1eae1',
                textAlign: 'left'
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                <span style={{ fontWeight: 600, fontSize: '13px' }}>Live FastAPI Backend</span>
                {dataMode === 'live' && <span style={{ color: '#66b895', fontSize: '10px', fontFamily: 'var(--font-mono)' }}>ACTIVE</span>}
              </div>
              <div style={{ fontSize: '11px', color: '#8f9a92', lineHeight: '1.4' }}>
                Attempts HTTP requests to local Python ETL & TimesFM inference server.
              </div>
            </button>
          </div>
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
        </div>

        {/* Simulated Latency Slider */}
        {dataMode === 'mock' && (
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
              <span>SIMULATED NETWORK LATENCY:</span>
              <span style={{ color: '#f1eae1' }}>{latency} ms</span>
            </div>
            <input
              type="range"
              min="0"
              max="1500"
              step="50"
              value={latency}
              onChange={(e) => setLatency(Number(e.target.value))}
              style={{ width: '100%', accentColor: '#a31c1b' }}
            />
          </div>
        )}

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
