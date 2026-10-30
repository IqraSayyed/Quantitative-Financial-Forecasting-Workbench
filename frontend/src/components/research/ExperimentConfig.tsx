import React, { useState } from 'react';
import type { AssetMetadata, ModelCapability } from '../../types';

interface ExperimentConfigProps {
  assets: AssetMetadata[];
  models: ModelCapability[];
  selectedAsset: string;
  startDate: string;
  endDate: string;
  horizonDays: number;
  selectedModel: string;
  isLoading: boolean;
  onAssetChange: (asset: string) => void;
  onStartDateChange: (date: string) => void;
  onEndDateChange: (date: string) => void;
  onHorizonChange: (horizon: number) => void;
  onModelChange: (modelId: string) => void;
  onRunAnalysis: () => void;
  onReset: () => void;
}

export const ExperimentConfig: React.FC<ExperimentConfigProps> = ({
  assets,
  models,
  selectedAsset,
  startDate,
  endDate,
  horizonDays,
  selectedModel,
  isLoading,
  onAssetChange,
  onStartDateChange,
  onEndDateChange,
  onHorizonChange,
  onModelChange,
  onRunAnalysis,
  onReset
}) => {
  const [dateError, setDateError] = useState<string | null>(null);

  const activeAssetMeta = assets.find(a => a.symbol === selectedAsset);
  const activeModelMeta = models.find(m => m.id === selectedModel);

  // Validate dates
  const handleStartChange = (val: string) => {
    if (val >= endDate) {
      setDateError('Historical Start Date must be earlier than End Date.');
    } else {
      setDateError(null);
    }
    onStartDateChange(val);
  };

  const handleEndChange = (val: string) => {
    if (startDate >= val) {
      setDateError('Historical End Date must be later than Start Date.');
    } else {
      setDateError(null);
    }
    onEndDateChange(val);
  };

  // Quick Range Presets
  const applyPreset = (preset: '1Y' | '2Y' | '3Y' | 'MAX') => {
    if (!activeAssetMeta) return;
    const end = activeAssetMeta.historicalEnd;
    const d = new Date(end);
    if (preset === '1Y') {
      d.setFullYear(d.getFullYear() - 1);
    } else if (preset === '2Y') {
      d.setFullYear(d.getFullYear() - 2);
    } else if (preset === '3Y') {
      d.setFullYear(d.getFullYear() - 3);
    } else if (preset === 'MAX') {
      onStartDateChange(activeAssetMeta.historicalStart);
      onEndDateChange(end);
      setDateError(null);
      return;
    }
    const newStart = d.toISOString().split('T')[0];
    onStartDateChange(newStart);
    onEndDateChange(end);
    setDateError(null);
  };

  const isFormValid = !dateError && startDate < endDate && !isLoading;

  return (
    <div
      style={{
        backgroundColor: '#0a1711',
        border: '1px solid #26362e',
        borderRadius: '4px',
        padding: '20px',
        display: 'flex',
        flexDirection: 'column',
        gap: '20px',
        boxShadow: 'var(--shadow-subtle)'
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
          EXPERIMENT CONFIGURATION
        </div>
        <button
          onClick={onReset}
          disabled={isLoading}
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
            color: '#8f9a92',
            textDecoration: 'underline',
            cursor: isLoading ? 'not-allowed' : 'pointer'
          }}
        >
          Reset Defaults
        </button>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '16px' }}>
        {/* Asset Selection */}
        <div>
          <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
            ASSET / TICKER
          </label>
          <select
            value={selectedAsset}
            onChange={(e) => onAssetChange(e.target.value)}
            disabled={isLoading}
            style={{
              width: '100%',
              padding: '8px 10px',
              backgroundColor: '#06110c',
              border: '1px solid #26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontFamily: 'var(--font-mono)',
              fontSize: '13px'
            }}
          >
            {assets.map(a => (
              <option key={a.symbol} value={a.symbol}>
                {a.symbol} — {a.name} ({a.assetClass})
              </option>
            ))}
          </select>
        </div>

        {/* Historical Start Date */}
        <div>
          <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
            HISTORICAL START
          </label>
          <input
            type="date"
            value={startDate}
            onChange={(e) => handleStartChange(e.target.value)}
            disabled={isLoading}
            style={{
              width: '100%',
              padding: '8px 10px',
              backgroundColor: '#06110c',
              border: '1px solid #26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontFamily: 'var(--font-mono)',
              fontSize: '13px'
            }}
          />
        </div>

        {/* Historical End Date */}
        <div>
          <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
            FORECAST ORIGIN T₀ (END)
          </label>
          <input
            type="date"
            value={endDate}
            onChange={(e) => handleEndChange(e.target.value)}
            disabled={isLoading}
            style={{
              width: '100%',
              padding: '8px 10px',
              backgroundColor: '#06110c',
              border: '1px solid #26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontFamily: 'var(--font-mono)',
              fontSize: '13px'
            }}
          />
        </div>
      </div>

      {/* Date Presets Strip */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginTop: '-8px' }}>
        <span style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>Range Presets:</span>
        {(['1Y', '2Y', '3Y', 'MAX'] as const).map(p => (
          <button
            key={p}
            onClick={() => applyPreset(p)}
            type="button"
            style={{
              padding: '2px 8px',
              fontSize: '10px',
              fontFamily: 'var(--font-mono)',
              border: '1px solid #26362e',
              backgroundColor: '#06110c',
              color: '#a9bdb1',
              borderRadius: '2px'
            }}
          >
            {p}
          </button>
        ))}
        {dateError && (
          <span style={{ color: '#a31c1b', fontSize: '11px', fontFamily: 'var(--font-mono)', marginLeft: '12px' }}>
            ⚠ {dateError}
          </span>
        )}
      </div>

      {/* Horizon and Model Selection */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 2fr', gap: '16px' }}>
        {/* Horizon Selection */}
        <div>
          <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
            FORECAST HORIZON (DAYS)
          </label>
          <div style={{ display: 'flex', gap: '6px' }}>
            {[7, 14, 30, 60, 90].map(h => (
              <button
                key={h}
                type="button"
                onClick={() => onHorizonChange(h)}
                disabled={isLoading}
                style={{
                  flex: 1,
                  padding: '8px 4px',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '12px',
                  borderRadius: '3px',
                  border: '1px solid',
                  borderColor: horizonDays === h ? '#a31c1b' : '#26362e',
                  backgroundColor: horizonDays === h ? 'rgba(163, 28, 27, 0.2)' : '#06110c',
                  color: horizonDays === h ? '#f1eae1' : '#8f9a92',
                  fontWeight: horizonDays === h ? 600 : 400
                }}
              >
                {h}D
              </button>
            ))}
          </div>
        </div>

        {/* Model Selection */}
        <div>            <label style={{ display: 'block', fontSize: '11px', fontFamily: 'var(--font-mono)', color: '#8f9a92', marginBottom: '6px' }}>
            FORECAST METHOD
          </label>
          <select
            value={selectedModel}
            onChange={(e) => onModelChange(e.target.value)}
            disabled={isLoading}
            style={{
              width: '100%',
              padding: '8px 10px',
              backgroundColor: '#06110c',
              border: '1px solid #26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontFamily: 'var(--font-mono)',
              fontSize: '13px'
            }}
          >
            {models.map(m => (
              <option
                key={m.id}
                value={m.id}
                disabled={m.status === 'not_available'}
              >
                {m.name} — [{m.category}] ({m.status.toUpperCase()})
                {m.availabilityNote ? ' · unavailable' : ''}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Model Capability Information strip */}
      {activeModelMeta && (
        <div
          style={{
            padding: '8px 12px',
            backgroundColor: '#06110c',
            border: '1px solid #1c2b23',
            borderRadius: '3px',
            fontSize: '12px',
            color: '#a9bdb1',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center'
          }}
        >
          <span style={{ maxWidth: '70%' }}>
            {activeModelMeta.description}
            {activeModelMeta.status === 'not_available' && activeModelMeta.availabilityNote && (
              <span style={{ display: 'block', color: '#c9a15a', marginTop: '2px' }}>
                {activeModelMeta.availabilityNote}
              </span>
            )}
          </span>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              padding: '2px 6px',
              borderRadius: '2px',
              backgroundColor: activeModelMeta.status === 'available' ? 'rgba(102, 184, 149, 0.15)' : 'rgba(201, 161, 90, 0.15)',
              color: activeModelMeta.status === 'available' ? '#66b895' : '#c9a15a',
              border: `1px solid ${activeModelMeta.status === 'available' ? 'rgba(102, 184, 149, 0.3)' : 'rgba(201, 161, 90, 0.3)'}`
            }}
          >
            {activeModelMeta.status.toUpperCase()}
          </span>
        </div>
      )}

      {/* Action Buttons */}
      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '12px', paddingTop: '8px', borderTop: '1px solid #1c2b23' }}>
        <button
          onClick={onRunAnalysis}
          disabled={!isFormValid}
          style={{
            padding: '10px 28px',
            backgroundColor: isFormValid ? '#a31c1b' : '#331a1a',
            color: isFormValid ? '#f1eae1' : '#885555',
            fontFamily: 'var(--font-mono)',
            fontSize: '12px',
            fontWeight: 600,
            letterSpacing: '0.06em',
            textTransform: 'uppercase',
            borderRadius: '3px',
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            cursor: isFormValid ? 'pointer' : 'not-allowed',
            transition: 'background-color 0.15s'
          }}
        >
          {isLoading ? (
            <>
              <div
                style={{
                  width: '12px',
                  height: '12px',
                  border: '2px solid #f1eae1',
                  borderTopColor: 'transparent',
                  borderRadius: '50%',
                  animation: 'spin 0.8s linear infinite'
                }}
              />
              GENERATING INFERENCE...
            </>
          ) : (
            'RUN ANALYSIS'
          )}
        </button>
      </div>
    </div>
  );
};
