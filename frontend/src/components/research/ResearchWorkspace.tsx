import React from 'react';
import type { AssetMetadata, ForecastResult, ModelCapability, RegimeType } from '../../types';
import { EditorialHeader } from './EditorialHeader';
import { ExperimentConfig } from './ExperimentConfig';
import { AssetInfoCard } from './AssetInfoCard';
import { ForecastChart } from './ForecastChart';
import { ForecastSummary } from './ForecastSummary';
import { TechnicalDetails } from './TechnicalDetails';

interface ResearchWorkspaceProps {
  assets: AssetMetadata[];
  models: ModelCapability[];
  selectedAsset: string;
  startDate: string;
  endDate: string;
  horizonDays: number;
  selectedModel: string;
  forecastData: ForecastResult | null;
  currentRegime?: RegimeType;
  isLoading: boolean;
  error?: string | null;
  onAssetChange: (asset: string) => void;
  onStartDateChange: (date: string) => void;
  onEndDateChange: (date: string) => void;
  onHorizonChange: (horizon: number) => void;
  onModelChange: (modelId: string) => void;
  onRunAnalysis: () => void;
  onReset: () => void;
}

export const ResearchWorkspace: React.FC<ResearchWorkspaceProps> = ({
  assets,
  models,
  selectedAsset,
  startDate,
  endDate,
  horizonDays,
  selectedModel,
  forecastData,
  currentRegime,
  isLoading,
  error,
  onAssetChange,
  onStartDateChange,
  onEndDateChange,
  onHorizonChange,
  onModelChange,
  onRunAnalysis,
  onReset
}) => {
  const activeAsset = assets.find(a => a.symbol === selectedAsset) || assets[0];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px', paddingBottom: '40px' }}>
      {/* 1. Editorial Research Header */}
      <EditorialHeader asset={activeAsset} currentRegime={currentRegime} />

      {/* 2. Top Controls & Asset Info */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(320px, 2fr) minmax(260px, 1fr)', gap: '20px' }}>
        <ExperimentConfig
          assets={assets}
          models={models}
          selectedAsset={selectedAsset}
          startDate={startDate}
          endDate={endDate}
          horizonDays={horizonDays}
          selectedModel={selectedModel}
          isLoading={isLoading}
          onAssetChange={onAssetChange}
          onStartDateChange={onStartDateChange}
          onEndDateChange={onEndDateChange}
          onHorizonChange={onHorizonChange}
          onModelChange={onModelChange}
          onRunAnalysis={onRunAnalysis}
          onReset={onReset}
        />
        <AssetInfoCard asset={activeAsset} />
      </div>

      {/* 3. Main Interactive Forecast Chart */}
      <ForecastChart
        data={forecastData}
        isLoading={isLoading}
        error={error}
        onRetry={onRunAnalysis}
      />

      {/* 4. Forecast Summary Metrics */}
      <ForecastSummary data={forecastData} />

      {/* 5. Collapsible Technical Run Audit Details */}
      <TechnicalDetails data={forecastData} />
    </div>
  );
};
