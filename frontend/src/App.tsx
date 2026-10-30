import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  AssetMetadata,
  DataCoverage,
  ForecastResult,
  HealthResponse,
  ModelCapability,
  RegimeType,
  WorkspaceTab,
} from './types';
import { apiClient, describeError } from './api/client';
import { TopNavbar } from './components/layout/TopNavbar';
import { SettingsModal } from './components/layout/SettingsModal';
import { PortfolioWorkspace } from './components/portfolio/PortfolioWorkspace';
import { ResearchWorkspace } from './components/research/ResearchWorkspace';
import { ModelsWorkspace } from './components/models/ModelsWorkspace';
import { RegimesRiskWorkspace } from './components/regimes/RegimesRiskWorkspace';
import { ReportsWorkspace } from './components/reports/ReportsWorkspace';

const PREFERRED_MODEL_ORDER = ['timesfm-base', 'timesfm-shrunk-0.2', 'hist-mean-baseline', 'zero-baseline'];

function shiftYears(isoDate: string, years: number): string {
  const date = new Date(`${isoDate}T00:00:00Z`);
  date.setUTCFullYear(date.getUTCFullYear() + years);
  return date.toISOString().slice(0, 10);
}

function pickModel(models: ModelCapability[], current: string): string {
  if (models.some((model) => model.id === current && model.status !== 'not_available')) return current;
  for (const id of PREFERRED_MODEL_ORDER) {
    const match = models.find((model) => model.id === id && model.status !== 'not_available');
    if (match) return match.id;
  }
  return models.find((model) => model.status !== 'not_available')?.id ?? models[0]?.id ?? '';
}

export function App() {
  // The application opens on the portfolio workspace with the predefined
  // paper portfolio selected.
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('portfolio');
  const [activePortfolioId, setActivePortfolioId] = useState<number | null>(null);

  // Workspace metadata (authoritative, backend-served)
  const [assets, setAssets] = useState<AssetMetadata[]>([]);
  const [models, setModels] = useState<ModelCapability[]>([]);
  const [dataCoverage, setDataCoverage] = useState<DataCoverage | null>(null);
  const [isLoadingMetadata, setIsLoadingMetadata] = useState<boolean>(true);
  const [metadataError, setMetadataError] = useState<string | null>(null);

  // Experiment configuration
  const [selectedAsset, setSelectedAsset] = useState<string>('');
  const [startDate, setStartDate] = useState<string>('');
  const [endDate, setEndDate] = useState<string>('');
  const [horizonDays, setHorizonDays] = useState<number>(30);
  const [selectedModel, setSelectedModel] = useState<string>('');

  // Forecast execution
  const [forecastData, setForecastData] = useState<ForecastResult | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [forecastError, setForecastError] = useState<string | null>(null);
  const forecastAbortRef = useRef<AbortController | null>(null);

  // Backend health
  const [backendHealth, setBackendHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  // Panels
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);

  const activeAsset = useMemo(
    () => assets.find((asset) => asset.symbol === selectedAsset),
    [assets, selectedAsset],
  );
  const currentRegime: RegimeType | undefined = forecastData?.regimeAtOrigin ?? undefined;

  // -------------------------------------------------------------------
  // Health probe
  // -------------------------------------------------------------------
  const checkHealth = useCallback(async () => {
    try {
      const health = await apiClient.getHealth();
      setBackendHealth(health);
      setHealthError(null);
    } catch (error) {
      setBackendHealth(null);
      setHealthError(describeError(error));
    }
  }, []);

  // -------------------------------------------------------------------
  // Metadata: assets and model capabilities come from the backend
  // -------------------------------------------------------------------
  const loadMetadata = useCallback(async () => {
    setIsLoadingMetadata(true);
    setMetadataError(null);
    try {
      const [assetsResponse, capabilities] = await Promise.all([
        apiClient.getAssets(),
        apiClient.getCapabilities(),
      ]);

      setAssets(assetsResponse.assets);
      setDataCoverage(assetsResponse.dataCoverage);
      setModels(capabilities.models);

      const preferredAsset = assetsResponse.defaultAsset ?? assetsResponse.assets[0]?.symbol ?? '';
      setSelectedAsset((current) =>
        assetsResponse.assets.some((asset) => asset.symbol === current) ? current : preferredAsset,
      );
      setSelectedModel((current) => pickModel(capabilities.models, current));
    } catch (error) {
      setAssets([]);
      setModels([]);
      setDataCoverage(null);
      setMetadataError(describeError(error));
    } finally {
      setIsLoadingMetadata(false);
    }
  }, []);

  useEffect(() => {
    void checkHealth();
    void loadMetadata();
  }, [checkHealth, loadMetadata]);

  // Keep the date window inside the selected asset's real coverage.
  useEffect(() => {
    if (!activeAsset) return;
    setEndDate(activeAsset.historicalEnd);
    const proposedStart = shiftYears(activeAsset.historicalEnd, -2);
    setStartDate(proposedStart < activeAsset.historicalStart ? activeAsset.historicalStart : proposedStart);
  }, [activeAsset]);

  // -------------------------------------------------------------------
  // Forecast execution with cancellation of superseded requests
  // -------------------------------------------------------------------
  const runForecast = useCallback(async () => {
    if (!selectedAsset || !selectedModel || !startDate || !endDate) return;

    forecastAbortRef.current?.abort();
    const controller = new AbortController();
    forecastAbortRef.current = controller;

    setIsLoading(true);
    setForecastError(null);

    try {
      const result = await apiClient.runForecast(
        {
          asset: selectedAsset,
          historicalStart: startDate,
          historicalEnd: endDate,
          horizonDays,
          modelId: selectedModel,
          includeConfidenceIntervals: true,
          includeBacktestGroundTruth: false,
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setForecastData(result);
    } catch (error) {
      if (controller.signal.aborted) return;
      setForecastData(null);
      setForecastError(describeError(error));
    } finally {
      if (!controller.signal.aborted) setIsLoading(false);
    }
  }, [selectedAsset, selectedModel, startDate, endDate, horizonDays]);

  useEffect(() => {
    if (isLoadingMetadata || metadataError) return;
    void runForecast();
  }, [runForecast, isLoadingMetadata, metadataError]);

  // Clear stale results as soon as the selection changes.
  const handleAssetChange = (asset: string) => {
    forecastAbortRef.current?.abort();
    setForecastData(null);
    setForecastError(null);
    setSelectedAsset(asset);
  };

  const handleModelChange = (modelId: string) => {
    forecastAbortRef.current?.abort();
    setForecastData(null);
    setForecastError(null);
    setSelectedModel(modelId);
  };

  const handleHorizonChange = (horizon: number) => {
    forecastAbortRef.current?.abort();
    setForecastData(null);
    setForecastError(null);
    setHorizonDays(horizon);
  };

  const handleResetConfig = () => {
    if (!activeAsset) return;
    setSelectedAsset(activeAsset.symbol);
    setEndDate(activeAsset.historicalEnd);
    setStartDate(
      shiftYears(activeAsset.historicalEnd, -2) < activeAsset.historicalStart
        ? activeAsset.historicalStart
        : shiftYears(activeAsset.historicalEnd, -2),
    );
    setHorizonDays(30);
    setSelectedModel(pickModel(models, ''));
    setForecastError(null);
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column', backgroundColor: '#06110c' }}>
      <TopNavbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        selectedAsset={selectedAsset}
        backendHealth={backendHealth}
        healthError={healthError}
        dataCoverage={dataCoverage}
        onOpenSettings={() => setIsSettingsOpen(true)}
      />

      <main
        style={{
          flex: 1,
          width: '100%',
          maxWidth: '1440px',
          margin: '0 auto',
          padding: '24px 32px',
          boxSizing: 'border-box',
        }}
      >
        {isLoadingMetadata && (
          <div style={{ padding: '80px 24px', textAlign: 'center', color: '#8f9a92', fontFamily: 'var(--font-mono)' }}>
            LOADING ASSETS AND MODEL CAPABILITIES FROM THE BACKEND...
          </div>
        )}

        {!isLoadingMetadata && metadataError && (
          <div
            style={{
              padding: '24px',
              backgroundColor: '#170c0c',
              border: '1px solid #a31c1b',
              borderRadius: '4px',
              color: '#f1eae1',
            }}
          >
            <div style={{ color: '#a31c1b', fontWeight: 600, marginBottom: '6px' }}>
              Backend unavailable
            </div>
            <div style={{ fontSize: '13px', color: '#8f9a92', marginBottom: '14px' }}>{metadataError}</div>
            <button
              onClick={() => void loadMetadata()}
              style={{
                padding: '8px 18px',
                backgroundColor: '#a31c1b',
                color: '#f1eae1',
                borderRadius: '3px',
                fontFamily: 'var(--font-mono)',
                fontSize: '12px',
              }}
            >
              Retry connection
            </button>
          </div>
        )}

        {!isLoadingMetadata && !metadataError && assets.length === 0 && (
          <div style={{ padding: '60px 24px', textAlign: 'center', color: '#8f9a92', fontSize: '13px' }}>
            The backend reported an empty asset universe. No analysis can be shown for this configuration.
          </div>
        )}

        {!isLoadingMetadata && !metadataError && assets.length > 0 && activeAsset && (
          <>
            {activeTab === 'portfolio' && (
              <PortfolioWorkspace
                assets={assets}
                portfolioId={activePortfolioId}
                onPortfolioChange={setActivePortfolioId}
              />
            )}

            {activeTab === 'research' && (
              <ResearchWorkspace
                assets={assets}
                models={models}
                selectedAsset={selectedAsset}
                startDate={startDate}
                endDate={endDate}
                horizonDays={horizonDays}
                selectedModel={selectedModel}
                forecastData={forecastData}
                currentRegime={currentRegime}
                isLoading={isLoading}
                error={forecastError}
                onAssetChange={handleAssetChange}
                onStartDateChange={setStartDate}
                onEndDateChange={setEndDate}
                onHorizonChange={handleHorizonChange}
                onModelChange={handleModelChange}
                onRunAnalysis={runForecast}
                onReset={handleResetConfig}
              />
            )}

            {activeTab === 'models' && (
              <ModelsWorkspace
                assets={assets}
                models={models}
                selectedAsset={selectedAsset}
                onAssetChange={handleAssetChange}
              />
            )}

            {activeTab === 'regimes-risk' && (
              <RegimesRiskWorkspace
                assets={assets}
                selectedAsset={selectedAsset}
                onAssetChange={handleAssetChange}
              />
            )}

            {activeTab === 'reports' && <ReportsWorkspace portfolioId={activePortfolioId} />}
          </>
        )}
      </main>

      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        backendHealth={backendHealth}
        healthError={healthError}
        dataCoverage={dataCoverage}
        onCheckHealth={checkHealth}
      />
    </div>
  );
}

export default App;
