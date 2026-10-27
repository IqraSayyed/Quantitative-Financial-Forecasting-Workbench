import { useState, useEffect, useCallback } from 'react';
import type {
  AssetMetadata,
  ForecastResult,
  ModelCapability,
  RegimeType,
  WorkspaceTab
} from './types';
import { apiClient, type AppDataMode } from './api/client';
import type { HealthResponse } from './api/types';
import { TopNavbar } from './components/layout/TopNavbar';
import { SettingsModal } from './components/layout/SettingsModal';
import { ResearchWorkspace } from './components/research/ResearchWorkspace';
import { ModelsWorkspace } from './components/models/ModelsWorkspace';
import { RegimesRiskWorkspace } from './components/regimes/RegimesRiskWorkspace';
import { ResearchAssistantDrawer } from './components/assistant/ResearchAssistantDrawer';
import { SUPPORTED_ASSETS, SUPPORTED_MODELS } from './api/mockData';

export function App() {
  // Navigation & Workspace State
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('research');

  // Capabilities & Assets
  const [assets, setAssets] = useState<AssetMetadata[]>(SUPPORTED_ASSETS);
  const [models, setModels] = useState<ModelCapability[]>(SUPPORTED_MODELS);

  // Experiment Configuration
  const [selectedAsset, setSelectedAsset] = useState<string>('SPY');
  const [startDate, setStartDate] = useState<string>('2021-01-04');
  const [endDate, setEndDate] = useState<string>('2024-03-28');
  const [horizonDays, setHorizonDays] = useState<number>(30);
  const [selectedModel, setSelectedModel] = useState<string>('timesfm-regime-routed');

  // Forecast Execution State
  const [forecastData, setForecastData] = useState<ForecastResult | null>(null);
  const [currentRegime, setCurrentRegime] = useState<RegimeType>('Bull');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [forecastError, setForecastError] = useState<string | null>(null);

  // Data Mode & Backend Health
  const [dataMode, setDataMode] = useState<AppDataMode>(apiClient.getConfig().mode);
  const [backendHealth, setBackendHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  // Modals & Panels
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [isAssistantOpen, setIsAssistantOpen] = useState<boolean>(false);

  // Health probe
  const checkHealth = useCallback(async () => {
    try {
      const health = await apiClient.checkHealth();
      setBackendHealth(health);
      setHealthError(null);
    } catch (err: unknown) {
      setBackendHealth(null);
      setHealthError(err instanceof Error ? err.message : 'Backend unreachable');
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  // Load Capabilities
  useEffect(() => {
    let isMounted = true;
    const fetchCapabilities = async () => {
      try {
        const caps = await apiClient.getCapabilities();
        if (isMounted) {
          if (caps.supportedAssets.length > 0) setAssets(caps.supportedAssets);
          if (caps.models.length > 0) setModels(caps.models);
        }
      } catch (err) {
        console.warn('Failed to fetch capabilities from backend, using default models:', err);
      }
    };
    fetchCapabilities();
    return () => { isMounted = false; };
  }, [dataMode]);

  // Run Forecast Action
  const handleRunForecast = useCallback(async () => {
    setIsLoading(true);
    setForecastError(null);

    try {
      const res = await apiClient.runForecast({
        asset: selectedAsset,
        historicalStart: startDate,
        historicalEnd: endDate,
        horizonDays,
        modelId: selectedModel,
        includeConfidenceIntervals: true,
        includeBacktestGroundTruth: true
      });

      if (res.success && res.data) {
        setForecastData(res.data);
        if (res.data.regimeAtOrigin) {
          setCurrentRegime(res.data.regimeAtOrigin);
        }
      } else {
        setForecastError(res.error || 'Failed to complete forecast computation');
      }
    } catch (err: unknown) {
      setForecastError(err instanceof Error ? err.message : 'Execution failed');
    } finally {
      setIsLoading(false);
    }
  }, [selectedAsset, startDate, endDate, horizonDays, selectedModel]);

  // Initial Forecast Run on Mount
  useEffect(() => {
    handleRunForecast();
  }, [selectedAsset, selectedModel, horizonDays, handleRunForecast]);

  // Reset Configuration
  const handleResetConfig = () => {
    setSelectedAsset('SPY');
    setStartDate('2021-01-04');
    setEndDate('2024-03-28');
    setHorizonDays(30);
    setSelectedModel('timesfm-regime-routed');
    setForecastError(null);
  };

  const handleModeChange = (newMode: AppDataMode) => {
    apiClient.setMode(newMode);
    setDataMode(newMode);
    checkHealth();
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column', backgroundColor: '#06110c' }}>
      {/* Persistent Application Shell Navbar */}
      <TopNavbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        selectedAsset={selectedAsset}
        dataMode={dataMode}
        backendHealth={backendHealth}
        healthError={healthError}
        onOpenSettings={() => setIsSettingsOpen(true)}
        onToggleAssistant={() => setIsAssistantOpen(!isAssistantOpen)}
        isAssistantOpen={isAssistantOpen}
      />

      {/* Main Workspace Canvas */}
      <main
        style={{
          flex: 1,
          width: '100%',
          maxWidth: '1440px',
          margin: '0 auto',
          padding: '24px 32px',
          boxSizing: 'border-box'
        }}
      >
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
            onAssetChange={setSelectedAsset}
            onStartDateChange={setStartDate}
            onEndDateChange={setEndDate}
            onHorizonChange={setHorizonDays}
            onModelChange={setSelectedModel}
            onRunAnalysis={handleRunForecast}
            onReset={handleResetConfig}
          />
        )}

        {activeTab === 'models' && (
          <ModelsWorkspace
            assets={assets}
            models={models}
            selectedAsset={selectedAsset}
            onAssetChange={setSelectedAsset}
          />
        )}

        {activeTab === 'regimes-risk' && (
          <RegimesRiskWorkspace
            assets={assets}
            selectedAsset={selectedAsset}
            onAssetChange={setSelectedAsset}
          />
        )}
      </main>

      {/* Collapsible Research Copilot Assistant Drawer */}
      <ResearchAssistantDrawer
        isOpen={isAssistantOpen}
        onClose={() => setIsAssistantOpen(false)}
        activeAsset={selectedAsset}
        activeModel={selectedModel}
        horizonDays={horizonDays}
        currentRegime={currentRegime}
        forecastData={forecastData}
      />

      {/* Settings Modal */}
      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        dataMode={dataMode}
        onModeChange={handleModeChange}
        backendHealth={backendHealth}
        healthError={healthError}
        onCheckHealth={checkHealth}
      />
    </div>
  );
}

export default App;
