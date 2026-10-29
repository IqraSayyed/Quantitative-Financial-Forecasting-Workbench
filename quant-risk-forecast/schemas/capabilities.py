from typing import List, Optional, Literal
from pydantic import BaseModel, Field

RegimeType = Literal["Bull", "Bear", "Crisis", "Unverified"]
ModelStatus = Literal["available", "simulated", "unverified", "not_available"]


class DataQualityAudit(BaseModel):
    missingBars: int = 0
    splitAdjusted: bool = True
    dividendAdjusted: bool = True
    verificationStatus: Literal["VERIFIED", "WARNING", "UNVERIFIED"] = "VERIFIED"


class AssetMetadata(BaseModel):
    symbol: str
    name: str
    assetClass: Literal["Equities", "Index", "Crypto", "Commodity"]
    historicalStart: str
    historicalEnd: str
    observationCount: int
    frequency: str
    lastClose: float
    currency: str = "USD"
    dataQualityAudit: DataQualityAudit


class ModelCapability(BaseModel):
    id: str
    name: str
    shortName: str
    category: Literal["Foundation", "General Fine-Tune", "Regime Expert", "Ensemble Mixture"]
    description: str
    status: ModelStatus
    adapterIdentifier: Optional[str] = None
    loraRank: Optional[int] = None
    loraAlpha: Optional[int] = None
    supportedHorizons: List[int] = Field(default_factory=lambda: [7, 14, 30, 60, 90])
    trainWindow: Optional[str] = None
    expertTargetRegime: Optional[RegimeType] = None


class DataCoverage(BaseModel):
    """Explicit provenance and freshness of the served historical observations."""
    source: Literal["postgres", "local_parquet", "unavailable"]
    datasetPath: Optional[str] = None
    databaseConfigured: bool = False
    databaseReachable: bool = False
    asOf: Optional[str] = Field(default=None, description="Last observation date in the served dataset")
    staleAfterDays: int = 7
    isStale: bool = False
    assetCount: int = 0
    observationCount: int = 0
    warnings: List[str] = Field(default_factory=list)


class CapabilitiesResponse(BaseModel):
    models: List[ModelCapability]
    supportedAssets: List[AssetMetadata]
    defaultAsset: str = "SPY"
    maxHorizonDays: int = 90
    environment: Literal["live", "mock"] = "live"
    dataCoverage: Optional[DataCoverage] = None
