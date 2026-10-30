from typing import List, Literal, Optional

from pydantic import BaseModel, Field

ModelStatus = Literal["available", "simulated", "unverified", "not_available"]
MethodKind = Literal["neural", "baseline", "shrinkage", "simulated"]


class DataQualityAudit(BaseModel):
    missingBars: int = 0
    splitAdjusted: bool = False
    dividendAdjusted: bool = False
    verificationStatus: Literal["VERIFIED", "WARNING", "UNVERIFIED"] = "UNVERIFIED"
    notes: List[str] = Field(default_factory=list)


class AssetMetadata(BaseModel):
    symbol: str
    name: str
    assetClass: Literal["Equities", "Index", "Crypto", "Commodity", "Unknown"]
    historicalStart: str
    historicalEnd: str
    observationCount: int
    frequency: str
    lastClose: float
    currency: str = "USD"
    dataQualityAudit: DataQualityAudit


class ModelCapability(BaseModel):
    """A forecasting method that is (or is not) executable right now."""

    id: str
    name: str
    shortName: str
    category: Literal["Foundation", "Baseline", "Shrinkage"]
    methodKind: MethodKind
    description: str
    status: ModelStatus
    supportedHorizons: List[int] = Field(default_factory=lambda: [7, 14, 30, 60, 90])
    trainWindow: Optional[str] = None
    availabilityNote: Optional[str] = None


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
    defaultAsset: str
    maxHorizonDays: int = 90
    environment: Literal["live", "mock"] = "live"
    dataCoverage: Optional[DataCoverage] = None


class AssetsResponse(BaseModel):
    """Authoritative supported asset universe served from validated observations."""

    assets: List[AssetMetadata]
    defaultAsset: Optional[str] = None
    count: int = 0
    dataCoverage: DataCoverage
