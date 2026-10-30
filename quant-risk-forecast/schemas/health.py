from typing import List, Literal, Optional

from pydantic import BaseModel, Field

ComponentStatus = Literal["ready", "degraded", "unavailable"]


class ServiceStatus(BaseModel):
    """Honest per-component availability, with a reason when not ready."""

    name: str
    status: ComponentStatus
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    version: str = "1.0.0"
    backend: str = "FastAPI Python Backend"
    databaseConnected: bool = False
    databaseConfigured: bool = False
    databaseMode: Literal["postgres", "in_memory_fallback"] = "in_memory_fallback"
    dataSource: Literal["postgres", "local_parquet", "unavailable"] = "unavailable"
    timesfmModelLoaded: bool = False
    modelLoadingEnabled: bool = False
    availableModels: List[str] = Field(
        default_factory=list, description="Forecasting model ids currently executable"
    )
    services: List[ServiceStatus] = Field(default_factory=list)
    serverTime: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    services: List[ServiceStatus]
    serverTime: str
