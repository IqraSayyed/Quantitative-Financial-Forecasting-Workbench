from typing import List, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    version: str = "1.0.0"
    backend: str = "FastAPI Python Backend"
    databaseConnected: bool = False
    databaseConfigured: bool = False
    databaseMode: Literal["postgres", "in_memory_fallback"] = "in_memory_fallback"
    timesfmModelLoaded: bool = False
    availableAdapters: List[str] = Field(default_factory=list)
    serverTime: str
