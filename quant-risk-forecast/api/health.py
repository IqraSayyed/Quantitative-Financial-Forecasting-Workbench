"""
Health and backend readiness routes.
"""

from datetime import datetime, timezone
from fastapi import APIRouter

from schemas.health import HealthResponse
from services.market_data_service import market_data_service
from services.model_service import model_service
from services.regime_service import regime_service
from config.database import get_database_url, test_connection

router = APIRouter(tags=["Health"])


@router.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """
    Verify backend connectivity, component readiness, and model availability status.
    Truthfully reports component status without fabricating availability.
    """
    # Check real database connectivity if configured. `databaseConnected` must
    # never be true while the app is only using the in-memory SQLite fallback.
    db_configured = bool(get_database_url())
    db_connected = db_configured and test_connection()
    database_mode = "postgres" if db_connected else "in_memory_fallback"

    # Model readiness
    timesfm_loaded = model_service.is_timesfm_loaded

    available_adapters = list(model_service.get_available_model_ids())

    return HealthResponse(
        status="ok",
        version="1.0.0",
        backend="FastAPI Quantitative Engine",
        databaseConnected=db_connected,
        databaseConfigured=db_configured,
        databaseMode=database_mode,
        timesfmModelLoaded=timesfm_loaded,
        availableAdapters=available_adapters,
        serverTime=datetime.now(timezone.utc).isoformat(),
    )
