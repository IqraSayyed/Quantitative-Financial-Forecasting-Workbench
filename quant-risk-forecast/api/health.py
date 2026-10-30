"""
Health and readiness routes.

`/api/health` is a process/component report; `/api/readiness` reports the same
information as a readiness checklist. Both always answer with HTTP 200 when the
process is up, and report unavailable components honestly instead of failing.
"""

from datetime import datetime, timezone
from typing import List

from fastapi import APIRouter

from config.database import get_database_url, test_connection
from schemas.health import HealthResponse, ReadinessResponse, ServiceStatus
from services.market_data_service import market_data_service
from services.model_service import model_service
from services.regime_service import regime_service

router = APIRouter(tags=["Health"])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_service_statuses() -> List[ServiceStatus]:
    """Current availability of each service, with the reason when degraded."""
    coverage = market_data_service.get_data_coverage()
    if coverage.source == "unavailable" or coverage.assetCount == 0:
        market_detail = "No validated market data source is available."
        market_status = "unavailable"
    else:
        market_status = "ready"
        market_detail = (
            f"{coverage.assetCount} assets / {coverage.observationCount} observations "
            f"from {coverage.source} (as of {coverage.asOf})."
        )

    if model_service.is_timesfm_loaded:
        forecast_status = "ready"
        forecast_detail = "TimesFM weights loaded; baselines also available."
    elif model_service.model_loading_enabled:
        forecast_status = "degraded"
        forecast_detail = (
            "TimesFM is enabled but not loaded yet; deterministic baselines are "
            "available and neural requests may take time to initialise."
        )
    else:
        forecast_status = "degraded"
        forecast_detail = (
            "Neural TimesFM weights are not loaded (MODEL_LOADING_ENABLED is off). "
            "Deterministic baselines are available; neural model requests return 503."
        )

    regime_status = "ready" if regime_service.is_ready else "unavailable"
    regime_detail = (
        f"HMM {regime_service.model_version or 'v2'} artifacts loaded."
        if regime_service.is_ready
        else (regime_service.unavailable_reason or "HMM artifacts unavailable.")
    )

    return [
        ServiceStatus(name="market_data", status=market_status, detail=market_detail),
        ServiceStatus(name="forecasting", status=forecast_status, detail=forecast_detail),
        ServiceStatus(name="regimes", status=regime_status, detail=regime_detail),
        ServiceStatus(
            name="risk",
            status="ready",
            detail="Module 7 Risk Engine available (historical, parametric, GARCH, backtest).",
        ),
        ServiceStatus(
            name="assistant",
            status="ready",
            detail="Deterministic grounded assistant available.",
        ),
    ]


@router.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Backend liveness plus truthful component and model availability."""
    db_configured = bool(get_database_url())
    db_connected = db_configured and test_connection()
    coverage = market_data_service.get_data_coverage()
    services = build_service_statuses()

    degraded = any(service.status != "ready" for service in services)

    return HealthResponse(
        status="degraded" if degraded else "ok",
        version="1.0.0",
        backend="FastAPI Quantitative Engine",
        databaseConnected=db_connected,
        databaseConfigured=db_configured,
        databaseMode="postgres" if db_connected else "in_memory_fallback",
        dataSource=coverage.source,
        timesfmModelLoaded=model_service.is_timesfm_loaded,
        modelLoadingEnabled=model_service.model_loading_enabled,
        availableModels=model_service.get_available_model_ids(),
        services=services,
        serverTime=_now(),
    )


@router.get("/api/readiness", response_model=ReadinessResponse)
def get_readiness() -> ReadinessResponse:
    """Readiness checklist that never masks an unavailable dependency."""
    services = build_service_statuses()
    status = "ready" if all(s.status == "ready" for s in services) else "degraded"
    return ReadinessResponse(status=status, services=services, serverTime=_now())
