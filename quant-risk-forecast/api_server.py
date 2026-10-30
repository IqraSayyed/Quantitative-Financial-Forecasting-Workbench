"""
FastAPI REST Server for Quant Risk Forecast Platform.

Connects:
- Validated market data (PostgreSQL / local Parquet snapshot)
- TimesFM forecasting service and deterministic baselines
- Independent Gaussian HMM regime analytics (descriptive, not a router)
- Module 7 Risk Engine

Run with:
    uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload

Startup only inspects configuration and artifacts. Neural weights are never
loaded here: they are loaded lazily, once, on the first neural request and only
when MODEL_LOADING_ENABLED=true.
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is in sys.path
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from api.analysis import router as analysis_router
from api.assets import router as assets_router
from api.assistant import router as assistant_router
from api.errors import register_error_handlers
from api.forecast import router as forecast_router
from api.health import build_service_statuses, router as health_router
from api.portfolio import router as portfolio_router
from config.database import get_database_url
from services.market_data_service import market_data_service
from services.model_service import model_service
from services.portfolio_service import portfolio_service

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quant_risk.server")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Log a truthful readiness summary; never block on model downloads."""
    logger.info("Initializing Quant Risk Forecast backend services...")

    try:
        coverage = market_data_service.get_data_coverage()
        logger.info(
            "Market data: source=%s assets=%s observations=%s asOf=%s stale=%s",
            coverage.source,
            coverage.assetCount,
            coverage.observationCount,
            coverage.asOf,
            coverage.isStale,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Market data initialization failed: %s", exc)

    if get_database_url():
        logger.info("DATABASE_URL is configured; connectivity is reported per request.")
    else:
        logger.info("DATABASE_URL not configured. Serving the verified local dataset.")

    for service in build_service_statuses():
        log = logger.info if service.status == "ready" else logger.warning
        log("Service %-12s %-12s %s", service.name, service.status, service.detail)

    # Portfolio tables live in the application database. Seeding the predefined
    # paper portfolio here means the app always opens with a usable portfolio; a
    # failure is reported (and surfaced by /api/health) instead of being hidden.
    try:
        portfolio_id = portfolio_service.seed_default_portfolio()
        logger.info("Default portfolio ready (id=%s).", portfolio_id)
    except Exception as exc:  # noqa: BLE001
        logger.error("Portfolio storage is unavailable: %s", exc)

    logger.info(
        "Neural model loading: %s",
        "enabled (lazy)" if model_service.model_loading_enabled else "disabled",
    )
    logger.info("Backend initialization complete; ready to serve requests.")
    yield
    logger.info("Shutting down backend services...")


def create_app() -> FastAPI:
    """FastAPI application factory."""
    application = FastAPI(
        title="Quant Risk Forecast API",
        description=(
            "Financial time-series forecasting, descriptive HMM regime analytics and "
            "quantitative risk analytics backend."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    env_origins = os.environ.get(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    allowed_origins = [origin.strip() for origin in env_origins.split(",") if origin.strip()]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    register_error_handlers(application)

    application.include_router(health_router)
    application.include_router(assets_router)
    application.include_router(portfolio_router)
    application.include_router(forecast_router)
    application.include_router(analysis_router)
    application.include_router(assistant_router)

    return application


app = create_app()
