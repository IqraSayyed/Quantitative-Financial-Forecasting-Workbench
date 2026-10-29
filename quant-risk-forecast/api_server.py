"""
FastAPI REST Server for Quant Risk Forecast Platform.

Connects:
- Validated market data (Neon PostgreSQL / Local store)
- TimesFM forecasting services & mathematical baselines
- Independent Gaussian HMM regime detection
- Module 7 Quantitative Risk Engine
- Frontend API Client & Workbench

Run with:
    uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

# Ensure project root is in sys.path
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from api.health import router as health_router
from api.forecast import router as forecast_router
from api.analysis import router as analysis_router
from api.assistant import router as assistant_router
from services.market_data_service import market_data_service
from services.regime_service import regime_service
from services.model_service import model_service
from config.database import get_database_url, test_connection

# Structured logging
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(name)-24s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quant_risk.server")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Lifespan context manager for FastAPI application.
    Executes service discovery and health validation on startup.
    Ensures clean resource release on shutdown.
    """
    logger.info("Initializing Quant Risk Forecast backend services...")

    # 1. Market Data Universe Discovery
    try:
        assets = market_data_service.get_supported_assets()
        logger.info(f"Market Data Service initialized with {len(assets)} verified assets.")
    except Exception as exc:
        logger.error(f"Failed to initialize Market Data Service: {exc}")

    # 2. Database Connectivity Diagnostic
    if get_database_url():
        db_ok = test_connection()
        logger.info(f"PostgreSQL Database connectivity: {'REACHABLE' if db_ok else 'UNREACHABLE'}")
    else:
        logger.info("DATABASE_URL not configured. Operating with verified local datasets.")

    # 3. HMM Regime Engine Readiness
    logger.info(f"HMM Regime Engine readiness: {'READY' if regime_service.is_ready else 'NOT LOADED'}")

    # 4. TimesFM Forecasting Engine Readiness
    logger.info(f"TimesFM Base Engine readiness: {'READY' if model_service.is_timesfm_loaded else 'TEST DOUBLE / BASELINE MODE'}")

    logger.info("Backend service initialization complete.")
    yield
    logger.info("Shutting down backend services...")


def create_app() -> FastAPI:
    """FastAPI application factory."""
    application = FastAPI(
        title="Quant Risk Forecast API",
        description="Regime-aware financial time-series forecasting and quantitative risk analytics backend.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS configuration
    # In development, support local frontend servers; configurable via CORS_ORIGINS
    env_origins = os.environ.get("CORS_ORIGINS", "")
    if env_origins:
        allowed_origins = [orig.strip() for orig in env_origins.split(",") if orig.strip()]
    else:
        allowed_origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
        ]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # Global Exception Handlers
    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning(f"Request validation error on {request.url.path}: {exc}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "success": False,
                "error": "Validation error in request parameters.",
                "details": exc.errors(),
            },
        )

    @application.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "error": "An internal server error occurred while processing the request.",
            },
        )

    # Register API routers
    application.include_router(health_router)
    application.include_router(forecast_router)
    application.include_router(analysis_router)
    application.include_router(assistant_router)

    return application


app = create_app()
