"""
Forecast execution and model comparison routes.
"""

import logging
from fastapi import APIRouter, HTTPException, status

from schemas.capabilities import CapabilitiesResponse
from schemas.forecast import ForecastRequest, ForecastResponse
from schemas.compare import MultiModelCompareRequest, MultiModelCompareResponse
from services.market_data_service import market_data_service, AssetNotFoundError, InsufficientDataError
from services.model_service import model_service, ModelNotReadyError

logger = logging.getLogger("quant_risk.api.forecast")

router = APIRouter(tags=["Forecast"])


@router.get("/api/forecast/capabilities", response_model=CapabilitiesResponse)
def get_capabilities() -> CapabilitiesResponse:
    """
    Return model architecture capabilities and verified supported assets.
    """
    models = model_service.get_capabilities()
    assets = market_data_service.get_supported_assets()
    coverage = market_data_service.get_data_coverage()

    return CapabilitiesResponse(
        models=models,
        supportedAssets=assets,
        defaultAsset="SPY",
        maxHorizonDays=90,
        environment="live" if coverage.source != "unavailable" else "mock",
        dataCoverage=coverage,
    )


@router.post("/api/forecast", response_model=ForecastResponse)
def run_forecast(req: ForecastRequest) -> ForecastResponse:
    """
    Execute forward-looking point forecast and prediction intervals.
    Connects to designated production inference path.
    """
    try:
        result = model_service.run_forecast(req, allow_test_double=True)
        return ForecastResponse(
            success=True,
            data=result,
            message="Forecast completed successfully.",
        )
    except AssetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except (InsufficientDataError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"Unexpected error during forecast execution: {exc}", exc_info=True)
        return ForecastResponse(
            success=False,
            error=f"Internal forecast execution error: {str(exc)}",
        )


@router.post("/api/forecast/compare", response_model=MultiModelCompareResponse)
def compare_models(req: MultiModelCompareRequest) -> MultiModelCompareResponse:
    """
    Compare multiple forecasting methods and baselines across the same historical window.
    """
    try:
        result = model_service.compare_models(req)
        return MultiModelCompareResponse(
            success=True,
            data=result,
        )
    except AssetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except (InsufficientDataError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"Unexpected error during model comparison: {exc}", exc_info=True)
        return MultiModelCompareResponse(
            success=False,
            error=f"Multi-model comparison failed: {str(exc)}",
        )
