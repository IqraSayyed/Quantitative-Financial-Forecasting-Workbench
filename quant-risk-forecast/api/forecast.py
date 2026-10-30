"""
Forecast execution and model comparison routes.

Routes validate input, call the model service, and translate domain failures
into the shared error envelope. No forecasting math lives here.
"""

import logging

from fastapi import APIRouter

from api.errors import (
    ApiError,
    asset_not_found,
    insufficient_data,
    model_not_available,
    service_unavailable,
)
from schemas.capabilities import CapabilitiesResponse
from schemas.compare import MultiModelCompareRequest, MultiModelCompareResponse
from schemas.forecast import MAX_HORIZON_DAYS, ForecastRequest, ForecastResponse
from services.market_data_service import (
    AssetNotFoundError,
    InsufficientDataError,
    market_data_service,
)
from services.model_service import ModelNotReadyError, model_service

logger = logging.getLogger("quant_risk.api.forecast")

router = APIRouter(tags=["Forecast"])


@router.get("/api/forecast/capabilities", response_model=CapabilitiesResponse)
def get_capabilities() -> CapabilitiesResponse:
    """Model methods and the verified supported asset universe."""
    assets = market_data_service.get_supported_assets()
    coverage = market_data_service.get_data_coverage()
    default_asset = market_data_service.get_default_asset()

    if coverage.source == "unavailable" or not assets:
        raise service_unavailable(
            "Forecast capabilities are unavailable because no validated market data "
            "source is configured."
        )

    return CapabilitiesResponse(
        models=model_service.get_capabilities(),
        supportedAssets=assets,
        defaultAsset=default_asset or assets[0].symbol,
        maxHorizonDays=MAX_HORIZON_DAYS,
        environment="live",
        dataCoverage=coverage,
    )


@router.post("/api/forecast", response_model=ForecastResponse)
def run_forecast(req: ForecastRequest) -> ForecastResponse:
    """Execute a forward forecast using a registered model method."""
    try:
        result = model_service.run_forecast(req)
    except AssetNotFoundError as exc:
        raise asset_not_found(req.asset.strip().upper()) from exc
    except InsufficientDataError as exc:
        raise insufficient_data(str(exc)) from exc
    except ModelNotReadyError as exc:
        raise model_not_available(str(exc), {"modelId": req.modelId}) from exc
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001 - never leak internals to the client
        logger.error("Unexpected forecast error for %s: %s", req.asset, exc, exc_info=True)
        raise ApiError(
            500,
            "internal_error",
            "Forecast execution failed unexpectedly. See backend logs.",
        ) from exc

    return ForecastResponse(
        success=True,
        data=result,
        message="Forecast completed successfully.",
    )


@router.post("/api/forecast/compare", response_model=MultiModelCompareResponse)
def compare_models(req: MultiModelCompareRequest) -> MultiModelCompareResponse:
    """Compare forecasting methods over one shared window and evaluation origin."""
    try:
        result = model_service.compare_models(req)
    except AssetNotFoundError as exc:
        raise asset_not_found(req.asset.strip().upper()) from exc
    except InsufficientDataError as exc:
        raise insufficient_data(str(exc)) from exc
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected comparison error for %s: %s", req.asset, exc, exc_info=True)
        raise ApiError(
            500,
            "internal_error",
            "Model comparison failed unexpectedly. See backend logs.",
        ) from exc

    return MultiModelCompareResponse(success=True, data=result)
