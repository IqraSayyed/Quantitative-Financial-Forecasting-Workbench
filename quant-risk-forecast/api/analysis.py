"""
Quantitative analysis routes for HMM market regimes and Risk Engine analytics.

Both are independent descriptive services; neither routes or parameterises the
forecasting model.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Query

from api.errors import ApiError, asset_not_found, insufficient_data, service_unavailable
from schemas.regimes import RegimeAnalysisResponse
from schemas.risk import RiskAnalysisResponse
from services.market_data_service import (
    AssetNotFoundError,
    InsufficientDataError,
    market_data_service,
)
from services.regime_service import (
    RegimeServiceUnavailable,
    regime_service,
)
from services.risk_service import risk_service

logger = logging.getLogger("quant_risk.api.analysis")

router = APIRouter(tags=["Analysis"])


def _resolve_asset(asset: Optional[str]) -> str:
    """Resolve an optional asset to a genuinely supported symbol."""
    if asset and asset.strip():
        symbol = asset.strip().upper()
        if not market_data_service.is_asset_supported(symbol):
            raise asset_not_found(symbol)
        return symbol

    default_asset = market_data_service.get_default_asset()
    if not default_asset:
        raise service_unavailable(
            "No validated market data is available, so no default asset can be resolved."
        )
    return default_asset


@router.get("/api/analysis/regimes", response_model=RegimeAnalysisResponse)
def get_regime_analysis(
    asset: Optional[str] = Query(default=None, description="Asset symbol"),
) -> RegimeAnalysisResponse:
    """Descriptive HMM regime classification computed with causal filtering."""
    symbol = _resolve_asset(asset)

    try:
        data = regime_service.analyze_regime(symbol)
    except AssetNotFoundError as exc:
        raise asset_not_found(symbol) from exc
    except InsufficientDataError as exc:
        raise insufficient_data(str(exc)) from exc
    except RegimeServiceUnavailable as exc:
        raise service_unavailable(str(exc), {"service": "regimes"}) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Regime analysis failed for %s: %s", symbol, exc, exc_info=True)
        raise ApiError(500, "internal_error", "Regime analysis failed unexpectedly.") from exc

    return RegimeAnalysisResponse(success=True, data=data)


@router.get("/api/analysis/risk", response_model=RiskAnalysisResponse)
def get_risk_analysis(
    asset: Optional[str] = Query(default=None, description="Asset symbol"),
) -> RiskAnalysisResponse:
    """Historical risk analytics computed by the Module 7 Risk Engine."""
    symbol = _resolve_asset(asset)

    try:
        data = risk_service.analyze_risk(symbol)
    except AssetNotFoundError as exc:
        raise asset_not_found(symbol) from exc
    except InsufficientDataError as exc:
        raise insufficient_data(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Risk analysis failed for %s: %s", symbol, exc, exc_info=True)
        raise ApiError(500, "internal_error", "Risk analysis failed unexpectedly.") from exc

    return RiskAnalysisResponse(success=True, data=data)
