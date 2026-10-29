"""
Quantitative analysis routes for HMM market regimes and Risk Engine analytics.
"""

import logging
from fastapi import APIRouter, Query, HTTPException, status

from schemas.regimes import RegimeAnalysisResponse
from schemas.risk import RiskAnalysisResponse
from services.market_data_service import market_data_service, AssetNotFoundError, InsufficientDataError
from services.regime_service import regime_service
from services.risk_service import risk_service

logger = logging.getLogger("quant_risk.api.analysis")

router = APIRouter(tags=["Analysis"])


@router.get("/api/analysis/regimes", response_model=RegimeAnalysisResponse)
def get_regime_analysis(asset: str = Query("SPY", description="Asset symbol")) -> RegimeAnalysisResponse:
    """
    Return independent 6-state Gaussian Hidden Markov Model regime state classifications.
    Decoupled from forecasting model adapters.
    """
    clean_symbol = asset.strip().upper()
    if not market_data_service.is_asset_supported(clean_symbol):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{clean_symbol}' not found in supported universe.",
        )

    try:
        data = regime_service.analyze_regime(clean_symbol)
        return RegimeAnalysisResponse(
            success=True,
            data=data,
        )
    except InsufficientDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"Regime analysis failed for {clean_symbol}: {exc}", exc_info=True)
        return RegimeAnalysisResponse(
            success=False,
            error=f"Regime analysis execution error: {str(exc)}",
        )


@router.get("/api/analysis/risk", response_model=RiskAnalysisResponse)
def get_risk_analysis(asset: str = Query("SPY", description="Asset symbol")) -> RiskAnalysisResponse:
    """
    Return historical realized volatility, underwater drawdowns, VaR, and Expected Shortfall
    computed using the verified Module 7 Risk Engine.
    """
    clean_symbol = asset.strip().upper()
    if not market_data_service.is_asset_supported(clean_symbol):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{clean_symbol}' not found in supported universe.",
        )

    try:
        data = risk_service.analyze_risk(clean_symbol)
        return RiskAnalysisResponse(
            success=True,
            data=data,
        )
    except InsufficientDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"Risk analysis failed for {clean_symbol}: {exc}", exc_info=True)
        return RiskAnalysisResponse(
            success=False,
            error=f"Risk analysis execution error: {str(exc)}",
        )
