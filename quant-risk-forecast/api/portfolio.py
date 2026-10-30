"""
Portfolio CRUD, valuation, portfolio-level risk and report routes.

Routes translate HTTP requests into service calls and domain failures into the
shared error envelope. No valuation or risk math lives here.
"""

import logging

from fastapi import APIRouter, Query
from sqlalchemy.exc import SQLAlchemyError

from api.errors import (
    ApiError,
    asset_not_found,
    insufficient_data,
    invalid_request,
    service_unavailable,
)
from schemas.portfolio import (
    DeletePortfolioResponse,
    PortfolioAnalyticsResponse,
    PortfolioCreateRequest,
    PortfolioListResponse,
    PortfolioResponse,
    PortfolioRiskResponse,
    PortfolioUpdateRequest,
)
from schemas.reports import ReportResponse
from services.market_data_service import AssetNotFoundError, InsufficientDataError
from services.portfolio_service import (
    MarketDataUnavailable,
    PortfolioConflictError,
    PortfolioNotFoundError,
    PortfolioValidationError,
    portfolio_service,
)
from services.report_service import report_service

logger = logging.getLogger("quant_risk.api.portfolio")

router = APIRouter(tags=["Portfolio"])

_DOMAIN_ERRORS = (
    PortfolioNotFoundError,
    PortfolioConflictError,
    PortfolioValidationError,
    AssetNotFoundError,
    InsufficientDataError,
    MarketDataUnavailable,
)


def _translate(exc: Exception) -> ApiError:
    """Map a service exception to the shared error envelope."""
    if isinstance(exc, PortfolioNotFoundError):
        return ApiError(404, "portfolio_not_found", str(exc))
    if isinstance(exc, PortfolioConflictError):
        return ApiError(409, "portfolio_conflict", str(exc))
    if isinstance(exc, AssetNotFoundError):
        return ApiError(404, "asset_not_found", str(exc))
    if isinstance(exc, InsufficientDataError):
        return insufficient_data(str(exc))
    if isinstance(exc, MarketDataUnavailable):
        return service_unavailable(str(exc), {"service": "market_data"})
    if isinstance(exc, PortfolioValidationError):
        return invalid_request(str(exc))
    if isinstance(exc, SQLAlchemyError):
        # Storage outages are named as such (HTTP 503) so the UI can say which
        # service is down instead of reporting an opaque internal error.
        logger.warning("Portfolio storage failure: %s", exc)
        return service_unavailable(
            "Portfolio storage is unavailable, so saved portfolios cannot be read "
            f"or written. ({type(exc).__name__}: {str(exc).splitlines()[0]})",
            {"service": "portfolio_storage"},
        )
    logger.error("Unexpected portfolio failure: %s", exc, exc_info=True)
    return ApiError(
        500, "internal_error", "Portfolio operation failed unexpectedly. See backend logs."
    )


@router.get("/api/portfolios", response_model=PortfolioListResponse)
def list_portfolios() -> PortfolioListResponse:
    """Every saved portfolio, with the predefined paper portfolio seeded first."""
    try:
        portfolio_service.seed_default_portfolio()
        return portfolio_service.list_portfolios()
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc


@router.post("/api/portfolios", response_model=PortfolioResponse, status_code=201)
def create_portfolio(req: PortfolioCreateRequest) -> PortfolioResponse:
    try:
        return PortfolioResponse(data=portfolio_service.create_portfolio(req))
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc


@router.get("/api/portfolios/{portfolio_id}", response_model=PortfolioResponse)
def get_portfolio(portfolio_id: int) -> PortfolioResponse:
    try:
        return PortfolioResponse(data=portfolio_service.get_summary(portfolio_id))
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc


@router.patch("/api/portfolios/{portfolio_id}", response_model=PortfolioResponse)
def update_portfolio(portfolio_id: int, req: PortfolioUpdateRequest) -> PortfolioResponse:
    try:
        return PortfolioResponse(data=portfolio_service.update_portfolio(portfolio_id, req))
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc


@router.delete("/api/portfolios/{portfolio_id}", response_model=DeletePortfolioResponse)
def delete_portfolio(portfolio_id: int) -> DeletePortfolioResponse:
    try:
        return DeletePortfolioResponse(deletedId=portfolio_service.delete_portfolio(portfolio_id))
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc


@router.get(
    "/api/portfolios/{portfolio_id}/analytics",
    response_model=PortfolioAnalyticsResponse,
)
def get_portfolio_analytics(portfolio_id: int) -> PortfolioAnalyticsResponse:
    """Valuation, holdings, weights and performance from observed market prices."""
    try:
        return PortfolioAnalyticsResponse(data=portfolio_service.analyze(portfolio_id))
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc


@router.get("/api/portfolios/{portfolio_id}/risk", response_model=PortfolioRiskResponse)
def get_portfolio_risk(portfolio_id: int) -> PortfolioRiskResponse:
    """Portfolio VaR/ES/volatility/GARCH/backtest computed by the Risk Engine."""
    try:
        return PortfolioRiskResponse(data=portfolio_service.analyze_risk(portfolio_id))
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc


@router.get("/api/reports/{portfolio_id}", response_model=ReportResponse)
def get_report(
    portfolio_id: int,
    horizonDays: int = Query(30, ge=1, le=90, description="Forecast horizon in trading days"),
) -> ReportResponse:
    """Composed report built from the same services the workspaces use."""
    try:
        document = report_service.build(portfolio_id, horizon_days=horizonDays)
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _translate(exc) from exc
    return ReportResponse(success=True, data=document)
