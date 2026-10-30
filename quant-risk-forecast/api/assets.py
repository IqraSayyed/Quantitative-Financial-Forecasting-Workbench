"""
Authoritative supported-asset routes.

The universe is discovered from validated observations (local Parquet store or
PostgreSQL). No symbol is advertised unless it can actually be loaded.
"""

from fastapi import APIRouter

from api.errors import service_unavailable
from schemas.capabilities import AssetsResponse
from services.market_data_service import market_data_service

router = APIRouter(tags=["Assets"])


@router.get("/api/assets", response_model=AssetsResponse)
def list_assets() -> AssetsResponse:
    """Return every asset that can genuinely be loaded and analysed."""
    assets = market_data_service.get_supported_assets()
    if not assets:
        raise service_unavailable(
            "No validated market data is available, so no assets can be listed.",
            {"hint": "Configure DATABASE_URL or provide data/market_data.parquet."},
        )

    return AssetsResponse(
        assets=assets,
        defaultAsset=market_data_service.get_default_asset(),
        count=len(assets),
        dataCoverage=market_data_service.get_data_coverage(),
    )
