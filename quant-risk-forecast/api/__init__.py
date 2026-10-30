from api.analysis import router as analysis_router
from api.assets import router as assets_router
from api.assistant import router as assistant_router
from api.forecast import router as forecast_router
from api.health import router as health_router

__all__ = [
    "analysis_router",
    "assets_router",
    "assistant_router",
    "forecast_router",
    "health_router",
]
