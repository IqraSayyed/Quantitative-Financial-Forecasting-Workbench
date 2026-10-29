from api.health import router as health_router
from api.forecast import router as forecast_router
from api.analysis import router as analysis_router
from api.assistant import router as assistant_router

__all__ = [
    "health_router",
    "forecast_router",
    "analysis_router",
    "assistant_router",
]
