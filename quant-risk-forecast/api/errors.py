"""API error types and exception handlers.

Routes raise :class:`ApiError` with a stable machine code; the handlers convert
it (and FastAPI's validation/HTTP exceptions) into the single envelope defined
in :mod:`schemas.errors`. Unexpected exceptions are logged with their traceback
and reported to clients only as a generic internal error.
"""

import logging
from typing import Any, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("quant_risk.api.errors")


class ApiError(Exception):
    """Domain error carrying an HTTP status and a stable machine code."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def asset_not_found(symbol: str) -> ApiError:
    return ApiError(
        status.HTTP_404_NOT_FOUND,
        "asset_not_found",
        f"Asset '{symbol}' is not in the supported asset universe.",
        {"asset": symbol},
    )


def insufficient_data(message: str) -> ApiError:
    return ApiError(status.HTTP_400_BAD_REQUEST, "insufficient_data", message)


def invalid_request(message: str, details: Optional[Any] = None) -> ApiError:
    return ApiError(status.HTTP_400_BAD_REQUEST, "invalid_request", message, details)


def model_not_available(message: str, details: Optional[Any] = None) -> ApiError:
    return ApiError(
        status.HTTP_503_SERVICE_UNAVAILABLE, "model_not_available", message, details
    )


def service_unavailable(message: str, details: Optional[Any] = None) -> ApiError:
    return ApiError(
        status.HTTP_503_SERVICE_UNAVAILABLE, "service_unavailable", message, details
    )


def _sanitize_validation_errors(errors: list) -> list:
    """Keep location/type/message and drop raw input values (may be sensitive)."""
    sanitized = []
    for err in errors:
        sanitized.append(
            {
                "loc": list(err.get("loc", [])),
                "type": err.get("type"),
                "msg": err.get("msg"),
            }
        )
    return sanitized


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        # 5xx internal faults are errors; 5xx unavailability is an expected,
        # client-visible state and is logged as a warning.
        log = logger.error if exc.code == "internal_error" else logger.warning
        log("%s %s -> %s (%s)", request.method, request.url.path, exc.status_code, exc.code)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = _sanitize_validation_errors(exc.errors())
        logger.warning("%s %s -> 422 validation error: %s", request.method, request.url.path, details)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": "Request parameters failed validation.",
                    "details": details,
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = "invalid_request" if exc.status_code < 500 else "internal_error"
        message = str(exc.detail) if exc.detail else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": message, "details": None}},
        )

    @app.exception_handler(Exception)
    async def _unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled exception on %s %s: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An internal server error occurred while processing the request.",
                    "details": None,
                }
            },
        )
