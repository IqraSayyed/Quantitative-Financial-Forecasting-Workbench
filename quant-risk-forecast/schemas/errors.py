"""Consistent API error contract.

Every non-2xx response from this service uses the same envelope:

    {"error": {"code": "<machine_code>", "message": "<safe text>", "details": ...}}

`message` is safe to display in the frontend; it never contains credentials,
secrets, stack traces or local filesystem paths. Diagnostic detail stays in the
backend logs.
"""

from typing import Any, Optional

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[Any] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


# Stable machine-readable codes used by the frontend and tests.
ERROR_CODES = {
    "invalid_request": "Request parameters failed validation.",
    "asset_not_found": "Requested asset is not in the supported universe.",
    "insufficient_data": "Not enough historical observations for the request.",
    "model_not_available": "Requested forecasting model is not available.",
    "service_unavailable": "Required analytical service is unavailable.",
    "internal_error": "An unexpected internal error occurred.",
}
