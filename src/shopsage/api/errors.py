"""
One error shape for every failure, so a client parses exactly one thing:

    {"error": {"code": "VALIDATION_FAILED", "message": "...", "requestId": "...", "details": {...}}}

`code` is stable and safe to branch on. Client errors (4xx) show their real message
because it tells the caller what to fix. Server errors (5xx) show a generic message:
internal messages often contain hostnames, ports or query fragments. The real
message goes to the log, findable by `requestId`.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from shopsage.logging_setup import get_logger, request_id_var

logger = get_logger(__name__)

GENERIC_MESSAGE = "An unexpected error occurred. Please try again."


class AppError(Exception):
    status = 500
    code = "INTERNAL_ERROR"

    def __init__(
        self, message: str, *, details: dict | None = None, headers: dict | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        self.headers = headers or {}

    @property
    def exposed(self) -> bool:
        return self.status < 500


class ValidationFailed(AppError):
    status, code = 400, "VALIDATION_FAILED"


class PayloadTooLarge(AppError):
    status, code = 413, "VALIDATION_FAILED"


class Unauthorized(AppError):
    status, code = 401, "UNAUTHORIZED"


class NotFound(AppError):
    status, code = 404, "NOT_FOUND"


class RateLimited(AppError):
    status, code = 429, "RATE_LIMITED"


class ServiceUnavailable(AppError):
    status, code = 503, "SERVICE_UNAVAILABLE"


class UpstreamFailure(AppError):
    status, code = 502, "UPSTREAM_FAILURE"


def envelope(error: AppError) -> dict:
    body = {
        "code": error.code,
        "message": error.message if error.exposed else GENERIC_MESSAGE,
        "requestId": request_id_var.get(),
    }
    if error.exposed and error.details:
        body["details"] = error.details
    return {"error": body}


def to_app_error(error: Exception) -> AppError:
    """Classify any exception. Anything unrecognised fails closed as a masked 500."""
    if isinstance(error, AppError):
        return error
    name = type(error).__name__
    # The OpenAI SDK's errors (used by LangChain) for a failing/slow gateway.
    if name in {
        "APIConnectionError",
        "APIStatusError",
        "RateLimitError",
        "AuthenticationError",
        "InternalServerError",
        "BadRequestError",
        "PermissionDeniedError",
        "NotFoundError",
    }:
        return UpstreamFailure(f"The language model gateway failed: {error}")
    if name in {"APITimeoutError", "TimeoutError", "ReadTimeout"}:
        timeout = UpstreamFailure(f"An upstream call timed out: {error}")
        timeout.status, timeout.code = 504, "TIMEOUT"
        return timeout
    return AppError(f"{name}: {error}")


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, error: AppError) -> JSONResponse:
        return _respond(error)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0] if error.errors() else {}
        field = ".".join(str(part) for part in first.get("loc", []) if part != "body")
        message = (
            f"{field}: {first.get('msg', 'invalid request')}"
            if field
            else first.get("msg", "invalid request")
        )
        return _respond(ValidationFailed(message, details={"field": field} if field else None))

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, error: StarletteHTTPException) -> JSONResponse:
        if error.status_code == 404:
            return _respond(NotFound("No such route"))
        app_error = AppError(str(error.detail))
        app_error.status, app_error.code = (
            error.status_code,
            "INTERNAL_ERROR" if error.status_code >= 500 else "VALIDATION_FAILED",
        )
        return _respond(app_error)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, error: Exception) -> JSONResponse:
        return _respond(to_app_error(error), original=error)


def _respond(error: AppError, original: Exception | None = None) -> JSONResponse:
    if error.status >= 500:
        logger.error(
            "request failed", exc_info=original or error, extra={"fields": {"code": error.code}}
        )
    return JSONResponse(envelope(error), status_code=error.status, headers=error.headers)
