"""One error body (:class:`~orss.services.errors_info.ServiceErrorInfo`) for every failure."""

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from orss.errors import OrssError
from orss.services._common import escape_text
from orss.services.errors_info import FieldError, ServiceErrorInfo, error_info

__all__ = ["ApiError", "error_response", "install_error_handlers"]

_log = logging.getLogger("orss.api")

_NOT_FOUND = (
    "project_not_found",
    "document_not_found",
    "revision_not_found",
    "unknown_job",
    "product_not_found",
)
_CONFLICT = (
    "revision_conflict",
    "project_exists",
    "project_not_empty",
    "project_busy",
    "job_not_finished",
    "idempotency_conflict",
    "patch_test_failed",
    "store_changed",
)
_INVALID = (
    "invalid_project",
    "invalid_document_name",
    "invalid_patch",
    "patch",
    "patch_path",
    "spec_error",
    "spec_load",
    "spec_validation",
    "unknown_operation",
    "invalid_parameters",
    "invalid_request",
    "invalid_product",
    "limit_exceeded",
    "unsafe_path",
    "unsafe_job_output",
)
STATUS_BY_CODE: dict[str, int] = {
    **dict.fromkeys(_NOT_FOUND, 404),
    **dict.fromkeys(_CONFLICT, 409),
    **dict.fromkeys(_INVALID, 422),
    "job_storage_error": 503,
}
"""HTTP status of each error code; a code that is not listed is our fault (500)."""


class ApiError(Exception):
    """A failure of the adapter itself (an unknown route parameter, a refused request)."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.info = ServiceErrorInfo(code=code, message=message, error_type="ApiError")


def error_response(status: int, info: ServiceErrorInfo) -> JSONResponse:
    return JSONResponse(info.model_dump(mode="json"), status_code=status)


def _scrub(value: Any, roots: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        for root in roots:
            value = value.replace(root, "<workspace>")
        return value
    if isinstance(value, list):
        return [_scrub(v, roots) for v in value]
    if isinstance(value, dict):
        return {k: _scrub(v, roots) for k, v in value.items()}
    return value


def install_error_handlers(app: FastAPI, workspace_root: Path) -> None:
    # Longest first, so the resolved form is not left half replaced.
    roots = tuple(
        sorted({str(workspace_root), os.path.realpath(workspace_root)}, key=len, reverse=True)
    )

    async def orss_error(_: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, OrssError)  # noqa: S101 - registered for OrssError only
        info = error_info(exc)
        status = STATUS_BY_CODE.get(info.code, 500)
        if status >= 500:
            _log.error("%s: %s", info.code, exc, exc_info=exc)
            info = ServiceErrorInfo(
                code=info.code,
                message="The server could not complete the request; see the server log.",
                error_type=info.error_type,
            )
        else:
            info = ServiceErrorInfo.model_validate(_scrub(info.model_dump(mode="json"), roots))
        return error_response(status, info)

    async def api_error(_: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, ApiError)  # noqa: S101
        return error_response(exc.status, exc.info)

    async def invalid_request(_: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)  # noqa: S101
        # Only the location and the message: the offending input may not be JSON (NaN).
        fields = tuple(
            FieldError(
                path=escape_text(".".join(str(p) for p in e["loc"]), 500),
                message=escape_text(e["msg"], 500),
            )
            for e in exc.errors()[:100]
        )
        message = "; ".join(f"{f.path}: {f.message}" for f in fields[:5])
        return error_response(
            422,
            ServiceErrorInfo(
                code="invalid_request",
                message=escape_text(message, 2000),
                error_type="RequestValidationError",
                field_errors=fields,
            ),
        )

    async def http_error(_: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, HTTPException)  # noqa: S101
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "bad_request")
        response = error_response(
            exc.status_code,
            ServiceErrorInfo(code=code, message=str(exc.detail), error_type="HTTPException"),
        )
        response.headers.update(exc.headers or {})
        return response

    async def internal_error(_: Request, exc: Exception) -> JSONResponse:
        # Starlette raises the exception again after this, so the server logs the traceback.
        return error_response(
            500,
            ServiceErrorInfo(
                code="internal_error",
                message="Internal server error; see the server log.",
                error_type="InternalError",
            ),
        )

    app.add_exception_handler(OrssError, orss_error)
    app.add_exception_handler(ApiError, api_error)
    app.add_exception_handler(RequestValidationError, invalid_request)
    app.add_exception_handler(HTTPException, http_error)
    app.add_exception_handler(Exception, internal_error)
