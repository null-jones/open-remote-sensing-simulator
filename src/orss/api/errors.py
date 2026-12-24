"""One error body (:class:`~orss.services.errors_info.ServiceErrorInfo`) for every failure."""

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from orss import _os
from orss.errors import AssetLibraryError, DataError, OrssError
from orss.services._common import escape_text
from orss.services.errors_info import FieldError, ServiceErrorInfo, error_info

__all__ = ["ApiError", "error_response", "install_error_handlers"]

_log = logging.getLogger("orss.api")

_NOT_FOUND = (
    "project_not_found",
    "document_not_found",
    "revision_not_found",
    "unknown_job",
    "preview_not_available",
    "product_not_found",
    "unknown_schema",
    "unknown_preset",
    "unknown_example",
    "draft_not_found",
    "upload_not_found",
)
_CONFLICT = (
    "revision_conflict",
    "project_exists",
    "project_not_empty",
    "project_busy",
    "dataset_exists",
    "job_not_finished",
    "nothing_made",
    "idempotency_conflict",
    "patch_test_failed",
    "store_changed",
    "document_edited",
    "hand_edit_not_discardable",
    "run_output",
    "run_resources",
    "upload_state",
    "site_changed",
)
_INVALID = (
    "render_error",
    "invalid_project",
    "invalid_document_name",
    "invalid_patch",
    "unknown_dataset_kind",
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
    "invalid_argument",
    "invalid_cursor",
    "mesh_format",
    "run_request",
    "invalid_surface_parameter",
    "invalid_recipe_parameter",
    "asset_library_error",
    "duplicate_model",
    "osm_error",
    "osm_format",
    "osm_limit",
    "osm_incomplete",
    "osm_file",
    "view_too_large",
    # a terrain scene's elevation file, or a place that does not fit it
    "elevation_file",
    "elevation_limit",
    "elevation_hash",
    "terrain",
    "terrain_bank",
    "outside_terrain",
    "frame_past_terrain",
    "terrain_unsupported",
    "invalid_geo_value",
    "outside_projection",
    "osm_scene_too_large",
    "osm_scene_empty",
    "osm_scene_invalid",
    "place_map",
    "upload_refused",
)
_STORED_DATA = (
    # What is on disk is damaged or from a newer ORSS: the message says what, and it is not a
    # fault of the server.
    "corrupt_product",
    "missing_data",
    "missing_chunk",
    "truncated_data",
    "compressed_chunk",
    "unsupported_product",
    "unknown_metadata_key",
    "unsupported_codec",
    "corrupt_revision",
    "unsupported_project_version",
    "corrupt_job_state",
)
STATUS_BY_CODE: dict[str, int] = {
    **dict.fromkeys(_NOT_FOUND, 404),
    "unknown_data": 404,
    "unknown_model": 404,
    "models_missing": 409,
    "data_busy": 409,
    **dict.fromkeys(_CONFLICT, 409),
    **dict.fromkeys((*_INVALID, *_STORED_DATA), 422),
    "job_storage_error": 503,
}
"""HTTP status of each error code a client can do something about."""

INTERNAL_CODES: frozenset[str] = frozenset(
    {
        "orss_error",
        "surface",
        "assembly",
        "assembly_mismatch",
        "invalid_transfer",
        "unphysical_environment",
        "schema_export_error",
        "product_error",
        "missing_provenance",
        "target_exists",
        "unreplaceable_target",
        "working_directory_target",
        "product_write",
        "product_read",
        "product_access",
        "product_closed",
        "source_overwrite",
        "project_error",
        "project_io",
        "unsupported_file_system",
        "studio_unavailable",
        "data_error",
        "data_download",
        "data_verification",
        "data_space",
        "disk_full",
        "data_cancelled",
        "model_archive_refused",
        "job_error",
        "invalid_operation_registration",
        "invalid_progress",
        "cancelled",
        "spectral_error",
        "invalid_grid",
        "grid_mismatch",
        "spectrum_shape",
        "invalid_spectrum",
        "quantity_mismatch",
        "invalid_response",
        "response_outside_grid",
        "response_truncated",
        "response_undersampled",
        "output_too_large",
        "invalid_physical_input",
        "instrument_error",
        "band_coverage",
        "missing_aperture",
        "invalid_instrument_parameter",
        "instrument_shape",
        "invalid_signal",
        "instrument_output_too_large",
        "material_error",
        "starter_pack_data",
        "collection_format",
        "unsupported_format_version",
        "duplicate_collection",
        "unusable_axis",
        "invalid_selection",
        "material_pack_format",
        "pack_exists",
        "pack_not_found",
        "pack_integrity",
        "invalid_build_request",
        "pack_write",
        "pack_version",
        "pack_limit",
        "pack_licence",
        "unknown_material_class",
        "unknown_spectrum",
        "invalid_run_request",
        "sampling",
        "mixed_scale",
        "atmosphere_error",
        "gas_error",
        "invalid_gas_argument",
        "invalid_gas_profile",
        "invalid_gas_table",
        "outside_gas_table",
        "gas_fit_failed",
        "gas_build_failed",
        "solar_position_error",
        "invalid_time",
        "naive_datetime",
        "non_utc_timezone",
        "year_out_of_range",
        "invalid_latitude",
        "invalid_longitude",
        "non_finite_input",
        "invalid_height",
        "invalid_delta_t",
        "input_shape",
        "invalid_vector",
        "invalid_atmosphere_state",
        "invalid_geometry",
        "table_shape",
        "table_value",
        "unsupported_array_type",
        "table_consistency",
        "pickle_refused",
        "cache_error",
        "cache_directory",
        "cache_reentry",
        "cache_key",
        "cache_store",
        "cache_entry_path",
        "unsupported_sky_basis",
        "sky_basis_registry",
        "invalid_sky_basis_spec",
        "backend_result_mismatch",
        "invalid_solar_spectrum",
        "invalid_analytic_argument",
        "outside_analytic_validity",
        "solar_spectrum_file",
        "solar_spectrum_file_not_found",
        "geo_error",
    }
)
"""Codes that answer 500: no request to this API can cause them except through a fault of ours.
Every ORSS code is in exactly one of this set and :data:`STATUS_BY_CODE` (a test checks it)."""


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
            value = _os.replace_path(value, root, "<workspace>")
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
        if isinstance(exc, AssetLibraryError | DataError):  # they name folders
            # imported here: the recipes need numpy, which opening the server does not
            from orss.services.recipes import path_free

            exc = path_free(exc)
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
