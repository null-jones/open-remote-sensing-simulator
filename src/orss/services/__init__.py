"""Services: the one service layer behind every interface.

Holds the typed operations on projects, scenes, sensors, atmospheres, runs and
results. The CLI, HTTP API, MCP server and Web Studio are thin adapters over
this package; behaviour lives here and nowhere else.

Importing this package imports nothing heavy (the CLI starts through it). The names below are
loaded on first use from :mod:`orss.services.projects` (projects, documents and the
workspace), :mod:`orss.services.jobs` (the job runner) and :mod:`orss.services.errors_info`
(turning any :class:`orss.errors.OrssError` into a serialisable model).
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from orss.services.errors_info import ServiceErrorInfo, error_info
    from orss.services.jobs import (
        CostEstimate,
        JobErrorInfo,
        JobListing,
        JobOutcome,
        JobRunner,
        JobStatus,
        OperationInfo,
        OperationSpec,
        WaitResult,
        register_operation,
    )
    from orss.services.projects import (
        Workspace,
        create_project,
        describe_project,
        diff_documents,
        document_history,
        get_document,
        list_documents,
        list_projects,
        open_project,
        patch_document,
        restore_revision,
        save_document,
        snapshot_run,
        verify_project,
    )

_PROJECT_NAMES = (
    "Workspace",
    "create_project",
    "describe_project",
    "diff_documents",
    "document_history",
    "get_document",
    "list_documents",
    "list_projects",
    "open_project",
    "patch_document",
    "restore_revision",
    "save_document",
    "snapshot_run",
    "verify_project",
)
_ERROR_NAMES = ("ServiceErrorInfo", "error_info")
_JOB_NAMES = (
    "CostEstimate",
    "JobErrorInfo",
    "JobListing",
    "JobOutcome",
    "JobRunner",
    "JobStatus",
    "OperationInfo",
    "OperationSpec",
    "WaitResult",
    "register_operation",
)
# Where each exported name lives; resolved on first access (PEP 562).
_MODULE_OF: dict[str, str] = {
    **dict.fromkeys(_PROJECT_NAMES, "orss.services.projects"),
    **dict.fromkeys(_JOB_NAMES, "orss.services.jobs"),
    **dict.fromkeys(_ERROR_NAMES, "orss.services.errors_info"),
}

__all__ = [
    "CostEstimate",
    "JobErrorInfo",
    "JobListing",
    "JobOutcome",
    "JobRunner",
    "JobStatus",
    "OperationInfo",
    "OperationSpec",
    "ServiceErrorInfo",
    "WaitResult",
    "Workspace",
    "create_project",
    "describe_project",
    "diff_documents",
    "document_history",
    "error_info",
    "get_document",
    "list_documents",
    "list_projects",
    "open_project",
    "patch_document",
    "register_operation",
    "restore_revision",
    "save_document",
    "snapshot_run",
    "verify_project",
]


def __getattr__(name: str) -> Any:
    """Export the project and job operations lazily, so importing ``orss.services`` stays cheap
    (the spec models and pydantic load only when an operation that needs them is used)."""
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
