"""Services: the one service layer behind every interface.

Holds the typed operations on projects, scenes, sensors, atmospheres, runs and
results. The CLI, HTTP API, MCP server and Web Studio are thin adapters over
this package; behaviour lives here and nowhere else.

Importing this package imports nothing heavy (the CLI starts through it). The names below are
loaded on first use from :mod:`orss.services.projects` (projects and documents) and
:mod:`orss.services.jobs` (the job runner).
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
        verify_project,
    )

_PROJECT_NAMES = (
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
    "verify_project",
)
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
    "WaitResult",
    "create_project",
    "describe_project",
    "diff_documents",
    "document_history",
    "get_document",
    "list_documents",
    "list_projects",
    "open_project",
    "patch_document",
    "register_operation",
    "restore_revision",
    "save_document",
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
