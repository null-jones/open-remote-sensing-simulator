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
    from orss.services._common import Problem
    from orss.services.errors_info import FieldError, ServiceErrorInfo, error_info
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
        Change,
        DeleteResult,
        DiffResult,
        DocumentContent,
        DocumentList,
        DocumentSummary,
        FileEdit,
        FileEditContent,
        HistoryResult,
        IssueInfo,
        PatchResult,
        PinnedReference,
        ProjectDescription,
        ProjectFootprint,
        ProjectList,
        ProjectManifest,
        ProjectSummary,
        RevisionInfo,
        RunSnapshot,
        SaveResult,
        VerifyResult,
        Workspace,
        apply_json_patch,
        apply_merge_patch,
        candidate_run,
        check_document_name,
        check_slug,
        create_project,
        delete_document,
        describe_project,
        diff_documents,
        discard_document_edit,
        distinct_name,
        document_history,
        file_edit_content,
        file_edits,
        get_document,
        list_documents,
        list_projects,
        open_project,
        patch_document,
        resolve_in_project,
        restore_revision,
        revision_number,
        runs_using,
        save_document,
        snapshot_run,
        take_in_edits,
        verify_project,
    )

_PROJECT_NAMES = (
    "Change",
    "DeleteResult",
    "DiffResult",
    "DocumentContent",
    "DocumentList",
    "DocumentSummary",
    "FileEdit",
    "FileEditContent",
    "HistoryResult",
    "IssueInfo",
    "PatchResult",
    "PinnedReference",
    "Problem",
    "ProjectDescription",
    "ProjectFootprint",
    "ProjectList",
    "ProjectManifest",
    "ProjectSummary",
    "RevisionInfo",
    "RunSnapshot",
    "SaveResult",
    "VerifyResult",
    "Workspace",
    "apply_json_patch",
    "apply_merge_patch",
    "check_document_name",
    "check_slug",
    "create_project",
    "describe_project",
    "diff_documents",
    "discard_document_edit",
    "distinct_name",
    "document_history",
    "file_edit_content",
    "file_edits",
    "get_document",
    "list_documents",
    "list_projects",
    "open_project",
    "patch_document",
    "resolve_in_project",
    "restore_revision",
    "revision_number",
    "delete_document",
    "runs_using",
    "save_document",
    "snapshot_run",
    "candidate_run",
    "take_in_edits",
    "verify_project",
)
_ERROR_NAMES = ("FieldError", "ServiceErrorInfo", "error_info")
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
    "Change",
    "CostEstimate",
    "DeleteResult",
    "DiffResult",
    "DocumentContent",
    "DocumentList",
    "DocumentSummary",
    "FieldError",
    "FileEdit",
    "FileEditContent",
    "HistoryResult",
    "IssueInfo",
    "JobErrorInfo",
    "JobListing",
    "JobOutcome",
    "JobRunner",
    "JobStatus",
    "OperationInfo",
    "OperationSpec",
    "PatchResult",
    "PinnedReference",
    "Problem",
    "ProjectDescription",
    "ProjectFootprint",
    "ProjectList",
    "ProjectManifest",
    "ProjectSummary",
    "RevisionInfo",
    "RunSnapshot",
    "SaveResult",
    "ServiceErrorInfo",
    "VerifyResult",
    "WaitResult",
    "Workspace",
    "apply_json_patch",
    "apply_merge_patch",
    "candidate_run",
    "check_document_name",
    "check_slug",
    "create_project",
    "delete_document",
    "describe_project",
    "diff_documents",
    "discard_document_edit",
    "distinct_name",
    "document_history",
    "error_info",
    "file_edit_content",
    "file_edits",
    "get_document",
    "list_documents",
    "list_projects",
    "open_project",
    "patch_document",
    "register_operation",
    "resolve_in_project",
    "restore_revision",
    "revision_number",
    "runs_using",
    "save_document",
    "snapshot_run",
    "take_in_edits",
    "verify_project",
]


def __getattr__(name: str) -> Any:
    """Export the project and job operations lazily, so importing ``orss.services`` stays cheap
    (the spec models and pydantic load only when an operation that needs them is used)."""
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
