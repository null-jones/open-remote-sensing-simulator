"""The project store: projects that hold validated documents with immutable revisions.

A project is a directory (see ``docs/guides/projects.md``): ``project.yaml`` plus ``documents/``,
``revisions/``, ``outputs/`` and ``cache/``. Scene, sensor, atmosphere and run documents are
saved as canonical YAML after validation; every save appends an immutable, hash-addressed
revision, and concurrent saves never lose one (a stale base is refused with a conflict).

Entry points: :func:`create_project`, :func:`open_project`, :func:`list_projects`,
:func:`describe_project`; :func:`save_document`, :func:`get_document`, :func:`list_documents`,
:func:`document_history`, :func:`diff_documents`, :func:`restore_revision`,
:func:`patch_document`, :func:`verify_project`, :func:`snapshot_run`; and
:func:`resolve_in_project` for jobs that write under ``outputs/`` or ``cache/``.

An HTTP API or MCP server must not take directory paths from clients: it configures a
:class:`Workspace` and addresses projects by slug (``Workspace.path(slug)`` gives the ``root``
to pass to the functions above).

Importing this package imports nothing heavy: the names load on first use (PEP 562). A job
worker needs only :func:`resolve_in_project`, and ``from orss.services.projects import
resolve_in_project`` loads just the path checks and the manifest reader (pydantic and YAML, no
numpy, zarr or scene and sensor spec models); the document functions load those models when
first used.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from orss.services._common import Problem
    from orss.services.projects._paths import (
        check_document_name,
        resolve_in_project,
    )
    from orss.services.projects.documents import (
        candidate_run,
        delete_document,
        diff_documents,
        document_history,
        get_document,
        list_documents,
        patch_document,
        restore_revision,
        revision_number,
        save_document,
        snapshot_run,
        verify_project,
    )
    from orss.services.projects.edits import (
        FileEditContent,
        discard_document_edit,
        file_edit_content,
        file_edits,
        runs_using,
        take_in_edits,
    )
    from orss.services.projects.lifecycle import (
        create_project,
        describe_project,
        distinct_name,
        list_projects,
        open_project,
    )
    from orss.services.projects.models import (
        Change,
        DeleteResult,
        DiffResult,
        DocumentContent,
        DocumentList,
        DocumentSummary,
        FileEdit,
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
    )
    from orss.services.projects.patching import (
        apply_json_patch,
        apply_merge_patch,
    )
    from orss.services.projects.workspace import (
        Workspace,
        check_slug,
    )

_MODULE_OF: dict[str, str] = {
    "Change": "orss.services.projects.models",
    "DeleteResult": "orss.services.projects.models",
    "DiffResult": "orss.services.projects.models",
    "DocumentContent": "orss.services.projects.models",
    "DocumentList": "orss.services.projects.models",
    "DocumentSummary": "orss.services.projects.models",
    "FileEdit": "orss.services.projects.models",
    "HistoryResult": "orss.services.projects.models",
    "IssueInfo": "orss.services.projects.models",
    "PatchResult": "orss.services.projects.models",
    "Problem": "orss.services._common",
    "PinnedReference": "orss.services.projects.models",
    "ProjectDescription": "orss.services.projects.models",
    "ProjectFootprint": "orss.services.projects.models",
    "ProjectList": "orss.services.projects.models",
    "ProjectManifest": "orss.services.projects.models",
    "ProjectSummary": "orss.services.projects.models",
    "RevisionInfo": "orss.services.projects.models",
    "RunSnapshot": "orss.services.projects.models",
    "SaveResult": "orss.services.projects.models",
    "VerifyResult": "orss.services.projects.models",
    "Workspace": "orss.services.projects.workspace",
    "apply_json_patch": "orss.services.projects.patching",
    "apply_merge_patch": "orss.services.projects.patching",
    "check_document_name": "orss.services.projects._paths",
    "check_slug": "orss.services.projects.workspace",
    "create_project": "orss.services.projects.lifecycle",
    "delete_document": "orss.services.projects.documents",
    "describe_project": "orss.services.projects.lifecycle",
    "distinct_name": "orss.services.projects.lifecycle",
    "diff_documents": "orss.services.projects.documents",
    "FileEditContent": "orss.services.projects.edits",
    "discard_document_edit": "orss.services.projects.edits",
    "file_edit_content": "orss.services.projects.edits",
    "file_edits": "orss.services.projects.edits",
    "runs_using": "orss.services.projects.edits",
    "take_in_edits": "orss.services.projects.edits",
    "document_history": "orss.services.projects.documents",
    "get_document": "orss.services.projects.documents",
    "list_documents": "orss.services.projects.documents",
    "list_projects": "orss.services.projects.lifecycle",
    "open_project": "orss.services.projects.lifecycle",
    "patch_document": "orss.services.projects.documents",
    "resolve_in_project": "orss.services.projects._paths",
    "restore_revision": "orss.services.projects.documents",
    "revision_number": "orss.services.projects.documents",
    "save_document": "orss.services.projects.documents",
    "snapshot_run": "orss.services.projects.documents",
    "candidate_run": "orss.services.projects.documents",
    "verify_project": "orss.services.projects.documents",
}

__all__ = [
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
    "runs_using",
    "save_document",
    "snapshot_run",
    "take_in_edits",
    "verify_project",
]


def __getattr__(name: str) -> Any:
    """Load an exported name from its module on first access (PEP 562)."""
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
