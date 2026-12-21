"""The project store: projects that hold validated documents with immutable revisions.

A project is a directory (see ``docs/projects.md``): ``project.yaml`` plus ``documents/``,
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
"""

from orss.services.projects._paths import check_document_name, resolve_in_project
from orss.services.projects.documents import (
    diff_documents,
    document_history,
    get_document,
    list_documents,
    patch_document,
    restore_revision,
    save_document,
    snapshot_run,
    verify_project,
)
from orss.services.projects.lifecycle import (
    create_project,
    describe_project,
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
    HistoryResult,
    IssueInfo,
    PatchResult,
    PinnedReference,
    ProjectDescription,
    ProjectList,
    ProjectManifest,
    ProjectSummary,
    RevisionInfo,
    RunSnapshot,
    SaveResult,
    VerifyResult,
)
from orss.services.projects.patching import apply_json_patch, apply_merge_patch
from orss.services.projects.workspace import Workspace, check_slug

__all__ = [
    "Change",
    "DeleteResult",
    "DiffResult",
    "DocumentContent",
    "DocumentList",
    "DocumentSummary",
    "HistoryResult",
    "IssueInfo",
    "PatchResult",
    "PinnedReference",
    "ProjectDescription",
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
    "document_history",
    "get_document",
    "list_documents",
    "list_projects",
    "open_project",
    "patch_document",
    "resolve_in_project",
    "restore_revision",
    "save_document",
    "snapshot_run",
    "verify_project",
]
