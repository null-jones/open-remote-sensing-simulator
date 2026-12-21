"""Services: the one service layer behind every interface.

Holds the typed operations on projects, scenes, sensors, atmospheres, runs and
results. The CLI, HTTP API, MCP server and Web Studio are thin adapters over
this package; behaviour lives here and nowhere else.
"""

from orss.services.projects import (  # noqa: E402 - the docstring above documents the package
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

__all__ = [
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
]
