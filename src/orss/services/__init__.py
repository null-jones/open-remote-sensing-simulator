"""Services: the one service layer behind every interface.

Holds the typed operations on projects, scenes, sensors, atmospheres, runs and
results. The CLI, HTTP API, MCP server and Web Studio are thin adapters over
this package; behaviour lives here and nowhere else.
"""

import importlib
from typing import Any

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


def __getattr__(name: str) -> Any:
    """Export the project operations lazily, so importing ``orss.services`` stays cheap (the
    spec models are only loaded when an operation that needs them is used)."""
    if name in __all__:
        return getattr(importlib.import_module("orss.services.projects"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
