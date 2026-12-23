"""WP-2.15: every listing refuses a bad cursor as ``invalid_cursor``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss.errors import InvalidCursorError
from orss.services import projects
from orss.services._common import encode_cursor
from orss.services.jobs import JobRunner
from orss.services.products import list_products

#: a cursor that decodes, for the right listing, with a position it cannot hold
FORGED: dict[str, tuple[Callable[[Path, str], Any], tuple[str, ...]]] = {
    "documents": (
        lambda root, c: projects.list_documents(root, cursor=c),
        (encode_cursor("documents:any", 5), encode_cursor("documents:any", "nonsense/a")),
    ),
    "history": (
        lambda root, c: projects.document_history(root, "atmosphere", "a", cursor=c),
        (
            encode_cursor("history:atmosphere/a", "x"),
            encode_cursor("history:atmosphere/a", 1),
        ),
    ),
    "projects": (
        lambda root, c: projects.list_projects(root.parent, cursor=c),
        (encode_cursor("projects:path", 5),),
    ),
    "products": (
        lambda root, c: list_products(root, cursor=c),
        (
            encode_cursor("products", 5),
            encode_cursor("products", "x:y"),
            encode_cursor("products", "5"),
        ),
    ),
    "jobs": (
        lambda root, c: JobRunner(root.parent / "jobs").list_jobs(cursor=c),
        (encode_cursor("jobs", "x"), encode_cursor("jobs", -1)),
    ),
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "p"
    projects.create_project(root, "P")
    text = "kind: atmosphere\nschema_version: 0\nmodel: {type: none}\n"
    projects.save_document(root, "atmosphere", "a", text)
    return root


@pytest.mark.parametrize("listing", sorted(FORGED))
def test_a_bad_cursor_is_invalid_cursor(listing: str, root: Path) -> None:
    call, forged = FORGED[listing]
    for cursor in ("nonsense", encode_cursor("another", "a"), "x" * 5000, *forged):
        with pytest.raises(InvalidCursorError, match="cursor"):
            call(root, cursor)
