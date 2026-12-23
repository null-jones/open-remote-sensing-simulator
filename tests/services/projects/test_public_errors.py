"""WP-1.8c item 4: every public function raises only ``orss.errors`` classes, whatever it is
given or whatever the file system does. One parametrised test runs every case the reviewers
found (and a few more) and requires an :class:`OrssError` of the expected class."""

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from orss.errors import (
    CorruptRevisionError,
    InvalidPatchError,
    InvalidProjectError,
    OrssError,
    PatchPathError,
    ProjectIOError,
    ProjectNotFoundError,
)
from orss.services._common import encode_cursor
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
    resolve_in_project,
    restore_revision,
    save_document,
    snapshot_run,
    verify_project,
)

Case = Callable[[Path, str], object]
"""``(project root with a saved scene 'flat', scene text) -> the call under test``."""


def _chmod(path: Path, mode: int, call: Callable[[], object]) -> object:
    path.chmod(mode)
    try:
        return call()
    finally:
        path.chmod(0o755)


def _deep_record(root: Path, text: str) -> object:
    record = root / "revisions" / "scenes" / "flat" / "000001.json"
    record.write_text("[" * 200_000 + "]" * 200_000)
    return get_document(root, "scene", "flat")


CASES: dict[str, tuple[Case, type[OrssError]]] = {
    "huge_array_index": (
        lambda r, t: patch_document(
            r, "scene", "flat", [{"op": "replace", "path": "/objects/" + "9" * 2000, "value": 1}]
        ),
        PatchPathError,
    ),
    "huge_index_in_text": (
        lambda r, t: patch_document(
            r, "scene", "flat", json.dumps([{"op": "remove", "path": "/x/" + "9" * 9000}])
        ),
        InvalidPatchError,
    ),
    "deep_patch_text": (
        lambda r, t: patch_document(r, "scene", "flat", "[" * 200_000),
        InvalidPatchError,
    ),
    "deep_patch_object": (
        lambda r, t: patch_document(
            r,
            "scene",
            "flat",
            {"metadata": {"x": json.loads("[" * 900 + "]" * 900)}},
            patch_format="merge_patch",
        ),
        InvalidPatchError,
    ),
    "deep_revision_record_get": (_deep_record, CorruptRevisionError),
    "deep_revision_record_history": (
        lambda r, t: (
            (r / "revisions" / "scenes" / "flat" / "000001.json").write_text("[" * 200_000),
            document_history(r, "scene", "flat"),
        ),
        CorruptRevisionError,
    ),
    "patch_value_set": (
        lambda r, t: patch_document(
            r, "scene", "flat", [{"op": "add", "path": "/a", "value": {1}}]
        ),
        InvalidPatchError,
    ),
    "patch_value_bytes": (
        lambda r, t: patch_document(
            r, "scene", "flat", {"metadata": {"name": b"x"}}, patch_format="merge_patch"
        ),
        InvalidPatchError,
    ),
    "merge_key_not_string": (
        lambda r, t: patch_document(r, "scene", "flat", {1: 2}, patch_format="merge_patch"),
        InvalidPatchError,
    ),
    "text_format_toml": (
        lambda r, t: save_document(r, "scene", "other", t, text_format="toml"),  # type: ignore[arg-type]
        InvalidProjectError,
    ),
    "root_none_save": (lambda r, t: save_document(None, "scene", "x", t), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_get": (lambda r, t: get_document(None, "scene", "x"), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_list": (lambda r, t: list_documents(None), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_history": (lambda r, t: document_history(None, "scene", "x"), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_diff": (lambda r, t: diff_documents(None, "scene", "x", 1), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_restore": (
        lambda r, t: restore_revision(None, "scene", "x", 1),
        InvalidProjectError,
    ),  # type: ignore[arg-type]
    "root_none_patch": (lambda r, t: patch_document(None, "scene", "x", []), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_verify": (lambda r, t: verify_project(None), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_snapshot": (lambda r, t: snapshot_run(None, "x"), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_open": (lambda r, t: open_project(None), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_describe": (lambda r, t: describe_project(None), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_resolve": (
        lambda r, t: resolve_in_project(None, "outputs", "x"),
        InvalidProjectError,
    ),  # type: ignore[arg-type]
    "root_none_create": (lambda r, t: create_project(None, "x"), InvalidProjectError),  # type: ignore[arg-type]
    "root_none_list_projects": (lambda r, t: list_projects(None), InvalidProjectError),  # type: ignore[arg-type]
    "root_int": (lambda r, t: open_project(3), InvalidProjectError),  # type: ignore[arg-type]
    "root_bytes": (lambda r, t: open_project(b"/tmp"), InvalidProjectError),  # type: ignore[arg-type]
    "root_missing": (lambda r, t: open_project(r / "nope"), ProjectNotFoundError),
    "bad_area": (lambda r, t: resolve_in_project(r, "documents", "x"), InvalidProjectError),
    "area_not_a_string": (lambda r, t: resolve_in_project(r, None, "x"), InvalidProjectError),  # type: ignore[arg-type]
    "kind_not_a_string": (lambda r, t: get_document(r, None, "flat"), InvalidProjectError),  # type: ignore[arg-type]
    "limit_zero": (lambda r, t: document_history(r, "scene", "flat", limit=0), InvalidProjectError),
    "limit_string": (lambda r, t: list_documents(r, limit="5"), InvalidProjectError),  # type: ignore[arg-type]
    "cursor_zero": (
        lambda r, t: document_history(r, "scene", "flat", cursor="0"),
        InvalidProjectError,
    ),
    "cursor_garbage": (lambda r, t: list_documents(r, cursor="nonsense"), InvalidProjectError),
    "clock_returns_string": (
        lambda r, t: save_document(
            r,
            "scene",
            "flat",
            t.replace("Flat calibration", "X"),
            base_revision=1,
            clock=lambda: "now",  # type: ignore[arg-type,return-value]
        ),
        InvalidProjectError,
    ),
    "clock_raises": (
        lambda r, t: save_document(
            r,
            "scene",
            "flat",
            t.replace("Flat calibration", "X"),
            base_revision=1,
            clock=lambda: 1 / 0,
        ),
        InvalidProjectError,
    ),
    "clock_naive_datetime": (
        lambda r, t: save_document(
            r,
            "scene",
            "flat",
            t.replace("Flat calibration", "X"),
            base_revision=1,
            clock=lambda: datetime(2026, 1, 1),
        ),
        InvalidProjectError,
    ),
    "clock_not_callable": (
        lambda r, t: save_document(
            r,
            "scene",
            "flat",
            t.replace("Flat calibration", "X"),
            base_revision=1,
            clock=5,  # type: ignore[arg-type]
        ),
        InvalidProjectError,
    ),
    "author_not_a_string": (
        lambda r, t: save_document(r, "scene", "x", t, author=3),
        InvalidProjectError,
    ),  # type: ignore[arg-type]
    "content_not_text": (lambda r, t: save_document(r, "scene", "x", 12), OrssError),  # type: ignore[arg-type]
}

_NEEDS_UNPRIVILEGED = not hasattr(os, "geteuid") or os.geteuid() == 0


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_failure_is_an_orss_error(root: Path, scene_text: str, name: str) -> None:
    save_document(root, "scene", "flat", scene_text, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    call, expected = CASES[name]
    with pytest.raises(expected) as info:
        call(root, scene_text)
    assert isinstance(info.value, OrssError)
    assert str(info.value)


@pytest.mark.skipif(_NEEDS_UNPRIVILEGED, reason="root and Windows ignore directory permissions")
@pytest.mark.parametrize(
    "operation",
    ["save", "list", "describe", "verify", "history", "list_cursor"],
)
def test_permission_errors_become_project_io_errors(
    root: Path, scene_text: str, operation: str
) -> None:
    """Item 4: ``mkdir`` and ``scandir`` raised a raw ``PermissionError``."""
    save_document(root, "scene", "flat", scene_text)
    calls: dict[str, Callable[[], object]] = {
        "save": lambda: save_document(root, "scene", "second", scene_text),
        "list": lambda: list_documents(root),
        "describe": lambda: describe_project(root),
        "verify": lambda: verify_project(root),
        "history": lambda: document_history(root, "scene", "flat"),
        "list_cursor": lambda: list_documents(
            root, "scene", cursor=encode_cursor("documents:scene", "scene/a")
        ),
    }
    scenes = root / "revisions" / "scenes"
    # saving needs to create a directory (read-only is enough); the others list one (no access)
    target_dir = scenes / "flat" if operation == "history" else scenes
    with pytest.raises(ProjectIOError) as info:
        _chmod(target_dir, 0o555 if operation == "save" else 0o000, calls[operation])
    assert isinstance(info.value.__cause__, PermissionError)


def test_a_failed_save_leaves_no_partial_state(root: Path, scene_text: str) -> None:
    """A clock that fails is detected before anything is written."""
    with pytest.raises(InvalidProjectError):
        save_document(root, "scene", "flat", scene_text, clock=lambda: "now")  # type: ignore[arg-type,return-value]
    assert not (root / "revisions" / "scenes" / "flat").exists()
    assert list((root / "revisions" / "objects").iterdir()) == []
    assert verify_project(root).ok


def test_deeply_nested_record_is_listed_by_verify_project(root: Path, scene_text: str) -> None:
    """Item 4: a record of 200,000 brackets is a corrupt revision that ``verify_project`` lists."""
    save_document(root, "scene", "flat", scene_text)
    (root / "revisions" / "scenes" / "flat" / "000001.json").write_text(
        "[" * 200_000 + "]" * 200_000
    )
    result = verify_project(root)
    assert not result.ok
    assert "nested too deeply" in result.problems[0]
    assert list_documents(root).documents[0].problem is not None


def test_the_boundary_converts_only_what_the_file_system_throws() -> None:
    """The wrapper in ``public`` converts an ``OSError`` and nothing else: a ``RecursionError``,
    ``ValidationError``, ``TypeError`` or ``ValueError`` out of the library's own code is a bug,
    not a client error, and propagates to the adapter's internal-error handler."""
    from pydantic import BaseModel, ValidationError

    from orss.errors import OrssError as Base
    from orss.services.projects._guard import public

    class Strict(BaseModel):
        number: int

    @public
    def recursion() -> None:
        recursion()

    @public
    def validation() -> None:
        Strict.model_validate({"number": "x"})

    @public
    def type_error() -> None:
        raise TypeError("a bug")

    @public
    def value_error() -> None:
        raise ValueError("a bug")

    @public
    def os_error() -> None:
        raise FileNotFoundError(2, "No such file or directory", "/secret/place/x")

    @public
    def own_error() -> None:
        raise InvalidProjectError("kept as it is")

    with pytest.raises(RecursionError):
        recursion()
    with pytest.raises(ValidationError):
        validation()
    with pytest.raises(TypeError, match="a bug"):
        type_error()
    with pytest.raises(ValueError, match="a bug"):
        value_error()
    with pytest.raises(ProjectIOError, match="No such file") as info:
        os_error()
    assert isinstance(info.value.__cause__, FileNotFoundError)
    assert "'x'" in str(info.value)  # the base name only ...
    assert "/secret" not in str(info.value)  # ... never the directory
    with pytest.raises(InvalidProjectError, match="kept as it is"):
        own_error()
    assert issubclass(ProjectIOError, Base)
    assert recursion.__name__ == "recursion"  # functools.wraps keeps the signature's identity
