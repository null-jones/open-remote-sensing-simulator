"""WP-1.8c items 1 and 2: oversize canonical text is refused before it is committed; a failure
to update the ``documents/`` view after a commit is a warning, not an exception."""

import errno
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

from orss.errors import DocumentNotFoundError, SpecValidationError
from orss.services.projects import _store as store
from orss.services.projects import (
    document_history,
    get_document,
    list_documents,
    patch_document,
    restore_revision,
    save_document,
    verify_project,
)
from orss.services.specs.documents import check_data, dump_text
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES


def _oversize_when_canonical(scene_text: str) -> str:
    """JSON text of a valid scene that is under the 4 MiB limit as given (3.78 MB) but whose
    canonical YAML is over it (4.30 MB): block YAML adds indentation and ``- `` to every value.

    Ten tabulated materials of 9900 wavelengths and values (the array limit is 10000, the value
    limit 200000); numbers have 17 significant digits so a JSON number is ~19 characters.
    """
    doc = yaml.safe_load(scene_text)
    n = 9900
    wavelengths = [350.1234567891234 + i * 0.2123456789012345 for i in range(n)]
    for m in range(10):
        doc["materials"][f"m{m}"] = {
            "reflectance": {
                "type": "tabulated",
                "wavelength_nm": wavelengths,
                "values": [0.1000123456789012 + i * 1.1234567891234567e-5 for i in range(n)],
            }
        }
    return json.dumps(doc, separators=(",", ":"))


def test_canonical_text_over_limit_is_refused_and_nothing_saved(
    root: Path, scene_text: str
) -> None:
    """Item 1 (blocker): a valid document whose canonical YAML exceeds the read limit although
    its input was smaller was committed and then could never be read; now it is refused."""
    text = _oversize_when_canonical(scene_text)
    assert len(text.encode()) < MAX_DOCUMENT_BYTES  # the input is under the limit ...
    checked = check_data(json.loads(text), "scene")
    assert checked.ok  # ... and valid ...
    assert checked.spec is not None
    assert len(dump_text(checked.spec).encode()) > MAX_DOCUMENT_BYTES  # ... but canonical is not
    refused = save_document(root, "scene", "big", text, text_format="json")
    assert not refused.valid
    issue = refused.issues[0]
    assert issue.code == "too_large"
    assert "canonical" in issue.message
    with pytest.raises(DocumentNotFoundError):
        get_document(root, "scene", "big")
    assert not (root / "revisions" / "scenes" / "big").exists()
    assert list(os.scandir(root / "revisions" / "objects")) == []
    assert verify_project(root).ok
    dry = save_document(root, "scene", "big", text, text_format="json", dry_run=True)
    assert not dry.valid
    assert dry.issues[0].code == "too_large"  # a dry run reports it too


@pytest.fixture
def small_limit(monkeypatch: pytest.MonkeyPatch, root: Path, scene_text: str) -> Path:
    """A project with a saved scene, then a canonical-size limit just above that scene."""
    first = save_document(root, "scene", "flat", scene_text)
    assert first.revision is not None
    checked = check_data(yaml.safe_load(scene_text), "scene")
    assert checked.spec is not None
    limit = len(dump_text(checked.spec).encode()) + 40
    monkeypatch.setattr(store, "MAX_DOCUMENT_BYTES", limit)
    return root


def test_patch_that_grows_the_canonical_text_past_the_limit_is_refused(small_limit: Path) -> None:
    long_name = "x" * 100
    result = patch_document(
        small_limit,
        "scene",
        "flat",
        [{"op": "replace", "path": "/metadata/name", "value": long_name}],
    )
    assert not result.valid
    assert not result.saved
    assert any(i.code == "too_large" for i in result.issues)
    assert document_history(small_limit, "scene", "flat").total == 1


def test_restore_of_a_revision_over_the_limit_is_refused(
    root: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_document(root, "scene", "flat", scene_text)
    save_document(
        root, "scene", "flat", scene_text.replace("Flat calibration site", "A"), base_revision=1
    )
    monkeypatch.setattr(store, "MAX_DOCUMENT_BYTES", 1300)  # the limit shrinks (revision 1 is 1392)
    refused = restore_revision(root, "scene", "flat", 1)
    assert not refused.valid
    assert refused.issues[0].code == "too_large"
    assert document_history(root, "scene", "flat").total == 2


def test_commit_itself_refuses_oversize_text(root: Path, scene_text: str) -> None:
    """Defence in depth: the store refuses even if a caller skipped the check."""
    layout = store.open_layout(root)
    with pytest.raises(SpecValidationError, match=r"too_large|bytes"):
        store.commit_revision(
            layout,
            "scene",
            "x",
            "a: 1",
            canonical="a: " + "b" * (MAX_DOCUMENT_BYTES + 1),
            base=None,
            author="a",
            message="",
            restored_from=None,
            clock=lambda: __import__("datetime").datetime.now(__import__("datetime").UTC),
        )


# ---------------------------------------------------------------------- item 2


@contextmanager
def _view_write_fails(error: OSError) -> Iterator[None]:
    """Make every write into ``documents/`` fail (revisions and content are not touched)."""
    real = store.atomic_file

    @contextmanager
    def failing(directory: Any, name: str, *, overwrite: bool) -> Iterator[Any]:
        if Path(directory).parent.name == "documents":
            raise error
        with real(directory, name, overwrite=overwrite) as handle:
            yield handle

    original = store.atomic_file
    store.atomic_file = failing  # type: ignore[assignment]
    try:
        yield
    finally:
        store.atomic_file = original


_FAILURES = {
    "disk_full": OSError(errno.ENOSPC, "No space left on device"),
    "read_only_directory": PermissionError(errno.EACCES, "Permission denied"),
    "read_only_file_system": OSError(errno.EROFS, "Read-only file system"),
}


@pytest.mark.parametrize("failure", sorted(_FAILURES))
def test_a_failed_view_write_after_commit_is_a_warning_not_an_exception(
    root: Path, scene_text: str, failure: str
) -> None:
    """Item 2: the revision record is linked, so the save succeeded."""
    with _view_write_fails(_FAILURES[failure]):
        result = save_document(root, "scene", "flat", scene_text)
    assert result.created
    assert result.revision is not None
    assert result.revision.number == 1
    warning = next(w for w in result.warnings if w.code == "view_not_updated")
    assert warning.severity == "warning"
    assert "documents/scenes/flat.yaml" in warning.message
    assert "verify_project" in warning.message
    # The save is real: the revision reads back, and a retry sees it (not a conflict, not a dup).
    assert get_document(root, "scene", "flat").revision.number == 1
    assert document_history(root, "scene", "flat").total == 1
    # The stale view is detected and repaired once the cause is gone.
    assert not verify_project(root).ok
    assert verify_project(root, repair_views=True).repaired == ("documents/scenes/flat.yaml",)
    assert verify_project(root).ok


def test_patch_and_restore_also_warn_instead_of_raising(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    with _view_write_fails(OSError(errno.ENOSPC, "No space left on device")):
        patched = patch_document(
            root, "scene", "flat", [{"op": "replace", "path": "/metadata/name", "value": "P"}]
        )
        restored = restore_revision(root, "scene", "flat", 1)
    assert patched.saved
    assert any(i.code == "view_not_updated" for i in patched.issues)
    assert restored.created
    assert any(w.code == "view_not_updated" for w in restored.warnings)
    assert document_history(root, "scene", "flat").total == 3


def test_a_directory_where_the_view_file_should_be_is_a_warning(
    root: Path, scene_text: str
) -> None:
    (root / "documents" / "scenes" / "flat.yaml").mkdir()
    result = save_document(root, "scene", "flat", scene_text)
    assert result.created
    assert [w.code for w in result.warnings] == ["view_not_updated"]
    assert get_document(root, "scene", "flat").revision.number == 1
    assert not verify_project(root).ok
    assert any("flat.yaml" in p for p in verify_project(root).problems)
    repaired = verify_project(root, repair_views=True)
    assert not repaired.ok
    assert "could not be repaired" in repaired.problems[0]
    assert list_documents(root).documents[0].revision_count == 1


@pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)
def test_a_really_read_only_documents_directory_is_a_warning(root: Path, scene_text: str) -> None:
    directory = root / "documents" / "scenes"
    directory.chmod(0o555)
    try:
        result = save_document(root, "scene", "flat", scene_text)
    finally:
        directory.chmod(0o755)
    assert result.created
    assert any(w.code == "view_not_updated" for w in result.warnings)
    assert verify_project(root, repair_views=True).ok
