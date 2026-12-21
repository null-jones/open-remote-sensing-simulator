"""WP-1.8c item 6: ``resolve_in_project`` opens the project and checks every component;
file systems without hard links are refused, never overwritten; a symlinked revision directory
is reported."""

import errno
import os
from pathlib import Path

import pytest

from orss._fsutil import atomic_write
from orss.errors import (
    InvalidProjectError,
    ProjectNotFoundError,
    TargetExistsError,
    UnsafePathError,
    UnsupportedFileSystemError,
)
from orss.services.projects import (
    create_project,
    describe_project,
    document_history,
    get_document,
    list_documents,
    resolve_in_project,
    save_document,
    verify_project,
)


def test_the_project_is_opened_first(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    with pytest.raises(ProjectNotFoundError):
        resolve_in_project(tmp_path, "outputs", "x")  # a directory is not a project
    with pytest.raises(ProjectNotFoundError):
        resolve_in_project(tmp_path / "missing", "outputs", "x")


@pytest.mark.parametrize("area", ["documents", "revisions", "objects", "", "Outputs", "../outputs"])
def test_only_outputs_and_cache_are_areas(root: Path, area: str) -> None:
    with pytest.raises(InvalidProjectError, match="area must be one of outputs, cache"):
        resolve_in_project(root, area, "x")


def test_the_area_directory_itself_must_not_be_a_symlink(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "outputs").rmdir()
    (root / "outputs").symlink_to(outside)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        resolve_in_project(root, "outputs", "run1/x.zarr")
    with pytest.raises(UnsafePathError, match="symbolic link"):  # the whole layout is checked
        resolve_in_project(root, "cache", "run1/x.zarr")


def test_a_hard_linked_file_is_refused(root: Path, tmp_path: Path) -> None:
    """Item 6: a hard link is another name for data that may live outside the project."""
    secret = tmp_path / "secret.bin"
    secret.write_text("outside data")
    (root / "outputs" / "run1").mkdir()
    os.link(secret, root / "outputs" / "run1" / "radiance.bin")
    with pytest.raises(UnsafePathError, match="hard link"):
        resolve_in_project(root, "outputs", "run1/radiance.bin")
    # a regular file with one name is fine, and a missing file is fine
    (root / "outputs" / "run1" / "plain.bin").write_text("x")
    assert resolve_in_project(root, "outputs", "run1/plain.bin").name == "plain.bin"
    assert resolve_in_project(root, "outputs", "run1/new.bin").name == "new.bin"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_special_file_is_refused(root: Path) -> None:
    os.mkfifo(root / "outputs" / "pipe")
    with pytest.raises(UnsafePathError, match="special file"):
        resolve_in_project(root, "outputs", "pipe")


def test_the_result_is_inside_the_resolved_project_root(root: Path) -> None:
    path = resolve_in_project(root, "outputs", "a/b.zarr")
    assert path == root.resolve() / "outputs" / "a" / "b.zarr"
    assert not path.exists()  # nothing is created


# ---------------------------------------------------------------------- no hard links


def _no_links(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(src: object, dst: object, **_kw: object) -> None:
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)


def test_a_file_system_without_hard_links_is_refused_not_overwritten(
    root: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 6: the old fallback checked then renamed, which could overwrite a record that a
    concurrent save had just created. Now the save stops with a clear error."""
    save_document(root, "scene", "flat", scene_text)
    record = root / "revisions" / "scenes" / "flat" / "000001.json"
    before = record.read_bytes()
    _no_links(monkeypatch)
    with pytest.raises(UnsupportedFileSystemError, match="does not support hard links"):
        save_document(
            root, "scene", "flat", scene_text.replace("Flat calibration", "X"), base_revision=1
        )
    monkeypatch.undo()
    assert record.read_bytes() == before
    assert document_history(root, "scene", "flat").total == 1
    assert not [p for p in root.rglob("*") if p.name.endswith(".tmp")]
    assert verify_project(root).ok


def test_create_project_checks_for_hard_links_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_links(monkeypatch)
    with pytest.raises(UnsupportedFileSystemError, match="FAT"):
        create_project(tmp_path / "p", "x")
    assert not (tmp_path / "p").exists()


def test_exclusive_create_never_overwrites(tmp_path: Path) -> None:
    atomic_write(tmp_path, "a.json", b"first", overwrite=False)
    with pytest.raises(TargetExistsError):
        atomic_write(tmp_path, "a.json", b"second", overwrite=False)
    assert (tmp_path / "a.json").read_bytes() == b"first"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]


# ---------------------------------------------------------------------- symlinked revisions


def test_a_symlinked_revision_directory_is_reported_not_dropped(
    root: Path, scene_text: str
) -> None:
    """Item 6: ``revisions/scenes/other`` as a link used to make the document vanish silently."""
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "scene", "other", scene_text)
    other = root / "revisions" / "scenes" / "other"
    moved = root.parent / "moved"
    other.rename(moved)
    other.symlink_to(moved)
    listing = list_documents(root)
    assert [d.name for d in listing.documents] == ["flat"]
    linked = [p for p in listing.problems if p.code == "symbolic_link"]
    assert [p.path for p in linked] == ["revisions/scenes/other"]
    assert "revisions/scenes/other is a symbolic link" in linked[0].message
    assert any("scenes/other" in p for p in describe_project(root).problems)
    result = verify_project(root)
    assert not result.ok
    assert any("symbolic link" in p for p in result.problems)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        get_document(root, "scene", "other")


def test_stray_entries_in_the_revision_store_are_reported(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    (root / "revisions" / "scenes" / "notes.txt").write_text("x")
    (root / "revisions" / "scenes" / "Bad Name").mkdir()
    (root / "revisions" / "scenes" / ".DS_Store").write_text("x")  # hidden: ignored
    problems = list_documents(root).problems
    by_code = {p.code: p for p in problems}
    assert by_code["not_a_document_directory"].path == "revisions/scenes/notes.txt"
    assert "notes.txt is not a document directory" in by_code["not_a_document_directory"].message
    assert by_code["invalid_document_name"].path == "revisions/scenes/Bad Name"
    assert "Bad Name is not a valid document name" in by_code["invalid_document_name"].message
    assert not any(".DS_Store" in p.message for p in problems)
