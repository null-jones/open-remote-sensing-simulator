"""WP-1.8 AC1/AC6: every name and path is resolved inside the project; attacks are refused."""

import unicodedata
from pathlib import Path

import pytest

from orss.errors import InvalidDocumentNameError, ProjectNotFoundError, UnsafePathError
from orss.services.projects import (
    check_document_name,
    get_document,
    resolve_in_project,
    save_document,
)

_BAD_NAMES = [
    "",
    "..",
    ".",
    "../x",
    "a/b",
    "a\\b",
    "/abs",
    "C:x",
    "~x",
    ".hidden",
    "-lead",
    "_lead",
    "Upper",
    "with space",
    "trailing.",
    "dot.yaml",
    "con",
    "nul",
    "aux",
    "prn",
    "com1",
    "lpt9",
    "com0",
    "a\x00b",
    "tab\tname",
    "x" * 65,
    "caf\u00e9",
    "cafe\u0301",
    "\u0430dmin",  # Cyrillic a
    "\u202eevil",
    "name\n",
]


@pytest.mark.parametrize("name", _BAD_NAMES)
def test_unsafe_document_names_are_refused(name: str) -> None:
    with pytest.raises(InvalidDocumentNameError) as info:
        check_document_name(name)
    assert "a-z 0-9 _ -" in str(info.value)  # says what would be valid


@pytest.mark.parametrize("name", ["a", "flat_site", "x-1", "0abc", "a" * 64, "console", "com10"])
def test_safe_document_names_are_accepted(name: str) -> None:
    assert check_document_name(name) == name


def test_name_errors_are_specific() -> None:
    with pytest.raises(InvalidDocumentNameError, match="did you mean 'upper'"):
        check_document_name("Upper")
    with pytest.raises(InvalidDocumentNameError, match="Unicode normalisation"):
        check_document_name("caf\u00e9")
    with pytest.raises(InvalidDocumentNameError, match="Windows device name"):
        check_document_name("con")
    with pytest.raises(InvalidDocumentNameError, match="NUL"):
        check_document_name("a\x00")
    with pytest.raises(InvalidDocumentNameError, match="has 65 characters"):
        check_document_name("x" * 65)
    with pytest.raises(InvalidDocumentNameError, match="must be a string"):
        check_document_name(5)


def test_unicode_normalisation_collision_cannot_arise() -> None:
    """NFC and NFD spellings of one name are both refused, so they can never alias on macOS."""
    nfc = unicodedata.normalize("NFC", "caf\u00e9")
    nfd = unicodedata.normalize("NFD", "caf\u00e9")
    assert nfc != nfd
    for name in (nfc, nfd):
        with pytest.raises(InvalidDocumentNameError):
            check_document_name(name)
        with pytest.raises(ProjectNotFoundError):  # the project is opened first (item 6)
            resolve_in_project("/nonexistent", "outputs", name + ".zarr")


def test_case_variants_cannot_collide(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    with pytest.raises(InvalidDocumentNameError):
        save_document(root, "scene", "FLAT", scene_text)
    with pytest.raises(InvalidDocumentNameError):
        get_document(root, "scene", "Flat")


@pytest.mark.parametrize(
    "relative",
    [
        "../escape",
        "a/../../escape",
        "a/./b",
        "a//b",
        "/etc/passwd",
        "C:/windows",
        "c:rel",
        "~/x",
        "a\\b",
        "..\\x",
        "x\x00y",
        "",
        "a/",
        "nul",
        "aux.txt",
        "dir/COM1.csv",
        "trail.",
        ".hidden",
        "-flag",
        "sp ace",
        "x" * 129,
        "caf\u00e9.bin",
        "a/" + "b" * 200,
    ],
)
def test_unsafe_project_paths_are_refused(root: Path, relative: str) -> None:
    with pytest.raises(UnsafePathError):
        resolve_in_project(root, "outputs", relative)


def test_safe_project_paths_resolve_inside(root: Path) -> None:
    path = resolve_in_project(root, "outputs", "run_1/radiance.zarr")
    assert path == root / "outputs" / "run_1" / "radiance.zarr"
    assert not path.exists()  # nothing is created
    assert resolve_in_project(root, "cache", "tables.v1.bin").parent == root / "cache"
    assert resolve_in_project(root, "outputs", "_x").name == "_x"


def test_path_errors_name_the_problem(root: Path) -> None:
    with pytest.raises(UnsafePathError, match="absolute paths are refused"):
        resolve_in_project(root, "outputs", "/elsewhere/x")
    with pytest.raises(UnsafePathError, match="backslash"):
        resolve_in_project(root, "outputs", "a\\b")
    with pytest.raises(UnsafePathError, match="NUL"):
        resolve_in_project(root, "outputs", "a\x00")
    with pytest.raises(UnsafePathError, match="Windows device name"):
        resolve_in_project(root, "outputs", "nul")
    with pytest.raises(UnsafePathError, match=r"ends with '\.'"):
        resolve_in_project(root, "outputs", "x.")
    with pytest.raises(UnsafePathError, match="not portable"):
        resolve_in_project(root, "outputs", "a/../b")
    with pytest.raises(UnsafePathError, match="non-empty"):
        resolve_in_project(root, "outputs", 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="area must be one of"):
        resolve_in_project(root, "elsewhere", "x")


def test_symlink_out_of_the_project_is_refused(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "outputs" / "link").symlink_to(outside)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        resolve_in_project(root, "outputs", "link/file.bin")
    with pytest.raises(UnsafePathError, match="symbolic link"):
        resolve_in_project(root, "outputs", "link")
    (root / "outputs" / "dangling").symlink_to(outside / "target.bin")
    with pytest.raises(UnsafePathError, match="symbolic link"):
        resolve_in_project(root, "outputs", "dangling")


def test_file_in_the_middle_of_a_path_is_refused(root: Path) -> None:
    (root / "outputs" / "file").write_text("x")
    with pytest.raises(UnsafePathError, match="a directory is needed there"):
        resolve_in_project(root, "outputs", "file/child")


def test_existing_sibling_differing_only_in_case_is_refused(root: Path) -> None:
    (root / "outputs" / "Run1").mkdir()
    with pytest.raises(UnsafePathError, match="differs from 'run1' only in letter case"):
        resolve_in_project(root, "outputs", "run1/x")
    assert resolve_in_project(root, "outputs", "Run1/x").name == "x"


def test_symlinked_revision_directory_is_refused(
    root: Path, scene_text: str, tmp_path: Path
) -> None:
    save_document(root, "scene", "flat", scene_text)
    outside = tmp_path / "stolen"
    (root / "revisions" / "scenes" / "flat").rename(outside)
    (root / "revisions" / "scenes" / "flat").symlink_to(outside)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        get_document(root, "scene", "flat")
    with pytest.raises(UnsafePathError, match="symbolic link"):
        save_document(root, "scene", "flat", scene_text, base_revision=1)


def test_symlinked_view_and_objects_directories_are_refused(
    root: Path, scene_text: str, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "documents" / "scenes").rmdir()
    (root / "documents" / "scenes").symlink_to(outside)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        save_document(root, "scene", "flat", scene_text)
    assert not any(outside.iterdir())
    assert list((root / "revisions" / "scenes").iterdir()) == []  # nothing committed either
    (root / "documents" / "scenes").unlink()
    (root / "documents" / "scenes").mkdir()
    save_document(root, "scene", "flat", scene_text)
    (root / "revisions" / "objects").rename(tmp_path / "objects_moved")
    (root / "revisions" / "objects").symlink_to(tmp_path / "objects_moved")
    with pytest.raises(UnsafePathError, match="symbolic link"):
        get_document(root, "scene", "flat")


def test_overlong_and_nul_roots_are_refused(tmp_path: Path) -> None:
    from orss.errors import InvalidProjectError, ProjectIOError
    from orss.services.projects import create_project

    with pytest.raises(InvalidProjectError):
        create_project(str(tmp_path) + "/a\x00b", "x")
    with pytest.raises(ProjectIOError, match="cannot create the project"):
        create_project(tmp_path / ("x" * 300), "x")
