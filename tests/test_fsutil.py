"""WP-1.8c item 10: ``orss._fsutil`` is dependency-free and its atomic writes behave."""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orss import _fsutil
from orss.errors import (
    InvalidProductError,
    LimitExceededError,
    ProductNotFoundError,
    TargetExistsError,
    UnsafePathError,
    UnsupportedFileSystemError,
)


def _imports(statement: str) -> set[str]:
    code = f"import sys; {statement}; print(' '.join(sorted(sys.modules)))"
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    ).stdout
    return set(out.split())


def test_fsutil_is_cheap_to_import() -> None:
    modules = _imports("import orss._fsutil")
    assert not modules & {"numpy", "zarr", "pydantic", "yaml", "orss.io", "orss.services"}


def test_the_project_store_no_longer_imports_orss_io() -> None:
    """Item 10: ``import orss.services.projects`` cost 0.6-0.7 s, mostly numpy and zarr."""
    # the package loads its names lazily: use one, so that the document store is imported
    modules = _imports("from orss.services.projects import save_document")
    assert "orss.io" not in modules
    assert "orss.io._fs" not in modules
    assert not modules & {"zarr", "numpy"}
    assert "orss._fsutil" in modules


# ---------------------------------------------------------------------- writers


def test_overwrite_replaces_atomically(tmp_path: Path) -> None:
    _fsutil.atomic_write(tmp_path, "a.txt", b"one", overwrite=True)
    _fsutil.atomic_write(tmp_path, "a.txt", b"two", overwrite=True)
    assert (tmp_path / "a.txt").read_bytes() == b"two"
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


def test_exclusive_create_refuses_an_existing_name(tmp_path: Path) -> None:
    _fsutil.atomic_write(tmp_path, "a.txt", b"one", overwrite=False)
    with pytest.raises(TargetExistsError):
        _fsutil.atomic_write(tmp_path, "a.txt", b"two", overwrite=False)
    assert (tmp_path / "a.txt").read_bytes() == b"one"
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


def test_a_failure_while_writing_leaves_the_old_content_and_no_temporary(tmp_path: Path) -> None:
    _fsutil.atomic_write(tmp_path, "a.txt", b"old", overwrite=True)

    def fail_midway() -> None:
        with _fsutil.atomic_file(tmp_path, "a.txt", overwrite=True) as handle:
            handle.write(b"partial")
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fail_midway()
    assert (tmp_path / "a.txt").read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


def test_a_symlink_or_directory_target_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    work = tmp_path / "w"
    work.mkdir()
    (work / "link").symlink_to(outside)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        _fsutil.atomic_write(work, "link", b"x", overwrite=True)
    with pytest.raises(UnsafePathError):
        _fsutil.atomic_write(work, "link", b"x", overwrite=False)
    assert outside.read_text() == "keep"
    (work / "dir").mkdir()
    with pytest.raises(TargetExistsError, match="not a regular file"):
        _fsutil.atomic_write(work, "dir", b"x", overwrite=True)


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", ".hidden", "a\x00b", "x" * 200, "-"])
def test_names_must_be_plain(tmp_path: Path, name: str) -> None:
    with pytest.raises(UnsafePathError, match="invalid file name"):
        _fsutil.atomic_write(tmp_path, name, b"x", overwrite=True)


def test_without_hard_links_exclusive_create_is_refused_not_downgraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(os, "link", refuse)
    with pytest.raises(UnsupportedFileSystemError, match="hard links"):
        _fsutil.atomic_write(tmp_path, "a.txt", b"x", overwrite=False)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(UnsupportedFileSystemError):
        _fsutil.check_hard_links(tmp_path)
    assert list(tmp_path.iterdir()) == []
    _fsutil.atomic_write(tmp_path, "b.txt", b"x", overwrite=True)  # overwrite needs no links


def test_other_link_errors_are_not_mistaken_for_missing_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "link", refuse)
    with pytest.raises(OSError, match="No space") as info:
        _fsutil.atomic_write(tmp_path, "a.txt", b"x", overwrite=False)
    assert not isinstance(info.value, UnsupportedFileSystemError)
    assert list(tmp_path.iterdir()) == []


def test_check_hard_links_passes_here_and_leaves_nothing(tmp_path: Path) -> None:
    _fsutil.check_hard_links(tmp_path)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------- readers


def test_read_untrusted_bounds_and_refusals(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"hello")
    assert _fsutil.read_untrusted(tmp_path / "f", "file", 5) == b"hello"
    with pytest.raises(LimitExceededError):
        _fsutil.read_untrusted(tmp_path / "f", "file", 4)
    with pytest.raises(ProductNotFoundError):
        _fsutil.read_untrusted(tmp_path / "missing", "file", 5)
    (tmp_path / "link").symlink_to(tmp_path / "f")
    with pytest.raises(UnsafePathError):
        _fsutil.read_untrusted(tmp_path / "link", "file", 5)
    (tmp_path / "d").mkdir()
    with pytest.raises(UnsafePathError):
        _fsutil.read_untrusted(tmp_path / "d", "file", 5)


@pytest.mark.parametrize("value", [None, 3, b"x", "", "a\x00b"])
def test_check_path_arg_refuses_unusable_paths(value: object) -> None:
    with pytest.raises(InvalidProductError):
        _fsutil.check_path_arg(value, "root")
    assert _fsutil.check_path_arg(Path("a") / "x", "root") == "a/x"
