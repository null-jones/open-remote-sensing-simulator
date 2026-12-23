"""Safe reading of referenced files (WP-1.2)."""

import os
from pathlib import Path
from typing import Any

import pytest

from orss.services.specs.files import FileProblem, read_regular_file, read_relative_file
from orss.specs.codes import IssueCode


def test_reads_regular_files_up_to_the_limit(tmp_path: Path) -> None:
    """WP-1.2: at most ``limit`` bytes are read, through nested directories."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c.yaml").write_bytes(b"x" * 100)
    assert read_relative_file(tmp_path, "a/b/c.yaml", 10) == b"x" * 10
    assert read_regular_file(tmp_path / "a" / "b" / "c.yaml", 1000) == b"x" * 100


@pytest.mark.parametrize(
    ("relative", "code"),
    [
        ("missing.yaml", IssueCode.REFERENCE_NOT_FOUND),
        ("nodir/x.yaml", IssueCode.REFERENCE_NOT_FOUND),
        ("file.yaml/x.yaml", IssueCode.REFERENCE_NOT_FOUND),
        ("dir", IssueCode.INVALID_PATH),
    ],
)
def test_problems(tmp_path: Path, relative: str, code: IssueCode) -> None:
    """WP-1.2: missing files, files used as directories and directories are problems with codes."""
    (tmp_path / "file.yaml").write_text("x", encoding="utf-8")
    (tmp_path / "dir").mkdir()
    with pytest.raises(FileProblem) as caught:
        read_relative_file(tmp_path, relative, 10)
    assert caught.value.code == code
    assert caught.value.message


def test_missing_base_directory(tmp_path: Path) -> None:
    """WP-1.2: a missing base directory is reference_not_found."""
    with pytest.raises(FileProblem) as caught:
        read_relative_file(tmp_path / "gone", "x.yaml", 10)
    assert caught.value.code == IssueCode.REFERENCE_NOT_FOUND


@pytest.mark.skipif(
    os.name == "nt"
    or (hasattr(os, "geteuid") and (not hasattr(os, "geteuid") or os.geteuid() == 0)),
    reason="needs POSIX permissions as non-root",
)
def test_unreadable_file(tmp_path: Path) -> None:
    """WP-1.2: a permission error is reference_not_found with the reason."""
    path = tmp_path / "secret.yaml"
    path.write_text("x", encoding="utf-8")
    path.chmod(0o000)
    try:
        with pytest.raises(FileProblem) as caught:
            read_relative_file(tmp_path, "secret.yaml", 10)
        assert caught.value.code == IssueCode.REFERENCE_NOT_FOUND
        assert "cannot read" in caught.value.message
    finally:
        path.chmod(0o600)


def _link(link: Path, target: Path, **more: Any) -> None:
    try:
        link.symlink_to(target, **more)
    except OSError:
        pytest.skip("this account may not make symbolic links")


def test_no_symlink_is_followed(tmp_path: Path) -> None:
    """WP-1.2: links to files or directories, and link loops, are invalid_path."""
    (tmp_path / "real.yaml").write_text("x", encoding="utf-8")
    _link(tmp_path / "link.yaml", tmp_path / "real.yaml")
    (tmp_path / "sub").mkdir()
    _link(tmp_path / "dirlink", tmp_path / "sub", target_is_directory=True)
    _link(tmp_path / "loop", tmp_path / "loop")
    for relative in ("link.yaml", "dirlink/x.yaml", "loop", "loop/x.yaml"):
        with pytest.raises(FileProblem) as caught:
            read_relative_file(tmp_path, relative, 10)
        assert caught.value.code == IssueCode.INVALID_PATH, relative
