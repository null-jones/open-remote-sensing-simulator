"""WP-1.8c item 10: ``orss._fsutil`` is dependency-free and its atomic writes behave."""

import errno
import os
import subprocess
import sys
import time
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
    assert _fsutil.check_path_arg(Path("a") / "x", "root") == str(Path("a") / "x")


# ---------------------------------------------------------------------- WP-1.8f item 10


@pytest.mark.parametrize(
    "name",
    ["a.", "x..", "con", "CON", "con.txt", "nul.yaml", "Aux.tar.gz", "com1", "lpt9.log", "prn"],
)
def test_atomic_write_refuses_names_windows_changes_or_treats_as_devices(
    tmp_path: Path, name: str
) -> None:
    with pytest.raises(UnsafePathError):
        _fsutil.atomic_write(tmp_path, name, b"x", overwrite=True)
    assert list(tmp_path.iterdir()) == []


def test_hidden_names_are_checked_for_device_names_too(tmp_path: Path) -> None:
    with pytest.raises(UnsafePathError, match="device"):
        _fsutil.atomic_write(tmp_path, ".con", b"x", overwrite=True, allow_hidden=True)
    _fsutil.atomic_write(tmp_path, ".config.json", b"x", overwrite=True, allow_hidden=True)
    _fsutil.atomic_write(tmp_path, "console.txt", b"x", overwrite=True)  # not a device name
    _fsutil.atomic_write(tmp_path, "a.b", b"x", overwrite=True)


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="needs POSIX directory handles")
def test_atomic_write_does_not_follow_a_link_in_place_of_the_directory(tmp_path: Path) -> None:
    """The parent is opened without following a link, so swapping it for a link after a
    caller's check cannot redirect the write."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = tmp_path / "link"
    link.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        _fsutil.atomic_write(link, "f.txt", b"x", overwrite=True)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        _fsutil.atomic_write(link, "f.txt", b"x", overwrite=False)
    assert list(elsewhere.iterdir()) == []
    plain_file = tmp_path / "file"
    plain_file.write_text("x")
    with pytest.raises(UnsafePathError):
        _fsutil.atomic_write(plain_file, "f.txt", b"x", overwrite=True)


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="needs POSIX directory handles")
def test_a_directory_swapped_for_a_link_after_opening_still_receives_the_write(
    tmp_path: Path,
) -> None:
    """Everything is relative to the opened directory: replacing the path by a link while the
    file is being written does not move the write to the link's target."""
    target = tmp_path / "d"
    target.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with _fsutil.atomic_file(target, "f.txt", overwrite=False) as handle:
        handle.write(b"data")
        moved = tmp_path / "moved"
        target.rename(moved)
        target.symlink_to(elsewhere, target_is_directory=True)
    assert (moved / "f.txt").read_bytes() == b"data"
    assert list(elsewhere.iterdir()) == []


def test_read_untrusted_through_a_file_is_not_found(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")
    with pytest.raises(ProductNotFoundError):
        _fsutil.read_untrusted(tmp_path / "file" / "x", "thing", 10)


def test_messages_name_files_not_directories(tmp_path: Path) -> None:
    secret = tmp_path / "secret_dir_name"
    secret.mkdir()
    (secret / "t").symlink_to(secret / "real")
    with pytest.raises(UnsafePathError) as info:
        _fsutil.atomic_write(secret, "t", b"x", overwrite=True)
    assert "secret_dir_name" not in str(info.value)
    (secret / "e").write_text("x")
    with pytest.raises(TargetExistsError) as exists:
        _fsutil.atomic_write(secret, "e", b"x", overwrite=False)
    assert "secret_dir_name" not in str(exists.value)
    with pytest.raises(ProductNotFoundError) as missing:
        _fsutil.read_untrusted(secret / "nope", "thing", 10)
    assert "secret_dir_name" not in str(missing.value)


def test_a_path_like_whose_fspath_raises_is_an_invalid_argument() -> None:
    class Hostile:
        def __fspath__(self) -> str:
            raise RuntimeError("boom")

    with pytest.raises(InvalidProductError, match="__fspath__"):
        _fsutil.check_path_arg(Hostile(), "root")


def _open_descriptors() -> int:
    return sum(1 for _ in Path("/dev/fd").iterdir())


_HOLD = """
import sys, time
from pathlib import Path
from orss import _fsutil
assert _fsutil.try_lock(Path(sys.argv[1])) is not None
print("held", flush=True)
time.sleep(120)
"""


class TestTryLock:
    def test_another_process_is_refused_and_a_killed_holder_frees_it(self, tmp_path: Path) -> None:
        """WP-2.14e: a real lock on every platform (``flock``, ``LockFileEx``)."""
        path = tmp_path / "lock"
        holder = subprocess.Popen(
            [sys.executable, "-c", _HOLD, str(path)], stdout=subprocess.PIPE, text=True
        )
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline() == "held\n"
            assert _fsutil.try_lock(path) is None
        finally:
            holder.kill()
            holder.communicate()
        deadline = time.monotonic() + 30  # Windows frees a dead process's locks soon after
        while (held := _fsutil.try_lock(path)) is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert held is not None
        os.close(held)

    def test_a_held_lock_is_none_until_it_is_let_go(self, tmp_path: Path) -> None:
        held = _fsutil.try_lock(tmp_path / "lock")
        assert held is not None
        assert _fsutil.try_lock(tmp_path / "lock") is None
        assert _fsutil.try_lock(tmp_path / "lock", shared=True, create=False) is None
        os.close(held)
        again = _fsutil.try_lock(tmp_path / "lock")
        assert again is not None
        os.close(again)

    @pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX only")
    @pytest.mark.parametrize("code", [errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOLCK, errno.EINVAL])
    def test_a_failing_flock_is_raised_and_leaves_no_descriptor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
    ) -> None:
        import fcntl

        def fails(*_: object) -> None:
            raise OSError(code, os.strerror(code))

        monkeypatch.setattr(fcntl, "flock", fails)
        before = _open_descriptors()
        with pytest.raises(OSError) as raised:  # noqa: PT011 - the errno is checked
            _fsutil.try_lock(tmp_path / "lock")
        assert raised.value.errno == code
        assert _open_descriptors() == before

    @pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX only")
    def test_an_interrupted_flock_is_tried_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import fcntl

        calls: list[int] = []

        def interrupted_once(*_: object) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise InterruptedError(errno.EINTR, "interrupted")

        monkeypatch.setattr(fcntl, "flock", interrupted_once)
        held = _fsutil.try_lock(tmp_path / "lock")
        assert held is not None
        os.close(held)
        assert len(calls) == 2
