"""Safe-write and untrusted-read helpers (WP-1.7 AC6)."""

from __future__ import annotations

import os
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import orss.io._fs as fs
from orss.errors import (
    LimitExceededError,
    ProductNotFoundError,
    ProductWriteError,
    TargetExistsError,
    UnsafePathError,
)
from orss.io._fs import (
    atomic_directory,
    atomic_file,
    check_file_name,
    open_untrusted,
    read_untrusted,
    untrusted_directory,
)

needs_symlink = pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")


def any_dir(_path: Path) -> str | None:
    """A predicate that accepts every directory (the format-specific rules are tested with the
    writers)."""
    return None


def names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def write_file(directory: Path, name: str, payload: bytes, overwrite: bool = False) -> None:
    with atomic_file(directory, name, overwrite=overwrite) as handle:
        handle.write(payload)


@contextmanager
def deadline(seconds: int) -> Iterator[None]:
    """Fail (instead of hanging) if the block blocks."""

    def on_alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError("call blocked")

    previous = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def open_fd_count() -> int:
    for root in ("/dev/fd", "/proc/self/fd"):
        if Path(root).is_dir():
            return len(list(Path(root).iterdir()))
    pytest.skip("cannot count descriptors")


# ----------------------------------------------------------------------- names


@pytest.mark.parametrize("name", ["a", "A1", "x.zarr", "a_b-c.d", "a" * 128, "1abc"])
def test_valid_file_names(name: str) -> None:
    """WP-1.7 AC6: plain single names are accepted (128 characters is the boundary)."""
    assert check_file_name(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        "..",
        ".",
        "../x",
        "a/../b",
        "/abs/x",
        "/x",
        ".hidden",
        "a/b",
        "a\\b",
        "a b",
        "a\n",
        "a" * 129,
        "é",
        "a\x00b",
        None,
        3,
        b"x",
    ],
)
def test_invalid_file_names_refused(name: Any) -> None:
    """WP-1.7 AC6: empty, hidden, absolute, `..`, separator, over-long and odd names refused
    with UnsafePathError."""
    with pytest.raises(UnsafePathError):
        check_file_name(name)


def test_trailing_newline_name_refused_by_writer(tmp_path: Path) -> None:
    """WP-1.7 AC6: the name pattern is matched in full (no `$`-before-newline slip)."""
    with pytest.raises(UnsafePathError), atomic_file(tmp_path, "ok\n", overwrite=False):
        pass
    assert names(tmp_path) == []


@pytest.mark.parametrize("name", ["", "..", "../escape", "/abs", ".hidden", "a" * 300])
def test_writers_refuse_bad_names(tmp_path: Path, name: str) -> None:
    """WP-1.7 AC6: both writers refuse unsafe names and leave nothing behind."""
    with pytest.raises(UnsafePathError), atomic_file(tmp_path, name, overwrite=True):
        pass
    with pytest.raises(UnsafePathError), atomic_directory(tmp_path, name, overwrite=True):
        pass
    assert names(tmp_path) == []


# ----------------------------------------------------------------------- files


def test_file_written_via_temporary_sibling_and_renamed(tmp_path: Path) -> None:
    """WP-1.7 AC6: output is built in a hidden temporary sibling, then renamed into place."""
    with atomic_file(tmp_path, "out.bin", overwrite=False) as handle:
        handle.write(b"abc")
        inside = names(tmp_path)
        assert len(inside) == 1
        assert inside[0].startswith(".out.bin.")
        assert inside[0].endswith(".tmp")
        assert not (tmp_path / "out.bin").exists()
    assert names(tmp_path) == ["out.bin"]
    assert (tmp_path / "out.bin").read_bytes() == b"abc"


def test_existing_file_refused_without_overwrite_and_unchanged(tmp_path: Path) -> None:
    """WP-1.7 AC6: an existing target is refused unless overwrite is requested, and is left
    byte-for-byte unchanged."""
    write_file(tmp_path, "t.bin", b"original")
    with pytest.raises(TargetExistsError):
        write_file(tmp_path, "t.bin", b"new")
    assert (tmp_path / "t.bin").read_bytes() == b"original"
    assert names(tmp_path) == ["t.bin"]
    write_file(tmp_path, "t.bin", b"new", overwrite=True)
    assert (tmp_path / "t.bin").read_bytes() == b"new"
    assert names(tmp_path) == ["t.bin"]


def test_commit_race_without_overwrite_loses_cleanly(tmp_path: Path) -> None:
    """WP-1.7 AC6: if the target appears while writing, the commit is refused (not replaced)
    and the temporary file is removed."""
    with pytest.raises(TargetExistsError), atomic_file(tmp_path, "t.bin", overwrite=False) as h:  # noqa: PT012
        h.write(b"mine")
        (tmp_path / "t.bin").write_bytes(b"theirs")
    assert (tmp_path / "t.bin").read_bytes() == b"theirs"
    assert names(tmp_path) == ["t.bin"]


@pytest.mark.parametrize("exc_type", [RuntimeError, OSError, KeyboardInterrupt])
def test_failure_midway_leaves_nothing_partial(
    tmp_path: Path, exc_type: type[BaseException]
) -> None:
    """WP-1.7 AC6: a failure partway (including KeyboardInterrupt) removes the temporary file and
    leaves an existing target byte-for-byte unchanged."""
    write_file(tmp_path, "t.bin", b"original")
    before = names(tmp_path)
    expected: Any = exc_type if exc_type is KeyboardInterrupt else ProductWriteError
    with pytest.raises(expected), atomic_file(tmp_path, "t.bin", overwrite=True) as handle:  # noqa: PT012
        handle.write(b"partial")
        handle.flush()
        raise exc_type("boom")
    assert names(tmp_path) == before
    assert (tmp_path / "t.bin").read_bytes() == b"original"


def test_failure_leaves_no_new_target(tmp_path: Path) -> None:
    """WP-1.7 AC6: a failed write to a fresh name leaves the directory empty."""
    with pytest.raises(ProductWriteError), atomic_file(tmp_path, "n.bin", overwrite=False) as h:  # noqa: PT012
        h.write(b"x")
        raise ValueError("boom")
    assert names(tmp_path) == []


def test_failure_in_fsync_commit_removes_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC6: a failure injected in the commit step (not the body) also cleans up."""

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk on fire")

    monkeypatch.setattr(fs, "_commit_file", boom)
    with pytest.raises(ProductWriteError, match="disk on fire"):
        write_file(tmp_path, "t.bin", b"x")
    assert names(tmp_path) == []


@needs_symlink
@pytest.mark.parametrize("overwrite", [False, True])
def test_symlink_target_refused(tmp_path: Path, overwrite: bool) -> None:
    """WP-1.7 AC6: a target that is a symlink is refused even with overwrite, and the link's
    destination is not modified."""
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"precious")
    out = tmp_path / "out"
    out.mkdir()
    (out / "t.bin").symlink_to(victim)
    with pytest.raises(UnsafePathError):
        write_file(out, "t.bin", b"evil", overwrite=overwrite)
    with pytest.raises(UnsafePathError), atomic_directory(out, "t.bin", overwrite=overwrite):
        pass
    assert victim.read_bytes() == b"precious"
    assert names(out) == ["t.bin"]


@needs_symlink
def test_dangling_symlink_target_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: a dangling symlink target is refused too (it would create the destination)."""
    (tmp_path / "t.bin").symlink_to(tmp_path / "nowhere")
    with pytest.raises(UnsafePathError):
        write_file(tmp_path, "t.bin", b"x", overwrite=True)
    assert not (tmp_path / "nowhere").exists()


@needs_symlink
def test_symlinked_parent_is_resolved_once(tmp_path: Path) -> None:
    """WP-1.7 AC6: a symlinked parent directory is resolved once; the write lands in its real
    directory and nothing is written elsewhere."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    write_file(tmp_path / "link", "t.bin", b"x")
    assert names(real) == ["t.bin"]


def test_wrong_kind_targets_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: a directory where a file is written (and the reverse) is refused."""
    (tmp_path / "d").mkdir()
    (tmp_path / "f").write_bytes(b"x")
    with pytest.raises(TargetExistsError):
        write_file(tmp_path, "d", b"x", overwrite=True)
    with pytest.raises(TargetExistsError), atomic_directory(tmp_path, "f", overwrite=True):
        pass
    assert names(tmp_path) == ["d", "f"]


def test_missing_and_non_directory_parent(tmp_path: Path) -> None:
    """WP-1.7 AC6: a missing parent (or one that is a file) gives ProductWriteError."""
    with pytest.raises(ProductWriteError, match="does not exist"):
        write_file(tmp_path / "missing", "t.bin", b"x")
    (tmp_path / "f").write_bytes(b"x")
    with pytest.raises(ProductWriteError, match="not a directory"):
        write_file(tmp_path / "f", "t.bin", b"x")
    with (
        pytest.raises(ProductWriteError),
        atomic_directory(tmp_path / "missing", "t", overwrite=False),
    ):
        pass


@pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)
def test_read_only_parent_gives_specific_error(tmp_path: Path) -> None:
    """WP-1.7 AC6: a read-only parent gives ProductWriteError and leaves nothing."""
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o555)
    try:
        with pytest.raises(ProductWriteError, match="temporary"):
            write_file(parent, "t.bin", b"x")
        with (
            pytest.raises(ProductWriteError, match="temporary"),
            atomic_directory(parent, "t", overwrite=False),
        ):
            pass
        assert names(parent) == []
    finally:
        parent.chmod(0o755)


def test_concurrent_writers_do_not_collide(tmp_path: Path) -> None:
    """WP-1.7 AC6: simultaneous writers of different targets in one directory both succeed and
    no temporary files remain."""
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def work(index: int) -> None:
        try:
            barrier.wait()
            for round_ in range(10):
                write_file(tmp_path, f"f{index}_{round_}.bin", bytes([index]) * 1000)
                with atomic_directory(tmp_path, f"d{index}_{round_}", overwrite=False) as tmp:
                    (tmp / "x").write_bytes(b"y")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    listing = names(tmp_path)
    assert len(listing) == 160
    assert not any(n.startswith(".") for n in listing)


def test_same_target_race_has_exactly_one_winner(tmp_path: Path) -> None:
    """WP-1.7 AC6: of several writers racing for one name without overwrite, exactly one wins
    and the rest get TargetExistsError."""
    barrier = threading.Barrier(6)
    results: list[object] = []

    def work(index: int) -> None:
        barrier.wait()
        try:
            write_file(tmp_path, "same.bin", bytes([index]) * 10)
            results.append("ok")
        except TargetExistsError:
            results.append("exists")

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 1
    assert results.count("exists") == 5
    assert names(tmp_path) == ["same.bin"]
    assert len(set((tmp_path / "same.bin").read_bytes())) == 1


# ------------------------------------------------------------------ directories


def test_directory_commit_and_overwrite(tmp_path: Path) -> None:
    """WP-1.7 AC6: a directory is built in a temporary sibling then renamed; an existing one is
    refused (unchanged) without overwrite and replaced with it."""
    with atomic_directory(tmp_path, "d", overwrite=False) as tmp:
        assert tmp.parent == tmp_path.resolve()
        assert tmp.name.startswith(".d.")
        (tmp / "a").write_bytes(b"1")
    assert names(tmp_path) == ["d"]
    with pytest.raises(TargetExistsError), atomic_directory(tmp_path, "d", overwrite=False) as tmp:
        (tmp / "a").write_bytes(b"2")
    assert (tmp_path / "d" / "a").read_bytes() == b"1"
    assert names(tmp_path) == ["d"]
    with atomic_directory(tmp_path, "d", overwrite=True, replaceable=any_dir) as tmp:
        (tmp / "b").write_bytes(b"3")
    assert names(tmp_path / "d") == ["b"]
    assert names(tmp_path) == ["d"]


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_directory_failure_leaves_nothing_and_keeps_existing(
    tmp_path: Path, exc_type: type[BaseException]
) -> None:
    """WP-1.7 AC6: a failure while filling a directory removes the temporary tree and leaves an
    existing target unchanged."""
    with atomic_directory(tmp_path, "d", overwrite=False) as tmp:
        (tmp / "a").write_bytes(b"1")
    expected: Any = exc_type if exc_type is KeyboardInterrupt else ProductWriteError
    with (  # noqa: PT012
        pytest.raises(expected),
        atomic_directory(tmp_path, "d", overwrite=True, replaceable=any_dir) as tmp,
    ):
        (tmp / "sub").mkdir()
        (tmp / "sub" / "partial").write_bytes(b"x")
        raise exc_type("boom")
    assert names(tmp_path) == ["d"]
    assert (tmp_path / "d" / "a").read_bytes() == b"1"


def test_directory_commit_failure_restores_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC6: if the second rename of an overwrite fails, the old directory is restored."""
    with atomic_directory(tmp_path, "d", overwrite=False) as tmp:
        (tmp / "a").write_bytes(b"1")
    real_rename = Path.rename

    def flaky(self: Path, target: Any) -> Path:
        if self.name.endswith(".tmp"):
            raise OSError("no")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with (
        pytest.raises(ProductWriteError),
        atomic_directory(tmp_path, "d", overwrite=True, replaceable=any_dir) as tmp,
    ):
        (tmp / "b").write_bytes(b"2")
    monkeypatch.undo()
    assert names(tmp_path) == ["d"]
    assert names(tmp_path / "d") == ["a"]


def test_directory_exists_after_wrong_race_is_reinspected(tmp_path: Path) -> None:
    """WP-1.7 AC6: a target created during the fill is refused without overwrite."""
    with pytest.raises(TargetExistsError), atomic_directory(tmp_path, "d", overwrite=False) as tmp:  # noqa: PT012
        (tmp / "x").write_bytes(b"1")
        (tmp_path / "d").mkdir()
        (tmp_path / "d" / "theirs").write_bytes(b"t")
    assert names(tmp_path) == ["d"]
    assert names(tmp_path / "d") == ["theirs"]


# ---------------------------------------------------------------------- readers


def test_untrusted_directory(tmp_path: Path) -> None:
    """WP-1.7 AC6: readers accept a real directory and refuse missing, file and symlink."""
    assert untrusted_directory(tmp_path, "store") == tmp_path.absolute()
    with pytest.raises(ProductNotFoundError):
        untrusted_directory(tmp_path / "nope", "store")
    (tmp_path / "f").write_bytes(b"x")
    with pytest.raises(UnsafePathError, match="not a directory"):
        untrusted_directory(tmp_path / "f", "store")
    if hasattr(os, "symlink"):
        (tmp_path / "l").symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(UnsafePathError, match="symlink"):
            untrusted_directory(tmp_path / "l", "store")


def test_open_untrusted_regular_file(tmp_path: Path) -> None:
    """WP-1.7 AC6: a regular file opens and reports the size of the file actually opened."""
    (tmp_path / "f").write_bytes(b"12345")
    handle, size = open_untrusted(tmp_path / "f", "thing")
    with handle:
        assert size == 5
        assert handle.read() == b"12345"
    with pytest.raises(ProductNotFoundError):
        open_untrusted(tmp_path / "missing", "thing")


@needs_symlink
def test_open_untrusted_refuses_symlink(tmp_path: Path) -> None:
    """WP-1.7 AC6: a symlink is refused, never followed."""
    (tmp_path / "f").write_bytes(b"x")
    (tmp_path / "l").symlink_to(tmp_path / "f")
    with pytest.raises(UnsafePathError, match="symlink"):
        open_untrusted(tmp_path / "l", "thing")
    with pytest.raises(UnsafePathError):
        read_untrusted(tmp_path / "l", "thing", 100)


def test_open_untrusted_refuses_directory_without_leaking(tmp_path: Path) -> None:
    """WP-1.7 AC6: a directory gives UnsafePathError (not a raw IsADirectoryError) and no
    descriptor leaks over many failing calls."""
    (tmp_path / "x").mkdir()
    with pytest.raises(UnsafePathError, match="not a regular file"):
        open_untrusted(tmp_path / "x", "f")
    before = open_fd_count()
    for _ in range(300):
        with pytest.raises(UnsafePathError):
            open_untrusted(tmp_path / "x", "f")
    assert open_fd_count() <= before + 2


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs")
def test_open_untrusted_refuses_fifo_promptly(tmp_path: Path) -> None:
    """WP-1.7 AC6: a FIFO is refused immediately (the call must not block waiting for a writer)
    and leaks no descriptor."""
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    before = open_fd_count()
    with deadline(5):
        for _ in range(20):
            with pytest.raises(UnsafePathError, match="not a regular file"):
                open_untrusted(fifo, "f")
            with pytest.raises(UnsafePathError):
                read_untrusted(fifo, "f", 10)
    assert open_fd_count() <= before + 2


def test_fdopen_failure_closes_descriptor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.7 AC6: if anything fails after the open, the descriptor is closed."""
    (tmp_path / "f").write_bytes(b"x")

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("fstat failed")

    monkeypatch.setattr(os, "fdopen", boom)
    before = open_fd_count()
    for _ in range(50):
        with pytest.raises(OSError, match="fstat failed"):
            open_untrusted(tmp_path / "f", "f")
    assert open_fd_count() <= before + 2


def test_read_untrusted_size_limit_boundary(tmp_path: Path) -> None:
    """WP-1.7 AC4/AC6: a file of exactly max_bytes is read; one byte more is refused."""
    (tmp_path / "f").write_bytes(b"x" * 10)
    assert read_untrusted(tmp_path / "f", "thing", 10) == b"x" * 10
    with pytest.raises(LimitExceededError):
        read_untrusted(tmp_path / "f", "thing", 9)
    (tmp_path / "e").write_bytes(b"")
    assert read_untrusted(tmp_path / "e", "thing", 1) == b""


def test_read_untrusted_file_that_grows_after_fstat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC4/AC6: a file that grows between fstat and read is still bounded: at most
    max_bytes + 1 bytes are read and LimitExceededError is raised."""
    (tmp_path / "f").write_bytes(b"x" * 50)
    real = fs.open_untrusted

    def lying(path: Path, what: str) -> Any:
        handle, _size = real(path, what)
        return handle, 5  # claims 5 bytes

    monkeypatch.setattr(fs, "open_untrusted", lying)
    with pytest.raises(LimitExceededError, match="larger than 10"):
        read_untrusted(tmp_path / "f", "thing", 10)


# ------------------------------------------------- WP-1.7h item 3: missing vs. inaccessible


@pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)
def test_permission_denied_is_access_error_not_not_found(tmp_path: Path) -> None:
    """WP-1.7h item 3: a path inside a directory that may not be searched is
    ProductAccessError (PermissionError as cause, path in the message), for the directory and
    the file opener alike; only a path that does not exist is ProductNotFoundError."""
    from orss.errors import ProductAccessError, ProductNotFoundError

    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "inside").mkdir()
    (locked / "file.bin").write_bytes(b"x")
    locked.chmod(0)
    try:
        with pytest.raises(ProductAccessError, match="inside") as caught_dir:
            untrusted_directory(locked / "inside", "store")
        with pytest.raises(ProductAccessError, match=r"file\.bin") as caught_file:
            open_untrusted(locked / "file.bin", "data file")
    finally:
        locked.chmod(0o755)
    assert isinstance(caught_dir.value.__cause__, PermissionError)
    assert isinstance(caught_file.value.__cause__, PermissionError)
    with pytest.raises(ProductNotFoundError):
        untrusted_directory(locked / "missing", "store")
    with pytest.raises(ProductNotFoundError):
        open_untrusted(locked / "missing", "data file")


def test_component_that_is_a_file_is_not_found_and_long_name_is_access_error(
    tmp_path: Path,
) -> None:
    """WP-1.7h item 3: ENOTDIR (a path component is a file) is ProductNotFoundError; a name
    over the system limit (ENAMETOOLONG) is ProductAccessError."""
    from orss.errors import ProductAccessError, ProductNotFoundError

    (tmp_path / "plain").write_bytes(b"x")
    with pytest.raises(ProductNotFoundError):
        untrusted_directory(tmp_path / "plain" / "child", "store")
    with pytest.raises(ProductNotFoundError):
        open_untrusted(tmp_path / "plain" / "child", "data file")
    long_name = tmp_path / ("a" * 5000)
    with pytest.raises(ProductAccessError):
        untrusted_directory(long_name, "store")
    with pytest.raises(ProductAccessError):
        open_untrusted(long_name, "data file")
