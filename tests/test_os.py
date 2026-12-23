"""WP-2.14e: `orss._os`, the one place where Windows and POSIX differ. Every test runs on both."""

import ast
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from orss import _os

SOURCES = Path(_os.__file__).parent

# Holds the lock of argv[1], says so in argv[2], and waits to be ended.
_HOLD = """
    import os, sys, time
    from pathlib import Path
    from orss import _os
    fd = _os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o644)
    _os.lock(fd, blocking=True)
    Path(sys.argv[2]).write_text("held", encoding="ascii")
    time.sleep(60)
"""


def _wait_for(condition: object, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():  # type: ignore[operator]
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def _free(path: Path) -> bool:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        return _os.lock(fd)
    finally:
        os.close(fd)


def test_locks_exclude_each_other_and_are_given_up_on_close(tmp_path: Path) -> None:
    path = tmp_path / "lock"
    first, second = (os.open(path, os.O_RDWR | os.O_CREAT, 0o644) for _ in range(2))
    try:
        assert _os.lock(first)
        assert not _os.lock(second)
        assert not _os.lock(second, shared=True)
        os.close(first)
        first = os.open(path, os.O_RDWR)
        assert _os.lock(second, shared=True)
        assert _os.lock(first, shared=True)
    finally:
        os.close(first)
        os.close(second)
    assert _free(path)


def test_a_locked_file_can_still_be_read_and_written(tmp_path: Path) -> None:
    """The pack cache writes how far a build is into the file whose lock the builder holds."""
    path = tmp_path / "lock"
    holder = _os.open(path, os.O_RDWR | os.O_CREAT, 0o644)  # binary on Windows
    try:
        assert _os.lock(holder)
        _os.pwrite(holder, b"0.5000\n", 0)
        reader = _os.open(path, os.O_RDONLY)
        try:
            assert _os.pread(reader, 16, 0) == b"0.5000\n"
        finally:
            os.close(reader)
    finally:
        os.close(holder)


def test_two_processes_one_lock_and_death_gives_it_up(tmp_path: Path) -> None:
    lock, said = tmp_path / "lock", tmp_path / "said"
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent(_HOLD), str(lock), str(said)])
    try:
        _wait_for(said.exists)
        assert not _free(lock)
    finally:
        holder.kill()
        holder.wait()
    _wait_for(lambda: _free(lock))


# closing ends a job object; a POSIX process group has nothing to close
_ENDS = ["terminate", "kill", *(["close"] if sys.platform == "win32" else [])]


@pytest.mark.parametrize("end", _ENDS)
def test_ending_a_group_leaves_no_process(tmp_path: Path, end: str) -> None:
    """Cancelling: the program and what it started are both gone. A lock each holds shows it."""
    inner, inner_said = tmp_path / "inner", tmp_path / "inner-said"
    outer, outer_said = tmp_path / "outer", tmp_path / "outer-said"
    start = f"""
        import subprocess, sys
        subprocess.Popen([sys.executable, "-c", {textwrap.dedent(_HOLD)!r},
                          {str(inner)!r}, {str(inner_said)!r}])
    """
    code = textwrap.dedent(start) + textwrap.dedent(_HOLD)
    fd = os.open(tmp_path / "given", os.O_RDWR | os.O_CREAT, 0o644)
    assert _os.lock(fd)
    with _os.open_append(tmp_path / "log") as log:
        # the lock argument ends up after the two paths, where the program ignores it
        group = _os.ProcessGroup(
            [sys.executable, "-c", code, str(outer), str(outer_said)], fd, log=log, cwd=tmp_path
        )
    try:
        _wait_for(lambda: inner_said.exists() and outer_said.exists())
        assert not _free(inner)
        getattr(group, end)()
        group.process.wait(timeout=60)
        _wait_for(lambda: _free(inner) and _free(outer))
    finally:
        group.kill()
        group.close()
        os.close(fd)


def test_a_started_program_holds_the_lock_it_was_given(tmp_path: Path) -> None:
    """The job's lock is held from before `spawn_with_lock` returns until the program ends."""
    lock, stop = tmp_path / "lock", tmp_path / "stop"
    code = """
        import sys, time
        from pathlib import Path
        from orss import _os
        _os.adopt_lock(int(sys.argv[3]), Path(sys.argv[1]))
        while not Path(sys.argv[2]).exists():
            time.sleep(0.02)
    """
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    assert _os.lock(fd)
    with _os.open_append(tmp_path / "log") as log:
        process = _os.spawn_with_lock(
            [sys.executable, "-c", textwrap.dedent(code), str(lock), str(stop)],
            fd,
            lock,
            log=log,
            cwd=tmp_path,
        )
    os.close(fd)
    try:
        assert not _free(lock), (tmp_path / "log").read_text(encoding="utf-8")
        assert _os.is_group_leader(process.pid)
    finally:
        stop.touch()
        process.wait(timeout=60)
    _wait_for(lambda: _free(lock))
    assert not _os.signal_group_leader(process.pid, force=True)


def test_the_log_is_appended_to_after_it_was_emptied(tmp_path: Path) -> None:
    """`worker.log` is kept short by truncating it while the job writes into it."""
    path = tmp_path / "log"
    code = """
        import os, sys, time
        from pathlib import Path
        os.write(1, b"x" * 1000)
        Path("first").touch()
        while not Path("go").exists():
            time.sleep(0.02)
        os.write(1, b"end")
    """
    with _os.open_append(path) as log:
        process = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(code)], stdout=log, cwd=tmp_path
        )
    _wait_for((tmp_path / "first").exists)
    os.truncate(path, 0)
    (tmp_path / "go").touch()
    assert process.wait(timeout=60) == 0
    assert path.read_bytes() == b"end"


def test_replacing_a_file_a_reader_has_open(tmp_path: Path) -> None:
    old, new = tmp_path / "state", tmp_path / "new"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    code = """
        import sys, time
        with open(sys.argv[1], "rb") as handle:
            print("open", flush=True)
            time.sleep(0.5)
    """
    reader = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(code), str(old)], stdout=subprocess.PIPE
    )
    assert reader.stdout is not None
    reader.stdout.readline()
    _os.replace(new, old)
    assert old.read_bytes() == b"new"
    reader.communicate(timeout=60)


def test_directory_descriptors(tmp_path: Path) -> None:
    root = _os.open(tmp_path, os.O_RDONLY | _os.O_DIRECTORY | _os.O_NOFOLLOW)
    try:
        _os.mkdir("sub", 0o755, dir_fd=root)
        sub = _os.open("sub", os.O_RDONLY | _os.O_DIRECTORY | _os.O_NOFOLLOW, dir_fd=root)
        try:
            fd = _os.open("a.tmp", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=sub)
            os.write(fd, b"line\n")
            _os.close(fd)
            _os.rename_at("a.tmp", "a", dir_fd=sub)
            assert _os.listdir(sub) == ["a"]
            assert _os.lstat("a", dir_fd=sub).st_size == 5  # binary: no line end was changed
            held, now = _os.fstat(sub), os.lstat(tmp_path / "sub")
            assert (held.st_dev, held.st_ino) == (now.st_dev, now.st_ino)
            _os.unlink("a", dir_fd=sub)
        finally:
            _os.close(sub)
        with pytest.raises(OSError, match=r".") as not_there:
            _os.open("missing", os.O_RDONLY, dir_fd=root)
        assert isinstance(not_there.value, FileNotFoundError)
    finally:
        _os.close(root)


def test_a_symbolic_link_is_refused(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "file").write_bytes(b"x")
    try:
        (tmp_path / "to-directory").symlink_to(tmp_path / "real", target_is_directory=True)
        (tmp_path / "to-file").symlink_to(tmp_path / "file")
    except OSError:
        pytest.skip("this account may not make symbolic links")
    for name, flags in (("to-directory", _os.O_DIRECTORY), ("to-file", 0)):
        with pytest.raises(OSError, match=r"."):
            _os.open(tmp_path / name, os.O_RDONLY | flags | _os.O_NOFOLLOW)


@pytest.mark.skipif(sys.platform != "win32", reason="junctions exist only on Windows")
def test_a_junction_is_refused(tmp_path: Path) -> None:  # pragma: no cover - Windows
    import _winapi

    (tmp_path / "real").mkdir()
    _winapi.CreateJunction(str(tmp_path / "real"), str(tmp_path / "junction"))  # type: ignore[attr-defined]
    with pytest.raises(OSError, match=r"."):
        _os.open(tmp_path / "junction", os.O_RDONLY | _os.O_DIRECTORY | _os.O_NOFOLLOW)


def test_the_machine_and_its_files(tmp_path: Path) -> None:
    assert _os.physical_memory_bytes() > 2**28
    assert _os.only_this_user_writes(tmp_path) is (
        os.name != "nt" or tmp_path.resolve().is_relative_to(Path.home().resolve())
    )


_ONLY_POSIX = {
    "O_DIRECTORY",
    "O_NOFOLLOW",
    "fchmod",
    "fork",
    "getpgid",
    "getpgrp",
    "getuid",
    "killpg",
    "mkfifo",
    "pread",
    "pwrite",
    "setsid",
    "sysconf",
}
_ONLY_POSIX_SIGNALS = {"SIGHUP", "SIGKILL", "SIGSTOP"}


def test_no_other_module_uses_what_one_system_lacks() -> None:
    """Imports and attributes that exist on one system only are in `orss._os` alone, so that
    every module imports on both. (CI also type-checks on both.)"""
    found = []
    for path in sorted(SOURCES.rglob("*.py")):
        if path == SOURCES / "_os.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = {a.name for a in node.names} & {"fcntl", "msvcrt", "resource", "pwd", "grp"}
                found += [f"{path.name}:{node.lineno} import {n}" for n in names]
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                module, name = node.value.id, node.attr
                if (module == "os" and name in _ONLY_POSIX) or (
                    module == "signal" and name in _ONLY_POSIX_SIGNALS
                ):
                    found.append(f"{path.name}:{node.lineno} {module}.{name}")
    assert not found


def test_source_files_are_opened_with_an_encoding() -> None:
    """Windows reads and writes text in its ANSI code page unless told otherwise, so every
    text-mode file access and subprocess in the library names its encoding."""
    found = []
    for path in sorted(SOURCES.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute):
                name, method = node.func.attr, True
            elif isinstance(node.func, ast.Name):
                name, method = node.func.id, False
            else:
                continue
            given = {k.arg for k in node.keywords}
            if "encoding" in given:
                continue
            count = len(node.args)
            mode = next(
                (
                    a.value
                    for a in [*node.args[0 if method else 1 :][:1]]
                    + [k.value for k in node.keywords if k.arg == "mode"]
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ),
                None,
            )
            text_mode = mode is not None and set(mode) <= set("rwxa+t")
            bare = (
                (method and name == "read_text" and count == 0)
                or (method and name == "write_text" and count == 1)
                or (name == "open" and text_mode)
                or (not method and name == "open" and count == 1 and "mode" not in given)
                or (name in ("run", "Popen", "check_output") and "text" in given)
            )
            if bare:
                found.append(f"{path.relative_to(SOURCES)}:{node.lineno} {name}")
    assert not found
