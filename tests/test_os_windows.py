"""WP-2.14e: what can be tried of Windows elsewhere. Every module is imported as Windows would
import it, and the Windows half of `orss._os` runs against stand-ins for the system calls.

This finds wrong names, types and logic, not what Windows itself does: the Windows workflow
does that. It does not run on Windows, where the real calls are tested.
"""

import ctypes
import errno
import importlib.util
import io
import os
import stat
import subprocess
import sys
import textwrap
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss import _fsutil, _os
from orss.errors import ProductWriteError
from orss.io import _fs as fs

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="stands in for Windows")

_IMPORT_ALL = """
import ctypes, importlib, os, pkgutil, signal, stat, subprocess, sys, types
import orss

names = [m.name for m in pkgutil.walk_packages(orss.__path__, "orss.")
         if not m.name.endswith("__main__")]
skipped = {}
for name in names:
    try:
        importlib.import_module(name)
    except ImportError as exc:  # an optional component that is not installed
        skipped[name] = exc

# now as on Windows: no POSIX-only modules or attributes, stand-ins for Windows' own
for name in [n for n in sys.modules if n == "orss" or n.startswith("orss.")]:
    del sys.modules[name]
for name in ("fcntl", "resource", "pwd", "grp", "termios"):
    sys.modules[name] = None
for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "getuid", "geteuid",
             "getpgid", "getpgrp", "killpg", "fork", "setsid", "sysconf", "pread", "pwrite",
             "fchmod", "fchown", "chown", "mkfifo", "statvfs", "register_at_fork", "waitpid"):
    if name != "waitpid" and hasattr(os, name):
        delattr(os, name)
os.O_BINARY = 0x8000
for name in ("SIGKILL", "SIGHUP", "SIGSTOP", "SIGCONT", "SIGUSR1"):
    if hasattr(signal, name):
        delattr(signal, name)
stat.IO_REPARSE_TAG_SYMLINK, stat.IO_REPARSE_TAG_MOUNT_POINT = 0xA000000C, 0xA0000003
subprocess.CREATE_NO_WINDOW, subprocess.CREATE_NEW_PROCESS_GROUP = 0x08000000, 0x200
sys.modules["msvcrt"] = types.ModuleType("msvcrt")
class Library:
    def __getitem__(self, name):
        return types.SimpleNamespace()
ctypes.WinDLL = lambda *a, **k: Library()
ctypes.WinError = lambda code=None: OSError(code)
ctypes.get_last_error = lambda: 0
sys.platform = "win32"

failed = []
for name in names:
    if name in skipped:
        continue
    try:
        importlib.import_module(name)
    except BaseException as exc:
        failed.append(f"{name}: {type(exc).__name__}: {exc}")
assert sys.modules["orss._os"].lock_argument(3) == "-1"
print("\\n".join(failed))
print(len(names) - len(skipped), "imported", file=sys.stderr)
sys.exit(1 if failed else 0)
"""


def test_every_module_imports_without_what_only_posix_has() -> None:
    done = subprocess.run(
        [sys.executable, "-c", _IMPORT_ALL], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert int(done.stderr.split()[-2]) > 200


class _Kernel:
    """Enough of kernel32, made from POSIX calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.error = 0
        self.jobs: list[int] = []
        self.broken = False
        self.consoles: set[int] = set()

    def __getitem__(self, name: str) -> Callable[..., Any]:
        behaviour = getattr(self, name)

        def function(*arguments: Any) -> Any:
            self.calls.append((name, arguments))
            return behaviour(*arguments)

        return function

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def LockFileEx(self, fd: int, flags: int, *_: Any) -> int:  # noqa: N802
        import fcntl

        operation = fcntl.LOCK_EX if flags & 0x2 else fcntl.LOCK_SH
        if flags & 0x1:
            operation |= fcntl.LOCK_NB
        if self.broken:
            self.error = 5
            return 0
        try:
            fcntl.flock(fd, operation)
        except BlockingIOError:
            self.error = 33
            return 0
        return 1

    def UnlockFileEx(self, fd: int, *_: Any) -> int:  # noqa: N802
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
        return 1

    def CreateFileW(self, path: str, *_: Any) -> int:  # noqa: N802
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)

    def OpenProcess(self, _access: int, _inherit: bool, pid: int) -> int:  # noqa: N802
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return 0
        return pid

    def WaitForSingleObject(self, pid: int, _ms: int) -> int:  # noqa: N802
        return 0x102 if self.OpenProcess(0, False, pid) else 0

    def TerminateProcess(self, pid: int, _code: int) -> int:  # noqa: N802
        os.kill(pid, 9)
        return 1

    def CloseHandle(self, _handle: int) -> int:  # noqa: N802
        return 1

    def CreateJobObjectW(self, *_: Any) -> int:  # noqa: N802
        return 77

    def SetInformationJobObject(self, _job: int, kind: int, limits: Any, size: int) -> int:  # noqa: N802
        assert (kind, size) == (9, ctypes.sizeof(limits._obj))
        assert limits._obj.basic.limit_flags == 0x2800  # ends all on close; may be left
        return 1

    def AssignProcessToJobObject(self, _job: int, pid: int) -> int:  # noqa: N802
        self.jobs.append(pid)
        return 1

    def TerminateJobObject(self, _job: int, _code: int) -> int:  # noqa: N802
        for pid in self.jobs:
            os.kill(pid, 9)
        return 1

    def GetConsoleMode(self, handle: int, _mode: Any) -> int:  # noqa: N802
        return int(handle in self.consoles)

    def CreateToolhelp32Snapshot(self, *_: Any) -> int:  # noqa: N802
        return 88

    def Thread32First(self, _snapshot: int, entry: Any) -> int:  # noqa: N802
        entry._obj.owner_process_id, entry._obj.thread_id = self.jobs[-1], 5
        return 1

    def Thread32Next(self, *_: Any) -> int:  # noqa: N802
        return 0

    def OpenThread(self, *_: Any) -> int:  # noqa: N802
        return 99

    def ResumeThread(self, _thread: int) -> int:  # noqa: N802
        return 0

    def GlobalMemoryStatusEx(self, status: Any) -> int:  # noqa: N802
        status._obj.total_physical = 16 << 30
        return 1


class _Os:
    """`os` as Windows' differs where the module looks."""

    O_BINARY = 0

    def __init__(self) -> None:
        self.junctions: set[Path] = set()
        self.busy = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def lstat(self, path: str | os.PathLike[str]) -> Any:
        info = os.lstat(path)
        tag = 0xA0000003 if Path(path) in self.junctions else 0
        fields = ("st_mode", "st_dev", "st_ino", "st_size")
        return types.SimpleNamespace(st_reparse_tag=tag, **{f: getattr(info, f) for f in fields})

    def replace(self, source: Any, target: Any) -> None:
        if self.busy:
            self.busy -= 1
            raise PermissionError(errno.EACCES, "in use")
        os.replace(source, target)  # noqa: PTH105 - os itself is stood in for


class _Subprocess:
    """`subprocess` that accepts Windows' creation flags and records them."""

    CREATE_NO_WINDOW, CREATE_NEW_PROCESS_GROUP = 0x0800_0000, 0x200

    def __init__(self) -> None:
        self.flags: list[int] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(subprocess, name)

    def Popen(self, command: list[str], *, creationflags: int = 0, **more: Any) -> Any:  # noqa: N802
        self.flags.append(creationflags)
        return subprocess.Popen(command, **more)


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> Any:
    kernel, fake_os, fake_subprocess = _Kernel(), _Os(), _Subprocess()
    msvcrt = types.ModuleType("msvcrt")
    msvcrt.get_osfhandle = lambda fd: fd  # type: ignore[attr-defined]
    msvcrt.open_osfhandle = lambda handle, _flags: handle  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_, **__: kernel, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda code=0: OSError(code, "error"), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: kernel.error, raising=False)
    for name in ("CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP"):
        monkeypatch.setattr(subprocess, name, getattr(_Subprocess, name), raising=False)
    monkeypatch.setattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C, raising=False)
    monkeypatch.setattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003, raising=False)
    spec = importlib.util.spec_from_file_location("orss_os_as_windows", _os.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        spec.loader.exec_module(module)
    module.os, module.subprocess = fake_os, fake_subprocess  # type: ignore[attr-defined]
    module.kernel, module.fake_os, module.flags = kernel, fake_os, fake_subprocess.flags
    return module


def test_the_windows_names_are_the_posix_names(windows: Any) -> None:
    assert windows.__all__ == _os.__all__
    assert [name for name in _os.__all__ if not hasattr(windows, name)] == []


def test_locks(windows: Any, tmp_path: Path) -> None:
    first, second = (os.open(tmp_path / "l", os.O_RDWR | os.O_CREAT, 0o644) for _ in range(2))
    try:
        assert windows.lock(first)
        assert not windows.lock(second, shared=True)
        windows.kernel.broken = True
        with pytest.raises(OSError, match="error"):
            windows.lock(second)
    finally:
        os.close(first)
        os.close(second)


def test_directory_descriptors(windows: Any, tmp_path: Path) -> None:
    read_directory = os.O_RDONLY | windows.O_DIRECTORY | windows.O_NOFOLLOW
    root = windows.open_root(tmp_path, read_directory)
    windows.close(root)
    top = windows.open(tmp_path, read_directory)
    assert top < 0
    windows.mkdir("sub", 0o755, dir_fd=top)
    sub = windows.open("sub", read_directory, dir_fd=top)
    fd = windows.open("a.tmp", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=sub)
    os.write(fd, b"x")
    windows.close(fd)
    windows.rename_at("a.tmp", "a", dir_fd=sub)
    assert windows.listdir(sub) == ["a"]
    assert windows.lstat("a", dir_fd=sub).st_size == 1
    assert windows.fstat(sub).st_ino == (tmp_path / "sub").stat().st_ino
    windows.unlink("a", dir_fd=sub)

    # the directory swapped for another: refused at the next use
    (tmp_path / "sub").rename(tmp_path / "moved")
    (tmp_path / "sub").mkdir()
    with pytest.raises(OSError, match="moved or replaced"):
        windows.listdir(sub)
    windows.close(sub)
    with pytest.raises(OSError, match="not an open directory"):
        windows.close(sub)

    windows.fake_os.junctions.add(tmp_path / "sub")
    with pytest.raises(OSError, match="junction"):
        windows.open("sub", read_directory, dir_fd=top)
    with pytest.raises(OSError, match="junction"):
        windows.open("sub", os.O_RDONLY | windows.O_NOFOLLOW, dir_fd=top)
    (tmp_path / "file").touch()
    with pytest.raises(NotADirectoryError):
        windows.open("file", read_directory, dir_fd=top)
    windows.close(top)


def test_a_file_in_use_is_tried_again(windows: Any, tmp_path: Path) -> None:
    (tmp_path / "new").write_bytes(b"new")
    windows.fake_os.busy = 3
    windows.replace(tmp_path / "new", tmp_path / "old")
    assert (tmp_path / "old").read_bytes() == b"new"
    windows.rename(tmp_path / "old", tmp_path / "other")
    windows.remove_tree(tmp_path / "missing", ignore_errors=True)
    with pytest.raises(FileNotFoundError):
        windows.remove_tree(tmp_path / "missing")


def test_the_log_is_opened_by_the_system_call(windows: Any, tmp_path: Path) -> None:
    with windows.open_append(tmp_path / "log") as log:
        log.write(b"a")
    assert (tmp_path / "log").read_bytes() == b"a"
    (name, arguments), *_ = windows.kernel.calls
    assert name == "CreateFileW"
    assert arguments[1] == 0x100004  # append data and synchronize, not write


# takes the lock of argv[1] as a worker would, unless told to end at once
_WORKER = """
import fcntl, os, sys, time
if sys.argv[2] == "end":
    sys.exit(3)
if sys.argv[2] == "lock":
    fd = os.open(sys.argv[1], os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
time.sleep(60)
"""


@pytest.mark.parametrize("behaviour", ["lock", "end", "idle"])
def test_a_worker_counts_as_started_once_it_holds_the_lock(
    windows: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, behaviour: str
) -> None:
    path = tmp_path / "worker.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    assert windows.lock(fd)
    monkeypatch.setattr(windows, "_START_WAIT_S", 2.0)
    command = [sys.executable, "-c", textwrap.dedent(_WORKER), str(path), behaviour]
    with windows.open_append(tmp_path / "log") as log:
        if behaviour == "lock":
            process = windows.spawn_with_lock(command, fd, path, log=log, cwd=tmp_path)
            assert not windows.lock(fd)
            assert windows.is_group_leader(process.pid)
            assert windows.signal_group_leader(process.pid, force=True)
            process.wait()
            assert not windows.is_group_leader(process.pid)
            assert not windows.signal_group_leader(process.pid, force=False)
            windows.forget(process)
        else:
            said = "ended with status 3" if behaviour == "end" else "did not begin"
            with pytest.raises(OSError, match=said):
                windows.spawn_with_lock(command, fd, path, log=log, cwd=tmp_path)
    os.close(fd)
    assert windows.flags == [0x0900_0200]  # no window, own group, out of the parent's job
    assert command[-1] == behaviour


def test_a_job_is_in_its_job_object_before_it_runs(windows: Any, tmp_path: Path) -> None:
    with windows.open_append(tmp_path / "log") as log:
        group = windows.ProcessGroup(
            [sys.executable, "-c", "import time; time.sleep(60)"], 3, log=log, cwd=tmp_path
        )
    assert group.process.args[-1] == "-1"  # no lock to inherit
    called = windows.kernel.names()
    assert called.index("AssignProcessToJobObject") < called.index("ResumeThread")
    assert windows.flags == [0x0800_0204]  # suspended until assigned
    group.terminate()
    assert group.process.wait(timeout=30) != 0
    group.close()
    group.close()
    group.kill()
    assert windows.kernel.names().count("TerminateJobObject") == 1


def test_the_rest(windows: Any, tmp_path: Path) -> None:
    assert windows.physical_memory_bytes() == 16 << 30
    windows.utf8_output()
    assert windows.only_this_user_writes(Path.home())
    assert not windows.only_this_user_writes(Path("/"))
    fd = os.open(tmp_path / "f", os.O_RDWR | os.O_CREAT, 0o644)
    windows.pwrite(fd, b"abc", 0)
    assert windows.pread(fd, 2, 1) == b"bc"
    assert windows.release_for_move(fd)
    held = windows.adopt_lock(-1, tmp_path / "f")
    assert held >= 0
    assert windows.lock_argument(held) == "-1"
    os.close(held)
    windows.take_lock(os.open(tmp_path / "f", os.O_RDWR))
    with pytest.raises(OSError, match="cannot fork"):
        windows.fork_sleeper(1)
    try:
        raise ValueError
    except ValueError as exc:
        windows.release_frames(exc)
    watcher = windows.spawn_watcher("import sys; sys.stdin.read()", "x")
    watcher.communicate(timeout=30)
    time.sleep(0)


def test_the_single_instance_lock_really_locks(
    windows: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_fsutil, "_os", windows)
    held = _fsutil.try_lock(tmp_path / "studio.lock")
    assert held is not None
    assert _fsutil.try_lock(tmp_path / "studio.lock") is None
    os.close(held)
    again = _fsutil.try_lock(tmp_path / "studio.lock")
    assert again is not None
    os.close(again)
    assert windows.kernel.names().count("LockFileEx") == 3


def test_what_the_dataset_build_asks(windows: Any, tmp_path: Path) -> None:
    assert windows.process_alive(os.getpid())
    assert not windows.process_alive(999_999_999)
    assert not windows.process_alive(0)
    windows.kernel.error = 5  # no handle, and access denied: another user's
    assert windows.process_alive(999_999_999)
    assert windows.ended_by(0) is None
    assert windows.ended_by(1) is None
    assert windows.ended_by(0xC0000005) == "exit code 0xC0000005"
    assert windows.run_apart([sys.executable, "-c", "raise SystemExit(3)"], dict(os.environ)) == 3
    (tmp_path / "a").write_bytes(b"a")
    windows.clone_or_copy(str(tmp_path / "a"), str(tmp_path / "b"))
    assert (tmp_path / "b").read_bytes() == b"a"
    assert not windows.others_can_read(Path.home())
    assert windows.others_can_read(Path("/"))
    fd = os.open(tmp_path / "b", os.O_RDWR)
    windows.remove_locked(fd, tmp_path / "b")
    assert not (tmp_path / "b").exists()


def test_paths_in_messages(windows: Any) -> None:
    path = r"C:\Users\me\jobs"
    assert windows.shown(path) == "'" + path + "'"
    for said in (repr(path + r"\j1"), path + r"\j1", "C:/Users/me/jobs/j1"):
        assert "<jobs>" in windows.replace_path(said, path, "<jobs>"), said
        assert "Users" not in windows.replace_path(said, path, "<jobs>")
    assert _os.shown(Path("/a")) == "'/a'"


@pytest.mark.parametrize("obstruct", ["file", "link", "empty directory"])
def test_the_old_product_survives_what_appears_between_the_renames(
    windows: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, obstruct: str
) -> None:
    """Windows says "exists" whatever holds the name: the backup must not be taken for
    superseded."""
    with fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=_any) as tmp:
        (tmp / "who").write_text("OLD")
    target = tmp_path / "t"
    real_rename = Path.rename

    def rename(self: Path, to: Path) -> Path:
        if os.path.lexists(to):
            raise FileExistsError(errno.EEXIST, "exists", str(to))
        result = real_rename(self, to)
        if str(to).endswith(".old"):  # just moved the old one aside
            if obstruct == "file":
                target.write_text("x")
            elif obstruct == "link":
                target.symlink_to(tmp_path)
            else:
                target.mkdir()
        return result

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(fs._os, "directory_in_the_way", windows.directory_in_the_way)
    with (
        pytest.raises(ProductWriteError, match="kept at"),
        fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=_any) as tmp,
    ):
        (tmp / "who").write_text("NEW")
    monkeypatch.undo()
    (backup,) = tmp_path.glob(".t.*.old")
    assert (backup / "who").read_text() == "OLD"


def test_what_held_the_name_and_is_already_gone_is_tried_again(
    windows: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another writer moved its product on before it could be looked at: retry, do not fail."""
    with fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=_any) as tmp:
        (tmp / "who").write_text("OLD")
    real_rename = Path.rename
    refused: list[Path] = []

    def rename(self: Path, to: Path) -> Path:
        if self.name.endswith(".tmp") and not refused:
            refused.append(self)
            raise FileExistsError(errno.EEXIST, "exists", str(to))
        return real_rename(self, to)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(fs._os, "directory_in_the_way", windows.directory_in_the_way)
    with fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=_any) as tmp:
        (tmp / "who").write_text("NEW")
    monkeypatch.undo()
    assert refused
    assert (tmp_path / "t" / "who").read_text() == "NEW"
    assert [path.name for path in tmp_path.iterdir()] == ["t"]


@pytest.mark.parametrize("failure", ["resume", "no thread", "open"])
def test_a_job_that_cannot_be_resumed_is_an_error_not_a_job_that_never_ends(
    windows: Any, tmp_path: Path, failure: str
) -> None:
    name, answer = {
        "resume": ("_resume_thread", 0xFFFFFFFF),
        "open": ("_open_thread", 0),
        "no thread": ("_first_thread", 0),
    }[failure]
    setattr(windows, name, lambda *_: answer)
    with (tmp_path / "log").open("wb") as log, (tmp_path / "lock").open("wb") as lock:
        command = [sys.executable, "-c", "import time; time.sleep(60)"]
        with pytest.raises(OSError, match=r"error|resume"):
            windows.ProcessGroup(command, lock.fileno(), log=log, cwd=tmp_path)
    (pid,) = windows.kernel.jobs
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_only_a_console_has_a_person_to_ask(
    windows: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``isatty`` says yes to NUL there."""
    with (tmp_path / "nul").open("w+") as stream:
        monkeypatch.setattr(stream, "isatty", lambda: True, raising=False)
        monkeypatch.setattr(sys, "stdin", stream)
        assert not windows.person_to_ask()
        windows.kernel.consoles.add(stream.fileno())
        assert windows.person_to_ask()
    assert not windows.person_to_ask()  # closed
    monkeypatch.setattr(sys, "stdin", None)
    assert not windows.person_to_ask()


def test_a_junction_is_a_link(windows: Any) -> None:
    for tag, linked in ((0xA0000003, True), (0xA000000C, True), (0, False)):
        info = types.SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=tag)
        assert windows.is_link(info) is linked


def test_utf8_output_keeps_how_errors_are_handled(
    windows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = io.BytesIO()
    stream = io.TextIOWrapper(written, encoding="ascii", errors="backslashreplace")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    windows.utf8_output()
    stream.write("\udcff")
    stream.flush()
    assert written.getvalue() == b"\\udcff"


def test_touching_a_marker(windows: Any, tmp_path: Path) -> None:
    marker = tmp_path / "asked"
    windows.touch(marker)
    os.utime(marker, (0, 0))
    windows.touch(marker)
    assert marker.stat().st_mtime > 0
    (tmp_path / "link").symlink_to(marker)
    with pytest.raises(OSError, match="link"):
        windows.touch(tmp_path / "link")


def test_a_directory_in_the_way(windows: Any, tmp_path: Path) -> None:
    exists = FileExistsError(errno.EEXIST, "exists")
    (tmp_path / "full" / "inner").mkdir(parents=True)
    assert windows.directory_in_the_way(exists, tmp_path / "full")
    assert not windows.directory_in_the_way(exists, tmp_path / "missing")
    assert not windows.directory_in_the_way(PermissionError(errno.EACCES, "no"), tmp_path / "full")


def _any(_path: Path) -> str | None:
    return None


def test_a_command_to_paste_has_the_quotes_its_terminal_knows(windows: Any) -> None:
    # the real one, on any system
    windows.subprocess.list2cmdline = subprocess.list2cmdline
    words = ["orss", "check", "my files\\park.yaml"]
    assert windows.command_line(words) == 'orss check "my files\\park.yaml"'
    assert _os.command_line(["orss", "check", "my files/a.yaml"]) == "orss check 'my files/a.yaml'"
