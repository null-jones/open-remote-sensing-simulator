"""What differs between Windows and POSIX, so that no other module branches on the platform.

On macOS and Linux every function here is the plain system call the callers made before (looked
up on each call). On Windows (x64) the same names give the closest thing Windows has, and where
that is a weaker promise it is said here and in ``docs/guides/running.md``:

* **Directory descriptors** do not exist. A "directory descriptor" is a negative number standing
  for a path and the identity the directory had when it was opened. Every use checks first that
  the path is still that directory and not a symbolic link or junction, then acts by path. A
  directory swapped *between* the check and the use is not caught, which POSIX does catch. Only
  someone who can write the directory can do that; ORSS trusts the user's own files.
* **Symbolic links and junctions** are refused by checking before opening, with the same gap.
* **Locks** (``LockFileEx``) are as strong as ``flock``, but a child process cannot inherit one:
  the worker takes its job's lock itself, and the job counts as running only once it has.
* **Processes** of a job are held in a job object. Cancelling, and the death of the supervisor,
  end all of them at once; there is no polite first signal, and nothing a job started survives
  it.
* **Replacing or removing a file that another process has open** fails for a moment on Windows,
  so it is retried for up to about two seconds.
* **Who may write a file** is not asked of the access control list: a file counts as only the
  user's if it lies under the user's home directory.
"""

# This module is the layer of system calls, which pathlib cannot say.
# ruff: noqa: PTH102, PTH105, PTH108, PTH112, PTH208

import contextlib
import ctypes
import errno
import gc
import io
import itertools
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, BinaryIO

__all__ = [
    "O_CLOEXEC",
    "O_DIRECTORY",
    "O_NOFOLLOW",
    "ProcessGroup",
    "adopt_lock",
    "allow_restart",
    "can_be_thrifty",
    "clone_or_copy",
    "close",
    "command_line",
    "directory_in_the_way",
    "ended_by",
    "entry_stat",
    "forget",
    "fork_sleeper",
    "fstat",
    "is_group_leader",
    "is_link",
    "is_link_path",
    "is_thrifty",
    "kill_self",
    "large_blocks_are_kept",
    "listdir",
    "lock",
    "lock_argument",
    "lstat",
    "mkdir",
    "only_this_user_writes",
    "open",
    "open_append",
    "open_root",
    "others_can_read",
    "person_to_ask",
    "physical_memory_bytes",
    "pread",
    "process_alive",
    "pwrite",
    "release_for_move",
    "release_frames",
    "remove_file",
    "remove_locked",
    "remove_tree",
    "rename",
    "rename_at",
    "replace",
    "replace_path",
    "restart_thrifty",
    "run_apart",
    "shown",
    "signal_group_leader",
    "spawn_watcher",
    "spawn_with_lock",
    "stay_awake",
    "take_lock",
    "touch",
    "unlink",
    "utf8_output",
]

O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


if sys.platform != "win32":
    import fcntl

    O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
    O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

    def command_line(words: Sequence[str]) -> str:
        """``words`` as a user can paste them into a terminal."""
        return shlex.join(words)

    # ---------------------------------------------------------------- files and directories

    def open(
        path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        """``os.open``."""
        if dir_fd is None:
            return os.open(path, flags, mode)
        return os.open(path, flags, mode, dir_fd=dir_fd)

    def open_root(path: Path, flags: int) -> int:
        """The root directory of ``path``, opened."""
        return os.open("/", flags)

    def close(fd: int) -> None:
        """``os.close``."""
        os.close(fd)

    def fstat(fd: int) -> os.stat_result:
        """``os.fstat``."""
        return os.fstat(fd)

    def lstat(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> os.stat_result:
        """``os.lstat``."""
        return os.lstat(path) if dir_fd is None else os.lstat(path, dir_fd=dir_fd)

    def mkdir(name: str, mode: int, *, dir_fd: int) -> None:
        """``os.mkdir`` inside an open directory."""
        os.mkdir(name, mode, dir_fd=dir_fd)

    def unlink(name: str, *, dir_fd: int) -> None:
        """``os.unlink`` inside an open directory."""
        os.unlink(name, dir_fd=dir_fd)

    def listdir(fd: int) -> list[str]:
        """The names in an open directory."""
        return os.listdir(fd)

    def clone_or_copy(source: str, target: str) -> None:
        """A copy of its own, as a copy-on-write clone where the file system can (APFS; Btrfs
        and XFS through ``copy_file_range``)."""
        if sys.platform == "darwin":
            clone = getattr(ctypes.CDLL(None, use_errno=True), "clonefile", None)
            if clone is not None and clone(os.fsencode(source), os.fsencode(target), 0) == 0:
                return
        shutil.copy2(source, target)  # uses copy_file_range or sendfile on Linux

    def remove_locked(fd: int, path: Path) -> None:
        """Delete the locked file ``path`` and release its lock ``fd``, in the order that
        leaves no moment in which another process could lock a file about to be deleted."""
        path.unlink(missing_ok=True)
        os.close(fd)

    def others_can_read(path: Path) -> bool:
        """Whether the mode of ``path`` lets anyone but its owner at it.

        Raises:
            OSError: it cannot be asked.
        """
        return stat.S_IMODE(path.stat().st_mode) & 0o077 != 0

    def process_alive(pid: int) -> bool:
        """Whether a process with this id exists (signal 0)."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def run_apart(command: Sequence[str], env: Mapping[str, str]) -> int:
        """Run ``command`` to its end in a process group of its own, and send it this
        process's SIGHUP, SIGINT and SIGTERM, once each, whether they were sent here alone or
        typed at the terminal. Returns its exit code, negative for a signal."""
        child = subprocess.Popen(command, env=dict(env), process_group=0)  # noqa: S603

        def forward(number: int, _: object) -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, number)

        before = {}
        try:
            for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                if signal.getsignal(number) is not signal.SIG_IGN:  # nohup asks to be let be
                    before[number] = signal.signal(number, forward)
            return child.wait()
        finally:
            for number, handler in before.items():
                signal.signal(number, handler)

    def ended_by(code: int) -> str | None:
        """What ended a process with this exit code, or ``None`` if it ended by itself."""
        return signal.Signals(-code).name if code < 0 else None

    def touch(path: Path) -> None:
        """Set the time of change of ``path`` to now, creating it, never through a link."""
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            os.utime(descriptor)
        finally:
            os.close(descriptor)

    def directory_in_the_way(error: OSError, target: Path) -> bool:
        """Whether renaming a directory onto ``target`` failed because a directory with
        something in it is there. The error says so, and no look at ``target`` is taken: with
        concurrent writers it comes and goes."""
        return error.errno in (errno.ENOTEMPTY, errno.EEXIST)

    def is_link(info: os.stat_result) -> bool:
        """Whether a status taken without following links is that of a link."""
        return stat.S_ISLNK(info.st_mode)

    def is_link_path(path: Path) -> bool:
        """``Path.is_symlink``."""
        return path.is_symlink()

    def remove_file(path: Path, *, missing_ok: bool = False) -> None:
        """``Path.unlink``."""
        path.unlink(missing_ok=missing_ok)

    def entry_stat(entry: "os.DirEntry[str]") -> os.stat_result:
        """The status of a directory entry, not following a link."""
        return entry.stat(follow_symlinks=False)

    def shown(path: object) -> str:
        """``path`` quoted, as a message shows it."""
        return repr(str(path))

    def replace_path(text: str, path: str, name: str) -> str:
        """``text`` with every mention of ``path`` replaced by ``name``."""
        return text.replace(path, name)

    def rename_at(source: str, target: str, *, dir_fd: int) -> None:
        """Rename ``source`` over ``target`` inside an open directory."""
        os.rename(source, target, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)

    def replace(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        dir_fd: int | None = None,
    ) -> None:
        """``os.replace``, both names inside ``dir_fd`` when it is given."""
        if dir_fd is None:
            os.replace(source, target)
        else:
            os.replace(source, target, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)

    def rename(source: Path, target: Path) -> None:
        """``Path.rename``."""
        source.rename(target)

    def remove_tree(path: str | os.PathLike[str], *, ignore_errors: bool = False) -> None:
        """``shutil.rmtree``."""
        if ignore_errors:
            shutil.rmtree(path, ignore_errors=True)
        else:
            shutil.rmtree(path)

    def release_frames(exc: BaseException) -> None:
        """Nothing to do: an open or mapped file does not stop its removal here."""

    def pread(fd: int, size: int, offset: int) -> bytes:
        """``os.pread``."""
        return os.pread(fd, size, offset)

    def pwrite(fd: int, data: bytes, offset: int) -> None:
        """``os.pwrite``."""
        os.pwrite(fd, data, offset)

    def open_append(path: Path) -> BinaryIO:
        """``path`` opened so that every write, of any process given it, goes to the end."""
        return path.open("ab")

    # ---------------------------------------------------------------- locks

    def lock(fd: int, *, shared: bool = False, blocking: bool = False) -> bool:
        """Take an ``flock`` on the open file ``fd``; False if it is held elsewhere and not
        ``blocking``. Closing the descriptor, or the death of its process, releases it.

        Raises:
            OSError: the file cannot be locked (for example ``ENOTSUP``, ``ENOLCK``).
        """
        operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:
            operation |= fcntl.LOCK_NB
        while True:
            try:
                fcntl.flock(fd, operation)
                return True
            except InterruptedError:
                continue
            except OSError as exc:
                if not blocking and exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                    return False
                raise

    def take_lock(fd: int) -> None:
        """Lock a file that nothing else should be holding.

        Raises:
            BlockingIOError: something is.
        """
        if not lock(fd):
            raise BlockingIOError(errno.EAGAIN, "the lock is held")

    def release_for_move(fd: int) -> bool:
        """Close ``fd`` if the file it holds could not otherwise be moved or removed; True if
        it was closed. Here it need not be."""
        return False

    # ---------------------------------------------------------------- processes

    def spawn_with_lock(
        command: Sequence[str], fd: int, lock_path: Path, *, log: IO[bytes], cwd: Path
    ) -> "subprocess.Popen[bytes]":
        """Start ``command`` in a session of its own, outliving this process, holding the lock
        that ``fd`` holds on ``lock_path``. ``lock_argument(fd)`` is appended to the command;
        the started program gets its lock with :func:`adopt_lock`."""
        return subprocess.Popen(  # noqa: S603 - the callers' fixed commands
            [*command, lock_argument(fd)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            pass_fds=(fd,),
            start_new_session=True,
        )

    def lock_argument(fd: int) -> str:
        """What tells a started program which lock it was given."""
        return str(fd)

    def adopt_lock(fd: int, lock_path: Path) -> int:
        """The descriptor holding the lock a program was started with."""
        return fd

    def spawn_watcher(code: str, argument: str) -> "subprocess.Popen[bytes]":
        """Run the Python program ``code`` apart from this process's session, its standard
        input a pipe from here."""
        return subprocess.Popen(  # noqa: S603 - our interpreter and a fixed program
            [sys.executable, "-I", "-S", "-c", code, argument],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    class ProcessGroup:
        """A started program and whatever it starts: a process group led by it."""

        def __init__(self, command: Sequence[str], fd: int, *, log: IO[bytes], cwd: Path) -> None:
            self.process = subprocess.Popen(  # noqa: S603 - the callers' fixed commands
                [*command, lock_argument(fd)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                pass_fds=(fd,),
                start_new_session=True,
            )

        def _signal(self, number: int) -> None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.process.pid, number)

        def terminate(self) -> None:
            """Ask the group to end (SIGTERM)."""
            self._signal(signal.SIGTERM)

        def kill(self) -> None:
            """End the group (SIGKILL)."""
            self._signal(signal.SIGKILL)

        def close(self) -> None:
            """Nothing to release."""

    def forget(process: "subprocess.Popen[bytes]") -> None:
        """Let go of a started program that outlives this one: no warning that it still runs,
        and no zombie."""

        def reap(pid: int) -> None:
            with contextlib.suppress(ChildProcessError, OSError):
                os.waitpid(pid, 0)

        process.returncode = 0
        threading.Thread(target=reap, args=(process.pid,), daemon=True).start()

    def is_group_leader(pid: int) -> bool:
        """True if ``pid`` is a live process that leads its own process group (a recorded pid
        that is not one is a reused pid and is left alone)."""
        if pid <= 1:
            return False
        try:
            return os.getpgid(pid) == pid
        except (ProcessLookupError, PermissionError):
            return False

    def signal_group_leader(pid: int, *, force: bool) -> bool:
        """SIGTERM (with ``force`` SIGKILL) the group led by ``pid``; False, and nothing sent,
        when ``pid`` is not a live group leader or leads this process's own group."""
        if not is_group_leader(pid) or pid == os.getpgrp():
            return False
        try:
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return False
        return True

    def kill_self() -> None:
        """End this process at once, as if from outside."""
        os.kill(os.getpid(), signal.SIGKILL)

    def fork_sleeper(seconds: float) -> int:
        """Fork a process that sleeps in a session of its own, holding every descriptor."""
        pid = os.fork()
        if pid == 0:  # pragma: no cover - runs in the forked child
            os.setsid()
            time.sleep(seconds)
            os._exit(0)
        return pid

    # ---------------------------------------------------------------- the machine

    def utf8_output() -> None:
        """Nothing to do: output is written in the locale's encoding, UTF-8 as a rule."""

    def person_to_ask() -> bool:
        """Whether standard input is a terminal, where a question reaches someone."""
        return sys.stdin is not None and sys.stdin.isatty()

    def physical_memory_bytes() -> int:
        """The machine's memory.

        Raises:
            OSError, ValueError: it cannot be told.
        """
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")

    def only_this_user_writes(path: Path) -> bool:
        """Whether ``path`` belongs to this user (or root) and nobody else may write it."""
        try:
            status = path.stat()
        except OSError:
            return False
        others = stat.S_IWGRP | stat.S_IWOTH
        return status.st_uid in (os.getuid(), 0) and not status.st_mode & others

else:  # pragma: no cover - measured by the Windows CI job only
    import msvcrt
    from ctypes import wintypes

    O_DIRECTORY = 0x1000_0000
    """Private to this module: ``open`` with it gives a directory descriptor."""
    O_NOFOLLOW = 0x2000_0000
    """Private to this module: ``open`` with it refuses a symbolic link or junction."""

    _LINK_TAGS = (stat.IO_REPARSE_TAG_SYMLINK, stat.IO_REPARSE_TAG_MOUNT_POINT)
    _directories: dict[int, tuple[Path, os.stat_result]] = {}
    _numbers = itertools.count(-1000, -1)
    _RETRY_WAITS_S = (0.001, 0.002, 0.005, 0.01, 0.02, *(0.05,) * 40)

    def command_line(words: Sequence[str]) -> str:
        """``words`` as a user can paste them into a terminal: single quotes mean nothing to
        the command prompt."""
        return subprocess.list2cmdline(words)

    def _retrying[T](action: Callable[[], T]) -> T:
        """``action``, tried again while Windows says another handle is in the way."""
        for wait in _RETRY_WAITS_S:
            try:
                return action()
            except PermissionError:
                time.sleep(wait)
        return action()

    def is_link(info: os.stat_result) -> bool:
        """Whether a status taken without following links is that of a symbolic link or a
        junction, which needs no privilege to make and is not ``S_ISLNK``."""
        return stat.S_ISLNK(info.st_mode) or info.st_reparse_tag in _LINK_TAGS

    def _register(path: Path) -> int:
        info = os.lstat(path)
        if is_link(info):
            raise OSError(errno.ELOOP, "a symbolic link or junction", str(path))
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, "not a directory", str(path))
        number = next(_numbers)
        _directories[number] = (path, info)
        return number

    def _at(name: str | os.PathLike[str], dir_fd: int | None) -> Path:
        """``name`` inside the directory ``dir_fd``, after checking that the directory's path
        still is that directory."""
        if dir_fd is None:
            return Path(name)
        path, opened = _directories[dir_fd]
        now = os.lstat(path)
        if is_link(now) or (now.st_dev, now.st_ino) != (opened.st_dev, opened.st_ino):
            raise OSError(errno.ELOOP, "the directory was moved or replaced", str(path))
        return path / name

    def open(
        path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        """``os.open``, always binary; ``O_DIRECTORY`` and ``O_NOFOLLOW`` of this module work."""
        target = _at(path, dir_fd)
        if flags & O_DIRECTORY:
            return _register(target.absolute())
        if flags & O_NOFOLLOW:
            try:
                info = os.lstat(target)
            except FileNotFoundError:
                pass
            else:
                if is_link(info):
                    raise OSError(errno.ELOOP, "a symbolic link or junction", str(target))
        real = (flags & ~(O_NOFOLLOW | O_DIRECTORY)) | os.O_BINARY
        if os.path.isdir(target):  # refused at once: waiting would not help
            return os.open(target, real, mode)
        return _retrying(lambda: os.open(target, real, mode))

    def open_root(path: Path, flags: int) -> int:
        """The root directory of ``path`` (its drive or share), opened."""
        return _register(Path(path.anchor))

    def close(fd: int) -> None:
        """``os.close``, or let go of a directory descriptor."""
        if fd < 0:
            if _directories.pop(fd, None) is None:
                raise OSError(errno.EBADF, "not an open directory")
        else:
            os.close(fd)

    def fstat(fd: int) -> os.stat_result:
        """``os.fstat``; for a directory, what it was when opened."""
        return _directories[fd][1] if fd < 0 else os.fstat(fd)

    def lstat(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> os.stat_result:
        """``os.lstat``."""
        return os.lstat(_at(path, dir_fd))

    def mkdir(name: str, mode: int, *, dir_fd: int) -> None:
        """``os.mkdir`` inside an open directory."""
        os.mkdir(_at(name, dir_fd), mode)

    def unlink(name: str, *, dir_fd: int) -> None:
        """``os.unlink`` inside an open directory."""
        os.unlink(_at(name, dir_fd))

    def listdir(fd: int) -> list[str]:
        """The names in an open directory."""
        return os.listdir(_at(".", fd))

    def rename_at(source: str, target: str, *, dir_fd: int) -> None:
        """Rename ``source`` over ``target`` inside an open directory."""
        replace(_at(source, dir_fd), _at(target, dir_fd))

    def replace(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        dir_fd: int | None = None,
    ) -> None:
        """``os.replace``, tried again while either name is open elsewhere."""
        src, dst = _at(source, dir_fd), _at(target, dir_fd)
        _retrying(lambda: os.replace(src, dst))

    def rename(source: Path, target: Path) -> None:
        """``Path.rename``, tried again while a file below is open elsewhere."""
        _retrying(lambda: source.rename(target))

    def is_link_path(path: Path) -> bool:
        """Whether ``path`` is a symbolic link or a junction; False if it cannot be told."""
        try:
            return is_link(os.lstat(path))
        except (OSError, ValueError):
            return False

    def remove_file(path: Path, *, missing_ok: bool = False) -> None:
        """``Path.unlink``, tried again while the file is open elsewhere."""
        _retrying(lambda: path.unlink(missing_ok=missing_ok))

    def remove_tree(path: str | os.PathLike[str], *, ignore_errors: bool = False) -> None:
        """``shutil.rmtree``, tried again while a file in it is open or mapped."""
        gc.collect()  # a mapped array nothing refers to still holds its file until collected
        try:
            _retrying(lambda: shutil.rmtree(path))
        except OSError:
            if not ignore_errors:
                raise
            shutil.rmtree(path, ignore_errors=True)

    def release_frames(exc: BaseException) -> None:
        """Drop the local variables of the finished frames of ``exc``, whose mapped files
        would otherwise stop a directory from being removed."""
        traceback.clear_frames(exc.__traceback__)

    def pread(fd: int, size: int, offset: int) -> bytes:
        """Read at ``offset``. It moves the file position, so ``fd`` is one thread's."""
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, size)

    def pwrite(fd: int, data: bytes, offset: int) -> None:
        """Write at ``offset``. It moves the file position, so ``fd`` is one thread's."""
        os.lseek(fd, offset, os.SEEK_SET)
        os.write(fd, data)

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def _function(name: str, result: object, *arguments: object) -> Callable[..., int]:
        function = _kernel32[name]
        function.restype = result  # type: ignore[assignment]
        function.argtypes = arguments  # type: ignore[assignment]
        return function

    class _Overlapped(ctypes.Structure):
        _fields_ = (
            ("internal", ctypes.c_void_p),
            ("internal_high", ctypes.c_void_p),
            ("offset", wintypes.DWORD),
            ("offset_high", wintypes.DWORD),
            ("event", wintypes.HANDLE),
        )

    class _BasicLimits(ctypes.Structure):
        _fields_ = (
            ("per_process_user_time", ctypes.c_int64),
            ("per_job_user_time", ctypes.c_int64),
            ("limit_flags", wintypes.DWORD),
            ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t),
            ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority_class", wintypes.DWORD),
            ("scheduling_class", wintypes.DWORD),
        )

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = (
            ("basic", _BasicLimits),
            ("io_counters", ctypes.c_uint64 * 6),
            ("process_memory_limit", ctypes.c_size_t),
            ("job_memory_limit", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t),
            ("peak_job_memory", ctypes.c_size_t),
        )

    class _ThreadEntry(ctypes.Structure):
        _fields_ = (
            ("size", wintypes.DWORD),
            ("usage", wintypes.DWORD),
            ("thread_id", wintypes.DWORD),
            ("owner_process_id", wintypes.DWORD),
            ("base_priority", wintypes.LONG),
            ("delta_priority", wintypes.LONG),
            ("flags", wintypes.DWORD),
        )

    class _MemoryStatus(ctypes.Structure):
        _fields_ = (
            ("length", wintypes.DWORD),
            ("load", wintypes.DWORD),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_page_file", ctypes.c_uint64),
            ("available_page_file", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        )

    _HANDLE, _DWORD, _BOOL = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL
    _LPVOID, _LPCWSTR = wintypes.LPVOID, wintypes.LPCWSTR
    _overlapped = ctypes.POINTER(_Overlapped)
    _entry = ctypes.POINTER(_ThreadEntry)
    _close_handle = _function("CloseHandle", _BOOL, _HANDLE)
    _lock_file = _function(
        "LockFileEx", _BOOL, _HANDLE, _DWORD, _DWORD, _DWORD, _DWORD, _overlapped
    )
    _create_file = _function(
        "CreateFileW", _HANDLE, _LPCWSTR, _DWORD, _DWORD, _LPVOID, _DWORD, _DWORD, _HANDLE
    )
    _open_process = _function("OpenProcess", _HANDLE, _DWORD, _BOOL, _DWORD)
    _terminate_process = _function("TerminateProcess", _BOOL, _HANDLE, wintypes.UINT)
    _wait = _function("WaitForSingleObject", _DWORD, _HANDLE, _DWORD)
    _create_job = _function("CreateJobObjectW", _HANDLE, _LPVOID, _LPCWSTR)
    _set_job = _function("SetInformationJobObject", _BOOL, _HANDLE, ctypes.c_int, _LPVOID, _DWORD)
    _assign = _function("AssignProcessToJobObject", _BOOL, _HANDLE, _HANDLE)
    _terminate_job = _function("TerminateJobObject", _BOOL, _HANDLE, wintypes.UINT)
    _console_mode = _function("GetConsoleMode", _BOOL, _HANDLE, ctypes.POINTER(_DWORD))
    _snapshot = _function("CreateToolhelp32Snapshot", _HANDLE, _DWORD, _DWORD)
    _first_thread = _function("Thread32First", _BOOL, _HANDLE, _entry)
    _next_thread = _function("Thread32Next", _BOOL, _HANDLE, _entry)
    _open_thread = _function("OpenThread", _HANDLE, _DWORD, _BOOL, _DWORD)
    _resume_thread = _function("ResumeThread", _DWORD, _HANDLE)
    _memory_status = _function("GlobalMemoryStatusEx", _BOOL, ctypes.POINTER(_MemoryStatus))

    def _failed() -> OSError:
        return ctypes.WinError(ctypes.get_last_error())

    def open_append(path: Path) -> BinaryIO:
        """``path`` opened so that every write, of any process given it, goes to the end
        (``FILE_APPEND_DATA``; the C library's append mode is this process's alone)."""
        append, synchronize, share_all, open_always = 0x0004, 0x0010_0000, 0x7, 4
        handle = _create_file(
            str(path), append | synchronize, share_all, None, open_always, 0x80, None
        )
        if handle in (None, wintypes.HANDLE(-1).value):
            raise _failed()
        fd = msvcrt.open_osfhandle(handle, os.O_APPEND | os.O_BINARY)
        return os.fdopen(fd, "ab")

    # ---------------------------------------------------------------- locks

    _LOCK_AT_HIGH = 0x4000_0000
    """The one byte locked lies far beyond any content: a lock here also forbids reading the
    bytes it covers."""

    def lock(fd: int, *, shared: bool = False, blocking: bool = False) -> bool:
        """``flock``'s meaning on one byte of the open file ``fd`` (``LockFileEx``).

        Raises:
            OSError: the file cannot be locked.
        """
        fail_immediately, exclusive = 0x1, 0x2
        flags = (0 if shared else exclusive) | (0 if blocking else fail_immediately)
        where = _Overlapped(offset_high=_LOCK_AT_HIGH)
        if _lock_file(msvcrt.get_osfhandle(fd), flags, 0, 1, 0, ctypes.byref(where)):
            return True
        error = ctypes.get_last_error()
        if not blocking and error in (33, 997):  # lock violation, I/O pending
            return False
        raise ctypes.WinError(error)

    def take_lock(fd: int) -> None:
        """Lock a file, waiting out whoever is only asking whether it is locked."""
        lock(fd, blocking=True)

    def release_for_move(fd: int) -> bool:
        """Close ``fd``: a directory with an open file in it cannot be moved or removed."""
        os.close(fd)
        return True

    # ---------------------------------------------------------------- processes

    _NO_WINDOW = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    _BREAKAWAY = 0x0100_0000
    _SUSPENDED = 0x0000_0004
    _START_WAIT_S = 60.0

    def _popen(
        command: Sequence[str], *, flags: int, log: IO[bytes] | None, cwd: Path | None
    ) -> "subprocess.Popen[bytes]":
        return subprocess.Popen(  # noqa: S603 - the callers' fixed commands
            list(command),
            stdin=subprocess.DEVNULL if log is not None else subprocess.PIPE,
            stdout=log if log is not None else subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log is not None else subprocess.DEVNULL,
            cwd=cwd,
            creationflags=flags,
        )

    def _popen_outliving(
        command: Sequence[str], *, log: IO[bytes] | None, cwd: Path | None
    ) -> "subprocess.Popen[bytes]":
        """Start a program that ends with neither this process, its console nor, where the job
        this process is in allows it, its job."""
        try:
            return _popen(command, flags=_NO_WINDOW | _BREAKAWAY, log=log, cwd=cwd)
        except PermissionError:  # the job does not let its processes leave
            return _popen(command, flags=_NO_WINDOW, log=log, cwd=cwd)

    def _is_locked(path: Path) -> bool:
        fd = os.open(path, os.O_RDWR)
        try:
            return not lock(fd)
        finally:
            os.close(fd)

    def spawn_with_lock(
        command: Sequence[str], fd: int, lock_path: Path, *, log: IO[bytes], cwd: Path
    ) -> "subprocess.Popen[bytes]":
        """Start ``command``, outliving this process, and return once it holds the lock of
        ``lock_path``. The lock ``fd`` holds is given up first: a child cannot inherit one.

        Raises:
            OSError: it could not be started, or did not take the lock.
        """
        unlock = _function("UnlockFileEx", _BOOL, _HANDLE, _DWORD, _DWORD, _DWORD, _overlapped)
        where = _Overlapped(offset_high=_LOCK_AT_HIGH)
        if not unlock(msvcrt.get_osfhandle(fd), 0, 1, 0, ctypes.byref(where)):
            raise _failed()
        process = _popen_outliving([*command, lock_argument(fd)], log=log, cwd=cwd)
        deadline = time.monotonic() + _START_WAIT_S
        while not _is_locked(lock_path):
            if process.poll() is not None:
                raise OSError(f"it ended with status {process.returncode} before it began")
            if time.monotonic() > deadline:
                process.kill()
                process.wait()
                raise OSError(f"it did not begin within {_START_WAIT_S:g} s")
            time.sleep(0.01)
        return process

    def lock_argument(fd: int) -> str:
        """What tells a started program which lock it was given: none, it takes it itself."""
        return "-1"

    def adopt_lock(fd: int, lock_path: Path) -> int:
        """Take the lock of ``lock_path``; the descriptor holding it. A descriptor ``fd`` of
        this process (not -1) holds it already."""
        if fd >= 0:
            return fd
        own = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        lock(own, blocking=True)
        return own

    def spawn_watcher(code: str, argument: str) -> "subprocess.Popen[bytes]":
        """Run the Python program ``code`` apart from this process's console and job, its
        standard input a pipe from here."""
        return _popen_outliving(
            [sys.executable, "-I", "-S", "-c", code, argument], log=None, cwd=None
        )

    def _resume(pid: int) -> None:
        """Resume the threads of a process started suspended."""
        threads = _snapshot(0x4, 0)
        if threads in (0, None, ctypes.c_void_p(-1).value):
            raise _failed()
        entry = _ThreadEntry(size=ctypes.sizeof(_ThreadEntry))
        resumed = 0
        try:
            more = _first_thread(threads, ctypes.byref(entry))
            while more:
                if entry.owner_process_id == pid:
                    thread = _open_thread(0x0002, False, entry.thread_id)
                    if not thread:
                        raise _failed()
                    try:
                        if _resume_thread(thread) == 0xFFFFFFFF:
                            raise _failed()
                    finally:
                        _close_handle(thread)
                    resumed += 1
                more = _next_thread(threads, ctypes.byref(entry))
        finally:
            _close_handle(threads)
        if not resumed:
            raise OSError(errno.ESRCH, "the started process has no thread to resume")

    class ProcessGroup:
        """A started program and whatever it starts, held in a job object of their own, which
        ends them all when it is closed or when the process holding it dies."""

        def __init__(self, command: Sequence[str], fd: int, *, log: IO[bytes], cwd: Path) -> None:
            self._job = _create_job(None, None)
            if not self._job:
                raise _failed()
            limits = _ExtendedLimits()
            kill_on_close, breakaway_ok = 0x2000, 0x0800
            limits.basic.limit_flags = kill_on_close | breakaway_ok
            if not _set_job(self._job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise _failed()
            # suspended, so that it is in the job before it can start anything
            self.process = _popen(
                [*command, lock_argument(fd)], flags=_NO_WINDOW | _SUSPENDED, log=log, cwd=cwd
            )
            handle = _open_process(0x0101, False, self.process.pid)  # set quota, terminate
            try:
                if not handle or not _assign(self._job, handle):
                    error = _failed()
                    self.process.kill()
                    self.process.wait()
                    raise error
            finally:
                if handle:
                    _close_handle(handle)
            try:
                _resume(self.process.pid)
            except OSError:
                self.process.kill()
                self.process.wait()
                raise

        def terminate(self) -> None:
            """End every process of the job. Windows has no request to end."""
            if self._job:
                _terminate_job(self._job, 1)

        def kill(self) -> None:
            """The same as :meth:`terminate`."""
            self.terminate()

        def close(self) -> None:
            """Release the job, which ends whatever of it still runs."""
            if self._job:
                _close_handle(self._job)
                self._job = 0

    def forget(process: "subprocess.Popen[bytes]") -> None:
        """Let go of a started program that outlives this one, without a warning."""
        process.returncode = 0

    def clone_or_copy(source: str, target: str) -> None:
        """A copy of its own."""
        shutil.copy2(source, target)

    def remove_locked(fd: int, path: Path) -> None:
        """Release the lock ``fd``, then delete the file ``path`` unless another process has
        opened it meanwhile: Windows refuses to delete an open file, so it stays theirs."""
        os.close(fd)
        with contextlib.suppress(OSError):
            path.unlink()

    def others_can_read(path: Path) -> bool:
        """Whether ``path`` lies outside this user's home directory, whose files Windows keeps
        to the user and administrators. The access control list is not read.

        Raises:
            OSError: it cannot be asked.
        """
        path.stat()
        return not only_this_user_writes(path)

    def process_alive(pid: int) -> bool:
        """Whether a process with this id is running. (``os.kill(pid, 0)`` must not be asked
        on Windows: signal 0 there is Ctrl+C.)"""
        if pid <= 0:
            return False
        handle = _open_process(0x0010_0000, False, pid)  # synchronize
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it is another user's
        try:
            return _wait(handle, 0) == 0x102  # still running
        finally:
            _close_handle(handle)

    def run_apart(command: Sequence[str], env: Mapping[str, str]) -> int:
        """Run ``command`` to its end in a process of its own and return its exit code.
        Ctrl+C typed at the console reaches it directly, so this process only waits. Unlike
        on POSIX, ending this process alone does not end the child."""
        child = subprocess.Popen(list(command), env=dict(env))  # noqa: S603
        before = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            return child.wait()
        finally:
            signal.signal(signal.SIGINT, before)

    def ended_by(code: int) -> str | None:
        """What ended a process with this exit code, or ``None`` if it ended by itself. Only
        a crash shows (an NTSTATUS error code); a process ended from outside looks like one
        that exited."""
        return f"exit code 0x{code:08X}" if code >= 0xC000_0000 else None

    def touch(path: Path) -> None:
        """Set the time of change of ``path`` to now, creating it; a link is refused."""
        with contextlib.suppress(FileNotFoundError):
            if is_link(os.lstat(path)):
                raise OSError(errno.ELOOP, "a symbolic link or junction", str(path))
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
        os.utime(path)  # Windows cannot set a time by descriptor

    def directory_in_the_way(error: OSError, target: Path) -> bool:
        """Whether renaming a directory onto ``target`` failed because a directory with
        something in it is there. Windows gives the same error whatever holds the name, a file
        included, so ``target`` is looked at; anything unclear answers no, which keeps the
        caller's backup."""
        if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            return False
        try:
            info = os.lstat(target)
            if is_link(info) or not stat.S_ISDIR(info.st_mode):
                return False
            return any(target.iterdir())
        except OSError:
            return False

    def entry_stat(entry: "os.DirEntry[str]") -> os.stat_result:
        """The status of a directory entry, not following a link. By its path: Windows'
        ``DirEntry.stat`` leaves the device and the file's identity zero."""
        return os.lstat(entry.path)

    def shown(path: object) -> str:
        """``path`` quoted, as a message shows it: with its backslashes single, so that it can
        be read and copied."""
        return repr(str(path)).replace("\\\\", "\\")

    def replace_path(text: str, path: str, name: str) -> str:
        """``text`` with every mention of ``path`` replaced by ``name``, also where it was
        written with doubled backslashes (in a ``repr``) or with forward slashes."""
        for form in (repr(path)[1:-1], path, path.replace("\\", "/")):
            text = text.replace(form, name)
        return text

    def is_group_leader(pid: int) -> bool:
        """True if a process ``pid`` is running. Windows cannot say whose it is; callers ask
        only about pids whose lock or record says they are a job's."""
        if pid <= 1:
            return False
        handle = _open_process(0x0010_0000, False, pid)  # synchronize
        if not handle:
            return False
        try:
            return _wait(handle, 0) == 0x102  # still running
        finally:
            _close_handle(handle)

    def signal_group_leader(pid: int, *, force: bool) -> bool:
        """End the process ``pid`` (its job object, if it holds one, ends with it); False when
        nothing was ended."""
        if not is_group_leader(pid) or pid == os.getpid():
            return False
        handle = _open_process(0x0001, False, pid)  # terminate
        if not handle:
            return False
        try:
            return bool(_terminate_process(handle, 1))
        finally:
            _close_handle(handle)

    def kill_self() -> None:
        """End this process at once, as if from outside."""
        os.kill(os.getpid(), signal.SIGTERM)  # TerminateProcess

    def fork_sleeper(seconds: float) -> int:
        """Windows cannot fork.

        Raises:
            OSError: always.
        """
        raise OSError("this system cannot fork a process")

    # ---------------------------------------------------------------- the machine

    def utf8_output() -> None:
        """Write UTF-8 to a redirected standard output and error: Windows would otherwise use
        the ANSI code page there, which lacks characters that names and units contain."""
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, io.TextIOWrapper) and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors=stream.errors)

    def person_to_ask() -> bool:
        """Whether standard input is a console, where a question reaches someone. ``isatty``
        will not do: it says yes to ``NUL``, which a service or a scheduled task is given."""
        if sys.stdin is None:
            return False
        try:
            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        except (OSError, ValueError):
            return False
        return bool(_console_mode(handle, ctypes.byref(_DWORD())))

    def physical_memory_bytes() -> int:
        """The machine's memory.

        Raises:
            OSError: it cannot be told.
        """
        status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not _memory_status(ctypes.byref(status)):
            raise _failed()
        return int(status.total_physical)

    def only_this_user_writes(path: Path) -> bool:
        """Whether ``path`` lies under this user's home directory, whose files Windows lets
        only the user and administrators write. The access control list is not read."""
        try:
            return path.resolve().is_relative_to(Path.home().resolve())
        except (OSError, RuntimeError):
            return False


#: macOS's allocator keeps large freed blocks for later unless this is "0" when a process starts
_LARGE_CACHE = "MallocLargeCache"
#: set, with it, in a program that ORSS started again to have it
_THRIFTY = "ORSS_THRIFTY"
#: set by the entry points of programs of ORSS's own, which may be started again
_may_restart: list[bool] = []


def large_blocks_are_kept() -> bool:
    """Whether this process's allocator may keep the large blocks it has freed, so that its
    memory passes what it holds (macOS, unless started with ``MallocLargeCache=0``). Linux and
    Windows: False, and nothing changes there; the excess was seen on macOS only, and none was
    measured elsewhere."""
    return sys.platform == "darwin" and os.environ.get(_LARGE_CACHE) != "0"


def allow_restart() -> None:
    """Say that this process is a program of ORSS's own (``orss`` or a job), which may be
    started again. Never called for library use."""
    _may_restart.append(True)


def can_be_thrifty() -> bool:
    """Whether a run that does not fit with kept blocks may be run without them, by starting this
    program, or a job it starts, again. Not where the user has set ``MallocLargeCache``, under a
    debugger or under pytest."""
    debugged = sys.gettrace() is not None or sys.monitoring.get_tool(0) is not None
    return (
        bool(_may_restart)
        and large_blocks_are_kept()
        and _LARGE_CACHE not in os.environ  # which also keeps a restarted program from another
        and not debugged
        and "pytest" not in sys.modules
    )


def is_thrifty() -> bool:
    """Whether this program was started again to keep no large blocks."""
    return os.environ.get(_THRIFTY) == "1" and os.environ.get(_LARGE_CACHE) == "0"


def restart_thrifty() -> None:
    """Start this program again, in the same process, so that it keeps no large blocks (macOS
    reads the setting as a process starts). Does not return if it does."""
    if not can_be_thrifty():
        return
    os.environ[_LARGE_CACHE] = "0"
    os.environ[_THRIFTY] = "1"
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, sys.orig_argv)  # noqa: S606 - the program that is running


@contextlib.contextmanager
def stay_awake() -> Iterator[None]:
    """Keep the computer from going to sleep by itself while the block runs (macOS and
    Windows; closing a lid still sleeps). Best effort: where it cannot, nothing happens."""
    if sys.platform == "darwin":
        try:  # ends by itself when this process does, however that happens
            helper = subprocess.Popen(  # noqa: S603 - a system program, fixed arguments
                ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            yield
            return
        try:
            yield
        finally:
            helper.terminate()
            helper.wait()
    elif sys.platform == "win32":  # pragma: no cover - measured by the Windows CI job only
        continuous, system_required = 0x8000_0000, 0x0000_0001
        api = ctypes.windll.kernel32
        api.SetThreadExecutionState(continuous | system_required)
        try:
            yield
        finally:
            api.SetThreadExecutionState(continuous)
    else:
        yield
