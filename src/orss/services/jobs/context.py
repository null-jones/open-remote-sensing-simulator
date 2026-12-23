"""What an operation receives while it runs: output directory, progress reporter, cancellation.

An operation has the signature ``function(parameters, context) -> result``. It calls
``context.progress.report(fraction, stage)`` as it advances and
``context.cancel.raise_if_cancelled()`` at points where it can stop cleanly.

**Writing outputs.** ``context.output_dir`` is a plain path, and a path can be redirected while
the job runs (a directory replaced by a symbolic link). An operation that writes files must use
one of: ``context.output_path(name)``, which re-checks that the output directory is still the
directory the job was given and then returns the path (a short window remains between the check
and the write); or ``context.output_dir_fd`` with ``dir_fd=`` in ``os.open`` (``O_NOFOLLOW``),
which cannot be redirected at all. Either way a replaced directory raises
:class:`~orss.errors.UnsafeJobOutputError` and fails the job.

**Directory products** (a Zarr store, a tile tree) are written into a subdirectory made with
``context.output_subdir(name)``. It returns an :class:`OutputDirectory`: the subdirectory is
created and opened relative to the output directory's descriptor with ``O_NOFOLLOW``, so it is
a real directory inside the output directory whatever happens to the path afterwards, and its
own descriptor serves ``open``/``mkdir``/``subdir`` the same way. A library that insists on a
path (zarr's ``LocalStore``) gets ``OutputDirectory.path``, which is re-checked (both the
subdirectory and the output directory) at the moment it is read. That is as far as the runner
can go: a library that opens paths itself is exposed to a replacement between the check and its
own ``open``. What stays the operation's responsibility is therefore (1) to take ``path`` as
late as possible and use it once, (2) to write nothing the library does not need into the
store from other processes, and (3) to call :meth:`OutputDirectory.check` again after a long
write, before it reports success.
"""

import contextlib
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from orss import _os
from orss._fsutil import atomic_write
from orss.errors import InvalidProgressError, JobCancelledError, UnsafeJobOutputError
from orss.services.jobs._files import write_text
from orss.services.jobs._layout import ProgressFile
from orss.services.jobs._safedir import open_subdirectory, same_directory
from orss.services.jobs._text import escape_text
from orss.services.jobs.models import JobInput, utc_now

__all__ = [
    "MAX_LOG_BYTES",
    "MAX_LOG_LINE_CHARS",
    "MAX_STAGE_CHARS",
    "CancellationToken",
    "JobContext",
    "OutputDirectory",
    "ProgressReporter",
]

MAX_LOG_BYTES = 1 << 20
"""Log lines beyond this many bytes per job are dropped (one line says so)."""
MAX_LOG_LINE_CHARS = 500
MAX_STAGE_CHARS = 200


class CancellationToken:
    """Tells an operation that cancellation was requested.

    The request is a marker file in the job directory, so it works across processes. Once seen
    it stays set.
    """

    def __init__(self, marker: Path) -> None:
        self._marker = marker
        self._set = False

    def is_cancelled(self) -> bool:
        """True once cancellation has been requested. Cheap: one ``stat`` call."""
        if not self._set:
            self._set = self._marker.exists()
        return self._set

    def raise_if_cancelled(self) -> None:
        """Raise :class:`~orss.errors.JobCancelledError` if cancellation was requested.

        Call it between units of work; let the exception propagate.
        """
        if self.is_cancelled():
            raise JobCancelledError("cancellation was requested for this job")


class ProgressReporter:
    """Writes the operation's progress and log lines where other processes can read them."""

    def __init__(
        self,
        progress_path: Path,
        log_path: Path,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._progress_path = progress_path
        self._log_path = log_path
        self._clock = clock
        self._sequence = 0
        self._stage = ""
        self._log_bytes = 0
        self._log_full = False
        # an operation may report and publish from another thread than its own
        self._lock = threading.RLock()
        self._last: ProgressFile | None = None

    def report(self, fraction: float, stage: str | None = None) -> None:
        """Record that the job is ``fraction`` (0 to 1) done, optionally naming the stage.

        Without ``stage`` the previous stage text is kept. Raises
        :class:`~orss.errors.InvalidProgressError` for a fraction outside 0 to 1 or not a number.
        Reports are written at once and not throttled: report at a sensible granularity
        (tens per second at most).
        """
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, int | float)
            or not math.isfinite(fraction)
            or not 0.0 <= fraction <= 1.0
        ):
            raise InvalidProgressError(
                f"progress fraction must be a number from 0 to 1, got {fraction!r}"
            )
        with self._lock:
            if stage is not None:
                self._stage = escape_text(stage, MAX_STAGE_CHARS)
            self._write(float(fraction))

    def _write(self, fraction: float) -> None:
        self._sequence += 1
        record = ProgressFile(
            sequence=self._sequence,
            fraction=fraction,
            stage=self._stage,
            updated_utc=self._clock(),
        )
        write_text(self._progress_path, record.model_dump_json(), durable=False)
        self._last = record

    def publish_preview(self, image: bytes, state: str) -> None:
        """Put a picture of the running job (PNG) and its state (JSON) where the server can read
        them, and count it as a change of the job, so that event streams send it on. They are
        not outputs: they are removed when the job ends."""
        directory = self._progress_path.parent
        for name, data in (("preview.png", image), ("preview.json", state.encode("utf-8"))):
            atomic_write(directory, name, data, overwrite=True, durable=False)
        with self._lock:
            if self._last is not None:
                self._write(self._last.fraction)

    def preview_asked_age_s(self) -> float | None:
        """Seconds since somebody asked for the live picture (``JobRunner.preview_files``);
        None if nobody has. For an operation to make its pictures no oftener than they are
        looked at; it must not change what the operation produces."""
        try:
            asked = os.lstat(self._progress_path.parent / "preview.asked").st_mtime
        except OSError:
            return None
        return max(0.0, time.time() - asked)

    def withdraw_preview(self) -> None:
        """Take the picture back, when no newer one will come: a picture and figures that no
        longer move would read as the run's own. Best effort; counts as a change."""
        directory = self._progress_path.parent
        for name in ("preview.json", "preview.png"):  # the state first: it holds the figures
            with contextlib.suppress(OSError):
                (directory / name).unlink(missing_ok=True)
        with self._lock:
            if self._last is not None:
                self._write(self._last.fraction)

    def log(self, message: str) -> None:
        """Append one line (truncated to :data:`MAX_LOG_LINE_CHARS`) to the job's log.

        The log is capped at :data:`MAX_LOG_BYTES`; beyond that lines are dropped.
        """
        with self._lock:
            self._append(message)

    def _append(self, message: str) -> None:
        if self._log_full:
            return
        line = escape_text(" ".join(str(message).split()), MAX_LOG_LINE_CHARS) + "\n"
        data = line.encode("utf-8")
        if self._log_bytes + len(data) > MAX_LOG_BYTES:
            self._log_full = True
            data = b"[log truncated: size limit reached]\n"
        self._log_bytes += len(data)
        with self._log_path.open("ab") as handle:
            handle.write(data)


_PLAIN_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")


def _check_plain_name(name: object) -> str:
    if not isinstance(name, str) or not _PLAIN_NAME.fullmatch(name) or name.endswith("."):
        raise UnsafeJobOutputError(
            f"output name {name!r} is not a plain name; use 1-128 characters from "
            "A-Z a-z 0-9 . _ - without '/'"
        )
    return name


class OutputDirectory:
    """A subdirectory of a job's output directory, held open by descriptor (see the module
    docstring). Use it as a context manager or call :meth:`close`.

    On POSIX ``fd`` serves ``os.open(name, flags | os.O_NOFOLLOW, dir_fd=fd)``; Windows has
    no directory descriptors (:mod:`orss._os`). :meth:`open`, :meth:`mkdir` and :meth:`subdir`
    work on both, with the name checked.
    """

    def __init__(self, fd: int, path: Path, root: "JobContext") -> None:
        self._fd: int | None = fd
        self._path = path
        self._context = root

    @property
    def fd(self) -> int:
        """The directory descriptor.

        Raises:
            UnsafeJobOutputError: the directory was closed.
        """
        if self._fd is None:
            raise UnsafeJobOutputError(f"the output directory {self._path.name!r} is closed")
        return self._fd

    def check(self) -> None:
        """Raise :class:`~orss.errors.UnsafeJobOutputError` unless this is still the directory
        found at its path inside the job's output directory (and that is still the output
        directory the job was given)."""
        self._context.check_output_dir()
        if not same_directory(self._path, self.fd):
            raise UnsafeJobOutputError(
                f"the output subdirectory {self._path.name!r} is no longer the directory this "
                "job created (it was replaced, moved or made a symbolic link while the job "
                "ran); stopping so that nothing is written outside it"
            )

    @property
    def path(self) -> Path:
        """The path of the directory, after :meth:`check` (for a library that needs a path)."""
        self.check()
        return self._path

    def open(self, name: str, flags: int = os.O_WRONLY | os.O_CREAT | os.O_EXCL) -> int:
        """Open the plain file ``name`` in this directory (``O_NOFOLLOW`` added)."""
        _check_plain_name(name)
        return _os.open(name, flags | _os.O_NOFOLLOW, 0o644, dir_fd=self.fd)

    def mkdir(self, name: str) -> None:
        """Create the plain directory ``name`` here (existing is fine if it is a directory)."""
        _check_plain_name(name)
        child = open_subdirectory(self.fd, name)
        _os.close(child)

    def subdir(self, name: str) -> "OutputDirectory":
        """A nested :class:`OutputDirectory` ``name``, created if missing."""
        _check_plain_name(name)
        return OutputDirectory(open_subdirectory(self.fd, name), self._path / name, self._context)

    def close(self) -> None:
        """Close the descriptor (safe to call twice)."""
        if self._fd is not None:
            with contextlib.suppress(OSError):
                _os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "OutputDirectory":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@dataclass(frozen=True)
class JobContext:
    """Passed to an operation: its job id, output directory (``None`` if the job has none; the
    directory exists when the operation starts), progress reporter, cancellation token and
    pinned ``inputs``.

    ``output_dir_fd`` is an open descriptor of the output directory (``None`` when the job has
    none or the context was built without one, as in unit tests); see the module docstring for
    how to write files safely.
    """

    job_id: str
    output_dir: Path | None
    progress: ProgressReporter
    cancel: CancellationToken
    inputs: tuple[JobInput, ...] = ()
    output_dir_fd: int | None = None

    def check_output_dir(self) -> None:
        """Raise :class:`~orss.errors.UnsafeJobOutputError` if the output directory is no longer
        the directory the job was started with (replaced, moved, or reached through a symbolic
        link). Does nothing when the job has no output directory or no descriptor."""
        if self.output_dir is None or self.output_dir_fd is None:
            return
        if not same_directory(self.output_dir, self.output_dir_fd):
            raise UnsafeJobOutputError(
                f"the output directory {_os.shown(self.output_dir)} is no longer the "
                "directory this "
                "job was given (it was replaced, moved or made a symbolic link while the job "
                "ran); stopping so that nothing is written outside it"
            )

    def output_path(self, name: str) -> Path:
        """The path of the plain file name ``name`` inside the output directory, after
        :meth:`check_output_dir`.

        Raises:
            UnsafeJobOutputError: the job has no output directory, ``name`` is not a plain name
                (no ``/``, no ``..``), or the directory was replaced.
        """
        if self.output_dir is None:
            raise UnsafeJobOutputError("this job has no output directory")
        if not isinstance(name, str) or not _PLAIN_NAME.fullmatch(name) or name.endswith("."):
            raise UnsafeJobOutputError(
                f"output file name {name!r} is not a plain name; use 1-128 characters from "
                "A-Z a-z 0-9 . _ - without '/'"
            )
        self.check_output_dir()
        return self.output_dir / name

    def output_subdir(self, name: str) -> OutputDirectory:
        """Create (or open, if it is already a real directory) the subdirectory ``name`` of the
        output directory and return it as an :class:`OutputDirectory`; the caller closes it.

        Raises:
            UnsafeJobOutputError: the job has no output directory or no descriptor, ``name`` is
                not a plain name, the output directory was replaced, or ``name`` exists and is
                a symbolic link or a file.
        """
        if self.output_dir is None or self.output_dir_fd is None:
            raise UnsafeJobOutputError(
                "this job has no output directory descriptor; output_subdir needs a job "
                "with an output directory"
            )
        _check_plain_name(name)
        self.check_output_dir()
        fd = open_subdirectory(self.output_dir_fd, name)
        return OutputDirectory(fd, self.output_dir / name, self)

    def open_output(self, name: str, flags: int = os.O_WRONLY | os.O_CREAT | os.O_EXCL) -> int:
        """Open the plain file ``name`` in the output directory through the held descriptor
        (``O_NOFOLLOW`` added) after :meth:`check_output_dir`; returns a file descriptor."""
        path = self.output_path(name)
        if self.output_dir_fd is None:
            return _os.open(path, flags | _os.O_NOFOLLOW, 0o644)
        return _os.open(name, flags | _os.O_NOFOLLOW, 0o644, dir_fd=self.output_dir_fd)
