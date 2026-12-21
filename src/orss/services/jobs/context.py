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
"""

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from orss.errors import InvalidProgressError, JobCancelledError, UnsafeJobOutputError
from orss.services.jobs._files import write_atomic
from orss.services.jobs._layout import ProgressFile
from orss.services.jobs._safedir import same_directory
from orss.services.jobs._text import escape_text
from orss.services.jobs.models import JobInput, utc_now

__all__ = [
    "MAX_LOG_BYTES",
    "MAX_LOG_LINE_CHARS",
    "MAX_STAGE_CHARS",
    "CancellationToken",
    "JobContext",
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
        if stage is not None:
            self._stage = escape_text(stage, MAX_STAGE_CHARS)
        self._sequence += 1
        record = ProgressFile(
            sequence=self._sequence,
            fraction=float(fraction),
            stage=self._stage,
            updated_utc=self._clock(),
        )
        write_atomic(self._progress_path, record.model_dump_json(), durable=False)

    def log(self, message: str) -> None:
        """Append one line (truncated to :data:`MAX_LOG_LINE_CHARS`) to the job's log.

        The log is capped at :data:`MAX_LOG_BYTES`; beyond that lines are dropped.
        """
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
                f"the output directory {str(self.output_dir)!r} is no longer the directory this "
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

    def open_output(self, name: str, flags: int = os.O_WRONLY | os.O_CREAT | os.O_EXCL) -> int:
        """Open the plain file ``name`` in the output directory through the held descriptor
        (``O_NOFOLLOW`` added) after :meth:`check_output_dir`; returns a file descriptor."""
        path = self.output_path(name)
        if self.output_dir_fd is None:
            return os.open(path, flags | os.O_NOFOLLOW, 0o644)
        return os.open(name, flags | os.O_NOFOLLOW, 0o644, dir_fd=self.output_dir_fd)
