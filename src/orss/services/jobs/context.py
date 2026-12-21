"""What an operation receives while it runs: output directory, progress reporter, cancellation.

An operation has the signature ``function(parameters, context) -> result``. It calls
``context.progress.report(fraction, stage)`` as it advances and
``context.cancel.raise_if_cancelled()`` at points where it can stop cleanly.
"""

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from orss.errors import InvalidProgressError, JobCancelledError
from orss.services.jobs._files import write_atomic
from orss.services.jobs._layout import ProgressFile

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
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._progress_path = progress_path
        self._log_path = log_path
        self._clock = clock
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
            self._stage = stage[:MAX_STAGE_CHARS]
        record = ProgressFile(fraction=float(fraction), stage=self._stage, updated_at=self._clock())
        write_atomic(self._progress_path, json.dumps(record.model_dump()), durable=False)

    def log(self, message: str) -> None:
        """Append one line (truncated to :data:`MAX_LOG_LINE_CHARS`) to the job's log.

        The log is capped at :data:`MAX_LOG_BYTES`; beyond that lines are dropped.
        """
        if self._log_full:
            return
        line = " ".join(str(message).split())[:MAX_LOG_LINE_CHARS] + "\n"
        data = line.encode("utf-8")
        if self._log_bytes + len(data) > MAX_LOG_BYTES:
            self._log_full = True
            data = b"[log truncated: size limit reached]\n"
        self._log_bytes += len(data)
        with self._log_path.open("ab") as handle:
            handle.write(data)


@dataclass(frozen=True)
class JobContext:
    """Passed to an operation: its job id, output directory (``None`` if the job has none; the
    directory exists when the operation starts), progress reporter and cancellation token."""

    job_id: str
    output_dir: Path | None
    progress: ProgressReporter
    cancel: CancellationToken
