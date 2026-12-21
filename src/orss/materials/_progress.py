"""Progress reporting for long jobs: loading a pack, building a run view."""

from __future__ import annotations

from collections.abc import Callable

__all__ = ["ProgressCallback", "report"]

#: ``progress(stage, done, total)``: ``stage`` names the step in words, ``done`` of ``total``
#: units of it are finished. Called from the calling thread, between units of work; an
#: exception it raises propagates and stops the job (a way to cancel it).
ProgressCallback = Callable[[str, int, int], None]


def report(progress: ProgressCallback | None, stage: str, done: int, total: int) -> None:
    """Call ``progress`` if there is one."""
    if progress is not None:
        progress(stage, done, total)
