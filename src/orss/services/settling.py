"""Jobs wait while ``orss serve`` is still looking at the data it found.

A look puts what it found into the environment a moment after the server has started, and jobs
read that environment. So the first job, and the first example, wait until the look is done:
the same click gives the same result whenever it is made. Pages and the rest of the API do not
wait. If the look takes longer than :data:`LIMIT_S`, it is given up for good: what was not yet
looked at is not used by this process at all, so later jobs match the first.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

__all__ = ["LIMIT_S", "Look", "begin", "settling", "wait_for_data"]

#: how long a job or an example waits for the look, s
LIMIT_S = 30.0


class Look:
    """One look at the data: what it may still change, and whether it is done."""

    def __init__(self, give_up: Callable[[], None]) -> None:
        self._give_up = give_up
        self._lock = threading.Lock()
        self._over = threading.Event()
        self._given_up = False

    def use(self, change: Callable[[], None]) -> bool:
        """Make ``change``, unless the look was given up; whether it was made."""
        with self._lock:
            if self._given_up:
                return False
            change()
            return True

    def done(self) -> None:
        self._over.set()

    @property
    def over(self) -> bool:
        return self._over.is_set()

    def wait(self, limit_s: float) -> None:
        if self._over.wait(limit_s):
            return
        with self._lock:
            if not self._over.is_set():
                self._given_up = True
                self._give_up()
                self._over.set()


_current: Look | None = None


def begin(give_up: Callable[[], None]) -> Look:
    """A look starts; ``give_up`` is called if something waits longer than :data:`LIMIT_S`."""
    global _current
    _current = Look(give_up)
    return _current


def settling() -> bool:
    """Whether a look is still going on."""
    return _current is not None and not _current.over


def wait_for_data() -> None:
    """Return when no look is going on, after at most :data:`LIMIT_S`."""
    if _current is not None:
        _current.wait(LIMIT_S)
