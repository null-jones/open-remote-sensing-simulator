"""The progress of a run on stderr: one line that updates in place on a terminal, and a few
lines otherwise."""

from __future__ import annotations

import re
import shutil
import time
from collections.abc import Callable

__all__ = ["ProgressLine"]

#: Without a terminal a line is printed when the stage changes or this much more is done.
_STEP_PERCENT = 10
#: Time left is guessed once the slow part is this far in and has run this long. Before
#: :data:`_SLOW_FROM` the run is reading and preparing, which says nothing about the rest.
_SLOW_FROM = 0.1
_GUESS_FROM = 0.15
_GUESS_AFTER_S = 3.0


def _time_left(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, round(seconds))} s left"
    if seconds < 5400:
        return f"about {round(seconds / 60)} min left"
    return f"about {seconds / 3600:.1f} h left"


class ProgressLine:
    """Takes ``(fraction, stage)`` calls and writes them with ``write`` (no newline added).

    Args:
        write: where the text goes.
        terminal: whether a carriage return redraws the line.
        clock: seconds, monotonic.
    """

    def __init__(
        self,
        write: Callable[[str], None],
        *,
        terminal: bool,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._write, self._terminal, self._clock = write, terminal, clock
        self._shown = 0  # characters on the terminal's line
        self._said: tuple[str, int] | None = None
        self._slow_since: float | None = None

    def __call__(self, fraction: float, stage: str) -> None:
        percent = int(100 * fraction)
        if self._terminal:
            self._redraw(f"[{percent:3d}%] {stage}{self._guess(fraction)}")
            return
        kind = re.sub(r" (tile|rows) .*", "", stage)
        if self._said and kind == self._said[0] and percent < self._said[1] + _STEP_PERCENT:
            return
        self._said = (kind, percent)
        self._write(f"[{percent:3d}%] {kind}\n")

    def _guess(self, fraction: float) -> str:
        if fraction < _SLOW_FROM or fraction >= 1:
            return ""
        now = self._clock()
        if self._slow_since is None:
            self._slow_since = now
        ran = now - self._slow_since
        if fraction < _GUESS_FROM or ran < _GUESS_AFTER_S:
            return ""
        return ", " + _time_left(ran * (1 - fraction) / (fraction - _SLOW_FROM))

    def _redraw(self, text: str) -> None:
        text = text[: max(shutil.get_terminal_size().columns - 1, 20)]
        self._write("\r" + text.ljust(self._shown))
        self._shown = len(text)

    def clear(self) -> None:
        """Remove the line from the terminal, so that other text starts at its beginning."""
        if self._shown:
            self._write("\r" + " " * self._shown + "\r")
            self._shown = 0
