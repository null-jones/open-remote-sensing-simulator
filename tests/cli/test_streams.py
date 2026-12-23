"""WP-2.14e: questions with nobody to answer them, and a process without standard streams."""

import io
import os
import subprocess
import sys

import pytest

from orss.cli.main import _ask


class _Interrupted(io.StringIO):
    def readline(self, *_: object) -> str:  # type: ignore[override]
        raise KeyboardInterrupt


class _AtItsEnd(io.StringIO):
    """What NUL is on Windows: it says it is a terminal and has nothing to say."""

    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize(("typed", "answer"), [("y\n", True), ("n\n", False), ("", False)])
def test_the_end_of_the_input_is_no(
    monkeypatch: pytest.MonkeyPatch, typed: str, answer: bool
) -> None:
    monkeypatch.setattr(sys, "stdin", _AtItsEnd(typed))
    assert _ask("Quit it?") is answer


def test_ctrl_c_at_a_question_still_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _Interrupted())
    with pytest.raises(KeyboardInterrupt):
        _ask("Quit it?")


_WITHOUT = """
import sys
sys.stdin = sys.stdout = sys.stderr = None  # as pythonw starts a program
sys.argv = ["orss", "doctor"]
from orss.cli.main import main
main()
"""


def test_a_process_without_streams_runs() -> None:
    done = subprocess.run([sys.executable, "-c", _WITHOUT], check=False, timeout=120)
    assert done.returncode == 0


@pytest.mark.skipif(os.name != "posix", reason="a shell closes the descriptors")
def test_a_process_with_closed_descriptors_runs() -> None:
    command = ["/bin/sh", "-c", 'exec "$0" -m orss doctor <&- >&- 2>&-', sys.executable]
    assert subprocess.run(command, check=False, timeout=120).returncode == 0
