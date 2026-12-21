"""Shared setup for the spec service tests.

Every issue created during these tests must serialise to strict JSON and encode as UTF-8. And
Hypothesis's cache directory (it caches its Unicode table and source constants as soon as the
property-test module is imported) is moved to a fresh temporary directory, so that running the
tests never writes ``.hypothesis/`` into the working tree.
"""

import contextlib
import json
import signal
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import hypothesis.configuration
import pytest

from orss.specs.issues import Issue

hypothesis.configuration.set_hypothesis_home_dir(Path(tempfile.mkdtemp(prefix="orss-hypothesis-")))


@pytest.fixture(autouse=True)
def _issues_always_serialise(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2: wrap Issue construction with an encodability check for the whole test."""
    original = Issue.__post_init__

    def checked(self: Issue) -> None:
        original(self)
        json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False).encode("utf-8")

    monkeypatch.setattr(Issue, "__post_init__", checked)


@pytest.fixture
def hang_guard() -> Callable[[int], contextlib.AbstractContextManager[None]]:
    """WP-1.2b: ``with hang_guard(10):`` fails the test (TimeoutError) if the block hangs.

    Implemented with ``SIGALRM``, restored afterwards; skips where it does not exist (Windows).
    """
    if not hasattr(signal, "SIGALRM"):  # pragma: no cover - Windows
        pytest.skip("needs SIGALRM")

    @contextlib.contextmanager
    def guard(seconds: int = 10) -> Iterator[None]:
        def expired(signum: int, frame: object) -> None:
            raise TimeoutError(f"still running after {seconds} s")

        previous = signal.signal(signal.SIGALRM, expired)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)

    return guard
