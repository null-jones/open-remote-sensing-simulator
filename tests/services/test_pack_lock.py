"""WP-3d-first-build: of the processes that need a pack, one builds and the others wait."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from orss.materials.starter import write_grey_panels

pytestmark = pytest.mark.skipif(os.name != "posix", reason="needs flock")
_BUILDER = Path(__file__).with_name("packbuilder.py")


class Process:
    """A packbuilder; its lines are read as they come, with a limit on the wait for each."""

    def __init__(self, folder: Path, name: str) -> None:
        self.child = subprocess.Popen(
            [sys.executable, str(_BUILDER), str(folder), name],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "ORSS_PACK_CACHE": str(folder / "cache")},
        )
        self.lines: queue.Queue[str] = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.child.stdout is not None
        for line in self.child.stdout:
            self.lines.put(line.strip())

    def says(self, start: str) -> str:
        """The next line beginning with ``start``."""
        while True:
            line = self.lines.get(timeout=60)
            if line.startswith(start):
                return line

    def finish(self) -> None:
        assert self.child.wait(60) == 0


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    write_grey_panels(tmp_path / "orss_synthetic.parquet", [10, 50])
    return tmp_path


@pytest.fixture
def start(folder: Path) -> Iterator[object]:
    started: list[Process] = []

    def make(name: str) -> Process:
        started.append(Process(folder, name))
        return started[-1]

    yield make
    for process in started:
        process.child.kill()
        process.child.wait()
        process.reader.join(60)
        assert process.child.stdout is not None
        process.child.stdout.close()


def _builds(folder: Path) -> list[str]:
    return (folder / "builds").read_text().split()


def test_the_second_process_waits_and_reads_what_the_first_built(folder: Path, start) -> None:  # type: ignore[no-untyped-def]
    first = start("first")
    first.says("building")
    second = start("second")
    assert second.says("share") == "share 0.5"  # how far the other is
    (folder / "go").touch()
    assert first.says("got") == second.says("got")
    first.finish()
    second.finish()
    assert _builds(folder) == ["first"]


def test_the_lock_of_a_dead_process_is_taken_over(folder: Path, start) -> None:  # type: ignore[no-untyped-def]
    first = start("first")
    first.says("building")
    second = start("second")
    second.says("share")  # waiting
    first.child.kill()
    first.child.wait()
    second.says("building")
    (folder / "go").touch()
    second.says("got")
    second.finish()
    assert _builds(folder) == ["first", "second"]


def test_waiting_can_be_cancelled_without_stopping_the_build(folder: Path, start) -> None:  # type: ignore[no-untyped-def]
    first = start("first")
    first.says("building")
    second = start("second")
    second.says("share")
    (folder / "cancel-second").touch()
    second.says("cancelled")
    second.finish()
    (folder / "go").touch()
    first.says("got")
    first.finish()
    assert _builds(folder) == ["first"]
