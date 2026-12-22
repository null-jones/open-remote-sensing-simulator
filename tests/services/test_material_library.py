"""WP-2.3d: the material library is built in the background, at low priority, and views wait
for it without holding the server up."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from typing import ClassVar

import pytest

from orss.services import material_library as library

SRC = "ORSS_OPENSPECLIB_DIR"


class Child:
    """Stands in for the process that builds: runs until told to finish."""

    started: ClassVar[list[list[str]]] = []

    def __init__(self, command: list[str], **_: object) -> None:
        self.started.append(command)
        self.done = threading.Event()
        Child.last = self

    def wait(self) -> None:
        assert self.done.wait(10)

    def kill(self) -> None:
        self.done.set()


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(library, "_warmed", set())
    monkeypatch.setattr(library, "_warming", None)
    monkeypatch.setattr(library.subprocess, "Popen", Child)
    monkeypatch.setattr(library, "starter_pack_cached", lambda: False)
    monkeypatch.setattr(Child, "started", [])
    monkeypatch.setenv(SRC, str(tmp_path))
    monkeypatch.setenv("ORSS_PACK_CACHE", str(tmp_path))
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)


def finish() -> None:
    assert library._warming is not None
    library._warming.join(10)
    assert not library.material_library_warming()


def until_building() -> None:
    for _ in range(1000):
        if library.material_library_building():
            return
        threading.Event().wait(0.01)
    raise AssertionError("no build started")


def test_it_builds_once_in_another_process_and_says_so(fresh: None) -> None:
    library.warm_material_library()
    until_building()
    assert library.material_library_warming()
    library.warm_material_library()  # already started
    Child.last.done.set()
    finish()
    assert not library.material_library_building()
    library.warm_material_library()
    assert Child.started == [[sys.executable, "-m", "orss.services.material_library"]]


@pytest.mark.parametrize("why", ["a pack file", "no release", "no cache", "cached", "no files"])
def test_it_leaves_alone_what_needs_no_build(
    fresh: None, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    if why == "a pack file":
        monkeypatch.setenv("ORSS_MATERIAL_PACK", "pack.parquet")
    elif why == "no release":
        monkeypatch.delenv(SRC)
    elif why == "no cache":
        monkeypatch.setenv("ORSS_PACK_CACHE", "off")
    elif why == "cached":
        monkeypatch.setattr(library, "starter_pack_cached", lambda: True)
    else:

        def missing() -> bool:
            raise OSError("gone")

        monkeypatch.setattr(library, "starter_pack_cached", missing)
    library.warm_material_library()
    if library._warming is not None:
        finish()
    assert Child.started == []
    assert not library.material_library_building()


def test_the_process_gives_way_and_leaves_the_pack_in_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done: list[object] = []
    monkeypatch.setattr(library.os, "nice", done.append)
    monkeypatch.setattr(library, "cached_starter_pack", lambda: done.append("built"))
    library.main()
    assert done == [10, "built"]


def test_a_priority_that_cannot_go_lower_does_not_stop_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refused(_: int) -> None:
        raise PermissionError("Operation not permitted")

    built: list[int] = []
    monkeypatch.setattr(library.os, "nice", refused)
    monkeypatch.setattr(library, "cached_starter_pack", lambda: built.append(1))
    library.main()
    assert built == [1]


def test_the_module_runs_by_itself() -> None:
    """As the server starts it; without a release it says so and ends."""
    found = subprocess.run(
        [sys.executable, "-m", "orss.services.material_library"],
        env={"PATH": "", "ORSS_PACK_CACHE": "off"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert found.returncode != 0
    assert SRC in found.stderr
    assert "RuntimeWarning" not in found.stderr
