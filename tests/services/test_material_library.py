"""WP-2.3d: the material library is built in the background and views wait
for it without holding the server up."""

from __future__ import annotations

import os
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
    assert Child.started == [[sys.executable, "-P", "-m", "orss.services.material_library"]]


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


def test_the_process_builds_at_the_priority_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A view or a job soon waits for it, and a priority cannot be raised again."""
    done: list[object] = []
    if hasattr(library.os, "nice"):
        monkeypatch.setattr(library.os, "nice", done.append)
    monkeypatch.setattr(library, "cached_starter_pack", lambda: done.append("built"))
    library.main()
    assert done == ["built"]


def test_the_module_runs_by_itself() -> None:
    """As the server starts it; without a release it says so and ends."""
    found = subprocess.run(
        [sys.executable, "-m", "orss.services.material_library"],
        env={"PATH": "", "ORSS_PACK_CACHE": "off"}
        # without it Windows cannot load its network provider, which asyncio needs
        | {k: v for k, v in os.environ.items() if k == "SYSTEMROOT"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert found.returncode != 0
    assert SRC in found.stderr
    assert "RuntimeWarning" not in found.stderr


def test_the_process_runs_nothing_from_the_working_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PYTHONPATH is still honoured: that is how the planted ``sitecustomize`` gets in."""
    marking = "from pathlib import Path\nPath(__file__).with_suffix('.ran').touch()\n"
    work, path = tmp_path / "work", tmp_path / "path"
    work.mkdir()
    path.mkdir()
    (work / "numpy.py").write_text(marking)
    (path / "sitecustomize.py").write_text(marking)
    monkeypatch.chdir(work)
    monkeypatch.setenv("PYTHONPATH", str(path))
    monkeypatch.setenv(SRC, str(tmp_path))  # no release files: the build ends after the imports
    monkeypatch.setenv("ORSS_PACK_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    monkeypatch.setattr(library, "_warmed", set())
    monkeypatch.setattr(library, "_warming", None)
    monkeypatch.setattr(library, "starter_pack_cached", lambda: False)
    library.warm_material_library()
    assert library._warming is not None
    library._warming.join(120)
    assert not library.material_library_warming()
    assert (path / "sitecustomize.ran").exists()
    assert not (work / "numpy.ran").exists()
