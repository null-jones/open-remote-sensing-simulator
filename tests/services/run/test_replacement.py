"""WP-2.14e: a finished run is never thrown away, and an interrupted replacement is undone."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss import _os
from orss.errors import RunOutputError
from orss.services.run import output, run_file
from orss.services.run.output import (
    MARKER,
    move_results,
    recover_output,
    replace_output,
    staging_directory,
)


def _run(folder: Path, what: str) -> Path:
    folder.mkdir()
    (folder / "data").write_text(what)
    summary = {"kind": MARKER, "files": ["data", "summary.json"]}
    (folder / "summary.json").write_text(json.dumps(summary))
    return folder


def _fail_replace(
    monkeypatch: pytest.MonkeyPatch,
    when: Callable[[Path, Path], bool],
    error: BaseException,
) -> None:
    real = _os.replace

    def replace(source: Any, target: Any, **more: Any) -> None:
        if when(Path(source), Path(target)):
            raise error
        real(source, target, **more)

    monkeypatch.setattr(_os, "replace", replace)


_IN_USE = PermissionError(13, "in use")


@pytest.mark.parametrize(
    "blocked",
    [
        pytest.param(lambda source, _: source.name == "out", id="old-is-open"),
        pytest.param(
            lambda source, target: target.name == "out" and "finished" in source.name,
            id="new-cannot-move",
        ),
    ],
)
@pytest.mark.parametrize("error", [_IN_USE, KeyboardInterrupt()], ids=["os", "interrupt"])
def test_a_finished_run_survives_a_failed_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked: Callable[[Path, Path], bool],
    error: BaseException,
) -> None:
    out = _run(tmp_path / "out", "old")
    staging = tmp_path / ".out.partial-1"
    _fail_replace(monkeypatch, blocked, error)
    expected = RunOutputError if isinstance(error, OSError) else KeyboardInterrupt

    def run() -> None:
        with staging_directory(staging):
            _run(staging / "run", "new")
            for name in ("data", "summary.json"):
                (staging / "run" / name).replace(staging / name)
            replace_output(staging, out, "1", overwrite=True)

    with pytest.raises(expected) as caught:
        run()
    finished = tmp_path / ".out.finished-1"
    assert (finished / "data").read_text() == "new"
    assert (out / "data").read_text() == "old"
    if expected is RunOutputError:
        assert str(finished) in str(caught.value)


def test_results_that_cannot_even_be_renamed_stay_where_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / ".out.partial-1"
    _fail_replace(monkeypatch, lambda source, _: source == staging, _IN_USE)

    def run() -> None:
        with staging_directory(staging):
            (staging / "data").write_text("new")
            replace_output(staging, tmp_path / "out", "1", overwrite=False)

    with pytest.raises(RunOutputError) as caught:
        run()
    assert (staging / "data").read_text() == "new"
    assert str(staging) in str(caught.value)


@pytest.mark.parametrize("move", ["replace", "job"])
def test_the_run_lock_is_let_go_before_anything_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move: str
) -> None:
    """Windows cannot rename a folder that holds an open lock file."""

    def released(descriptor: int) -> bool:
        os.close(descriptor)
        return True

    real = _os.replace

    def replace(source: Any, target: Any, **more: Any) -> None:
        if Path(source) in output._HELD:
            raise PermissionError(13, "the lock in it is open")
        real(source, target, **more)

    monkeypatch.setattr(_os, "release_for_move", released)
    monkeypatch.setattr(_os, "replace", replace)
    out = tmp_path / "out"
    out.mkdir()
    staging = tmp_path / ".out.partial-1"
    with staging_directory(staging):
        (staging / "data").write_text("new")
        if move == "replace":
            replace_output(staging, out, "1", overwrite=False)
        else:
            move_results(staging, out, "1", ["data"])
    assert (out / "data").read_text() == "new"


def test_an_interrupt_while_the_results_are_set_apart_keeps_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / ".out.partial-1"
    _fail_replace(monkeypatch, lambda source, _: source == staging, KeyboardInterrupt())

    def run() -> None:
        with staging_directory(staging):
            (staging / "data").write_text("new")
            replace_output(staging, tmp_path / "out", "1", overwrite=False)

    with pytest.raises(KeyboardInterrupt):
        run()
    assert (staging / "data").read_text() == "new"


def test_results_of_a_job_that_cannot_be_moved_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "outputs"
    out.mkdir()
    _fail_replace(monkeypatch, lambda source, _: source.name == "data", _IN_USE)
    staging = out / ".partial-1"

    def run() -> None:
        with staging_directory(staging):
            (staging / "data").write_text("new")
            move_results(staging, out, "1", ["data"])

    with pytest.raises(RunOutputError, match="finished-1"):
        run()
    assert (out / ".finished-1" / "data").read_text() == "new"


def test_a_run_killed_between_the_renames_is_put_back(tmp_path: Path) -> None:
    _run(tmp_path / ".out.old-1", "old")
    _run(tmp_path / ".out.finished-1", "new")
    notes = recover_output(tmp_path / "out")
    assert (tmp_path / "out" / "data").read_text() == "old"
    assert "put back" in notes[0]
    assert ".out.finished-1" in notes[1]


def test_what_is_left_of_a_removed_run_is_not_put_back(tmp_path: Path) -> None:
    old = _run(tmp_path / ".out.old-1", "old")
    (old / "data").unlink()
    assert recover_output(tmp_path / "out") == []
    assert not os.path.lexists(tmp_path / "out")


@pytest.mark.parametrize("overwrite", [True, False])
def test_the_next_run_puts_it_back_and_says_so(
    write_run: RunWriter, tmp_path: Path, overwrite: bool
) -> None:
    run = write_run(plate_scene(), sensor_document(pixels=16), samples_per_pixel=4)
    out = tmp_path / "out"
    run_file(run, out)
    out.rename(tmp_path / ".out.old-1")
    if overwrite:
        report = run_file(run, out, overwrite=True)
        assert any("put back" in text for text in report.late_warnings)
    else:
        with pytest.raises(RunOutputError, match="put back"):
            run_file(run, out)
        assert (out / "summary.json").is_file()
