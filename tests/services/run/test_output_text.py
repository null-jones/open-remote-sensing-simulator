"""What `orss run` prints: progress, the short notes and where the rest is."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from orss.cli.main import app
from orss.cli.progress import ProgressLine
from orss.services.run import run_file
from orss.services.run.accuracy import noise_brief
from orss.services.run.notes import brief_notes

from .conftest import RunWriter, plate_scene, sensor_document

#: A run's calls, as the pipeline makes them for 80 tiles and 20 strips.
CALLS = (
    [(0.0, "reading the documents"), (0.0, "computing the atmosphere"), (0.1, "building the scene")]
    + [(0.1 + 0.7 * i / 80, f"rendering tile {i + 1} of 80") for i in range(80)]
    + [(0.8 + 0.15 * i / 20, f"assembling rows {6 * i + 1} to {6 * i + 6}") for i in range(20)]
    + [(0.95, "writing"), (1.0, "done")]
)


def test_without_a_terminal_a_line_per_stage_or_tenth() -> None:
    written: list[str] = []
    line = ProgressLine(written.append, terminal=False)
    for call in CALLS:
        line(*call)
    line.clear()
    assert len(written) <= 16
    assert all(t.endswith("\n") and t.count("\n") == 1 and "\r" not in t for t in written)
    text = "".join(written)
    for stage in ("reading", "atmosphere", "building", "rendering", "assembling", "writing"):
        assert stage in text
    assert "tile" not in text
    assert "rows" not in text


def test_on_a_terminal_one_line_is_redrawn_with_the_time_left() -> None:
    written: list[str] = []
    now = [0.0]
    line = ProgressLine(written.append, terminal=True, clock=lambda: now[0])
    for call in CALLS:
        line(*call)
        now[0] += 2.0
    assert all(t.startswith("\r") and "\n" not in t for t in written)
    # half way through the slow part, which has taken 2 s a call
    (half,) = [t for t in written if "rendering tile 41 of 80" in t]
    assert "about 2 min left" in half
    # a shorter text blanks what was there
    assert len(written[-1]) >= len(written[-2].rstrip())
    line.clear()
    assert written[-1].strip() == ""


def test_the_brief_notes_are_short_and_the_most_important_first() -> None:
    notes = brief_notes(
        preview=True,
        sun=(33.2, 139.0),
        layout=["overlap: " + "x" * 300, "other"],
        renderer=["paths were cut", "leaf transmittance 'x' and its reflectance sum to 1.1"],
        opaque=("a", "b", "c", "d", "e"),
        noise="Shadows are noisy.",
        materials={f"m{i}": "illustrative: typed" for i in range(20)},
        no_gas_absorption=True,
        synthetic_sun=True,
        image_surroundings=True,
        view_angle="One view angle.",
        surface_reflectance=True,
    )
    assert notes[0].startswith("Preview")
    assert "zenith 33, azimuth 139" in notes[1]
    assert notes[2].startswith("Layout: 2 warning(s)")
    assert "lowered to 1 - reflectance" in notes[3]
    assert "Renderer: 1 warning(s). paths were cut" in notes[4]
    assert "a, b, c and 2 more" in notes[5]
    assert max(len(n) for n in notes) <= 160
    assert len(notes) == len(set(notes)) == 13


def test_the_brief_noise_note() -> None:
    split = {"shadowed": {"pixels": 500, "median": [0.02, 0.04], "rms": [0.06, 0.12]}}
    full = noise_brief(split, 64)
    assert full is not None
    assert "about 12% of radiance there (estimated, root mean square)" in full
    assert "samples_per_pixel: 1024 should bring it to 3%" in full
    assert len(full) <= 160
    preview = noise_brief(split, 8, preview=True)
    assert preview is not None
    assert "a full run has more samples" in preview
    assert noise_brief({"shadowed": {"pixels": 50, "median": [0.5], "rms": [0.5]}}, 64) is None


def _case(write_run: RunWriter) -> Path:
    return write_run(
        plate_scene(),
        sensor_document(pixels=16),
        atmosphere="midlatitude_summer_clear",
        outputs=["radiance", "class_mask", "surface_reflectance"],
    )


def test_every_warning_is_in_the_summary_and_printed_with_verbose(
    write_run: RunWriter, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    report = run_file(_case(write_run), out)
    summary = json.loads((out / "summary.json").read_text())
    assert report.warnings
    assert summary["warnings"] == list(report.warnings)
    assert summary["key_warnings"] == list(report.notes)
    short, full = "\n".join(report.lines()), "\n".join(report.lines(verbose=True))
    for text in (*summary["warnings"], *summary["key_warnings"]):
        assert text in full
    for warning in report.warnings:
        assert warning not in short
    for note in report.brief:
        assert f"  * {note}" in short
        assert len(note) <= 160
    assert f"All {len(report.warnings)} warnings" in short
    assert str(out / "summary.json") in short
    assert report.lines()[-1] == f"Picture: {out / 'quicklook.png'}"


@pytest.mark.parametrize("terminal", [False, True], ids=["pipe", "terminal"])
def test_the_command(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    monkeypatch.setattr(Console, "is_terminal", property(lambda self: terminal))
    run = str(_case(write_run))
    runner = CliRunner()
    done = runner.invoke(app, ["run", run, "-o", str(tmp_path / "a")])
    assert done.exit_code == 0, done.output
    assert "no gas table" in done.stderr.splitlines()[0]  # which data the run used
    assert done.stdout.rstrip().splitlines()[-1].startswith("Picture: ")
    assert "Warnings (" not in done.stdout
    if terminal:
        assert "\r[" in done.stderr
        # the sun, the gas table, the estimate and the redrawn line, left clean
        assert done.stderr.count("\n") <= 4
    else:
        assert "\r" not in done.stderr
        assert 3 <= done.stderr.count("\n") <= 16
    quiet = runner.invoke(app, ["run", run, "-o", str(tmp_path / "b"), "--quiet"])
    assert "[" not in quiet.stderr
    verbose = runner.invoke(app, ["run", run, "-o", str(tmp_path / "c"), "-q", "--verbose"])
    assert "Warnings (" in verbose.stdout
    assert "Time:" in verbose.stdout
