"""WP-1.10a: what is left on disk after refusals and interruptions, and the command line."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, files_of, plate_scene, sensor_document
from typer.testing import CliRunner

from orss.cli.main import app
from orss.errors import RenderError, RunOutputError, SpecValidationError
from orss.services.run import pipeline, run_file

EXAMPLES = Path(__file__).parents[3] / "examples"


class _StopError(Exception):
    pass


def _small(write_run: RunWriter, name: str = "case") -> Path:
    return write_run(plate_scene(), sensor_document(pixels=16), name=name)


def test_interrupted_run_leaves_nothing_that_looks_complete(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Acceptance: stop at every stage in turn; the output directory never appears."""
    run = _small(write_run)
    out = tmp_path / "out" / "result"
    for stop_at in ("computing", "building", "rendering", "assembling", "writing"):

        def progress(_: float, stage: str, stop_at: str = stop_at) -> None:
            if stage.startswith(stop_at):
                raise _StopError(stage)

        with pytest.raises(_StopError):
            run_file(run, out, progress=progress)
        assert not out.exists()
        assert list(out.parent.iterdir()) == []


def test_interrupted_overwrite_keeps_the_earlier_run(write_run: RunWriter, tmp_path: Path) -> None:
    run = _small(write_run)
    out = tmp_path / "out"
    run_file(run, out)
    before = files_of(out)

    def progress(_: float, stage: str) -> None:
        if stage.startswith("assembling"):
            raise _StopError

    with pytest.raises(_StopError):
        run_file(run, out, overwrite=True, progress=progress)
    assert files_of(out) == before


def test_an_earlier_run_is_replaced_only_when_asked(write_run: RunWriter, tmp_path: Path) -> None:
    run = _small(write_run)
    out = tmp_path / "out"
    run_file(run, out)
    with pytest.raises(RunOutputError, match="--overwrite"):
        run_file(run, out)
    run_file(run, out, overwrite=True)
    assert json.loads((out / "summary.json").read_text())["kind"] == "orss.run_output"


def test_a_directory_with_other_files_is_never_replaced(
    write_run: RunWriter, tmp_path: Path
) -> None:
    out = tmp_path / "mine"
    out.mkdir()
    (out / "notes.txt").write_text("keep")
    with pytest.raises(RunOutputError, match="not empty"):
        run_file(_small(write_run), out, overwrite=True)
    assert files_of(out) == {"notes.txt": b"keep"}


def test_command_line_runs_and_refuses(write_run: RunWriter, tmp_path: Path) -> None:
    run = _small(write_run)
    out = tmp_path / "out"
    runner = CliRunner()
    done = runner.invoke(app, ["run", str(run), "--output", str(out), "--quiet"])
    assert done.exit_code == 0, done.output
    assert "product.zarr" in done.output
    assert (out / "quicklook.png").is_file()
    refused = runner.invoke(app, ["run", str(run), "--output", str(out)])
    assert refused.exit_code == 2
    missing = runner.invoke(app, ["run", str(tmp_path / "absent.run.yaml")])
    assert missing.exit_code == 1


@pytest.mark.parametrize("name", ["field_spectrometer", "car_park_demo", "orchard"])
def test_examples_without_spectra_are_refused(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance: without a material pack these examples are refused, saying how
    to give one, and nothing is written."""
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
    out = tmp_path / "out"
    with pytest.raises(SpecValidationError, match="missing_spectra"):
        run_file(EXAMPLES / f"{name}.run.yaml", out, preview=True)
    assert not out.exists()


def test_the_car_park_without_its_models_is_refused(tmp_path: Path) -> None:
    """Its paints are typed in, so it needs no spectra, but its cars are fetched models: the
    refusal names them and says how large they are, and nothing is written."""
    out = tmp_path / "out"
    with pytest.raises(SpecValidationError, match=r"MB to download.*saloon_midsize") as refused:
        run_file(EXAMPLES / "car_park.run.yaml", out, preview=True)
    assert "missing_models" in str(refused.value)
    assert not out.exists()


@pytest.mark.slow
@pytest.mark.parametrize("name", ["flat_site_sentinel2", "vehicles_uav"])
def test_examples_without_library_spectra_run(name: str, tmp_path: Path) -> None:
    report = run_file(EXAMPLES / f"{name}.run.yaml", tmp_path / "out", preview=True)
    assert (report.output_dir / "product.zarr").is_dir()


def test_a_radiance_that_is_not_a_number_is_never_written(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = pipeline.assemble_block

    def poisoned(*args: Any) -> Any:
        block = real(*args)
        values = block.radiance_w_m2_sr_nm.copy()
        values[0, 0] = np.nan
        return dataclasses.replace(block, radiance_w_m2_sr_nm=values)

    monkeypatch.setattr(pipeline, "assemble_block", poisoned)
    out = tmp_path / "out"
    with pytest.raises(RenderError, match="not numbers"):
        run_file(_small(write_run), out)
    assert not out.exists()
