"""WP-2.13e after review: a grid that the run refuses is an error of the check, naming the band."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from orss.cli.main import app
from orss.errors import SpecValidationError
from orss.services.specs.crosscheck import load_run_bundle

EXAMPLES = Path(__file__).parents[3] / "examples"


def run_files(tmp_path: Path, start_nm: float, stop_nm: float, sensor: str) -> Path:
    scene = (EXAMPLES / "scenes" / "flat_site.yaml").read_text("utf-8")
    (tmp_path / "scene.yaml").write_text(scene, "utf-8")
    path = tmp_path / "run.yaml"
    path.write_text(
        "kind: run\nschema_version: 0\nscene: {path: scene.yaml}\n"
        f"sensor: {sensor}\natmosphere: {{preset: none}}\n"
        f"spectral_grid: {{start_nm: {start_nm}, stop_nm: {stop_nm}, step_nm: 1}}\nseed: 1\n",
        "utf-8",
    )
    return path


def test_a_grid_that_cuts_a_tabulated_band_is_an_error(tmp_path: Path) -> None:
    """Dragonette-003 on 430 to 900 nm held 0.9976 of a band: `check` passed, `run` refused."""
    path = run_files(tmp_path, 430, 900, "{preset: wyvern_dragonette_003}")
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(path)
    messages = [i.message for i in caught.value.issues if i.severity.value == "error"]
    assert any("band 'b445'" in m and "0.999" in m for m in messages), messages
    assert not any("min_coverage" in m for m in messages)
    result = CliRunner().invoke(app, ["run", str(path), "-o", str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "b445" in result.output
    assert "min_coverage" not in result.output


def test_the_grid_the_message_asks_for_is_accepted(tmp_path: Path) -> None:
    path = run_files(tmp_path, 400, 1000, "{preset: wyvern_dragonette_003}")
    load_run_bundle(path)


def test_a_huge_response_is_refused_by_check(tmp_path: Path) -> None:
    """Values near the largest float used to end `orss check` in an IndexError."""
    (tmp_path / "sensor.yaml").write_text(HUGE, "utf-8")
    path = run_files(tmp_path, 400, 700, "{path: sensor.yaml}")
    result = CliRunner().invoke(app, ["check", str(path)])
    assert result.exit_code == 1, result.output
    assert "at most 1e+06" in result.output


HUGE = """\
kind: sensor
schema_version: 0
bands:
  type: list
  items:
    - id: b
      center_nm: 550
      fwhm_nm: 50
      response:
        wavelength_nm: [500, 550, 600]
        relative_response: [0.0, 1.0e+308, 0.0]
camera: {type: gsd, gsd_m: 5, swath_m: 100}
platform: {altitude_m: 500000}
"""
