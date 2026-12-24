"""WP-2.17h: ``orss check`` refuses what ``orss run`` refuses of the atmosphere, in its words."""

import shutil
from pathlib import Path

import pytest

from orss.errors import SpecValidationError
from orss.services.geometry import check_run_file
from orss.services.run import load_run, plan_run

REPO = Path(__file__).resolve().parents[3]


def _project(folder: Path, sun_zenith_deg: float) -> Path:
    shutil.copytree(REPO / "examples", folder / "examples")
    scene = folder / "examples" / "scenes" / "vehicles.yaml"
    text = scene.read_text("utf-8")
    assert "solar_zenith_deg: 50" in text
    scene.write_text(text.replace("solar_zenith_deg: 50", f"solar_zenith_deg: {sun_zenith_deg}"))
    return folder / "examples" / "vehicles_uav.run.yaml"


def test_wp217h_a_sun_at_75_degrees_is_refused_by_check_as_by_run(tmp_path: Path) -> None:
    run = _project(tmp_path, 75)
    bundle, pack = load_run(run)
    with pytest.raises(SpecValidationError) as planned:
        plan_run(bundle, run.parent, pack=pack)
    with pytest.raises(SpecValidationError) as checked:
        check_run_file(run)
    assert "zenith angles up to 70 degrees, got 75.00" in str(checked.value)
    assert str(checked.value) == str(planned.value)


def test_wp217h_a_sun_below_the_limit_still_passes(tmp_path: Path) -> None:
    assert check_run_file(_project(tmp_path, 69)).summary is not None
