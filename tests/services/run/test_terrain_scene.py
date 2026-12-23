"""A run of a terrain scene (WP-2.9b-5): checked on the terrain, refused by the 3D view."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.scene.test_terrain_document import document, write_dem
from tests.services.run.conftest import RunWriter, sensor_document

from orss.errors import TerrainUnsupportedError
from orss.scene.spec.models import SceneSpec
from orss.services.geometry import check_geometry
from orss.services.geometry.run import check_run_file
from orss.services.scene3d import view_of


def test_the_check_is_made_on_the_terrain(write_run: RunWriter, tmp_path: Path) -> None:
    folder = tmp_path / "case"
    folder.mkdir()
    sha = write_dem(folder)
    run = write_run(document(sha), sensor_document(view_zenith_deg=30.0, view_azimuth_deg=90.0))
    check = check_run_file(run)
    terrain = check.terrain
    assert terrain is not None
    # the camera is 500 m above the ground at the target, seen from the east at 30 degrees
    camera = check.summary.camera
    target_z = float(terrain.height(0.0, 0.0))
    assert camera.position_m[2] == pytest.approx(target_z + 500.0, abs=0.01)
    assert camera.position_m[0] == pytest.approx(500.0 * np.tan(np.radians(30.0)), abs=0.01)
    footprint = check.summary.footprint
    assert footprint is not None
    # The ground rises to the east by 0.5 m a post of 15.73 m, so the corners of the image are
    # where their rays meet that plane, not z = 0. From the target, the camera is at
    # (500 tan 30, 0, 500) and the rays through the left and right edges, 8 m of the image at
    # 500 m, have east and up parts 500 F -/+ 8 R.
    slope, sin, cos = 0.5 / 15.73, np.sin(np.radians(30.0)), np.cos(np.radians(30.0))
    start = np.array([500.0 * sin / cos, 500.0])
    edges = []
    for side in (-8.0, 8.0):
        east, up = -500.0 * sin + side * cos, -500.0 * cos - side * sin
        along = (slope * start[0] - start[1]) / (up - slope * east)
        edges.append(start[0] + along * east)
    assert footprint.east_range_m == pytest.approx(edges, rel=5e-3)
    assert not [p for p in check.geometry.problems if p.code.startswith("camera")]
    assert check.plan_png().startswith(b"\x89PNG")


def test_without_the_file_the_camera_is_not_judged_and_a_note_says_so() -> None:
    spec = SceneSpec.model_validate(document())
    report = check_geometry(spec)
    assert any("was not read" in n for n in report.notes)


def test_a_camera_under_the_hills_is_a_problem(write_run: RunWriter, tmp_path: Path) -> None:
    folder = tmp_path / "case"
    folder.mkdir()
    sha = write_dem(folder)
    scene = document(sha, extent_m=[-500, -500, 500, 500])
    # from the east, nearly level: 500 m out the ground has risen 16 m and the camera 10 m
    sensor = sensor_document(altitude_m=10.0, view_zenith_deg=88.85, view_azimuth_deg=90.0)
    check = check_run_file(write_run(scene, sensor))
    assert "camera_below_terrain" in [p.code for p in check.geometry.problems]


def test_a_building_the_slope_buries_is_reported(write_run: RunWriter, tmp_path: Path) -> None:
    folder = tmp_path / "case"
    folder.mkdir()
    sha = write_dem(folder)
    scene = document(sha)
    scene["objects"]["hut"]["geometry"]["size_m"] = [200, 4, 3]  # the ground rises 6 m under it
    scene["objects"]["hut"]["transform"]["translation_m"] = [0, 0, 1.5]
    check = check_run_file(write_run(scene))
    assert "buried_by_slope" in [p.code for p in check.geometry.problems]
    # review S4: on a plinth it stands at the middle height, and the uphill end still buries it
    scene["objects"]["hut"] |= {"seat": "plinth"}
    scene["objects"]["hut"]["geometry"]["size_m"] = [200, 4, 2]
    scene["objects"]["hut"]["transform"]["translation_m"] = [0, 0, 1.0]
    check = check_run_file(write_run(scene))
    assert "buried_by_slope" in [p.code for p in check.geometry.problems]


def test_the_3d_view_refuses_and_says_what_is_missing() -> None:
    kwargs: dict[str, Any] = {"name": "s", "run": None, "revision": "r", "mesh_bounds": {}}
    with pytest.raises(TerrainUnsupportedError, match=r"3D view yet\. The scene document is valid"):
        view_of(SceneSpec.model_validate(document()), **kwargs)
