"""Earthworks under ``ground.graded`` (WP-2.9b-5b).

On a plane slope everything is closed form: the graded plane keeps the slope's direction at the
allowed gradient and the slope's height at the outline's middle, and beyond the shoulder the
bank may not leave that plane faster than the batter.
"""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from tests.scene.test_placement import terrain_of
from tests.scene.test_terrain_document import document, problems, write_dem

from orss.errors import TerrainError
from orss.geo import TerrainSurface
from orss.scene.grading import grade_terrain, graded_extent
from orss.scene.spec.models import GradedArea, SceneSpec
from orss.scene.terrain import load_terrain

OUTLINE = ((-12.0, -10.0), (14.0, -10.0), (14.0, 8.0), (-12.0, 8.0))
MIDDLE = (1.0, -1.0)


def hill(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(0.12 * x + 0.05 * y)  # 13 %


def graded(surface: TerrainSurface, *, slope: float = 5.0, batter: float = 50.0) -> TerrainSurface:
    area = GradedArea(outer_m=OUTLINE, max_slope_percent=slope, batter_percent=batter)
    return grade_terrain(surface, (area,))


def points(surface: TerrainSurface) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = surface.vertices_m.reshape(-1, 3)
    return v[:, 0], v[:, 1], v[:, 2]


def test_inside_is_one_plane_no_steeper_than_allowed_at_the_old_mean_height() -> None:
    before = terrain_of(hill, step=2.0)
    after = graded(before)
    x, y = np.meshgrid(np.linspace(-11.9, 13.9, 97), np.linspace(-9.9, 7.9, 83))
    steep = math.hypot(0.12, 0.05)
    gradient = np.array([0.12, 0.05]) * 0.05 / steep
    middle = float(before.height(*MIDDLE))
    expected = middle + (x - MIDDLE[0]) * gradient[0] + (y - MIDDLE[1]) * gradient[1]
    np.testing.assert_allclose(after.height(x, y), expected, atol=2e-3)
    assert np.all(after.slope_aspect(x, y)[0] <= math.degrees(math.atan(0.05)) + 1e-6)


def test_far_off_is_untouched_and_the_bank_is_no_steeper_than_asked() -> None:
    before = terrain_of(hill, step=2.0)
    after = graded(before)
    x, y, z = points(before)
    moved = after.vertices_m.reshape(-1, 3)[:, 2] - z
    east = np.maximum(np.maximum(-12 - x, x - 14), 0)
    north = np.maximum(np.maximum(-10 - y, y - 8), 0)
    away = np.hypot(east, north)
    # the ground differs from the graded plane by about (13 % - 5 %) of the distance from the
    # middle, under 2 m here, which a 1 in 2 bank closes within 9 m beyond the 2.8 m shoulder,
    # counting the rounded shoulder and toe and the fifth that noise may take off the distance
    np.testing.assert_array_equal(moved[away > 12], 0.0)
    assert moved.max() > 0.5  # filled below
    assert moved.min() < -0.5  # cut above
    assert abs(moved[away == 0].mean()) < 0.02  # as much cut as filled
    nx = after.vertices_m[..., 2]
    # the noise makes a bank locally steeper than the batter, by a third at most
    assert np.abs(np.diff(nx, axis=1)).max() <= (0.5 * 1.34 + 0.05) * 2.0


def test_gentle_ground_and_an_earlier_area_are_respected() -> None:
    gentle = terrain_of(lambda x, y: np.asarray(0.02 * x), step=2.0)
    np.testing.assert_allclose(graded(gentle).vertices_m, gentle.vertices_m, atol=1e-6)
    level = graded(terrain_of(hill, step=2.0), slope=0.0)
    x, y = np.meshgrid(np.linspace(-11, 13, 25), np.linspace(-9, 7, 17))
    middle = float(terrain_of(hill, step=2.0).height(*MIDDLE))
    np.testing.assert_allclose(level.height(x, y), middle, atol=2e-3)
    assert grade_terrain(gentle, ()) is gentle
    assert graded_extent(()) is None


def test_a_bank_that_runs_off_the_terrain_and_an_outline_off_it_are_refused() -> None:
    steep = terrain_of(lambda x, y: np.asarray(0.6 * x), half=20.0, step=2.0)
    with pytest.raises(TerrainError, match=r"ground\.graded\.0.*runs off"):
        graded(steep, batter=20.0)
    small = terrain_of(hill, half=10.0, step=2.0)
    with pytest.raises(TerrainError, match="reaches past the terrain"):
        graded(small)


def _with(area: dict[str, Any]) -> dict[str, Any]:
    data = document()
    data["ground"]["graded"] = [area]
    return data


def test_a_hillside_beyond_the_bank_is_left_as_it_is() -> None:
    """WP-2.9b-5b: the envelope of a bank also meets a mountain far off, which is no earthwork.

    Flat ground round the pad, then a 1 in 1 face from 100 m east rising 300 m: it crosses the
    1 in 2 envelope of the pad and runs to the edge of the mesh, and nothing may change."""

    def face(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip(x - 100.0, 0.0, 300.0) + 0.02 * x)

    before = terrain_of(face, step=4.0, half=500.0)
    after = graded(before)
    np.testing.assert_allclose(after.vertices_m, before.vertices_m, atol=2e-3)


def test_the_document_checks_the_outline_and_the_slopes() -> None:
    assert "ground.terrain.graded.0" in problems(
        _with({"outer_m": [[0, 0], [1, 1], [1, 0], [0, 1]]})
    ).replace("tagged-union", "")
    for field, value in (("max_slope_percent", 20), ("batter_percent", 5)):
        with pytest.raises(ValidationError, match=field):
            SceneSpec.model_validate(_with({"outer_m": list(OUTLINE), field: value}))


def test_loading_grades_the_terrain(tmp_path: Any) -> None:
    sha = write_dem(tmp_path)
    data = document(sha)
    data["ground"]["graded"] = [{"outer_m": list(OUTLINE), "max_slope_percent": 0}]
    surface = load_terrain(SceneSpec.model_validate(data), tmp_path, pixel_m=1.0)
    x, y = np.meshgrid(np.linspace(-11, 13, 25), np.linspace(-9, 7, 17))
    assert np.ptp(surface.height(x, y)) < 1e-6


def test_shoulder_and_toe_are_rounded() -> None:
    # level ground, a level area raised 2 m above it by an earlier area: a plain fill
    ground = terrain_of(
        lambda x, y: np.where((np.abs(x) < 1) & (np.abs(y) < 1), 0.0, 0.0), step=0.5
    )
    mesh = ground.vertices_m.copy()
    inside = (np.abs(mesh[..., 0]) <= 13) & (np.abs(mesh[..., 1]) <= 11)
    mesh[..., 2] = np.where(inside, 2.0, 0.0)
    after = grade_terrain(
        replace(ground, vertices_m=mesh), (GradedArea(outer_m=OUTLINE, max_slope_percent=0),)
    )
    x = np.arange(14.0, 30.0, 0.5)
    z = after.height(x, np.full(x.size, -1.0))
    step = np.diff(z) / 0.5
    assert np.all(step <= 1e-9)  # falling all the way
    assert np.abs(np.diff(step)).max() < 0.3  # the slope turns gradually, never at a corner
    assert step.min() < -0.45  # and the bank itself is there
    assert z[-1] == pytest.approx(0.0, abs=1e-6)


def test_the_toe_follows_the_scenes_seed() -> None:
    before = terrain_of(hill, step=1.0)
    area = (GradedArea(outer_m=OUTLINE),)
    one, again, other = (grade_terrain(before, area, seed) for seed in (1, 1, 2))
    np.testing.assert_array_equal(one.vertices_m, again.vertices_m)
    assert np.abs(one.vertices_m - other.vertices_m).max() > 0.05
    x, y = np.meshgrid(np.linspace(-11, 13, 25), np.linspace(-9, 7, 17))
    np.testing.assert_array_equal(one.height(x, y), other.height(x, y))  # the plane is the same
