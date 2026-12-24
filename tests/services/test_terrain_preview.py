"""WP-2.9c c-1 (3) and c-2 (5): what a check says of the elevation and of objects on it, and
the terrain on the plan."""

import io
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image
from tests.geo.terrain_dems import GRADE, write_ramp
from tests.services.test_terrain_import import PLACE, UNITS, checked, command

from orss.services.geometry.relief import Relief, read_relief
from orss.services.geometry.text import render_check
from orss.services.run.terrain import RunGround


def scene_on_ramp(folder: Path, *boxes: tuple[str, float, float]) -> None:
    """A scene on the ramp with boxes ``(name, side_m, seat_east)`` 3 m tall."""
    source = write_ramp(folder)
    result = command(str(source), *PLACE, *UNITS, "-o", str(folder / "scene.yaml"))
    assert result.exit_code == 0, result.output
    scene = yaml.safe_load((folder / "scene.yaml").read_text())
    scene["objects"] = {
        name: {
            "geometry": {"type": "box", "size_m": [side, 2, 3]},
            "transform": {"translation_m": [east, 0, 1.5]},
            "material": "ground",
            "semantic_class": "building",
            "instance_id": number,
        }
        for number, (name, side, east) in enumerate(boxes, start=1)
    }
    (folder / "scene.yaml").write_text(yaml.safe_dump(scene))


def test_c1_check_says_which_elevation_and_its_resolution_against_the_pixel(
    tmp_path: Path,
) -> None:
    scene_on_ramp(tmp_path)
    check = checked(tmp_path)
    (note,) = [n for n in check.geometry.notes if "elevation" in n]
    # posts 11.1 m apart (north to south, the larger), pixels 500 m * 5.5 um / 8 mm = 0.34 m
    assert re.match(
        r"11\.1 m elevation under 0\.34\d* m pixels \(scene-elevation-\w{8}\.tif, ", note
    )
    assert "EGM2008): slopes are smooth between the posts" in note
    assert "narrower than 22.2 m are not in the ground" in note
    assert note in render_check(check)


def test_c1_objects_that_float_or_sink_more_than_half_a_metre_are_said(tmp_path: Path) -> None:
    # on a grade of 0.1 a box stands on the lowest ground under it and is cut into the rise:
    # 20 m long rises 2 m, 3 m long rises 0.3 m
    scene_on_ramp(tmp_path, ("long", 20.0, -50.0), ("short", 3.0, 50.0))
    problems = {p.code: p for p in checked(tmp_path).geometry.problems}
    assert "floats_over_terrain" not in problems
    sinks = problems["sinks_into_terrain"]
    assert sinks.objects == ("long",)
    assert "by more than 0.5 m" in sinks.message
    found = re.search(r"long sinks ([\d.]+) m into the ground", sinks.message)
    assert found is not None
    assert float(found[1]) == pytest.approx(20 * GRADE, abs=0.1)

    scene = yaml.safe_load((tmp_path / "scene.yaml").read_text())
    scene["objects"]["long"]["seat"] = "centre"
    (tmp_path / "scene.yaml").write_text(yaml.safe_dump(scene))
    problems = {p.code: p for p in checked(tmp_path).geometry.problems}
    found = re.search(r"long floats ([\d.]+) m above", problems["floats_over_terrain"].message)
    assert found is not None
    # seated at its middle, half the rise is under it and half over
    assert float(found[1]) == pytest.approx(10 * GRADE, abs=0.1)
    assert "long" in problems["sinks_into_terrain"].objects

    scene["objects"]["long"]["seat"] = "tilt"
    (tmp_path / "scene.yaml").write_text(yaml.safe_dump(scene))
    codes = {p.code for p in checked(tmp_path).geometry.problems}
    assert not codes & {"floats_over_terrain", "sinks_into_terrain"}


def test_c2_the_plan_has_relief_contours_and_says_the_terrain_in_words(tmp_path: Path) -> None:
    scene_on_ramp(tmp_path, ("hut", 8.0, 0.0))
    check = checked(tmp_path)
    words = check.terrain_text()
    assert words is not None
    assert "heights above EGM2008" in words
    # the ramp rises to the east
    high = re.search(r"highest [\d.]+ m at east (-?\d+)", words)
    low = re.search(r"lowest [\d.]+ m at east (-?\d+)", words)
    assert high is not None
    assert low is not None
    assert int(high[1]) > 0 > int(low[1])
    interval = re.search(r"Contour lines every ([\d.]+) m", words)
    assert interval is not None
    assert words in render_check(check)

    plan = np.asarray(Image.open(io.BytesIO(check.plan_png())).convert("RGB"), int)[:, :800]
    brown = (np.abs(plan - (138, 90, 48)).sum(axis=2) < 6) | (
        np.abs(plan - (96, 56, 20)).sum(axis=2) < 6
    )
    # lines of one height run north to south on an east ramp: columns of brown, not rows
    columns = np.flatnonzero(brown[300:500].sum(axis=0) > 150)
    assert len(columns) >= 3
    assert not (brown[:, 100:700].sum(axis=1) > 450).any()


def test_c2_relief_is_exact_where_the_ground_is_and_nothing_where_it_is_not(
    tmp_path: Path,
) -> None:
    scene_on_ramp(tmp_path)
    terrain = checked(tmp_path).terrain
    assert terrain is not None
    relief = read_relief(terrain, (0.0, 0.0), 100.0)
    assert relief is not None
    east, _ = relief.point(0, 0)
    # the datum's heights, not the scene's z
    assert relief.height_m[0, 0] == pytest.approx(100.0 + GRADE * east, abs=0.01)
    assert relief.highest_m - relief.lowest_m == pytest.approx(GRADE * 100.0, rel=0.01)
    assert relief.interval_m == 0.5  # 10 lines at most over just under 10 m
    assert math.isnan(read_relief(terrain, (0.0, 0.0), 1e5).height_m[0, 0])  # type: ignore[union-attr]
    assert read_relief(terrain, (4e4, 4e4), 100.0) is None


def test_c2_north_is_up_on_the_relief() -> None:
    def height(x: np.ndarray, y: np.ndarray, outside_nan: bool = False) -> np.ndarray:
        return 0.1 * y

    relief = read_relief(SimpleNamespace(height=height, reference_m=0.0), (0.0, 0.0), 100.0)  # type: ignore[arg-type]
    assert relief is not None
    assert relief.height_m[0, 0] > 4.9
    assert relief.height_m[-1, 0] < -4.9
    assert relief.point(0, 0)[1] > 0


def test_c2_the_edge_of_the_ground_draws_no_contours_of_its_own() -> None:
    values = np.full((100, 100), 50.0)
    values[:, 60:] = np.nan  # level ground that ends
    values[0, 0] = 40.0  # so that there is an interval to draw
    relief = Relief(values, (0.0, 0.0), 100.0)
    canvas = Image.new("RGB", (400, 400), (255, 255, 255))
    relief.contours(canvas, 400)
    drawn = (np.asarray(canvas) != 255).any(axis=2)
    assert not drawn[40:, 40:].any()


def test_c1_a_missing_shadow_note_names_the_margin() -> None:
    shading = SimpleNamespace(searched_all=False, searched_m=300.0)
    note = RunGround.shadow_note.fget(SimpleNamespace(shading=shading, sun_elevation_deg=20.0))  # type: ignore[attr-defined]
    assert "--margin-m" in note


def test_c1_a_buried_object_is_not_also_said_to_sink(tmp_path: Path) -> None:
    # 100 m long on a grade of 0.1 rises 10 m: over the top of a 3 m box
    scene_on_ramp(tmp_path, ("long", 100.0, 0.0), ("middle", 20.0, -100.0))
    problems = {p.code: p for p in checked(tmp_path).geometry.problems}
    assert problems["buried_by_slope"].objects == ("long",)
    sinks = problems["sinks_into_terrain"]
    assert sinks.objects == ("middle",)
    assert sinks.message.startswith("1 object cuts into the ground")


def test_c1_one_line_a_kind_names_the_three_worst(tmp_path: Path) -> None:
    sides = {"a": 8.0, "b": 20.0, "c": 12.0, "d": 16.0, "e": 6.0}
    scene_on_ramp(tmp_path, *((n, s, -150.0 + 60 * k) for k, (n, s) in enumerate(sides.items())))
    (sinks,) = [p for p in checked(tmp_path).geometry.problems if p.code.endswith("_terrain")]
    assert sinks.message.startswith("5 objects cut into the ground")
    assert re.search(r": b sinks .*; d sinks .*; c sinks .*; and 2 more", sinks.message)
