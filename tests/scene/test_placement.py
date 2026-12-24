"""Seating objects on terrain (WP-2.9b-5, ADR-0003 decision 4).

The oracles are closed forms on planes, and on rough ground a search that samples the
footprint's edges and area far more finely than the mesh, with ``TerrainSurface.height``
(itself tested against closed forms in tests/geo).
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import sensor_document

from orss.errors import OutsideTerrainError
from orss.geo import ElevationGrid, GridCrs, LocalFrame, TerrainSurface, build_terrain, to_utm
from orss.instrument.spec.models import SensorSpec
from orss.render.geometry import transform_matrix
from orss.render.scene import compile_scene
from orss.scene import footprints, placement
from orss.scene.footprints import Rings, contains
from orss.scene.placement import ground_range, seat_scene
from orss.scene.spec.models import SceneSpec
from orss.services.geometry import checks
from orss.services.geometry.checks import check_geometry
from orss.services.specs.acquisition import effective_acquisition

FRAME = LocalFrame(45.0, -3.0)  # on the central meridian of UTM zone 30
_K0 = 0.9996


def terrain_of(
    shape: Callable[[np.ndarray, np.ndarray], np.ndarray], half: float = 60.0, step: float = 4.0
) -> TerrainSurface:
    east, north = (float(v) for v in to_utm(45.0, -3.0, zone=30)[:2])
    n = round(2 * half / step) + 1

    def build(elevation: np.ndarray) -> TerrainSurface:
        grid = ElevationGrid(
            elevation_m=elevation,
            x_first=east - _K0 * half,
            y_first=north + _K0 * half,
            x_step=_K0 * step,
            y_step=_K0 * step,
            crs=GridCrs(32630, "WGS 84", 30, False),
            registration="point",
            vertical_datum="EGM2008",
            vertical_datum_from_file=True,
            sha256="0" * 64,
            window=(0, 0),
        )
        return build_terrain(grid, FRAME)

    flat = build(np.full((n, n), 100.0))
    x, y = flat.vertices_m[..., 0], flat.vertices_m[..., 1]
    return build(100.0 + shape(x, y))


def rough(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    values = np.random.default_rng(5).uniform(0.0, 3.0, x.shape)
    return np.asarray(values + 0.2 * x)


def plane(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(0.3 * x - 0.1 * y)


def scene(objects: dict[str, Any]) -> SceneSpec:
    for number, obj in enumerate(objects.values(), start=1):
        obj.setdefault("material", "m")
        obj.setdefault("semantic_class", "building")
        obj.setdefault("instance_id", number)
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 100.0},
            "ground": {"material": "m"},
            "materials": {"m": {"reflectance": 0.2}},
            "objects": objects,
        }
    )


def box(x: float, y: float, size: tuple[float, float, float], **extra: Any) -> dict[str, Any]:
    return {
        "geometry": {"type": "box", "size_m": list(size)},
        "transform": {"translation_m": [x, y, size[2] / 2]},
        **extra,
    }


def polygon(outline: list[list[float]], top: float, **extra: Any) -> dict[str, Any]:
    return {
        "geometry": {"type": "extruded_polygon", "outer_m": outline, "top_m": top},
        **extra,
    }


def square(x: float, y: float, half: float) -> list[list[float]]:
    return [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]]


def searched(surface: TerrainSurface, rings: Rings, spacing: float = 0.02) -> tuple[float, float]:
    """The oracle: heights at points all along the edges and over the area."""
    points = [rings.points]
    for a, b in zip(rings.points, rings.ends, strict=True):
        n = math.ceil(float(np.linalg.norm(b - a)) / spacing) + 1
        points.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    low, high = rings.points.min(axis=0), rings.points.max(axis=0)
    x, y = np.meshgrid(*(np.arange(low[i], high[i], 10 * spacing) for i in (0, 1)))
    grid = np.column_stack([x.ravel(), y.ravel()])
    points.append(grid[contains(rings, grid)])
    every = np.concatenate(points)
    z = surface.height(every[:, 0], every[:, 1])
    return float(z.min()), float(z.max())


def test_the_extremes_under_a_footprint_are_exact_on_rough_ground() -> None:
    surface = terrain_of(rough)
    rng = np.random.default_rng(11)
    for number in range(40):
        angle = np.sort(rng.uniform(0, 2 * math.pi, 7))
        radius = rng.uniform(0.3, 9.0, 7)
        centre = rng.uniform(-40, 40, 2)
        outline = centre + np.column_stack([np.cos(angle), np.sin(angle)]) * radius[:, None]
        rings = [outline]
        if number % 4 == 0:  # with a hole, whose edges bound the ground covered too
            rings.append(centre + 0.3 * (outline - centre))
        found = Rings.of(*rings)
        low, high = ground_range(surface, found)
        seen_low, seen_high = searched(surface, found)
        # nothing sampled lies outside the range, and the range is reached to within the
        # slope (below 1.2) times the sampling distance
        assert low <= seen_low + 1e-9
        assert seen_low - low < 0.25
        assert high >= seen_high - 1e-9
        assert high - seen_high < 0.25


def test_a_footprint_inside_one_cell_is_found() -> None:
    surface = terrain_of(plane)
    low, high = ground_range(surface, Rings.of(square(1.7, 1.9, 0.2)))
    assert low == pytest.approx(0.3 * 1.5 - 0.1 * 2.1, abs=2e-3)
    assert high == pytest.approx(0.3 * 1.9 - 0.1 * 1.7, abs=2e-3)


def placed_points(obj: Any, seat: Any, local: list[tuple[float, float, float]]) -> np.ndarray:
    """Points of an object's own frame, where the placement puts them."""
    t = obj.transform
    matrix = seat.apply(transform_matrix(t.translation_m, t.rotation_deg, t.scale))
    return np.asarray([matrix @ (*p, 1.0) for p in local])


def test_no_corner_of_a_building_is_clear_of_rough_ground() -> None:
    surface = terrain_of(rough)
    rng = np.random.default_rng(3)
    objects = {}
    for number in range(20):
        x, y = rng.uniform(-40, 40, 2)
        angle = np.sort(rng.uniform(0, 2 * math.pi, 5))
        outline = [[x + 5 * math.cos(a), y + 5 * math.sin(a)] for a in angle]
        objects[f"b{number:02d}"] = polygon(outline, 4.0)
    found = scene(objects)
    seats = seat_scene(found, surface)
    for name, obj in found.objects.items():
        points = np.asarray(obj.geometry.outer_m)  # type: ignore[union-attr]
        for a, b in zip(points, np.roll(points, -1, axis=0), strict=True):
            along = a + np.linspace(0, 1, 400)[:, None] * (b - a)
            ground = surface.height(along[:, 0], along[:, 1])
            assert seats[name].pivot[2] <= ground.min() + 1e-9
        rings = Rings.of(points)
        assert seats[name].pivot[2] == pytest.approx(searched(surface, rings)[0], abs=0.25)


def test_each_kind_of_seat_on_a_plane() -> None:
    surface = terrain_of(plane)
    found = scene(
        {
            "house": box(10.0, 5.0, (4.0, 2.0, 3.0)),
            "tree": {"geometry": {"type": "sphere", "radius_m": 1.0},
                     "transform": {"translation_m": [-8, 4, 1.0]}},
            "car": box(3.0, -6.0, (4.0, 2.0, 1.4), seat="tilt"),
        }
    )  # fmt: skip
    seats = seat_scene(found, surface)
    # lowest: the corner at (8, 4) of x in [8, 12], y in [4, 6]
    assert seats["house"].pivot[2] == pytest.approx(0.3 * 8 - 0.1 * 6, abs=2e-3)
    base = placed_points(found.objects["house"], seats["house"], [(2, 1, -1.5), (-2, -1, -1.5)])
    assert base[:, 2] == pytest.approx([seats["house"].pivot[2]] * 2)
    assert seats["tree"].pivot[2] == pytest.approx(0.3 * -8 - 0.1 * 4, abs=2e-3)
    assert seats["tree"].seat == "centre"
    # tilt: all four wheels on the plane
    car = found.objects["car"]
    corners = [(sx * 0.5, sy * 0.5, -0.5) for sx in (-1, 1) for sy in (-1, 1)]
    matrix = transform_matrix(car.transform.translation_m)
    matrix[:, :3] *= (4.0, 2.0, 1.4)
    wheels = np.asarray([seats["car"].apply(matrix) @ (*p, 1.0) for p in corners])
    np.testing.assert_allclose(wheels[:, 2], surface.height(wheels[:, 0], wheels[:, 1]), atol=2e-3)
    normal = np.array([-0.3, 0.1, 1.0]) / math.sqrt(1.1)
    assert seats["car"].rotation[:, 2] == pytest.approx(normal, abs=1e-4)
    assert seats["car"].rotation @ seats["car"].rotation.T == pytest.approx(np.eye(3), abs=1e-12)


def test_parts_of_a_building_share_a_level() -> None:
    surface = terrain_of(plane)
    found = scene(
        {
            "hall": polygon(square(0.0, 0.0, 4.0), 6.0),
            "wing": polygon(square(9.0, 0.0, 3.0), 3.0, level_with="hall"),
            "tower": polygon(square(-10.0, 0.0, 2.0), 9.0),
            "bridge": {
                "geometry": {"type": "extruded_polygon", "outer_m": square(-20.0, 0.0, 2.0),
                             "base_m": 3.0, "top_m": 4.0},
                "level_with": "hall",
            },
        }
    )  # fmt: skip
    seats = seat_scene(found, surface)
    level = 0.3 * -4 - 0.1 * 4  # the lowest corner of hall and wing: the bridge does not stand
    assert seats["hall"].pivot[2] == seats["wing"].pivot[2] == seats["bridge"].pivot[2]
    assert seats["hall"].pivot[2] == pytest.approx(level, abs=2e-3)
    assert seats["tower"].pivot[2] == pytest.approx(0.3 * -12 - 0.1 * 2, abs=2e-3)


def test_a_group_moves_as_one_thing() -> None:
    surface = terrain_of(plane)
    shared = {"group": "boat", "instance_id": 4}
    found = scene(
        {
            "boat": box(0.0, 0.0, (6.0, 2.0, 1.0), **shared),
            "cabin": {
                "geometry": {"type": "box", "size_m": [2.0, 1.0, 1.0]},
                "transform": {"translation_m": [1.0, 0.0, 1.5]},
                **shared,
            },
        }
    )
    seats = seat_scene(found, surface)
    assert seats["boat"].pivot == pytest.approx(seats["cabin"].pivot)
    heights = [
        placed_points(found.objects[n], seats[n], [(0, 0, 0)])[0, 2] for n in ("boat", "cabin")
    ]
    assert heights[1] - heights[0] == pytest.approx(1.0)  # as in the document


def test_past_the_terrain_is_refused_with_the_name() -> None:
    with pytest.raises(OutsideTerrainError, match=r"objects\.shed"):
        seat_scene(scene({"shed": box(59.0, 0.0, (4.0, 4.0, 2.0))}), terrain_of(plane))


def test_s4_s5_blocks_and_bands_change_nothing_and_the_seats_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ring = [
        [30 * math.cos(k / 200 * 2 * math.pi), 20 * math.sin(k / 200 * 2 * math.pi)]
        for k in range(200)
    ]
    doc = scene(
        {
            "yard": {"geometry": {"type": "extruded_polygon", "outer_m": ring, "top_m": 3}},
            "hut": {
                "geometry": {"type": "box", "size_m": [6, 3, 2]},
                "transform": {"translation_m": [-40, 30, 1]},
            },
        }
    )
    whole = seat_scene(doc, terrain_of(rough, step=2.0))
    for module, name in ((placement, "_PAIRS"), (placement, "_BAND_POSTS"), (footprints, "_BLOCK")):
        monkeypatch.setattr(module, name, 7)
    ground = terrain_of(rough, step=2.0)
    pieces = seat_scene(doc, ground)
    for key, seat in whole.items():
        assert pieces[key].ground_low_m == seat.ground_low_m
        assert pieces[key].ground_high_m == seat.ground_high_m
    # a plan asks to compile and again to check: the ground is read once
    monkeypatch.setattr(placement, "ground_range", None)
    assert seat_scene(doc, ground).keys() == whole.keys()


def _level(objects: dict[str, Any], name: str) -> float:
    return float(seat_scene(scene(objects), terrain_of(plane))[name].pivot[2])


def test_s6_footprints_follow_the_shape_its_turn_and_its_scale() -> None:
    steep = math.hypot(0.3, 0.1)
    pole = {"geometry": {"type": "cylinder", "radius_m": 5, "height_m": 2}}
    # the ring holds the circle: no higher than its lowest, and by no more than the ring adds
    lowest = _level({"a": pole}, "a")
    assert -steep * 5 / math.cos(math.pi / 32) - 1e-6 <= lowest <= -steep * 5 + 1e-6
    beam = {
        "geometry": {"type": "box", "size_m": [20, 2, 1]},
        "transform": {"translation_m": [0, 0, 0.5], "rotation_deg": [0, 0, 90]},
    }
    assert _level({"a": beam}, "a") == pytest.approx(-0.3 * 1 - 0.1 * 10, abs=1e-6)
    yard = {
        "geometry": {
            "type": "extruded_polygon",
            "outer_m": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
            "top_m": 1,
        },
        "transform": {"scale": [5, 5, 1]},
    }
    assert _level({"a": yard}, "a") == pytest.approx(-(0.3 + 0.1) * 10, abs=1e-6)


def test_s6_a_flat_plane_tilts_unless_told_otherwise() -> None:
    sheet = {"geometry": {"type": "plane", "size_m": [4, 4]}}
    assert seat_scene(scene({"a": sheet}), terrain_of(plane))["a"].seat == "tilt"


def test_s6_a_mesh_is_seated_by_its_extent_when_compiled(tmp_path: Path) -> None:
    (tmp_path / "bar.obj").write_text(
        "v -10 -1 0\nv 10 -1 0\nv 10 1 0\nv -10 1 0\nf 1 2 3\nf 1 3 4\n"
    )
    bar = {"geometry": {"type": "mesh", "path": "bar.obj"}, "seat": "lowest"}
    data = scene({"bar": bar}).model_dump(mode="json")
    data["origin"] = {"latitude_deg": 45.0, "longitude_deg": -3.0}
    data["ground"] = {
        "type": "terrain",
        "material": "m",
        "elevation": {"path": "dem.tif", "sha256": "0" * 64, "credit": "x"},
    }
    compiled = compile_scene(
        SceneSpec.model_validate(data), assets_dir=tmp_path, terrain=terrain_of(plane)
    )
    assert compiled.instances[0].matrix[2, 3] == pytest.approx(-0.3 * 10 - 0.1, abs=1e-6)


def test_s6_the_checks_judge_objects_where_they_stand(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[np.ndarray] = []
    monkeypatch.setattr(checks, "_camera_checks", lambda items, camera, found: seen.append(items))
    car = {
        "geometry": {"type": "box", "size_m": [4.5, 1.8, 1.5]},
        "transform": {"translation_m": [30, 0, 0.75], "rotation_deg": [0, 0, 40]},
        "seat": "tilt",
    }
    doc = scene({"car": car})
    ground = terrain_of(plane)
    sensor = SensorSpec.model_validate(sensor_document())
    acquisition = effective_acquisition(None, doc, sensor)
    check_geometry(doc, sensor=sensor, acquisition=acquisition, terrain=ground)
    (items,) = seen
    # the box round the car as the renderer places it, corner by corner
    seat = seat_scene(doc, ground)["car"]
    matrix = seat.apply(transform_matrix((30, 0, 0.75), (0, 0, 40), (1, 1, 1)))
    corners = np.array(
        [
            matrix[:, :3] @ (x, y, z) + matrix[:, 3]
            for x in (-2.25, 2.25)
            for y in (-0.9, 0.9)
            for z in (-0.75, 0.75)
        ]
    )
    np.testing.assert_allclose(items.low[0], corners.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(items.high[0], corners.max(axis=0), atol=1e-6)


def test_s6_a_building_high_on_the_slope_is_not_called_buried() -> None:
    hut = {
        "geometry": {"type": "box", "size_m": [4, 4, 3]},
        "transform": {"translation_m": [40, 0, 1.5]},
    }  # the ground under it is 12 m up and rises 1.6 m across it
    report = check_geometry(scene({"hut": hut}), terrain=terrain_of(plane))
    # not buried, but cut into the slope by the 1.6 m it rises (WP-2.9c)
    assert [p.code for p in report.problems] == ["sinks_into_terrain"]


def test_s6_ground_past_thirty_degrees_round_the_objects_is_named() -> None:
    hut = {"geometry": {"type": "box", "size_m": [4, 4, 30]}}
    ground = terrain_of(lambda x, y: np.asarray(math.tan(math.radians(40)) * x))
    report = check_geometry(scene({"hut": hut}), terrain=ground)
    assert "steep_terrain" in [p.code for p in report.problems]


def test_s6_the_flat_shadow_check_is_left_out_on_terrain() -> None:
    mast = {
        "geometry": {"type": "box", "size_m": [30, 30, 200]},
        "transform": {"translation_m": [30, 0, 100]},
    }
    doc = scene({"mast": mast})
    sensor = SensorSpec.model_validate(sensor_document(pixels=40))
    acquisition = effective_acquisition(None, doc, sensor)
    flat = check_geometry(doc, sensor=sensor, acquisition=acquisition)
    assert "shadow_across_image" in [p.code for p in flat.problems]
    hilly = check_geometry(
        doc, sensor=sensor, acquisition=acquisition, terrain=terrain_of(plane, half=200.0)
    )
    assert "shadow_across_image" not in [p.code for p in hilly.problems]
