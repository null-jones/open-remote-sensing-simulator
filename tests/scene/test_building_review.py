"""WP-2.10e, after review: parts stand on the roof, limits hold before anything is built, and
what reads a building sees its real shape."""

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from tests.render.test_scene import Resolver
from tests.services.osm_scene.test_houses import _box, _build, _buildings, _house, _one

from orss.render import rust_loop
from orss.render.scene import compile_scene, prism_mesh
from orss.scene.building import (
    asked_openings,
    building_mesh,
    extent_of,
    opening_count,
    triangle_bound,
)
from orss.scene.placement import footprint
from orss.scene.spec.models import MAX_SCENE_OPENINGS, ExtrudedPolygon, SceneSpec
from orss.services import place_camera
from orss.services.geometry.instances import instances_of
from orss.services.osm_scene import BuilderOptions, builder, houses

L_SHAPE = [(0, 0), (12, 0), (12, 5), (6, 5), (6, 11), (0, 11)]
T_SHAPE = [(0, 0), (15, 0), (15, 5), (10, 5), (10, 12), (5, 12), (5, 5), (0, 5)]
TRIANGLE = [(0, 0), (14, 0), (7, 10)]
RECT = [(0, 0), (10, 0), (10, 7), (0, 7)]
WINDOWS = {"window_m": (1.2, 1.3), "spacing_m": 2.8}


def _building(outer: Any, **fields: Any) -> ExtrudedPolygon:
    fields.setdefault("top_m", 5.6)
    return ExtrudedPolygon(type="extruded_polygon", outer_m=outer, **fields)


def _faces(mesh: Any, slot: str) -> np.ndarray:
    return mesh.vertices[mesh.faces[mesh.face_slot == mesh.slots.index(slot)]]


def _inside(points: np.ndarray, ring: Any) -> np.ndarray:
    """Points inside a ring, by the winding angle: not the code under test."""
    v = np.asarray(ring, float)[None] - points[:, None]
    w = np.roll(v, -1, axis=1)
    angle = np.arctan2(v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0], (v * w).sum(axis=-1)).sum(
        axis=1
    )
    return np.abs(angle) > math.pi


def _roof_height(faces: np.ndarray, point: np.ndarray) -> float:
    """The highest roof triangle over a point, by barycentric coordinates."""
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (
            (point[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (point[1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        ) / det
        v = (
            (point[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) - (point[0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        ) / det
    hit = (np.abs(det) > 1e-9) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    assert hit.any(), f"no roof under {point}"
    z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
    return float(z[hit].max())


def _random_shape(rng: np.random.Generator) -> list[tuple[float, float]]:
    kind = int(rng.integers(5))
    if kind < 3:
        base = [L_SHAPE, T_SHAPE, TRIANGLE][kind]
    elif kind == 3:
        base = RECT
    else:
        n = int(rng.integers(5, 9))
        angle = (np.arange(n) + rng.uniform(0.2, 0.8, n)) * 2 * math.pi / n
        radius = rng.uniform(3, 10, n)
        base = [
            (float(r * math.cos(a)), float(r * math.sin(a)))
            for a, r in zip(angle, radius, strict=True)
        ]
    turn = math.radians(float(rng.uniform(0, 360)))
    c, s = math.cos(turn), math.sin(turn)
    return [(round(c * x - s * y, 3), round(s * x + c * y, 3)) for x, y in base]


def test_parts_stand_on_the_roof_and_inside_the_outline_for_random_outlines() -> None:
    """WP-2.10e review 1: every point of a part's foot is inside the outline and over the roof,
    a chimney reaches from under it to its height above, a roof window lies on one slope, and
    two parts share no ground. Checked by a winding angle and a vertical ray of this test."""
    rng = np.random.default_rng(np.random.SeedSequence(20261225))
    chimneys = windows = 0
    for number in range(400):
        outer = _random_shape(rng)
        form = str(rng.choice(["flat", "gabled", "hipped"]))
        ridge = round(float(rng.uniform(0, 360)), 3)
        roof: dict[str, Any] = {"form": form, "ridge_deg": ridge}
        if form != "flat":
            roof.update(rise_m=float(rng.uniform(1, 4)), eave_m=0.4, verge_m=0.2)
        entry = {"type": "extruded_polygon", "outer_m": outer, "top_m": 5.6, "roof": roof}
        planned = None if form == "flat" else houses.Roof(form, ridge, 3.0, 5.6, "x")
        added = houses.parts(entry, planned, ridge, np.random.default_rng(number))
        if not added:
            continue
        geometry = ExtrudedPolygon.model_validate({**entry, "roof": {**roof, "parts": added}})
        mesh = prism_mesh(geometry)
        cover = _faces(mesh, "roof")
        feet = []
        for part in geometry.roof.parts:  # type: ignore[union-attr]
            if part.type == "chimney":
                found = _faces(mesh, "chimneys").reshape(-1, 3)
                chimneys += 1
            else:
                found = _faces(mesh, "windows").reshape(-1, 3)
                windows += 1
            low, high = found[:, :2].min(axis=0), found[:, :2].max(axis=0)
            # the foot along the ridge's axes, a little inside its edges
            turn = math.radians(ridge)
            axes = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
            steps = np.linspace(-0.98, 0.98, 7)
            half = np.array(part.size_m) / 2
            foot = np.array(
                [
                    np.array(part.at_m) + (np.array([i, j]) * half) @ axes
                    for i in steps
                    for j in steps
                ]
            )
            assert np.all(low - 1e-3 <= foot.min(axis=0))
            assert np.all(high + 1e-3 >= foot.max(axis=0))
            assert _inside(foot, outer).all(), (number, part.type)
            under = np.array([_roof_height(cover, p) for p in foot])
            if part.type == "chimney":
                bottom, top = found[:, 2].min(), found[:, 2].max()
                assert bottom < under.min() - 0.02, "it floats or stands on one edge"
                assert bottom > under.min() - 0.3
                # the highest roof under it is at a corner of the foot or at the ridge
                assert top == pytest.approx(under.max() + part.height_m, abs=0.08)
            else:
                pane = _faces(mesh, "windows").reshape(-1, 3)
                off = np.array(
                    [
                        p[2] - _roof_height(cover, p[:2] * 0.999 + np.array(part.at_m) * 0.001)
                        for p in pane
                    ]
                )
                assert off == pytest.approx(np.full(len(off), 0.04), abs=0.01)
            feet.append((np.array(part.at_m) @ axes.T, half))
        if len(feet) == 2:
            apart = np.abs(feet[0][0] - feet[1][0]) - (feet[0][1] + feet[1][1])
            assert apart.max() > 0
    assert chimneys > 80
    assert windows > 30


@pytest.mark.parametrize("outer", [L_SHAPE, T_SHAPE, TRIANGLE], ids=["L", "T", "triangle"])
def test_the_builders_chimneys_are_over_the_house(outer: Any) -> None:
    """WP-2.10e review 1: through the map builder."""
    found = 0
    for seed in range(30):
        geometry = _one(_build([(outer, _house())], seed))["geometry"]
        for part in geometry.get("roof", {}).get("parts", []):
            x, y = part["at_m"]
            foot = np.array([(x + i * 0.2, y + j * 0.15) for i in (-1, 1) for j in (-1, 1)])
            assert _inside(foot, geometry["outer_m"]).all()
            found += 1
    assert found > 8


@pytest.mark.parametrize(
    ("at", "size"),
    [((9, 9), (0.6, 0.45)), ((5.9, 8), (0.6, 0.45)), ((3, 3), (7, 0.4))],
    ids=["in-the-notch", "across-a-wall", "too-long"],
)
def test_a_part_off_the_house_is_refused(at: Any, size: Any) -> None:
    part = {"type": "chimney", "at_m": at, "size_m": size}
    with pytest.raises(ValidationError, match=r"roof.parts.0.at_m"):
        _building(L_SHAPE, roof={"form": "flat", "parts": [part]})


def test_parts_that_share_ground_are_refused() -> None:
    parts = [{"type": "chimney", "at_m": (3, 3)}, {"type": "chimney", "at_m": (3.3, 3)}]
    with pytest.raises(ValidationError, match="overlaps another part"):
        _building(RECT, roof={"form": "flat", "parts": parts})


def _many(count: int, geometry: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
        "ground": {"material": "a", "semantic_class": "ground"},
        "materials": {"a": {"reflectance": {"type": "constant", "value": 0.3}}},
        "objects": {
            f"h{i}": {
                "geometry": geometry,
                "semantic_class": "building",
                "instance_id": i + 1,
                "material": "a",
                "transform": {"translation_m": [i * 700, 0, 0]},
            }
            for i in range(count)
        },
    }


def test_the_openings_of_a_scene_are_counted_before_anything_is_built() -> None:
    """WP-2.10e review 2: each house within its own limit, the scene over it: refused at once
    with the field's name and what would do."""
    geometry = {
        "type": "extruded_polygon",
        "outer_m": [(0, 0), (600, 0), (600, 24), (0, 24)],
        "top_m": 60,
        "facade": {"storeys": 4, "spacing_m": 1.0, "window_m": (0.8, 1)},
    }
    assert (
        asked_openings(
            _building(**{"outer": geometry["outer_m"], "top_m": 60, "facade": geometry["facade"]})
        )
        == 4976
    )
    with pytest.raises(ValidationError, match=f"at most {MAX_SCENE_OPENINGS}.*facade.spacing_m"):
        SceneSpec.model_validate(_many(41, geometry))
    SceneSpec.model_validate(_many(4, geometry))


def test_the_triangles_of_a_scene_are_bounded_before_anything_is_built() -> None:
    geometry = {
        "type": "extruded_polygon",
        "outer_m": [
            (100 * math.cos(2 * math.pi * i / 60), 100 * math.sin(2 * math.pi * i / 60))
            for i in range(60)
        ],
        "top_m": 400,
        "facade": {
            "storeys": 100,
            "spacing_m": 1.2,
            "window_m": (1, 1),
            "blank": list(range(2, 60)),
        },
    }
    bound = triangle_bound(_building(geometry["outer_m"], top_m=400, facade=geometry["facade"]))
    with pytest.raises(ValidationError, match=r"may make .* triangles|windows and doors"):
        SceneSpec.model_validate(_many(5_000_000 // bound + 2, geometry))


def test_the_bound_of_a_buildings_triangles_holds_and_is_near() -> None:
    """WP-2.10e review 2: the number that the limit and the memory estimate use."""
    rng = np.random.default_rng(np.random.SeedSequence(7))
    done = 0
    while done < 150:
        outer = _random_shape(rng)
        form = str(rng.choice(["flat", "gabled", "hipped"]))
        facade: dict[str, Any] = {"storeys": int(rng.integers(1, 6)), **WINDOWS}
        if rng.random() < 0.5:
            facade["doors"] = [(0, math.dist(outer[0], outer[1]) / 2)]
        roof = None if form == "flat" else {"form": form, "rise_m": 2.0, "eave_m": 0.3}
        try:
            geometry = _building(outer, top_m=float(rng.uniform(3, 20)), roof=roof, facade=facade)
        except ValidationError:
            continue
        done += 1
        assert len(prism_mesh(geometry).faces) <= triangle_bound(geometry)
    house = _building(RECT, roof={"form": "gabled", "rise_m": 3, "eave_m": 0.4},
                      facade={"storeys": 2, **WINDOWS, "doors": [(0, 5)]})  # fmt: skip
    assert triangle_bound(house) <= 4 * len(prism_mesh(house).faces)


def test_a_scene_over_the_opening_limit_gives_up_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from orss.scene.spec import models

    monkeypatch.setattr(models, "MAX_SCENE_OPENINGS", 20)
    built = _build([(_box(12 * i - 40, 0), _house()) for i in range(6)])
    assert any("windows and doors are left out" in line for line in built.given_up)
    assert not any("window_m" in str(o["geometry"]) for o in _buildings(built).values())


@pytest.mark.parametrize("corners", [1990, 2000])
def test_a_pitched_roof_on_very_many_corners_is_refused_at_validation(corners: int) -> None:
    """WP-2.10e review 4: not a document that validates and fails when built."""
    ring = [
        (50 * math.cos(2 * math.pi * i / corners), 50 * math.sin(2 * math.pi * i / corners))
        for i in range(corners)
    ]
    with pytest.raises(ValidationError, match=r"at most .* points"):
        _building(ring, roof={"form": "gabled", "rise_m": 3, "eave_m": 0.4})
    flat = _building(ring, roof={"form": "flat"})
    assert len(prism_mesh(flat).faces) > corners
    most = ring[::2][:980]
    prism_mesh(_building(most, roof={"form": "hipped", "rise_m": 3, "eave_m": 0.4}))


@pytest.mark.parametrize(
    "roof",
    [
        None,
        {"form": "gabled", "rise_m": 3, "eave_m": 0.4, "verge_m": 0.2,
         "parts": [{"type": "chimney", "at_m": (3, 3.4), "height_m": 0.9}]},
        {"form": "hipped", "rise_m": 3, "eave_m": 0.5, "ridge_deg": 15},
        {"form": "flat", "eave_m": 0.5, "verge_m": 0.3},
        {"form": "flat", "parts": [{"type": "roof_window", "at_m": (3, 3)}]},
    ],
)  # fmt: skip
def test_the_box_of_a_building_is_its_mesh(roof: Any) -> None:
    """WP-2.10e review 5: placement, instances and highest_m see the real extent, eaves and
    chimneys included."""
    geometry = _building(RECT, roof=roof)
    mesh = prism_mesh(geometry)
    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    assert np.array(extent_of(geometry)[0]) == pytest.approx(low, abs=2e-4)
    assert np.array(extent_of(geometry)[1]) == pytest.approx(high, abs=2e-4)
    assert geometry.highest_m == pytest.approx(high[2], abs=2e-4)
    scene = SceneSpec.model_validate(_many(1, geometry.model_dump(mode="json")))
    found = instances_of(scene, {})
    assert found.center[0] - found.extent[0] == pytest.approx(low, abs=2e-4)
    assert found.center[0] + found.extent[0] == pytest.approx(high, abs=2e-4)
    assert footprint("h0", scene.objects["h0"], {}).top_m == pytest.approx(high[2], abs=2e-4)


def test_the_place_camera_clears_the_roof(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(place_camera, "_framing", lambda root: (512, 512))
    monkeypatch.setattr(place_camera, "_aim", lambda *a: (0.0, 0.0))
    geometry = {"type": "extruded_polygon", "top_m": 300,
                "roof": {"form": "gabled", "rise_m": 45, "parts": [{"height_m": 20}]}}  # fmt: skip
    document = {"objects": {"h": {"geometry": geometry}}}
    camera = place_camera.camera_for(str(tmp_path), None, (0, 0, 50, 50), document, None)  # type: ignore[arg-type]
    assert camera.sensor_altitude_m >= 365 + place_camera._CLEARANCE_M


def test_a_door_stays_where_it_is_put_on_a_clockwise_outline() -> None:
    ring = RECT[::-1]  # (0, 7) (10, 7) (10, 0) (0, 0): edge 2 runs from (10, 0) to (0, 0)
    mesh = prism_mesh(_building(ring, facade={**WINDOWS, "doors": [(2, 2.0)], "blank": [0]}))
    door = _faces(mesh, "doors").reshape(-1, 3)
    assert door.mean(axis=0)[:2] == pytest.approx((8.0, 0.0), abs=1e-6)
    assert not np.isclose(_faces(mesh, "windows")[..., 1], 7.0).all(axis=1).any()
    assert np.isclose(_faces(mesh, "windows")[..., 0], 0.0).all(axis=1).any()


def test_openings_lie_where_the_document_puts_them() -> None:
    """Sill above each storey's floor, windows clear of doors, texture upright, floor and roof
    in their slots."""
    geometry = _building(RECT, facade={**WINDOWS, "storeys": 2, "sill_m": 1.1, "doors": [(0, 2.2)]})
    mesh = building_mesh(geometry)
    bottoms = sorted({round(float(t[:, 2].min()), 4) for t in _faces(mesh, "windows")})
    assert bottoms[0] == pytest.approx(1.1, abs=1e-4)
    glass, door = _faces(mesh, "windows"), _faces(mesh, "doors").reshape(-1, 3)
    for t in glass[np.isclose(glass[..., 1], 0).all(axis=1)]:
        apart_x = t[:, 0].min() >= door[:, 0].max() or t[:, 0].max() <= door[:, 0].min()
        assert apart_x or t[:, 2].min() >= door[:, 2].max()
    south = np.isclose(mesh.vertices[mesh.faces][..., 1], 0).all(axis=1) & (mesh.face_slot == 0)
    for face, uv in zip(mesh.faces[south], mesh.uvs_m[south], strict=True):
        points = mesh.vertices[face]
        assert uv[:, 0] - points[:, 0] == pytest.approx(
            np.full(3, uv[0, 0] - points[0, 0]), abs=1e-4
        )
        assert uv[:, 1] - points[:, 2] == pytest.approx(
            np.full(3, uv[0, 1] - points[0, 2]), abs=1e-4
        )
    roof = _faces(mesh, "roof")
    assert roof[..., 2].min() == pytest.approx(5.6, abs=1e-4)


def test_a_door_adds_triangles_to_its_own_wall_only() -> None:
    """WP-2.10e review 8."""
    ring = [(0, 0), (30, 0), (30, 12), (20, 12), (20, 20), (0, 20)]
    facade = {"storeys": 3, **WINDOWS}
    bare = prism_mesh(_building(ring, top_m=9, facade=facade))
    one = prism_mesh(_building(ring, top_m=9, facade={**facade, "doors": [(0, 5.0)]}))

    def elsewhere(mesh: Any) -> int:
        """Triangles off the door's wall, y = 0."""
        return int((~np.isclose(mesh.vertices[mesh.faces][..., 1], 0).all(axis=1)).sum())

    # the two corners the wall shares with its neighbours take the door's heights
    assert 0 <= elsewhere(one) - elsewhere(bare) <= 4


def test_blank_walls_stay_blank_when_openings_are_given_up() -> None:
    row = [(_box(9 * i - 20, 0), _house(roof__shape="hipped")) for i in range(3)]
    full = _build(row)
    less = None
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builder, "_Detail", _without_openings(builder._Detail))
        less = _build(row)
    for number in (1, 2, 3):
        blank = _one(full, number)["geometry"]["facade"]["blank"]
        assert _one(less, number)["geometry"]["facade"] == {"blank": blank}


def _without_openings(cls: Any) -> Any:
    return lambda **given: cls(**{**given, "openings": False})


def test_a_house_whose_detail_does_not_fit_keeps_its_full_height(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(houses, "checked", lambda entry: None)
    built = _build([(_box(0, 0), _house(height="8", roof__shape="gabled"))])
    assert _one(built)["geometry"] == {**_one(built)["geometry"], "top_m": 8.0}
    assert any("built plain" in line for line in built.report)


def test_a_stated_height_is_the_ridge_and_the_ridge_runs_along_the_house() -> None:
    for seed in range(6):
        for width, depth in ((14, 7), (7, 12)):
            found = _one(
                _build([(_box(0, 0, width, depth), _house(height="9", roof__shape="gabled"))], seed)
            )
            roof = found["geometry"]["roof"]
            assert found["geometry"]["top_m"] + roof["rise_m"] == pytest.approx(9.0, abs=2e-3)
            assert roof["ridge_deg"] % 180 == pytest.approx(0 if width > depth else 90, abs=0.2)


def test_a_house_too_large_for_windows_keeps_its_roof() -> None:
    way = (_box(-35, -6, 72, 13), {"building": "house", "building:levels": "100",
                                   "roof:shape": "gabled"})  # fmt: skip
    geometry = _one(_build([way]))["geometry"]
    assert geometry["roof"]["form"] == "gabled"
    assert "window_m" not in geometry.get("facade", {})


def test_the_shares_of_roofs_and_parts_are_as_stated() -> None:
    """WP-2.10e: 70 % gabled, 25 % hipped, 5 % flat; chimneys on half, roof windows on 35 %
    of the pitched. z below 5 for each."""
    counts: dict[str, int] = {}
    total = 0
    ways = [(_box(-70 + 12 * (i % 12), -60 + 14 * (i // 12)), _house()) for i in range(96)]
    for seed in np.random.SeedSequence(5).generate_state(6):
        for entry in _buildings(_build(ways, int(seed))).values():
            roof = entry["geometry"].get("roof", {})
            total += 1
            for key in [roof.get("form", "flat"), *(p["type"] for p in roof.get("parts", []))]:
                counts[key] = counts.get(key, 0) + 1
    pitched = counts["gabled"] + counts["hipped"]
    for key, share, n in (("gabled", 0.70, total), ("hipped", 0.25, total), ("flat", 0.05, total),
                          ("chimney", 0.5, total), ("roof_window", 0.35, pitched)):  # fmt: skip
        z = (counts[key] - share * n) / math.sqrt(n * share * (1 - share))
        assert abs(z) < 5, (key, counts[key] / n)


def test_a_default_map_scene_can_be_traced_by_the_rust_core_and_glass_cannot() -> None:
    """WP-2.10e review 3: panes are matt unless asked; glass leaves the Rust loop."""

    class Measured(Resolver):
        """Library spectra as dark as measured grass: the made-up 0.9 of the base class would
        pass 1 once brightened, which no grass or soil of the pack does (0.51 at most)."""

        def spectrum(self, spectrum_id: str) -> Any:
            return replace(super().spectrum(spectrum_id), values=np.array([0.4]))

    ways = [(_box(12 * i - 40, 0), _house()) for i in range(6)]
    for options, wanted in (
        (None, []),
        (BuilderOptions(glass_windows=True), ["glass or bare metal"]),
    ):
        built = _build(ways, options=options)
        compiled = compile_scene(SceneSpec.model_validate(built.document), resolver=Measured())
        settings = type("Settings", (), {"samples_per_pixel": 64})()
        assert rust_loop.unsupported_features(compiled, [], settings) == wanted
    glass = [o["geometry"]["facade"] for o in _buildings(built).values()]
    assert all(f["glass"] for f in glass)


def test_the_summary_says_what_is_invented_drawn_by_hand_and_stood_in() -> None:
    """WP-2.10e review 6: one short line each, only when it applies."""
    ways = [(_box(12 * i - 60, 0), _house(roof__material="slate")) for i in range(10)]
    built = _build(ways)
    lines = list(built.summary)
    windows = sum(
        opening_count(ExtrudedPolygon.model_validate(o["geometry"]))[0]
        for o in _buildings(built).values()
    )
    assert sum(f"{windows} windows" in line and "invented" in line for line in lines) == 1
    assert sum("hand-drawn" in line for line in lines) == 1
    assert sum("concrete tile" in line for line in lines) == 1
    plain = _build(ways, options=BuilderOptions(buildings="plain")).summary
    assert not any(w in line for line in plain for w in ("invented", "hand-drawn", "concrete tile"))
