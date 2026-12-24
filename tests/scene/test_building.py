"""WP-2.10e: the geometry of roofs and facades, against closed forms."""

import collections
import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from orss.render.scene import compile_scene, prism_mesh
from orss.scene.building import THICKNESS_M
from orss.scene.polygon import extrude, make_polygon
from orss.scene.spec.models import ExtrudedPolygon, SceneSpec
from orss.specs.hashing import INPUT_HASH, LAYER_IDENTITY, hashed_form

L_SHAPE = ((0, 0), (9, 0), (9, 4), (5, 4), (5, 7), (0, 7))
TRIANGLE = ((0, 0), (9, 0), (4, 6))


def _turned(width: float, depth: float, deg: float, at: tuple[float, float] = (0, 0)) -> Any:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    corners = ((0, 0), (width, 0), (width, depth), (0, depth))
    return tuple((at[0] + c * x - s * y, at[1] + s * x + c * y) for x, y in corners)


def _building(outer: Any, **fields: Any) -> ExtrudedPolygon:
    fields.setdefault("top_m", 5.6)
    return ExtrudedPolygon(type="extruded_polygon", outer_m=outer, **fields)


def _roof(form: str, rise: float = 3.1, ridge: float = 0.0, **more: Any) -> dict[str, Any]:
    return {
        "form": form,
        "rise_m": 0.0 if form == "flat" else rise,
        "ridge_deg": ridge % 360,
        **more,
    }


def _areas(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """The area and the unit normal of each triangle."""
    tri = mesh.vertices[mesh.faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(cross, axis=1)
    return size / 2, cross / np.maximum(size, 1e-30)[:, None]


def _slot_area(mesh: Any, slot: str, upright: bool | None = None) -> float:
    area, normal = _areas(mesh)
    chosen = mesh.face_slot == mesh.slots.index(slot)
    if upright is not None:
        chosen &= (np.abs(normal[:, 2]) < 1e-6) == upright
    return float(area[chosen].sum())


def _closed_and_outward(mesh: Any) -> None:
    """Every edge of a face is matched by one the other way round, and each closed part has a
    positive volume: its faces look outward."""
    edges: collections.Counter[tuple[int, int]] = collections.Counter()
    parent = list(range(len(mesh.vertices)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in mesh.faces.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            edges[u, v] += 1
            parent[root(u)] = root(v)
    assert all(n == 1 and edges[v, u] == 1 for (u, v), n in edges.items())
    tri = mesh.vertices[mesh.faces] - mesh.vertices[0]
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
    parts: dict[int, float] = collections.defaultdict(float)
    for face, value in zip(mesh.faces.tolist(), volume.tolist(), strict=True):
        parts[root(face[0])] += value
    assert min(parts.values()) > 0
    assert _areas(mesh)[0].min() > 0


def _no_overlap(mesh: Any) -> None:
    """No point of a face lies inside another face of the same plane, so nothing flickers."""
    area, normal = _areas(mesh)
    planes: dict[tuple[float, ...], list[int]] = collections.defaultdict(list)
    for i, face in enumerate(mesh.faces):
        if area[i] < 1e-5:  # the millimetre slivers beside a party wall
            continue
        n = normal[i]
        first = n[np.argmax(np.abs(n) > 1e-6)]
        n = n * np.sign(first)
        planes[(*np.round(n, 4), round(float(n @ mesh.vertices[face[0]]), 3))].append(i)
    weights = np.array([[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    for members in planes.values():
        drop = int(np.argmax(np.abs(normal[members[0]])))
        keep = [k for k in range(3) if k != drop]
        tri = mesh.vertices[mesh.faces[members]][:, :, keep]
        for number, own in enumerate(tri):
            for point in weights @ own:
                a, b = tri, np.roll(tri, -1, axis=1)
                side = (b[..., 0] - a[..., 0]) * (point[1] - a[..., 1]) - (
                    b[..., 1] - a[..., 1]
                ) * (point[0] - a[..., 0])
                inside = np.all(side > 1e-7, axis=1) | np.all(side < -1e-7, axis=1)
                inside[number] = False
                assert not inside.any(), "overlapping faces in one plane"


def test_a_polygon_without_roof_or_facade_is_as_before() -> None:
    """WP-2.10e: documents without the new fields keep their geometry and their hashes."""
    geometry = _building(L_SHAPE)
    mesh = prism_mesh(geometry)
    before = extrude(make_polygon(L_SHAPE), 0.0, 5.6)
    np.testing.assert_array_equal(mesh.vertices, before.vertices)
    np.testing.assert_array_equal(mesh.faces, before.faces)
    assert mesh.slots == ("walls", "roof") == geometry.slot_names
    for form in (INPUT_HASH, LAYER_IDENTITY):
        assert set(hashed_form(geometry, form)) == {"type", "outer_m", "holes_m", "base_m", "top_m"}
    assert set(geometry.model_dump(exclude_defaults=True)) == {"type", "outer_m", "top_m"}
    detailed = _building(L_SHAPE, facade={"window_m": (1, 1)})
    assert "facade" in hashed_form(detailed, INPUT_HASH)


@pytest.mark.parametrize("form", ["gabled", "hipped"])
@pytest.mark.parametrize("deg", [0.0, 17.0, 90.0, 143.5])
def test_roof_area_ridge_and_volume_are_the_closed_forms(form: str, deg: float) -> None:
    """WP-2.10e: a W by D house, turned: the roof covers the rectangle and its overhangs at one
    pitch, so its area is that rectangle's over cos(pitch); the ridge is rise_m above top_m."""
    width, depth, rise, eave, verge, top = 9.0, 7.0, 3.1, 0.4, 0.2, 5.6
    outer = _turned(width, depth, deg, (100.0, -50.0))
    roof = _roof(form, rise, deg, eave_m=eave, verge_m=verge)
    mesh = prism_mesh(_building(outer, roof=roof))
    _closed_and_outward(mesh)
    _no_overlap(mesh)
    end = eave if form == "hipped" else verge
    covered = (width + 2 * end) * (depth + 2 * eave)
    slope = rise / (depth / 2)
    # exact geometry from coordinates rounded to a tenth of a millimetre
    assert _slot_area(mesh, "roof") == pytest.approx(
        covered * math.hypot(1, slope), rel=1e-6, abs=0
    )
    assert mesh.vertices[:, 2].max() == pytest.approx(top + rise, rel=1e-9, abs=0)
    assert _building(outer, roof=roof).highest_m == pytest.approx(top + rise, rel=1e-9, abs=0)
    # gabled: a prism; hipped, W >= D: h D (3 W - D) / 6
    prism, hip = width * depth * rise / 2, rise * depth * (3 * width - depth) / 6
    above = prism if form == "gabled" else hip
    ring = covered - width * depth
    volume = width * depth * top + above + ring * THICKNESS_M
    tri = mesh.vertices[mesh.faces] - mesh.vertices[0]
    found = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    assert found == pytest.approx(volume, rel=1e-6, abs=0)


@pytest.mark.parametrize("form", ["flat", "gabled", "hipped"])
def test_wall_area_is_the_walls_less_the_openings(form: str) -> None:
    """WP-2.10e: wall, pane and door areas add up to the walls, and the panes are as asked."""
    width, depth, top, rise = 9.0, 7.0, 5.6, 3.1
    facade = {"storeys": 2, "window_m": (1.2, 1.3), "sill_m": 0.9, "spacing_m": 2.8,
              "doors": [(0, 3.1)]}  # fmt: skip
    roof = None if form == "flat" else _roof(form, rise)
    mesh = prism_mesh(_building(_turned(width, depth, 0), roof=roof, facade=facade))
    _closed_and_outward(mesh)
    _no_overlap(mesh)
    head = top - (THICKNESS_M if roof else 0.0)
    gables = depth * rise if form == "gabled" else 0.0
    walls = 2 * (width + depth) * head + gables
    # bays: floor((9 - 0.8) / 2.8) = 2 and floor((7 - 0.8) / 2.8) = 2, two storeys; the door
    # takes the place of the one window it meets
    windows = 4 * 2 * 2 - 1
    glass = _slot_area(mesh, "windows")
    door = _slot_area(mesh, "doors")
    assert glass == pytest.approx(windows * 1.2 * 1.3, rel=1e-6, abs=0)
    assert door == pytest.approx(1.0 * 2.1, rel=1e-6, abs=0)
    assert _slot_area(mesh, "walls", upright=True) == pytest.approx(
        walls - glass - door, rel=1e-6, abs=0
    )


def _random_outline(rng: np.random.Generator) -> tuple[tuple[float, float], ...]:
    kind = rng.integers(3)
    if kind == 0:  # a turned rectangle
        return _turned(rng.uniform(3, 20), rng.uniform(3, 12), rng.uniform(0, 360), (40.0, -7.0))
    count = int(rng.integers(3, 8))
    angle = np.sort(rng.uniform(0, 2 * math.pi, count) * 0.3) / 0.3
    angle = (np.arange(count) + rng.uniform(0.1, 0.9, count)) * 2 * math.pi / count
    radius = rng.uniform(3, 10, count)
    ring = tuple(
        (round(float(r * math.cos(a)), 3), round(float(r * math.sin(a)), 3))
        for a, r in zip(angle, radius, strict=True)
    )
    return ring[::-1] if kind == 2 else ring


def test_panes_lie_in_their_walls_and_every_solid_is_closed_for_200_outlines() -> None:
    """WP-2.10e: random outlines, flat, gabled and hipped, with party walls: closed, outward,
    nothing below the base, and every pane and door flat in a wall of the outline."""
    rng = np.random.default_rng(np.random.SeedSequence(20261224))
    built = 0
    while built < 200:
        outer = _random_outline(rng)
        form = str(rng.choice(["flat", "gabled", "hipped"]))
        blank = tuple(sorted({int(k) for k in rng.integers(0, len(outer), rng.integers(0, 3))}))
        rise, ridge, eave, verge = rng.uniform((0.3, 0, 0, 0), (5, 360, 0.5, 0.3)).tolist()
        roof = _roof(form, rise, ridge, eave_m=eave, verge_m=verge)
        facade = {"storeys": int(rng.integers(1, 4)), "window_m": (1.2, 1.3), "blank": blank}
        try:
            geometry = _building(outer, top_m=float(rng.uniform(4, 9)), roof=roof, facade=facade)
        except ValidationError:
            continue  # an outline that crosses itself, or a roof that would reach the base
        built += 1
        mesh = prism_mesh(geometry)
        _closed_and_outward(mesh)
        assert mesh.vertices[:, 2].min() == 0.0
        if "windows" not in mesh.slots:
            continue
        edges = list(zip(outer, [*outer[1:], outer[0]], strict=True))
        open_walls = [edge for k, edge in enumerate(edges) if k not in blank]
        for face in mesh.faces[mesh.face_slot == mesh.slots.index("windows")]:
            corners = mesh.vertices[face]
            assert any(_in_wall(corners, *edge) for edge in open_walls)
            assert corners[:, 2].min() > 0
            assert corners[:, 2].max() < geometry.top_m


def _in_wall(corners: np.ndarray, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether points lie in the wall from ``a`` to ``b``, away from its ends."""
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    along = (corners[:, 0] - a[0]) * ux + (corners[:, 1] - a[1]) * uy
    off = (corners[:, 1] - a[1]) * ux - (corners[:, 0] - a[0]) * uy
    return bool(np.all(np.abs(off) < 1e-6) and np.all((along > 0.3) & (along < length - 0.3)))


@pytest.mark.parametrize("outer", [L_SHAPE, TRIANGLE], ids=["L", "triangle"])
@pytest.mark.parametrize("form", ["gabled", "hipped"])
def test_a_roof_over_any_outline_is_closed(outer: Any, form: str) -> None:
    """WP-2.10e: a hand-written roof over an outline that is no rectangle still closes."""
    mesh = prism_mesh(_building(outer, roof=_roof(form, eave_m=0.4), facade={"window_m": (1, 1)}))
    _closed_and_outward(mesh)
    _no_overlap(mesh)


def test_a_courtyard_house_has_windows_and_a_flat_roof() -> None:
    hole = (((3, 3), (7, 3), (7, 6), (3, 6)),)
    geometry = _building(_turned(12, 10, 0), holes_m=hole, facade={"window_m": (1, 1)})
    mesh = prism_mesh(geometry)
    _closed_and_outward(mesh)
    _no_overlap(mesh)
    with pytest.raises(ValidationError, match="without courtyards"):
        _building(_turned(12, 10, 0), holes_m=hole, roof=_roof("gabled"))


def test_blank_walls_get_no_openings_and_no_overhang() -> None:
    """WP-2.10e: a party wall is blank and the roof does not reach over the neighbour; a hipped
    house is gabled towards it."""
    facade = {"storeys": 2, "window_m": (1.2, 1.3), "blank": [1]}  # the east end
    for form in ("gabled", "hipped"):
        roof = _roof(form, eave_m=0.4, verge_m=0.2)
        mesh = prism_mesh(_building(_turned(9, 7, 0), roof=roof, facade=facade))
        _closed_and_outward(mesh)
        _no_overlap(mesh)
        assert mesh.vertices[:, 0].max() == pytest.approx(9.001, abs=1e-6)
        panes = mesh.vertices[mesh.faces[mesh.face_slot == mesh.slots.index("windows")]]
        assert np.abs(panes[:, :, 0] - 9).min() > 0.1
        assert mesh.vertices[:, 0].min() < -0.19
        east = mesh.vertices[np.abs(mesh.vertices[:, 0] - 9) < 1e-6]
        assert east[:, 2].max() == pytest.approx(5.6 + 3.1 - THICKNESS_M, abs=1e-6)


def test_chimneys_and_roof_windows_are_solids_on_the_roof() -> None:
    parts = [{"type": "chimney", "at_m": (3, 3.6), "height_m": 0.7},
             {"type": "roof_window", "at_m": (5, 1.7), "size_m": (0.8, 1.0)}]  # fmt: skip
    geometry = _building(_turned(9, 7, 0), roof=_roof("gabled", parts=parts))
    mesh = prism_mesh(geometry)
    _closed_and_outward(mesh)
    _no_overlap(mesh)
    assert geometry.slot_names == ("walls", "roof", "windows", "trim", "chimneys")
    ridge = 5.6 + 3.1
    assert mesh.vertices[:, 2].max() == pytest.approx(ridge + 0.7, abs=1e-6)
    assert geometry.highest_m == pytest.approx(ridge + 0.7, abs=1e-9)
    # the pane lies on the slope: 0.8 m along the ridge, 1.0 m of plan up it
    tilted = math.hypot(1, 3.1 / 3.5)
    top = _slot_area(mesh, "windows")
    assert top == pytest.approx(0.8 * 1.0 * tilted, rel=1e-6, abs=0)


@pytest.mark.parametrize(
    ("fields", "path", "words"),
    [
        ({"roof": _roof("gabled", 0)}, "roof.rise_m", "must be above 0"),
        ({"roof": {"form": "flat", "rise_m": 1}}, "roof.rise_m", "must be 0"),
        ({"roof": {"form": "shed"}}, "roof.form", "'flat', 'gabled' or 'hipped'"),
        ({"facade": {"blank": [4]}}, "facade.blank.0", "edges 0 to 3"),
        ({"facade": {"doors": [(4, 1.0)]}}, "facade.doors.0.0", "edges 0 to 3"),
        ({"facade": {"doors": [(0, 0.2)]}}, "facade.doors.0.1", "from 0.60 to 8.40 m"),
        ({"facade": {"doors": [(0, 3)], "blank": [0]}}, "facade.doors.0.0", "blank wall"),
        ({"facade": {"window_m": (2, 1), "spacing_m": 2}}, "facade.spacing_m", "at least"),
        (
            {"top_m": 900, "facade": {"window_m": (0.3, 1), "spacing_m": 0.5, "storeys": 100}},
            "facade.spacing_m",
            "at most 5000",
        ),
        (
            {"top_m": 0.5, "roof": _roof("gabled", 6, eave_m=1.0)},
            "top_m",
            "top_m must be at least",
        ),
        (
            {"roof": _roof("gabled", parts=[{"type": "chimney", "at_m": (20, 3)}])},
            "roof.parts.0.at_m",
            "not wholly inside",
        ),
        (
            {"roof": _roof("gabled", parts=[{"type": "roof_window", "at_m": (3, 3.5)}])},
            "roof.parts.0.at_m",
            "one slope",
        ),
    ],
)
def test_errors_name_the_field_and_say_what_is_valid(
    fields: dict[str, Any], path: str, words: str
) -> None:
    """WP-2.10e: validation errors name the field and say what would be valid."""
    with pytest.raises(ValidationError) as found:
        _building(_turned(9, 7, 0), **fields)
    text = str(found.value)
    assert words in text
    assert path in text.replace("(", "").replace(")", "") or path.split(".")[-1] in text


def _scene(geometry: dict[str, Any], **entry: Any) -> dict[str, Any]:
    grey = {"reflectance": {"type": "constant", "value": 0.3}}
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
        "ground": {"material": "grey", "semantic_class": "ground"},
        "materials": {"grey": grey, "glass": {"type": "glass"}},
        "objects": {
            "house": {
                "geometry": geometry,
                "semantic_class": "building",
                "instance_id": 1,
                "material": "grey",
                **entry,
            }
        },
    }


HOUSE = {"type": "extruded_polygon", "outer_m": _turned(9, 7, 0), "top_m": 5.6,
         "roof": _roof("hipped", eave_m=0.4),
         "facade": {"storeys": 2, "window_m": (1.2, 1.3), "doors": [(0, 3.1)]}}  # fmt: skip


def test_the_renderer_holds_the_new_triangles() -> None:
    """WP-2.10e: the run's memory estimate counts the triangles of the compiled meshes; those
    hold the roof and facade."""
    plain = {k: v for k, v in HOUSE.items() if k not in ("roof", "facade")}
    counts = {}
    for name, geometry in (("plain", plain), ("detailed", HOUSE)):
        slots = {"windows": "glass"} if name == "detailed" else None
        scene = SceneSpec.model_validate(_scene(geometry, **({"slots": slots} if slots else {})))
        counts[name] = sum(len(m.faces) for m in compile_scene(scene).meshes)
    mesh = prism_mesh(ExtrudedPolygon.model_validate(HOUSE))
    assert counts["detailed"] - counts["plain"] == len(mesh.faces) - 12
    assert len(mesh.faces) > 200


def test_dirt_on_a_house_with_glass_compiles() -> None:
    dirt = {"material": "grey", "amount": 0.05}
    scene = SceneSpec.model_validate(_scene(HOUSE, slots={"windows": "glass"}, dirt=dirt))
    compile_scene(scene)


def test_a_layered_surface_is_refused_on_upright_slots() -> None:
    document = _scene(HOUSE, slots={"trim": "layers"})
    document["materials"]["layers"] = {"type": "layered", "base": {"material": "grey"}}
    with pytest.raises(ValidationError, match="layered surface, which trim cannot have"):
        SceneSpec.model_validate(document)


def test_a_slot_the_building_lacks_is_refused_with_its_slots() -> None:
    plain = {k: v for k, v in HOUSE.items() if k not in ("roof", "facade")}
    with pytest.raises(ValidationError, match="its slots are 'walls' and 'roof'"):
        SceneSpec.model_validate(_scene(plain, slots={"windows": "glass"}))
    with pytest.raises(ValidationError, match="'walls', 'roof', 'windows', 'doors' and 'trim'"):
        SceneSpec.model_validate(_scene(HOUSE, slots={"chimneys": "grey"}))


def test_a_draped_solid_has_no_roof() -> None:
    document = _scene(HOUSE, seat="drape")
    with pytest.raises(ValidationError, match="no roof or facade"):
        SceneSpec.model_validate(document)


@pytest.mark.parametrize("form", ["gabled", "hipped"])
def test_there_is_no_gap_at_the_eaves(form: str) -> None:
    """WP-2.10e: walls and roof are one closed surface, each edge shared with its neighbour, so
    no ray passes between wall and roof."""
    roof = _roof(form, eave_m=0.4, verge_m=0.2)
    mesh = prism_mesh(_building(_turned(9, 7, 25), roof=roof, facade={"window_m": (1.2, 1.3)}))
    _closed_and_outward(mesh)
    parent = list(range(len(mesh.vertices)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b, c in mesh.faces.tolist():
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    assert len({root(i) for i in mesh.faces.flatten().tolist()}) == 1
