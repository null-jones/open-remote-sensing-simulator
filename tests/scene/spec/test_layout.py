"""WP-2.0a: the rows layout, obstacles (including meshes) and mesh extents."""

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import MeshFormatError, SpecValidationError
from orss.scene.mesh_slots import read_mesh_bounds
from orss.scene.scatter import expand_scatter, scatter_problems
from orss.scene.spec import SceneSpec
from orss.services.specs.crosscheck import expand_scene, load_run_bundle
from orss.services.specs.documents import check_data, check_text, dump_text, load_text
from orss.specs.codes import IssueCode

CAR = {
    "geometry": {"type": "box", "size_m": [4.5, 1.8, 1.5]},
    "material": "a",
    "semantic_class": "vehicle",
}
ROWS = {"type": "rows", "spacing_along_m": 3, "spacing_between_m": 6, "headings_deg": [90]}


def scene(layout: dict[str, Any] | None = None, **entry: Any) -> dict[str, Any]:
    cars: dict[str, Any] = {
        "region": {"type": "rectangle", "size_m": [30, 24]},
        "layout": {**ROWS, **(layout or {})},
        "choices": [CAR],
        **entry,
    }
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
        "ground": {"material": "a"},
        "materials": {"a": {"reflectance": 0.1}},
        "scatter": {"cars": cars},
    }


def expand(data: dict[str, Any]) -> SceneSpec:
    result = check_data(data, "scene")
    assert result.ok, [str(i) for i in result.issues]
    assert isinstance(result.spec, SceneSpec)
    return expand_scatter(result.spec)


def placed(spec: SceneSpec) -> list[tuple[float, float]]:
    return [o.transform.translation_m[:2] for k, o in spec.objects.items() if "-" in k]


def test_each_copy_is_seated_as_its_choice_says() -> None:
    data = scene()
    data["scatter"]["cars"]["choices"] = [CAR | {"seat": "tilt"}]
    copies = [o for k, o in expand(data).objects.items() if "-" in k]
    assert copies
    assert {o.seat for o in copies} == {"tilt"}


def test_rows_fill_every_place_in_order() -> None:
    """WP-2.0a rows: places half a spacing inside the region, row by row, heading applied."""
    out = expand(scene())
    xs = [-13.5 + 3 * i for i in range(10)]
    expected = [(x, y) for y in (-9.0, -3.0, 3.0, 9.0) for x in xs]
    assert np.allclose(placed(out), expected, atol=1e-5, rtol=0)  # positions are rounded to 1e-6
    assert {o.transform.rotation_deg[2] for o in out.objects.values()} == {90}
    assert [o.instance_id for o in out.objects.values()] == list(range(1, 41))


def test_direction_and_aisles() -> None:
    """WP-2.0a rows: rows run along direction_deg; an aisle widens every n-th gap."""
    north = expand(scene({"direction_deg": 90}))
    xs = sorted({round(x, 3) for x, _ in placed(north)})
    assert xs == [-12, -6, 0, 6, 12]  # five rows across the 30 m side
    aisled = expand(scene({"aisle_every_rows": 2, "aisle_width_m": 4}))
    assert sorted({round(y, 3) for _, y in placed(aisled)}) == [-9, -3, 7]


def test_jitter_empty_places_headings_and_count() -> None:
    """WP-2.0a rows: jitter is bounded, places stay empty, headings are mixed, count stops."""
    layout = {"jitter_m": 0.2, "jitter_deg": 5, "empty_fraction": 0.3, "headings_deg": [90, -90]}
    data = scene(layout, seed=4)
    out = expand(data)
    assert out == expand(data)
    full = placed(out)
    assert 15 < len(full) < 40
    for x, y in full:
        assert abs((x + 13.5 + 1.5) % 3 - 1.5) <= 0.2 + 1e-5
        assert abs((y + 9 + 3) % 6 - 3) <= 0.2 + 1e-5
    headings = [o.transform.rotation_deg[2] for o in out.objects.values()]
    assert all(min(abs(h - 90), abs(h - 270)) <= 5 + 1e-5 for h in headings)
    assert any(h < 180 for h in headings)
    assert any(h > 180 for h in headings)
    assert placed(expand(scene(layout, seed=4, count=7))) == full[:7]
    assert placed(expand(scene(layout, seed=5))) != full


def test_rows_in_a_polygon_and_around_obstacles() -> None:
    """WP-2.0a rows: places outside a polygon or reaching an object stay empty."""
    triangle = {"type": "polygon", "vertices_m": [[0, 0], [60, 0], [0, 60]]}
    assert all(x + y <= 60 for x, y in placed(expand(scene(region=triangle))))
    data = scene()
    data["objects"] = {
        "hut": {
            "geometry": {"type": "box", "size_m": [4, 2, 3]},
            "transform": {"translation_m": [0, 0, 1.5]},
            "material": "a",
            "semantic_class": "building",
            "instance_id": 1,
        },
        "tank": {
            "geometry": {"type": "cylinder", "radius_m": 2, "height_m": 3},
            "transform": {"translation_m": [-13.5, 9, 1.5]},
            "material": "a",
            "semantic_class": "tank",
            "instance_id": 2,
        },
    }
    free = placed(expand(data))
    assert len(free) < 40
    for x, y in free:
        # A car across the rows is 1.8 m east-west and 4.5 m north-south; it may not overlap.
        assert abs(x) >= 2 + 0.9 - 1e-5 or abs(y) >= 1 + 2.25 - 1e-5
        assert math.hypot(max(abs(x + 13.5) - 0.9, 0), max(abs(y - 9) - 2.25, 0)) >= 2 - 1e-5


def test_random_copies_keep_clear_of_rows() -> None:
    """WP-2.0a: entries of different layouts do not land on each other."""
    data = scene()
    data["scatter"]["zz"] = {
        "region": {"type": "rectangle", "size_m": [60, 48]},
        "count": 20,
        "choices": [CAR],
    }
    out = expand(data)
    rows = [o.transform.translation_m[:2] for k, o in out.objects.items() if k.startswith("cars")]
    for key, obj in out.objects.items():
        if key.startswith("zz"):
            nearest = min(math.dist(obj.transform.translation_m[:2], p) for p in rows)
            assert nearest >= (math.hypot(4.5, 1.8) + 3) / 2 - 1e-5


def test_tight_rows_warn_of_overlap() -> None:
    """WP-2.0a rows: spacing below the footprint warns, naming the spacing needed."""
    result = check_data(scene({"spacing_along_m": 1.5, "headings_deg": [90]}), "scene")
    (warning,) = result.warnings
    assert (warning.code, warning.path) == (
        IssueCode.OVERLAP_POSSIBLE,
        "/scatter/cars/layout/spacing_along_m",
    )
    assert "at least 1.8 m" in warning.message
    sphere = {**CAR, "geometry": {"type": "sphere", "radius_m": 4}}
    assert len(check_data(scene(choices=[sphere]), "scene").warnings) == 2


def rows_errors(data: dict[str, Any]) -> list[tuple[str, IssueCode]]:
    return [(i.path, i.code) for i in check_data(data, "scene").errors]


@pytest.mark.parametrize(
    ("layout", "entry", "path", "code", "words"),
    [
        ({}, {"count": 41}, "/scatter/cars", IssueCode.TOO_MANY, "40 places"),
        ({}, {"density_per_ha": 5}, "density_per_ha", IssueCode.CONFLICTING_FIELDS, "'count'"),
        ({}, {"min_spacing_m": 5}, "min_spacing_m", IssueCode.CONFLICTING_FIELDS, "along_m"),
        ({}, {"rotation_deg": [0, 1]}, "rotation_deg", IssueCode.CONFLICTING_FIELDS, "headings"),
        (
            {"aisle_width_m": 3},
            {},
            "layout/aisle_every_rows",
            IssueCode.MISSING_DEPENDENCY,
            "both",
        ),
        (
            {"aisle_every_rows": 3},
            {},
            "layout/aisle_width_m",
            IssueCode.MISSING_DEPENDENCY,
            "both",
        ),
        ({"spacing_along_m": 0.0001}, {}, "cars", IssueCode.TOO_MANY, "places"),
        ({"spacing_between_m": 50}, {}, "cars", IssueCode.TOO_MANY, "places is empty or blocked"),
        ({"empty_fraction": 1}, {}, "empty_fraction", IssueCode.OUT_OF_RANGE, "less than 1"),
    ],
)
def test_rows_mistakes_are_explained(
    layout: dict[str, Any], entry: dict[str, Any], path: str, code: IssueCode, words: str
) -> None:
    """WP-2.0a rows: the same clear errors and limits as random placement."""
    (issue,) = check_data(scene(layout, **entry), "scene").errors
    assert issue.code is code
    assert path in issue.path
    assert words in issue.message


def test_rows_respect_the_instance_and_work_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.0a rows: a bounded number of instances, and bounded work."""
    monkeypatch.setattr("orss.scene.scatter.MAX_SCENE_OBJECTS", 20_000)  # quicker to pass
    big = scene(region={"type": "rectangle", "size_m": [600, 1200]})
    assert rows_errors(big) == [("/scatter", IssueCode.TOO_MANY)]
    monkeypatch.setattr("orss.scene.scatter.MAX_CHECKS", 0)
    (issue,) = check_data(scene(), "scene").errors
    assert "too much work" in issue.message


def test_layout_round_trips_and_random_is_the_default() -> None:
    """WP-2.0a rows: documents without a layout are random; rows dump and reload."""
    spec = load_text(dump_text(check_data(scene(), "scene").spec))  # type: ignore[arg-type]
    assert spec == check_data(scene(), "scene").spec
    data = scene(count=3)
    del data["scatter"]["cars"]["layout"]
    result = check_data(data, "scene")
    assert isinstance(result.spec, SceneSpec)
    assert result.spec.scatter["cars"].layout.type == "random"


@pytest.mark.parametrize("kind", [{"a": 1}, "scenes", 3])
def test_wrong_kind_argument_is_a_clear_error(kind: Any) -> None:
    """WP-2.0a: a bad `kind` argument says what is valid instead of failing inside Issue."""
    with pytest.raises(ValueError, match="kind must be one of 'scene'"):
        check_data({"kind": "scene"}, kind)
    for call in (check_text, load_text):
        with pytest.raises(ValueError, match="kind must be one of 'scene'"):
            call("kind: scene", kind=kind)  # type: ignore[operator]


# --------------------------------------------------------------------------- meshes

# A 10 x 6 x 4 m building whose origin is at one corner.
HOUSE = (
    b"".join(b"v %d %d %d\n" % (x, y, z) for x in (0, 10) for y in (0, 6) for z in (0, 4))
    + b"f 1 2 3\n"
)
HOUSE_BOUNDS = ((0.0, 0.0, 0.0), (10.0, 6.0, 4.0))


def gltf(nodes: list[dict[str, Any]] | None = None) -> bytes:
    """A box from (0, 0, -6) to (10, 4, 0) in glTF's Y-up frame: HOUSE in the scene frame."""
    document: dict[str, Any] = {
        "accessors": [{"min": [0, 0, -6], "max": [10, 4, 0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    if nodes is not None:
        document["nodes"] = nodes
        document["scenes"] = [{"nodes": [0]}]
    return json.dumps(document).encode()


def ply(form: str) -> bytes:
    header = (
        f"ply\nformat {form} 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
        "property float z\nproperty uchar red\nelement face 0\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode()
    if form == "ascii":
        return header + b"0 0 0 1\n10 6 4 1\n"
    order = "<" if form == "binary_little_endian" else ">"
    return header + struct.pack(order + "fffBfffB", 0, 0, 0, 1, 10, 6, 4, 1)


def test_mesh_bounds_of_each_format() -> None:
    """WP-2.0a obstacles: OBJ, PLY, glTF and GLB extents, in the z-up scene frame."""
    assert read_mesh_bounds(HOUSE, "a.obj") == HOUSE_BOUNDS
    for form in ("ascii", "binary_little_endian", "binary_big_endian"):
        assert read_mesh_bounds(ply(form), "a.ply") == HOUSE_BOUNDS
    text = gltf()
    assert read_mesh_bounds(text, "a.gltf") == HOUSE_BOUNDS
    glb = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(text), len(text), b"JSON") + text
    assert read_mesh_bounds(glb, "a.glb") == HOUSE_BOUNDS


def test_gltf_node_transforms_apply() -> None:
    """WP-2.0a obstacles: translation, rotation, scale and matrices of glTF nodes."""
    half = math.sqrt(0.5)  # 90 degrees about glTF's +y, which is the scene's +z
    nodes = [
        {"translation": [1, 0, 0], "children": [1]},
        {"mesh": 0, "rotation": [0, half, 0, half], "scale": [2, 1, 1]},
    ]
    low, high = read_mesh_bounds(gltf(nodes), "a.gltf")
    assert low == pytest.approx((-5, 0, 0), abs=1e-9)
    assert high == pytest.approx((1, 20, 4), abs=1e-9)
    matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1]
    low, _ = read_mesh_bounds(gltf([{"mesh": 0, "matrix": matrix}]), "a.gltf")
    assert low == pytest.approx((5, 0, 0), abs=1e-9)


@pytest.mark.parametrize(
    ("data", "name"),
    [
        (b"f 1 2 3\n", "a.obj"),
        (b"v 1 two 3\n", "a.obj"),
        (b"v 1 2\n", "a.obj"),
        (b"v 1 2 nan\n", "a.obj"),
        (b"v 1e99 0 0\n", "a.obj"),
        (b"solid", "a.ply"),
        (b"ply\nelement face 1\nend_header\n", "a.ply"),
        (ply("ascii")[:-10], "a.ply"),
        (ply("binary_little_endian")[:-10], "a.ply"),
        (b"ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\n"
         b"property float z\nend_header\n", "a.ply"),
        (b"[]", "a.gltf"),
        (b"{}", "a.gltf"),
        (b"[" * 100_000, "a.gltf"),
        (gltf([{"mesh": 0, "children": [0]}]), "a.gltf"),
        (gltf([{"mesh": 7}]), "a.gltf"),
    ],
)  # fmt: skip
def test_unreadable_meshes_are_refused(data: bytes, name: str) -> None:
    """WP-2.0a obstacles: hostile or broken mesh files raise MeshFormatError."""
    with pytest.raises(MeshFormatError):
        read_mesh_bounds(data, name)


def mesh_scene(layout: str, path: str = "house.obj") -> dict[str, Any]:
    data = scene()
    if layout == "random":
        data["scatter"]["cars"] = {
            "region": {"type": "rectangle", "size_m": [30, 24]},
            "count": 15,
            "choices": [CAR],
        }
    data["objects"] = {
        "house": {
            "geometry": {"type": "mesh", "path": path},
            "transform": {"translation_m": [-2, -3, 0], "rotation_deg": [0, 0, 90]},
            "material": "a",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    return data


@pytest.mark.parametrize("layout", ["random", "rows"])
def test_copies_stay_out_of_mesh_buildings(layout: str, tmp_path: Path) -> None:
    """WP-2.0a obstacles: a mesh's ground box, turned and offset, holds no copy."""
    spec = SceneSpec.model_validate(mesh_scene(layout))
    (tmp_path / "house.obj").write_bytes(HOUSE)
    assert scatter_problems(spec) == []
    with pytest.raises(SpecValidationError, match="extent"):
        expand_scatter(spec)
    out = expand_scene(spec, tmp_path)
    # Turned 90 degrees about its origin at (-2, -3): x in [-8, -2], y in [-3, 7].
    half = 0.9
    for x, y in placed(out):
        assert math.hypot(max(abs(x + 5) - 3, 0), max(abs(y - 2) - 5, 0)) >= half - 1e-5


def test_flat_meshes_are_not_obstacles(tmp_path: Path) -> None:
    """WP-2.0a obstacles: a flat painted patch does not block copies."""
    (tmp_path / "house.obj").write_bytes(b"v -50 -50 0\nv 50 50 0\n")
    out = expand_scene(SceneSpec.model_validate(mesh_scene("rows")), tmp_path)
    assert len(placed(out)) == 40


def test_bundle_holds_the_expanded_scene(tmp_path: Path) -> None:
    """WP-2.0a: a loaded run carries the scene to render, and reports missing meshes."""
    text = dump_text(SceneSpec.model_validate(mesh_scene("rows")))
    (tmp_path / "scene.yaml").write_text(text, "utf-8")
    (tmp_path / "run.yaml").write_text(
        "kind: run\nschema_version: 0\nscene: {path: scene.yaml}\n"
        "sensor: {preset: sentinel2a_msi}\natmosphere: {preset: none}\nseed: 1\n",
        "utf-8",
    )
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(tmp_path / "run.yaml")
    assert [(i.path, i.code) for i in caught.value.issues] == [
        ("/objects/house/geometry/path", IssueCode.REFERENCE_NOT_FOUND)
    ]
    (tmp_path / "house.obj").write_bytes(HOUSE)
    bundle = load_run_bundle(tmp_path / "run.yaml")
    assert bundle.scene.scatter
    assert not bundle.expanded_scene.scatter
    assert len(bundle.expanded_scene.objects) > 1
    # A building over the whole region leaves no place: found only once its file is read.
    (tmp_path / "house.obj").write_bytes(b"v -50 -50 0\nv 50 50 4\n")
    with pytest.raises(SpecValidationError, match="too full"):
        load_run_bundle(tmp_path / "run.yaml")
