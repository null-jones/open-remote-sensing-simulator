"""WP-2.0a: class materials, the number shorthand, mesh slots and scatter."""

import copy
import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest

from orss.errors import SpecValidationError
from orss.scene.catalog import MaterialCatalog
from orss.scene.mesh_slots import MeshFormatError, MeshSlots, read_mesh_slots, slot_problems
from orss.scene.scatter import expand_scatter
from orss.scene.spec import SceneSpec
from orss.services.specs.crosscheck import check_mesh_slots, load_run_bundle
from orss.services.specs.documents import check_data, check_text, dump_text, load_file
from orss.specs.codes import IssueCode

REPO = Path(__file__).resolve().parents[3]
CAR = {
    "geometry": {"type": "box", "size_m": [4.5, 1.8, 1.5]},
    "material": "paint",
    "semantic_class": "vehicle",
}
SCENE: dict[str, Any] = {
    "kind": "scene",
    "schema_version": 0,
    "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
    "ground": {"material": "asphalt"},
    "materials": {"asphalt": {"reflectance": 0.08}, "paint": {"reflectance": 0.5}},
}
CATALOG = MaterialCatalog.of(
    classes=["paint.automotive.red", "paint.automotive.white", "roof.clay_tile"],
    spectrum_ids=["usgs:red_paint"],
)


def scene(**changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(SCENE), **copy.deepcopy(changes)}


def cars(**changes: Any) -> dict[str, Any]:
    entry = {
        "count": 40,
        "region": {"type": "rectangle", "size_m": [80, 60]},
        "choices": [CAR],
        "seed": 5,
        **changes,
    }
    return scene(scatter={"cars": {k: v for k, v in entry.items() if v is not None}})


def valid(data: dict[str, Any]) -> SceneSpec:
    result = check_data(data, "scene")
    assert result.ok, [str(i) for i in result.issues]
    assert isinstance(result.spec, SceneSpec)
    return result.spec


def errors(data: dict[str, Any], **kwargs: Any) -> list[tuple[str, IssueCode]]:
    return [(i.path, i.code) for i in check_data(data, "scene", **kwargs).errors]


# --------------------------------------------------------------------------- shorthand, classes


def test_number_means_constant_reflectance() -> None:
    """WP-2.0a item 2: reflectance: 0.05 is a constant, and dumps back as one."""
    spec = valid(scene(materials={"asphalt": {"reflectance": 0}, "paint": {"reflectance": 1}}))
    assert spec.materials["paint"].reflectance.model_dump() == {"type": "constant", "value": 1.0}
    again = check_text(dump_text(spec))
    assert again.spec == spec


@pytest.mark.parametrize("bad", [5, -0.1, True, "0.05", [0.05]])
def test_bad_shorthand_says_what_is_valid(bad: object) -> None:
    """WP-2.0a item 2: a percentage, a string and a list are refused at the field."""
    data = scene()
    data["materials"]["paint"]["reflectance"] = bad
    (issue,) = check_data(data, "scene").errors
    assert issue.path == "/materials/paint/reflectance"
    assert "number from 0 to 1" in issue.message
    assert "'class'" in issue.message


def material(source: dict[str, Any]) -> dict[str, Any]:
    data = scene()
    data["materials"]["paint"]["reflectance"] = source
    return data


def test_class_material_round_trips_under_the_name_class() -> None:
    """WP-2.0a item 1: classes and pools, with a draw rule, written as 'class'."""
    for name in ("roof.clay_tile", "paint.automotive.*"):
        spec = valid(material({"type": "class", "class": name, "draw": "per_scene"}))
        text = dump_text(spec)
        assert "class: " in text
        assert "class_id" not in text
        assert check_text(text).spec == spec
    default = valid(material({"type": "class", "class": "roof.slate"}))
    assert default.materials["paint"].reflectance.model_dump()["draw"] == "per_instance"


@pytest.mark.parametrize("bad", ["roof", "Roof.Tile", "roof..tile", "*", "roof.*.tile", "a." * 70])
def test_class_syntax(bad: str) -> None:
    """WP-2.0a item 1: the class id syntax is checked without a catalog."""
    assert errors(material({"type": "class", "class": bad})) == [
        ("/materials/paint/reflectance/class", IssueCode.INVALID_ID)
    ]


def test_unknown_class_with_a_catalog_suggests() -> None:
    """WP-2.0a item 1: existence is checked against a catalog, with near matches."""
    data = material({"type": "class", "class": "roof.clay_tiles"})
    assert check_data(data, "scene").issues == ()
    (issue,) = check_data(data, "scene", catalog=CATALOG).errors
    assert issue.path == "/materials/paint/reflectance/class"
    assert "did you mean 'roof.clay_tile'" in issue.message
    for good in ("paint.automotive.*", "roof.clay_tile"):
        assert not errors(material({"type": "class", "class": good}), catalog=CATALOG)
    assert errors(material({"type": "class", "class": "metal.*"}), catalog=CATALOG)


def test_library_ids_warn_without_a_pack_and_fail_with_one() -> None:
    """WP-2.0a item 1: a nonexistent spectrum id is a warning, or an error with a pack."""
    data = material({"type": "library", "spectrum_ids": ["usgs:red_pant"]})
    result = check_data(data, "scene")
    assert result.ok
    assert [(i.code, i.path) for i in result.warnings] == [
        (IssueCode.UNVERIFIED_REFERENCE, "/materials/paint/reflectance/spectrum_ids")
    ]
    (issue,) = check_data(data, "scene", catalog=CATALOG).errors
    assert (issue.path, issue.code) == (
        "/materials/paint/reflectance/spectrum_ids/0",
        IssueCode.UNKNOWN_REFERENCE,
    )
    assert "usgs:red_paint" in issue.message
    good = material({"type": "library", "spectrum_ids": ["usgs:red_paint"]})
    assert check_data(good, "scene", catalog=CATALOG).issues == ()


def test_catalog_errors_are_reported_beside_field_errors() -> None:
    """WP-2.0a item 1: a bad angle does not hide an unknown class."""
    data = material({"type": "class", "class": "roof.nope"})
    data["sun"]["solar_zenith_deg"] = 200
    assert [p for p, _ in errors(data, catalog=CATALOG)] == [
        "/materials/paint/reflectance/class",
        "/sun/solar_zenith_deg",
    ]


# --------------------------------------------------------------------------- slots


def mesh_object(**changes: Any) -> dict[str, Any]:
    obj = {
        "geometry": {"type": "mesh", "path": "car.obj"},
        "slots": {"paint": "paint", "glazing": "asphalt"},
        "semantic_class": "vehicle",
        "instance_id": 1,
        **changes,
    }
    return scene(objects={"car": {k: v for k, v in obj.items() if v is not None}})


def test_slots_replace_material_only_for_meshes() -> None:
    """WP-2.0a item 3: slots make material optional, on meshes only."""
    assert valid(mesh_object()).objects["car"].material is None
    box = {"type": "box", "size_m": [1, 1, 1]}
    assert errors(mesh_object(geometry=box)) == [
        ("/objects/car/slots", IssueCode.CONFLICTING_FIELDS)
    ]
    assert errors(mesh_object(slots=None)) == [("/objects/car/material", IssueCode.REQUIRED)]
    assert errors(mesh_object(slots={"paint": "nope"})) == [
        ("/objects/car/slots/paint", IssueCode.UNKNOWN_REFERENCE)
    ]


OBJ = b"mtllib x.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl paint\nf 1 2 3\nusemtl glazing\nf 1 2 3\n"


def test_slot_problems_name_unknown_and_unmapped_slots() -> None:
    """WP-2.0a item 3: unknown slots are errors; unmapped ones warn with a fallback."""
    mesh = read_mesh_slots(OBJ, "car.obj")
    assert mesh == MeshSlots(("glazing", "paint"), unnamed=False)
    meshes = {"car.obj": mesh}
    assert slot_problems(valid(mesh_object()), meshes) == []
    typo = valid(mesh_object(slots={"pant": "paint", "glazing": "asphalt"}))
    unknown, unmapped = slot_problems(typo, meshes)
    assert unknown.path == ("objects", "car", "slots", "pant")
    assert "did you mean 'paint'" in unknown.message
    assert unmapped.severity == "error"
    fallback = valid(mesh_object(slots={"glazing": "asphalt"}, material="paint"))
    (warning,) = slot_problems(fallback, meshes)
    assert warning.severity == "warning"
    assert "'paint'" in warning.message
    loose = read_mesh_slots(b"f 1 2 3\n" + OBJ, "car.obj")
    assert loose.unnamed
    (problem,) = slot_problems(valid(mesh_object()), {"car.obj": loose})
    assert "no named material" in problem.message


def test_gltf_and_glb_slots_and_bad_files() -> None:
    """WP-2.0a item 3: glTF material names used by primitives; bad files are refused."""
    document = {
        "materials": [{"name": "paint"}, {"name": "unused"}, {}],
        "meshes": [{"primitives": [{"material": 0}, {"material": 2}]}],
    }
    text = json.dumps(document).encode()
    expected = MeshSlots(("paint",), unnamed=True)
    assert read_mesh_slots(text, "a.gltf") == expected
    glb = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(text), len(text), b"JSON") + text
    assert read_mesh_slots(glb, "a.glb") == expected
    assert read_mesh_slots(b"ply", "a.ply") == MeshSlots((), unnamed=True)
    many = "".join(f"usemtl m{i}\nf 1 2 3\n" for i in range(300)).encode()
    for data, name in (
        (b"nonsense", "a.glb"),
        (b"[", "a.gltf"),
        (b"[" * 100_000, "a.gltf"),
        (b'{"meshes": [{"primitives": [{"material": -1}]}]}', "a.gltf"),
        (b'{"meshes": [{"primitives": [{"material": 3}]}]}', "a.gltf"),
        (many, "a.obj"),
    ):
        with pytest.raises(MeshFormatError):
            read_mesh_slots(data, name)


def test_bundle_reads_meshes_for_mapped_slots(tmp_path: Path) -> None:
    """WP-2.0a item 3: loading a run reports unknown slots and missing meshes."""
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "car.obj").write_bytes(OBJ)
    spec = valid(mesh_object(slots={"paint": "paint"}))
    (tmp_path / "s" / "scene.yaml").write_text(dump_text(spec), "utf-8")
    (tmp_path / "run.yaml").write_text(
        "kind: run\nschema_version: 0\nscene: {path: s/scene.yaml}\n"
        "sensor: {preset: sentinel2a_msi}\natmosphere: {preset: none}\nseed: 1\n",
        "utf-8",
    )
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(tmp_path / "run.yaml")
    (issue,) = caught.value.issues
    assert (issue.path, issue.code) == ("/objects/car/slots", IssueCode.MISSING_DEPENDENCY)
    assert issue.source.endswith("scene.yaml")
    assert check_mesh_slots(spec, tmp_path / "s")[0].path == "/objects/car/slots"
    (tmp_path / "s" / "car.obj").unlink()
    (issue,) = check_mesh_slots(spec, tmp_path / "s")
    assert (issue.path, issue.code) == (
        "/objects/car/geometry/path",
        IssueCode.REFERENCE_NOT_FOUND,
    )
    (tmp_path / "s" / "car.obj").write_bytes(b"".join(b"usemtl %d\nf 1\n" % i for i in range(300)))
    (issue,) = check_mesh_slots(spec, tmp_path / "s")
    assert issue.code is IssueCode.INVALID_VALUE


# --------------------------------------------------------------------------- scatter


def positions(spec: SceneSpec) -> list[tuple[float, float]]:
    return [o.transform.translation_m[:2] for o in spec.objects.values()]


def closest(points: list[tuple[float, float]]) -> float:
    return min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1 :])


def test_expand_is_deterministic_spaced_and_labelled() -> None:
    """WP-2.0a item 4: same scene, same copies; spacing holds; ids are stable."""
    spec = valid(cars(scale=[0.9, 1.1], rotation_deg=[0, 90]))
    out = expand_scatter(spec)
    assert out == expand_scatter(spec)
    assert not out.scatter
    assert list(out.objects) == [f"cars-{i:04d}" for i in range(1, 41)]
    assert [o.instance_id for o in out.objects.values()] == list(range(1, 41))
    diameter = math.hypot(4.5, 1.8) * 1.1
    assert closest(positions(out)) >= diameter - 1e-5  # positions are rounded to 1e-6
    for obj in out.objects.values():
        x, y, z = obj.transform.translation_m
        assert abs(x) <= 40
        assert abs(y) <= 30
        assert 0.9 <= obj.transform.scale[0] <= 1.1
        assert z == pytest.approx(0.75 * obj.transform.scale[0], abs=1e-5)
        assert 0 <= obj.transform.rotation_deg[2] <= 90
    assert SceneSpec.model_validate(out.model_dump()) == out
    assert expand_scatter(out) is out
    assert positions(expand_scatter(valid(cars(seed=6)))) != positions(out)


def test_raising_the_count_keeps_earlier_copies() -> None:
    """WP-2.0a item 4: editing the count does not move the copies already there."""
    few = positions(expand_scatter(valid(cars(count=10))))
    assert positions(expand_scatter(valid(cars(count=30))))[:10] == few


def test_density_polygon_choices_and_explicit_objects() -> None:
    """WP-2.0a item 4: density over a polygon, weighted choices, obstacles avoided."""
    van = {**CAR, "semantic_class": "van", "weight": 1, "z_m": 3.0}
    data = cars(
        count=None,
        density_per_ha=100,
        region={"type": "polygon", "vertices_m": [[0, 0], [100, 0], [0, 100]]},
        choices=[{**CAR, "weight": 3}, van],
    )
    data["objects"] = {
        "shed": {
            "geometry": {"type": "box", "size_m": [30, 10, 4]},
            "transform": {"translation_m": [30, 30, 2], "rotation_deg": [0, 0, 90]},
            "material": "paint",
            "semantic_class": "building",
            "instance_id": 9,
        },
        "patch": {
            "geometry": {"type": "plane", "size_m": [200, 200]},
            "material": "paint",
            "semantic_class": "road",
            "instance_id": 2,
        },
    }
    out = expand_scatter(valid(data))
    copies = [o for k, o in out.objects.items() if k.startswith("cars-")]
    assert len(copies) == 50  # 100 per hectare over 0.5 ha
    assert min(o.instance_id for o in copies) == 10
    vans = [o for o in copies if o.semantic_class == "van"]
    assert 0 < len(vans) < len(copies) / 2
    assert {o.transform.translation_m[2] for o in vans} == {3.0}
    half = math.hypot(4.5, 1.8) / 2
    for obj in copies:
        x, y = obj.transform.translation_m[:2]
        assert x >= 0
        assert y >= 0
        assert x + y <= 100 + 1e-6
        # The shed is turned 90 degrees: 10 m east-west, 30 m north-south.
        assert math.hypot(max(abs(x - 30) - 5, 0), max(abs(y - 30) - 15, 0)) >= half - 1e-5


@pytest.mark.parametrize(
    "geometry",
    [
        {"type": "sphere", "radius_m": 10},
        {"type": "cylinder", "radius_m": 10, "height_m": 2},
        {"type": "box", "size_m": [20, 20, 2]},
    ],
)
def test_every_primitive_is_an_obstacle(geometry: dict[str, Any]) -> None:
    """WP-2.0a item 4: copies stay clear of spheres, cylinders and tilted boxes."""
    data = cars()
    data["objects"] = {
        "tank": {
            "geometry": geometry,
            "transform": {"rotation_deg": [1, 0, 0]},
            "material": "paint",
            "semantic_class": "tank",
            "instance_id": 1,
        }
    }
    out = expand_scatter(valid(data))
    assert all(
        math.hypot(*p) >= 10
        for k, p in zip(out.objects, positions(out), strict=True)
        if k != "tank"
    )


def test_two_entries_keep_apart() -> None:
    """WP-2.0a item 4: spacing also holds between entries."""
    data = cars(count=25)
    data["scatter"]["more"] = data["scatter"]["cars"]
    assert closest(positions(expand_scatter(valid(data)))) >= math.hypot(4.5, 1.8) - 1e-5


def test_small_spacing_warns_and_is_honoured() -> None:
    """WP-2.0a item 4: a spacing below the footprint is allowed, with a warning."""
    result = check_data(cars(min_spacing_m=2.0), "scene")
    assert [(i.code, i.path) for i in result.warnings] == [
        (IssueCode.OVERLAP_POSSIBLE, "/scatter/cars/min_spacing_m")
    ]
    assert isinstance(result.spec, SceneSpec)
    assert closest(positions(expand_scatter(result.spec))) >= 2.0 - 1e-5


@pytest.mark.parametrize(("count", "words"), [(5000, "at most about"), (220, "placed")])
def test_full_region_fails_clearly(count: int, words: str) -> None:
    """WP-2.0a item 4: an impossible count fails at once, a jammed one after trying."""
    data = cars(count=count)
    (issue,) = check_data(data, "scene").errors
    assert (issue.path, issue.code) == ("/scatter/cars", IssueCode.TOO_MANY)
    assert "too full" in issue.message
    assert words in issue.message
    with pytest.raises(SpecValidationError):
        expand_scatter(SceneSpec.model_validate(data))


def test_instance_bounds() -> None:
    """WP-2.0a item 4: the total number of instances and their ids are bounded."""
    data = cars(count=130_000)  # two of them are over the 250,000 of a scene
    data["scatter"]["more"] = data["scatter"]["cars"]
    assert ("/scatter", IssueCode.TOO_MANY) in errors(data)
    huge = cars(count=None, density_per_ha=1e6)
    assert ("/scatter", IssueCode.TOO_MANY) in errors(huge)
    empty = cars(count=None, density_per_ha=0.1)
    assert errors(empty) == [("/scatter/cars/density_per_ha", IssueCode.OUT_OF_RANGE)]
    top = cars()
    top["objects"] = {"a": {**CAR, "instance_id": 2**31 - 2}}
    assert errors(top) == [("/scatter", IssueCode.OUT_OF_RANGE)]
    # Only the copies there are need ids: three fit above 2**31 - 4, and four do not.
    fits = cars(count=3)
    fits["objects"] = {"a": {**CAR, "instance_id": 2**31 - 4}}
    ids = [o.instance_id for o in expand_scatter(valid(fits)).objects.values()]
    assert ids == [2**31 - 4, 2**31 - 3, 2**31 - 2, 2**31 - 1]
    fits["scatter"]["cars"]["count"] = 4
    assert errors(fits) == [("/scatter", IssueCode.OUT_OF_RANGE)]


def test_scatter_name_and_reference_checks() -> None:
    """WP-2.0a item 4: copy names cannot collide; choice materials must exist."""
    data = cars()
    data["objects"] = {"cars-0001": {**CAR, "instance_id": 1}}
    assert errors(data) == [("/objects/cars-0001", IssueCode.DUPLICATE_ID)]
    data = cars(choices=[{**CAR, "material": "nope"}])
    assert errors(data) == [("/scatter/cars/choices/0/material", IssueCode.UNKNOWN_REFERENCE)]
    long = scene(scatter={"c" * 60: cars()["scatter"]["cars"]})
    assert errors(long)[0][1] is IssueCode.INVALID_ID
    mesh = cars(choices=[{**CAR, "geometry": {"type": "mesh", "path": "a.obj"}}])
    assert errors(mesh) == [("/scatter/cars/min_spacing_m", IssueCode.REQUIRED)]
    with_spacing = mesh
    with_spacing["scatter"]["cars"]["min_spacing_m"] = 5
    assert expand_scatter(valid(with_spacing)).objects["cars-0001"].transform.translation_m[2] == 0


def test_car_park_example_has_200_cars() -> None:
    """WP-2.0a: the short example places 200 cars with sampled paint classes."""
    bundle = load_run_bundle(REPO / "tests" / "fixtures" / "car_park" / "car_park.run.yaml")
    out = bundle.expanded_scene
    assert out == expand_scatter(bundle.scene)
    assert len(out.objects) == 200
    assert {o.semantic_class for o in out.objects.values()} == {"vehicle", "van"}


def test_the_shipped_car_park_places_200_models() -> None:
    """WP-2.17e: the example is the same park with 3D models, and still short."""
    path = REPO / "examples" / "scenes" / "car_park.yaml"
    scene = load_file(path)
    assert isinstance(scene, SceneSpec)
    out = expand_scatter(scene)
    assert len(out.objects) == 200
    assert {o.semantic_class for o in out.objects.values()} == {"vehicle", "van"}
    assert all(o.geometry.type == "mesh" for o in out.objects.values())
    assert len(path.read_text().splitlines()) < 70


# --------------------------------------------------------------------------- errors for writers


def wrong(edit: Any) -> dict[str, Any]:
    data = cars()
    edit(data)
    return data


def entry(data: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = data["scatter"]["cars"]
    return found


TEN_WRONG: list[tuple[str, Any, str, str]] = [
    (
        "percentage",
        lambda d: d["materials"]["paint"].update(reflectance=50),
        "/materials/paint/reflectance",
        "5% is 0.05",
    ),
    (
        "class as a field",
        lambda d: d["materials"]["paint"].update(reflectance={"type": "class", "name": "a.b"}),
        "/materials/paint/reflectance/class",
        "A material class such as",
    ),
    (
        "bad draw rule",
        lambda d: d["materials"]["paint"].update(
            reflectance={"type": "class", "class": "a.b", "draw": "random"}
        ),
        "/materials/paint/reflectance/draw",
        "per_instance",
    ),
    (
        "count and density",
        lambda d: entry(d).update(density_per_ha=5),
        "/scatter/cars/density_per_ha",
        "either 'count' or 'density_per_ha'",
    ),
    (
        "region as a size",
        lambda d: entry(d).update(region=[80, 60]),
        "/scatter/cars/region",
        "'type'",
    ),
    (
        "circle region",
        lambda d: entry(d).update(region={"type": "circle", "radius_m": 9}),
        "/scatter/cars/region/type",
        "'rectangle', 'polygon'",
    ),
    (
        "scalar rotation",
        lambda d: entry(d).update(rotation_deg=90),
        "/scatter/cars/rotation_deg",
        "a list",
    ),
    (
        "objects instead of choices",
        lambda d: entry(d).update(objects=entry(d).pop("choices")),
        "/scatter/cars/objects",
        "valid fields are choices",
    ),
    (
        "bow-tie polygon",
        lambda d: entry(d).update(
            region={"type": "polygon", "vertices_m": [[0, 0], [9, 9], [9, 0], [0, 9]]}
        ),
        "/scatter/cars/region/vertices_m",
        "in order around the boundary",
    ),
    (
        "reversed scale",
        lambda d: entry(d).update(scale=[2, 1]),
        "/scatter/cars/scale",
        "[minimum, maximum]",
    ),
    (
        "choice without material",
        lambda d: entry(d).update(choices=[{k: v for k, v in CAR.items() if k != "material"}]),
        "/scatter/cars/choices/0/material",
        "material: <id from materials>",
    ),
]


@pytest.mark.parametrize(
    ("name", "edit", "path", "help_text"), TEN_WRONG, ids=[case[0] for case in TEN_WRONG]
)
def test_plausible_mistakes_name_the_path_and_the_fix(
    name: str, edit: Any, path: str, help_text: str
) -> None:
    """WP-2.0a: ten plausible wrong documents, each with its field path and what is valid."""
    found = {i.path: i.message for i in check_data(wrong(edit), "scene").errors}
    assert path in found, (name, found)
    assert help_text in found[path], (name, found[path])


def test_placement_work_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.0a item 4: hostile scenes stop after a fixed amount of work."""
    spec = valid(cars())
    monkeypatch.setattr("orss.scene.scatter.MAX_CHECKS", 3)
    with pytest.raises(SpecValidationError, match="too full"):
        expand_scatter(spec)


def test_far_objects_are_not_obstacles(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.0a item 4: explicit objects away from every region cost nothing."""
    data = cars(count=10)
    data["objects"] = {
        f"far_{i}": {**CAR, "instance_id": i + 1, "transform": {"translation_m": [5000, i, 0]}}
        for i in range(100)
    }
    spec = valid(data)
    monkeypatch.setattr("orss.scene.scatter.MAX_CHECKS", 100)
    assert len(expand_scatter(spec).objects) == 110
