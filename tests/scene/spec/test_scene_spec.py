"""Scene spec v0 (WP-1.2 AC2, AC6).

Starts from one valid scene and changes one thing per test, asserting the exact issue path and
code that results.
"""

import copy
from datetime import UTC, datetime
from typing import Any

import pytest

from orss.scene.spec import (
    Box,
    ConstantSpectrum,
    Cylinder,
    LibrarySpectrum,
    Mesh,
    Plane,
    SceneSpec,
    Sphere,
    SunAngles,
    SunFromTime,
    TabulatedSpectrum,
)
from orss.scene.spec.models import MAX_EXTENT_M, MAX_MATERIALS, MAX_OBJECTS, MAX_SPECTRUM_POINTS
from orss.services.specs.documents import check_data
from orss.specs.codes import IssueCode, Severity

CAR: dict[str, Any] = {
    "geometry": {"type": "box", "size_m": [4, 2, 1.5]},
    "transform": {"translation_m": [0, 0, 0.75], "rotation_deg": [0, 0, 45]},
    "material": "paint",
    "semantic_class": "vehicle",
    "instance_id": 1,
}
BASE: dict[str, Any] = {
    "kind": "scene",
    "schema_version": 0,
    "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
    "ground": {"material": "soil"},
    "objects": {"car": CAR},
    "materials": {
        "soil": {"reflectance": {"type": "constant", "value": 0.2}},
        "paint": {
            "reflectance": {
                "type": "tabulated",
                "wavelength_nm": [400, 700, 2500],
                "values": [0.1, 0.5, 0.4],
            }
        },
    },
}


def scene(**changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(BASE)
    doc.update(copy.deepcopy(changes))
    return doc


def obj(**changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(CAR), **changes}


def found(doc: dict[str, Any]) -> list[tuple[str, IssueCode]]:
    result = check_data(doc, "scene")
    assert result.spec is None
    return [(i.path, i.code) for i in result.issues]


def with_material(name: str, reflectance: dict[str, Any]) -> dict[str, Any]:
    materials = copy.deepcopy(BASE["materials"])
    materials[name] = {"reflectance": reflectance}
    return scene(materials=materials)


# --------------------------------------------------------------------------- valid content


def test_minimal_scene() -> None:
    """WP-1.2 AC2: a scene needs only kind, version, sun, ground and materials."""
    spec = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 0, "solar_azimuth_deg": 0},
            "ground": {"material": "g"},
            "materials": {"g": {"reflectance": {"type": "constant", "value": 1}}},
        }
    )
    assert spec.objects == {}
    assert spec.origin is None
    assert (spec.ground.type, spec.ground.semantic_class) == ("flat", "ground")
    assert spec.materials["g"].brdf.type == "lambertian"
    assert isinstance(spec.sun, SunAngles)
    assert spec.sun.earth_sun_distance_au == 1.0


def test_every_geometry_type() -> None:
    """WP-1.2 AC2: box, plane, sphere, cylinder and mesh objects, each with a transform."""
    geometries = [
        {"type": "box", "size_m": [1, 2, 3]},
        {"type": "plane", "size_m": [1, 2]},
        {"type": "sphere", "radius_m": 1},
        {"type": "cylinder", "radius_m": 1, "height_m": 2},
        {"type": "mesh", "path": "meshes/x.obj"},
        {"type": "mesh", "path": "a.PLY"},
        {"type": "mesh", "path": "b.glb"},
        {"type": "mesh", "path": "c.gltf"},
    ]
    objects = {
        f"o{i}": obj(geometry=g, instance_id=i + 1, transform={"scale": [1, 2, 3]})
        for i, g in enumerate(geometries)
    }
    spec = SceneSpec.model_validate(scene(objects=objects))
    kinds = [type(o.geometry) for o in spec.objects.values()]
    assert kinds == [Box, Plane, Sphere, Cylinder, Mesh, Mesh, Mesh, Mesh]
    assert spec.objects["o0"].transform.scale == (1.0, 2.0, 3.0)
    assert spec.objects["o0"].transform.translation_m == (0.0, 0.0, 0.0)


def test_objects_and_materials_are_kept_sorted() -> None:
    """WP-1.2 AC2: objects and materials are maps keyed by id, kept sorted."""
    objects = {"zeta": obj(instance_id=1), "alpha": obj(instance_id=2)}
    spec = SceneSpec.model_validate(scene(objects=objects))
    assert list(spec.objects) == ["alpha", "zeta"]
    assert list(spec.materials) == ["paint", "soil"]


def test_every_spectrum_source() -> None:
    """WP-1.2 AC2: library ids, inline constant and inline tabulated values; Lambertian BRDF."""
    materials = {
        **BASE["materials"],
        "a": {
            "reflectance": {"type": "library", "spectrum_ids": ["usgs_splib07:x", "usgs_splib07:y"]}
        },
        "b": {"reflectance": {"type": "constant", "value": 0}, "brdf": {}},
        "c": {"reflectance": {"type": "tabulated", "wavelength_nm": [1, 2], "values": [0, 1]}},
    }
    spec = SceneSpec.model_validate(scene(materials=materials))
    library = spec.materials["a"].reflectance
    assert isinstance(library, LibrarySpectrum)
    assert library.spectrum_ids == ("usgs_splib07:x", "usgs_splib07:y")
    assert isinstance(spec.materials["b"].reflectance, ConstantSpectrum)
    assert spec.materials["b"].brdf.type == "lambertian"
    assert isinstance(spec.materials["c"].reflectance, TabulatedSpectrum)


def test_sun_from_time_with_origin() -> None:
    """WP-1.2 AC2: the sun may be given by a UTC time when the scene has a geodetic origin."""
    spec = SceneSpec.model_validate(
        scene(
            origin={"latitude_deg": -33.9, "longitude_deg": 151.2},
            sun={"type": "time", "time_utc": "2024-12-21T02:00:00Z"},
        )
    )
    assert isinstance(spec.sun, SunFromTime)
    assert spec.sun.time_utc == datetime(2024, 12, 21, 2, tzinfo=UTC)
    assert spec.origin is not None
    assert spec.origin.height_m == 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"origin": {"latitude_deg": 90, "longitude_deg": -180}},
        {"origin": {"latitude_deg": -90, "longitude_deg": 180, "height_m": 10000}},
        {"sun": {"type": "angles", "solar_zenith_deg": 89.999, "solar_azimuth_deg": 359.999}},
        {
            "sun": {
                "type": "angles",
                "solar_zenith_deg": 0,
                "solar_azimuth_deg": 0,
                "earth_sun_distance_au": 0.97,
            }
        },
        {"objects": {"c": obj(transform={"rotation_deg": [-360, 360, 0]})}},
        {"objects": {"c": obj(transform={"translation_m": [-MAX_EXTENT_M, MAX_EXTENT_M, 0]})}},
        {"objects": {"c": obj(geometry={"type": "sphere", "radius_m": MAX_EXTENT_M})}},
        {"objects": {"c": obj(instance_id=2**31 - 1)}},
    ],
)
def test_exact_bounds_accepted(changes: dict[str, Any]) -> None:
    """WP-1.2 AC2: values exactly at their bounds are valid."""
    SceneSpec.model_validate(scene(**changes))


def test_list_limits_accepted_at_their_bound() -> None:
    """WP-1.2: MAX_SPECTRUM_POINTS points, MAX_OBJECTS objects and MAX_MATERIALS materials pass."""
    points = [float(400 + i) for i in range(MAX_SPECTRUM_POINTS)]
    spec = SceneSpec.model_validate(
        with_material(
            "soil", {"type": "tabulated", "wavelength_nm": points, "values": [0.5] * len(points)}
        )
    )
    assert len(spec.materials["soil"].reflectance.wavelength_nm) == MAX_SPECTRUM_POINTS  # type: ignore[union-attr]
    objects = {f"o{i}": obj(instance_id=i + 1) for i in range(MAX_OBJECTS)}
    assert len(SceneSpec.model_validate(scene(objects=objects)).objects) == MAX_OBJECTS
    materials = {
        f"m{i}": {"reflectance": {"type": "constant", "value": 0.1}}
        for i in range(MAX_MATERIALS - 1)
    }
    materials["soil"] = BASE["materials"]["soil"]
    SceneSpec.model_validate(scene(materials=materials, objects={}))


# --------------------------------------------------------------------------- single-field errors


@pytest.mark.parametrize(
    ("sun", "path", "code"),
    [
        (
            {"type": "angles", "solar_zenith_deg": 123.0, "solar_azimuth_deg": 0},
            "/sun/solar_zenith_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "angles", "solar_zenith_deg": 90, "solar_azimuth_deg": 0},
            "/sun/solar_zenith_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "angles", "solar_zenith_deg": -1, "solar_azimuth_deg": 0},
            "/sun/solar_zenith_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "angles", "solar_zenith_deg": 10, "solar_azimuth_deg": 360},
            "/sun/solar_azimuth_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {
                "type": "angles",
                "solar_zenith_deg": 10,
                "solar_azimuth_deg": 0,
                "earth_sun_distance_au": 1.1,
            },
            "/sun/earth_sun_distance_au",
            IssueCode.OUT_OF_RANGE,
        ),
        ({"type": "angles", "solar_zenith_deg": 10}, "/sun/solar_azimuth_deg", IssueCode.REQUIRED),
        (
            {
                "type": "angles",
                "solar_zenith_deg": 10,
                "solar_azimuth_deg": 0,
                "time_utc": "2024-01-01T00:00:00Z",
            },
            "/sun/time_utc",
            IssueCode.UNKNOWN_FIELD,
        ),
        ({"type": "moon"}, "/sun/type", IssueCode.INVALID_CHOICE),
        ({"solar_zenith_deg": 10, "solar_azimuth_deg": 0}, "/sun/type", IssueCode.REQUIRED),
        (
            {"type": "time", "time_utc": "2024-06-21T10:00:00"},
            "/sun/time_utc",
            IssueCode.INVALID_TIMESTAMP,
        ),
        ("noon", "/sun", IssueCode.WRONG_TYPE),
    ],
)
def test_sun_errors(sun: object, path: str, code: IssueCode) -> None:
    """WP-1.2 AC2, AC6: sun angles below 90 degrees, one way of giving the sun, a known type."""
    assert found(scene(sun=sun, origin={"latitude_deg": 0, "longitude_deg": 0})) == [(path, code)]


def test_sun_messages_are_the_contract() -> None:
    """WP-1.2 AC6: the range and choice messages state what is valid."""
    result = check_data(
        scene(sun={"type": "angles", "solar_zenith_deg": 123.0, "solar_azimuth_deg": 0})
    )
    assert result.issues[0].message == "must be at least 0 and less than 90 degrees; got 123.0"
    result = check_data(scene(sun={"type": "moon"}))
    assert result.issues[0].message == "type must be one of 'angles', 'time'; got 'moon'"


@pytest.mark.parametrize(
    ("origin", "path", "code"),
    [
        ({"latitude_deg": 91, "longitude_deg": 0}, "/origin/latitude_deg", IssueCode.OUT_OF_RANGE),
        (
            {"latitude_deg": 0, "longitude_deg": -180.5},
            "/origin/longitude_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"latitude_deg": 0, "longitude_deg": 0, "height_m": 20000},
            "/origin/height_m",
            IssueCode.OUT_OF_RANGE,
        ),
        ({"latitude_deg": 0}, "/origin/longitude_deg", IssueCode.REQUIRED),
    ],
)
def test_origin_errors(origin: object, path: str, code: IssueCode) -> None:
    """WP-1.2 AC2, AC6: the geodetic origin is bounded."""
    assert found(scene(origin=origin)) == [(path, code)]


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        (
            {"geometry": {"type": "box", "size_m": [0, 1, 1]}},
            "/objects/car/geometry/size_m/0",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"geometry": {"type": "box", "size_m": [1, 1]}},
            "/objects/car/geometry/size_m",
            IssueCode.WRONG_LENGTH,
        ),
        (
            {"geometry": {"type": "sphere", "radius_m": MAX_EXTENT_M * 1.000001}},
            "/objects/car/geometry/radius_m",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"geometry": {"type": "cylinder", "radius_m": 1}},
            "/objects/car/geometry/height_m",
            IssueCode.REQUIRED,
        ),
        ({"geometry": {"type": "cone"}}, "/objects/car/geometry/type", IssueCode.INVALID_CHOICE),
        (
            {"geometry": {"type": "mesh", "path": "x.fbx"}},
            "/objects/car/geometry/path",
            IssueCode.UNSUPPORTED_FILE_TYPE,
        ),
        (
            {"geometry": {"type": "mesh", "path": "../x.obj"}},
            "/objects/car/geometry/path",
            IssueCode.PATH_TRAVERSAL,
        ),
        (
            {"transform": {"scale": [1, 0, 1]}},
            "/objects/car/transform/scale/1",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"transform": {"scale": [1, -1, 1]}},
            "/objects/car/transform/scale/1",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"transform": {"rotation_deg": [0, 0, 360.001]}},
            "/objects/car/transform/rotation_deg/2",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"transform": {"rotation_deg": [0, 0, float("nan")]}},
            "/objects/car/transform/rotation_deg/2",
            IssueCode.NOT_FINITE,
        ),
        ({"instance_id": 0}, "/objects/car/instance_id", IssueCode.OUT_OF_RANGE),
        ({"instance_id": 2**31}, "/objects/car/instance_id", IssueCode.OUT_OF_RANGE),
        ({"instance_id": 1.0}, "/objects/car/instance_id", IssueCode.WRONG_TYPE),
        ({"semantic_class": "Vehicle"}, "/objects/car/semantic_class", IssueCode.INVALID_ID),
        ({"id": "car"}, "/objects/car/id", IssueCode.UNKNOWN_FIELD),
    ],
)
def test_object_errors(changes: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC2, AC6: object geometry, transform (including zero scale) and labels are checked."""
    assert found(scene(objects={"car": obj(**changes)})) == [(path, code)]


def test_zero_scale_message() -> None:
    """WP-1.2 AC6: an object with zero scale is told that scales must be positive."""
    result = check_data(scene(objects={"car": obj(transform={"scale": [1, 0, 1]})}))
    assert result.issues[0].message == "must be greater than 0 and at most 1000000; got 0"


def test_object_ids_follow_the_id_rule() -> None:
    """WP-1.2 AC2: object keys are ids."""
    assert found(scene(objects={"Car 1": obj()})) == [("/objects/Car 1", IssueCode.INVALID_ID)]


@pytest.mark.parametrize(
    ("reflectance", "path", "code"),
    [
        (
            {"type": "constant", "value": 1.5},
            "/materials/soil/reflectance/value",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "constant", "value": -0.001},
            "/materials/soil/reflectance/value",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "constant", "value": 0.2, "reflectance": 0.2},
            "/materials/soil/reflectance/reflectance",
            IssueCode.UNKNOWN_FIELD,
        ),
        (
            {"type": "library", "spectrum_ids": []},
            "/materials/soil/reflectance/spectrum_ids",
            IssueCode.WRONG_LENGTH,
        ),
        (
            {"type": "library", "spectrum_ids": "usgs:x"},
            "/materials/soil/reflectance/spectrum_ids",
            IssueCode.WRONG_TYPE,
        ),
        (
            {"type": "library", "spectrum_ids": ["has space"]},
            "/materials/soil/reflectance/spectrum_ids/0",
            IssueCode.INVALID_SPECTRUM_ID,
        ),
        (
            {"type": "library", "spectrum_ids": ["a:x", "a:x"]},
            "/materials/soil/reflectance/spectrum_ids/1",
            IssueCode.DUPLICATE_VALUE,
        ),
        (
            {"type": "tabulated", "wavelength_nm": [400], "values": [0.1, 0.2]},
            "/materials/soil/reflectance/wavelength_nm",
            IssueCode.WRONG_LENGTH,
        ),
        (
            {"type": "tabulated", "wavelength_nm": [400, 500], "values": [0.1, -0.1]},
            "/materials/soil/reflectance/values/1",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "tabulated", "wavelength_nm": [0, 500], "values": [0.1, 0.1]},
            "/materials/soil/reflectance/wavelength_nm/0",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "rgb", "value": [1, 0, 0]},
            "/materials/soil/reflectance/type",
            IssueCode.INVALID_CHOICE,
        ),
    ],
)
def test_material_errors(reflectance: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC2, AC6: spectrum sources are bounded fractions; library ids are a non-empty set."""
    assert found(with_material("soil", reflectance)) == [(path, code)]


def test_spectrum_point_limit() -> None:
    """WP-1.2: one more than MAX_SPECTRUM_POINTS is rejected."""
    points = [float(400 + i) for i in range(MAX_SPECTRUM_POINTS + 1)]
    doc = with_material(
        "soil", {"type": "tabulated", "wavelength_nm": points, "values": [0.5] * len(points)}
    )
    assert found(doc) == [
        ("/materials/soil/reflectance/values", IssueCode.WRONG_LENGTH),
        ("/materials/soil/reflectance/wavelength_nm", IssueCode.WRONG_LENGTH),
    ]


@pytest.mark.parametrize(
    ("wavelengths", "values", "path", "code"),
    [
        (
            [400, 500, 600],
            [0.1, 0.2],
            "/materials/soil/reflectance/values",
            IssueCode.LENGTH_MISMATCH,
        ),
        (
            [400, 500, 500],
            [0.1, 0.2, 0.3],
            "/materials/soil/reflectance/wavelength_nm/2",
            IssueCode.NOT_INCREASING,
        ),
        (
            [400, 600, 500],
            [0.1, 0.2, 0.3],
            "/materials/soil/reflectance/wavelength_nm/2",
            IssueCode.NOT_INCREASING,
        ),
        (
            [600, 500, 400],
            [0.1, 0.2, 0.3],
            "/materials/soil/reflectance/wavelength_nm/1",
            IssueCode.NOT_INCREASING,
        ),
    ],
)
def test_tabulated_cross_field(
    wavelengths: list[float], values: list[float], path: str, code: IssueCode
) -> None:
    """WP-1.2 AC6: tabulated wavelengths strictly increase and match the values one to one."""
    doc = with_material(
        "soil", {"type": "tabulated", "wavelength_nm": wavelengths, "values": values}
    )
    assert found(doc) == [(path, code)]


def test_brdf_only_lambertian() -> None:
    """WP-1.2 AC2: BRDF model 'lambertian' only in v0; its type may be omitted."""
    materials = copy.deepcopy(BASE["materials"])
    materials["soil"]["brdf"] = {"type": "rpv"}
    assert found(scene(materials=materials)) == [
        ("/materials/soil/brdf/type", IssueCode.INVALID_CHOICE)
    ]


def test_ground_type() -> None:
    """WP-1.2 AC2: the ground is flat unless it says 'terrain'; its type may be omitted."""
    SceneSpec.model_validate(scene(ground={"type": "flat", "material": "soil"}))
    assert found(scene(ground={"type": "hills", "material": "soil"})) == [
        ("/ground/type", IssueCode.INVALID_CHOICE)
    ]


def test_table_bounds() -> None:
    """WP-1.2 AC2: at least one material; too many objects or materials are rejected."""
    assert found(scene(materials={}, objects={}, ground={"material": "x"})) == [
        ("/ground/material", IssueCode.UNKNOWN_REFERENCE),
        ("/materials", IssueCode.WRONG_LENGTH),
    ]
    objects = {f"o{i}": obj(instance_id=i + 1) for i in range(MAX_OBJECTS + 1)}
    assert found(scene(objects=objects)) == [("/objects", IssueCode.WRONG_LENGTH)]


# --------------------------------------------------------------------------- cross-field errors


def test_unknown_material_reference() -> None:
    """WP-1.2 AC6: a material reference not in the table, with a suggestion."""
    result = check_data(scene(ground={"material": "soli"}, objects={"car": obj(material="pain")}))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/ground/material", IssueCode.UNKNOWN_REFERENCE),
        ("/objects/car/material", IssueCode.UNKNOWN_REFERENCE),
    ]
    ground, car = result.issues
    assert ground.value == "soli"
    assert "did you mean 'soil'?" in ground.message
    assert "did you mean 'paint'?" in car.message


def test_duplicate_instance_ids_name_the_first() -> None:
    """WP-1.2 AC6: instance ids are unique within a scene."""
    result = check_data(scene(objects={"a": obj(), "b": obj(instance_id=1)}))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/objects/b/instance_id", IssueCode.DUPLICATE_VALUE)
    ]
    assert "already used at /objects/a/instance_id" in result.issues[0].message


def test_sun_time_requires_origin() -> None:
    """WP-1.2 AC2, AC6: a sun given by time needs the geodetic origin to compute angles."""
    assert found(scene(sun={"type": "time", "time_utc": "2024-06-21T10:00:00Z"})) == [
        ("/origin", IssueCode.MISSING_DEPENDENCY)
    ]


def test_reference_problems_reported_with_field_errors() -> None:
    """WP-1.2 AC6: an unknown material is reported in the same pass as a bad angle."""
    doc = scene(
        sun={"type": "time", "time_utc": "2024-06-21T10:00:00Z"},
        ground={"material": "nope"},
        objects={"a": obj(), "b": obj(material="nope", transform={"scale": [0, 1, 1]})},
    )
    assert found(doc) == [
        ("/ground/material", IssueCode.UNKNOWN_REFERENCE),
        ("/objects/b/instance_id", IssueCode.DUPLICATE_VALUE),
        ("/objects/b/material", IssueCode.UNKNOWN_REFERENCE),
        ("/objects/b/transform/scale/0", IssueCode.OUT_OF_RANGE),
        ("/origin", IssueCode.MISSING_DEPENDENCY),
    ]


def test_many_unknown_references_are_bounded() -> None:
    """WP-1.2: 5000 distinct unknown materials against 1000 defined stay fast and capped."""
    materials = {
        f"m{i:04d}": {"reflectance": {"type": "constant", "value": 0.1}} for i in range(1000)
    }
    objects = {f"o{i}": obj(material=f"x{i:04d}", instance_id=i + 1) for i in range(MAX_OBJECTS)}
    result = check_data(scene(materials=materials, objects=objects, ground={"material": "m0000"}))
    assert len(result.issues) == 1000
    assert result.issues[-1].code == IssueCode.TOO_MANY_ISSUES
    assert sum(len(i.message) for i in result.issues) < 1_000_000


# --------------------------------------------------------------------------- warnings


def test_high_sun_zenith_is_a_warning() -> None:
    """WP-1.2: a sun beyond 80 degrees zenith is valid but warned about."""
    result = check_data(
        scene(sun={"type": "angles", "solar_zenith_deg": 80.5, "solar_azimuth_deg": 0})
    )
    assert result.ok
    assert [(i.path, i.code, i.severity) for i in result.issues] == [
        ("/sun/solar_zenith_deg", IssueCode.HIGH_ZENITH, Severity.WARNING)
    ]
    assert (
        check_data(
            scene(sun={"type": "angles", "solar_zenith_deg": 80, "solar_azimuth_deg": 0})
        ).issues
        == ()
    )
