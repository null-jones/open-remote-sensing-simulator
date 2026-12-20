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
    ConstantReflectance,
    Cylinder,
    LibraryReflectance,
    Mesh,
    Plane,
    SceneSpec,
    Sphere,
    SunAngles,
    SunFromTime,
    TabulatedReflectance,
)
from orss.services.specs.codes import IssueCode
from orss.services.specs.documents import check_data

BASE: dict[str, Any] = {
    "kind": "scene",
    "schema_version": 0,
    "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
    "ground": {"material": "soil"},
    "objects": [
        {
            "id": "car",
            "geometry": {"type": "box", "size_m": [4, 2, 1.5]},
            "transform": {"translation_m": [0, 0, 0.75], "rotation_deg": [0, 0, 45]},
            "material": "paint",
            "semantic_class": "vehicle",
            "instance_id": 1,
        }
    ],
    "materials": {
        "soil": {"reflectance": {"type": "constant", "reflectance": 0.2}},
        "paint": {
            "reflectance": {
                "type": "tabulated",
                "wavelength_nm": [400, 700, 2500],
                "reflectance": [0.1, 0.5, 0.4],
            }
        },
    },
}


def scene(**changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(BASE)
    doc.update(copy.deepcopy(changes))
    return doc


def found(doc: dict[str, Any]) -> list[tuple[str, IssueCode]]:
    result = check_data(doc, "scene")
    assert result.spec is None
    return [(i.path, i.code) for i in result.issues]


def obj(**changes: Any) -> dict[str, Any]:
    base = copy.deepcopy(BASE["objects"][0])
    base.update(changes)
    return base


# --------------------------------------------------------------------------- valid content


def test_minimal_scene() -> None:
    """WP-1.2 AC2: a scene needs only kind, version, sun, ground and materials."""
    spec = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 0, "solar_azimuth_deg": 0},
            "ground": {"material": "g"},
            "materials": {"g": {"reflectance": {"type": "constant", "reflectance": 1}}},
        }
    )
    assert spec.objects == ()
    assert spec.origin is None
    assert spec.ground.semantic_class == "ground"
    assert spec.materials["g"].brdf.type == "lambertian"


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
    objects = [
        obj(id=f"o{i}", geometry=g, instance_id=i + 1, transform={"scale": [1, 2, 3]})
        for i, g in enumerate(geometries)
    ]
    spec = SceneSpec.model_validate(scene(objects=objects))
    kinds = [type(o.geometry) for o in spec.objects]
    assert kinds == [Box, Plane, Sphere, Cylinder, Mesh, Mesh, Mesh, Mesh]
    assert spec.objects[0].transform.scale == (1.0, 2.0, 3.0)
    assert spec.objects[0].transform.translation_m == (0.0, 0.0, 0.0)


def test_every_material_source() -> None:
    """WP-1.2 AC2: library id, inline constant and inline tabulated reflectance, Lambertian BRDF."""
    materials = {
        "a": {"reflectance": {"type": "library", "spectrum_id": "usgs_splib07:x"}},
        "b": {
            "reflectance": {"type": "constant", "reflectance": 0},
            "brdf": {"type": "lambertian"},
        },
        "c": {"reflectance": {"type": "tabulated", "wavelength_nm": [1, 2], "reflectance": [0, 1]}},
        "soil": BASE["materials"]["soil"],
        "paint": BASE["materials"]["paint"],
    }
    spec = SceneSpec.model_validate(scene(materials=materials))
    assert isinstance(spec.materials["a"].reflectance, LibraryReflectance)
    assert isinstance(spec.materials["b"].reflectance, ConstantReflectance)
    assert isinstance(spec.materials["c"].reflectance, TabulatedReflectance)
    assert list(spec.materials) == ["a", "b", "c", "paint", "soil"]  # kept sorted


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
    assert isinstance(SceneSpec.model_validate(BASE).sun, SunAngles)


def test_semantic_labels_and_instance_ids() -> None:
    """WP-1.2 AC2: each object carries a semantic class and an instance id."""
    spec = SceneSpec.model_validate(BASE)
    assert spec.objects[0].semantic_class == "vehicle"
    assert spec.objects[0].instance_id == 1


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
            {"type": "angles", "solar_zenith_deg": -1, "solar_azimuth_deg": 0},
            "/sun/solar_zenith_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "angles", "solar_zenith_deg": 10, "solar_azimuth_deg": 360},
            "/sun/solar_azimuth_deg",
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
        ({"type": "time"}, "/sun/time_utc", IssueCode.REQUIRED),
        (
            {"type": "time", "time_utc": "2024-06-21T10:00:00"},
            "/sun/time_utc",
            IssueCode.INVALID_TIMESTAMP,
        ),
        ("noon", "/sun", IssueCode.WRONG_TYPE),
    ],
)
def test_sun_errors(sun: object, path: str, code: IssueCode) -> None:
    """WP-1.2 AC2, AC6: sun angle bounds, exactly one way of giving the sun, a known type."""
    assert found(scene(sun=sun)) == [(path, code)]


def test_sun_messages() -> None:
    """WP-1.2 AC6: the messages state what is valid."""
    result = check_data(
        scene(sun={"type": "angles", "solar_zenith_deg": 123.0, "solar_azimuth_deg": 0})
    )
    assert result.issues[0].message == "must be between 0 and 90 degrees; got 123.0"
    result = check_data(scene(sun={"type": "moon"}))
    assert result.issues[0].message == "type must be one of 'angles', 'time'; got 'moon'"
    result = check_data(scene(sun={"solar_zenith_deg": 1}))
    assert "must be one of 'angles', 'time'" in result.issues[0].message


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
        ({"lat": 0, "longitude_deg": 0, "latitude_deg": 0}, "/origin/lat", IssueCode.UNKNOWN_FIELD),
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
            "/objects/0/geometry/size_m/0",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"geometry": {"type": "box", "size_m": [1, 1]}},
            "/objects/0/geometry/size_m",
            IssueCode.WRONG_LENGTH,
        ),
        (
            {"geometry": {"type": "plane", "size_m": [1, -1]}},
            "/objects/0/geometry/size_m/1",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"geometry": {"type": "sphere", "radius_m": 0}},
            "/objects/0/geometry/radius_m",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"geometry": {"type": "cylinder", "radius_m": 1}},
            "/objects/0/geometry/height_m",
            IssueCode.REQUIRED,
        ),
        ({"geometry": {"type": "cone"}}, "/objects/0/geometry/type", IssueCode.INVALID_CHOICE),
        (
            {"geometry": {"type": "mesh", "path": "x.fbx"}},
            "/objects/0/geometry/path",
            IssueCode.UNSUPPORTED_FILE_TYPE,
        ),
        (
            {"geometry": {"type": "mesh", "path": "../x.obj"}},
            "/objects/0/geometry/path",
            IssueCode.PATH_TRAVERSAL,
        ),
        (
            {"geometry": {"type": "mesh", "path": "/x.obj"}},
            "/objects/0/geometry/path",
            IssueCode.ABSOLUTE_PATH,
        ),
        (
            {"transform": {"scale": [1, 0, 1]}},
            "/objects/0/transform/scale/1",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"transform": {"scale": [1, -1, 1]}},
            "/objects/0/transform/scale/1",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"transform": {"translation_m": [0, 0, 2e6]}},
            "/objects/0/transform/translation_m/2",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"transform": {"rotation_deg": [0, 0, 400]}},
            "/objects/0/transform/rotation_deg/2",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"transform": {"rotation_deg": [0, 0, float("nan")]}},
            "/objects/0/transform/rotation_deg/2",
            IssueCode.NOT_FINITE,
        ),
        ({"instance_id": 0}, "/objects/0/instance_id", IssueCode.OUT_OF_RANGE),
        ({"instance_id": 2**31}, "/objects/0/instance_id", IssueCode.OUT_OF_RANGE),
        ({"instance_id": 1.0}, "/objects/0/instance_id", IssueCode.WRONG_TYPE),
        ({"semantic_class": "Vehicle"}, "/objects/0/semantic_class", IssueCode.INVALID_ID),
        ({"id": "car 1"}, "/objects/0/id", IssueCode.INVALID_ID),
        ({"colour": "red"}, "/objects/0/colour", IssueCode.UNKNOWN_FIELD),
    ],
)
def test_object_errors(changes: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC2, AC6: object geometry, transform (including zero scale) and labels are checked."""
    assert found(scene(objects=[obj(**changes)])) == [(path, code)]


def test_zero_scale_message() -> None:
    """WP-1.2 AC6: an object with zero scale gets a message saying scales must be positive."""
    result = check_data(scene(objects=[obj(transform={"scale": [1, 0, 1]})]))
    assert result.issues[0].message == "must be greater than 0 and at most 1000000; got 0"


@pytest.mark.parametrize(
    ("reflectance", "path", "code"),
    [
        (
            {"type": "constant", "reflectance": 1.5},
            "/materials/soil/reflectance/reflectance",
            IssueCode.OUT_OF_RANGE,
        ),
        ({"type": "constant"}, "/materials/soil/reflectance/reflectance", IssueCode.REQUIRED),
        (
            {"type": "library", "spectrum_id": "has space"},
            "/materials/soil/reflectance/spectrum_id",
            IssueCode.INVALID_SPECTRUM_ID,
        ),
        (
            {"type": "tabulated", "wavelength_nm": [400], "reflectance": [0.1, 0.2]},
            "/materials/soil/reflectance/wavelength_nm",
            IssueCode.WRONG_LENGTH,
        ),
        (
            {"type": "tabulated", "wavelength_nm": [400, 500], "reflectance": [0.1, -0.1]},
            "/materials/soil/reflectance/reflectance/1",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "tabulated", "wavelength_nm": [0, 500], "reflectance": [0.1, 0.1]},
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
    """WP-1.2 AC2, AC6: inline reflectances are bounded fractions on positive wavelengths."""
    materials = copy.deepcopy(BASE["materials"])
    materials["soil"] = {"reflectance": reflectance}
    assert found(scene(materials=materials)) == [(path, code)]


@pytest.mark.parametrize(
    ("wavelengths", "values", "path", "code"),
    [
        (
            [400, 500, 600],
            [0.1, 0.2],
            "/materials/soil/reflectance/reflectance",
            IssueCode.LENGTH_MISMATCH,
        ),
        (
            [400, 500],
            [0.1, 0.2, 0.3],
            "/materials/soil/reflectance/reflectance",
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
def test_tabulated_reflectance_cross_field(
    wavelengths: list[float], values: list[float], path: str, code: IssueCode
) -> None:
    """WP-1.2 AC6: tabulated wavelengths strictly increase and match the values one to one."""
    materials = copy.deepcopy(BASE["materials"])
    materials["soil"] = {
        "reflectance": {"type": "tabulated", "wavelength_nm": wavelengths, "reflectance": values}
    }
    assert found(scene(materials=materials)) == [(path, code)]


def test_brdf_only_lambertian() -> None:
    """WP-1.2 AC2: BRDF model 'lambertian' only in v0."""
    materials = copy.deepcopy(BASE["materials"])
    materials["soil"]["brdf"] = {"type": "rpv"}
    assert found(scene(materials=materials)) == [
        ("/materials/soil/brdf/type", IssueCode.INVALID_CHOICE)
    ]
    materials["soil"]["brdf"] = {}
    assert found(scene(materials=materials)) == [("/materials/soil/brdf/type", IssueCode.REQUIRED)]


def test_material_table_bounds() -> None:
    """WP-1.2 AC2: at least one material; material ids follow the id rule."""
    assert found(scene(materials={})) == [("/materials", IssueCode.WRONG_LENGTH)]
    materials = {**BASE["materials"], "Bad Name": BASE["materials"]["soil"]}
    assert found(scene(materials=materials)) == [("/materials/Bad Name", IssueCode.INVALID_ID)]


# --------------------------------------------------------------------------- cross-field errors


def test_unknown_material_reference() -> None:
    """WP-1.2 AC6: a material reference that is not in the table, with a suggestion."""
    result = check_data(scene(ground={"material": "soli"}, objects=[obj(material="pain")]))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/ground/material", IssueCode.UNKNOWN_REFERENCE),
        ("/objects/0/material", IssueCode.UNKNOWN_REFERENCE),
    ]
    ground, car = result.issues
    assert ground.value == "soli"
    assert "did you mean 'soil'?" in ground.message
    assert "defined materials are 'paint', 'soil'" in car.message


def test_duplicate_object_ids_name_both() -> None:
    """WP-1.2 AC6: a duplicate object id is reported with the path of the first one."""
    objects = [obj(), obj(instance_id=2), obj(id="other", instance_id=3), obj(instance_id=4)]
    result = check_data(scene(objects=objects))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/objects/1/id", IssueCode.DUPLICATE_ID),
        ("/objects/3/id", IssueCode.DUPLICATE_ID),
    ]
    assert "already used at /objects/0/id" in result.issues[0].message


def test_duplicate_instance_ids() -> None:
    """WP-1.2 AC6: instance ids are unique within a scene."""
    objects = [obj(), obj(id="b", instance_id=1)]
    assert found(scene(objects=objects)) == [("/objects/1/instance_id", IssueCode.DUPLICATE_VALUE)]


def test_sun_time_requires_origin() -> None:
    """WP-1.2 AC2, AC6: a sun given by time needs the geodetic origin to compute angles."""
    result = check_data(scene(sun={"type": "time", "time_utc": "2024-06-21T10:00:00Z"}))
    assert [(i.path, i.code) for i in result.issues] == [("/origin", IssueCode.MISSING_DEPENDENCY)]
    assert "sun.type is 'time'" in result.issues[0].message


def test_all_cross_field_problems_reported_together() -> None:
    """WP-1.2 AC6: every cross-field problem is reported in one pass, sorted by path."""
    doc = scene(
        sun={"type": "time", "time_utc": "2024-06-21T10:00:00Z"},
        ground={"material": "nope"},
        objects=[obj(), obj(material="nope")],
    )
    assert found(doc) == [
        ("/ground/material", IssueCode.UNKNOWN_REFERENCE),
        ("/objects/1/id", IssueCode.DUPLICATE_ID),
        ("/objects/1/instance_id", IssueCode.DUPLICATE_VALUE),
        ("/objects/1/material", IssueCode.UNKNOWN_REFERENCE),
        ("/origin", IssueCode.MISSING_DEPENDENCY),
    ]


def test_list_limits() -> None:
    """WP-1.2: object and material counts are bounded."""
    from orss.scene.spec.models import MAX_MATERIALS, MAX_OBJECTS

    objects = [obj(id=f"o{i}", instance_id=i + 1) for i in range(MAX_OBJECTS + 1)]
    assert found(scene(objects=objects)) == [("/objects", IssueCode.WRONG_LENGTH)]
    materials = {f"m{i}": BASE["materials"]["soil"] for i in range(MAX_MATERIALS + 1)}
    assert found(scene(materials=materials)) == [("/materials", IssueCode.WRONG_LENGTH)]
