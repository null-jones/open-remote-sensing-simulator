"""Small builders for scene, sensor and run documents."""

from typing import Any

from orss.instrument.spec.models import SensorSpec
from orss.scene.spec.models import SceneSpec
from orss.services.geometry import GeometryReport, check_geometry


def at(
    x: float, y: float, z: float, rz: float = 0.0, rx: float = 0.0, ry: float = 0.0
) -> dict[str, Any]:
    return {"translation_m": [x, y, z], "rotation_deg": [rx, ry, rz]}


def box(x: float, y: float, z: float) -> dict[str, Any]:
    return {"type": "box", "size_m": [x, y, z]}


def plane(x: float, y: float) -> dict[str, Any]:
    return {"type": "plane", "size_m": [x, y]}


def sphere(r: float) -> dict[str, Any]:
    return {"type": "sphere", "radius_m": r}


def cylinder(r: float, h: float) -> dict[str, Any]:
    return {"type": "cylinder", "radius_m": r, "height_m": h}


def scene(
    objects: dict[str, tuple[dict[str, Any], dict[str, Any], str]],
    sun: tuple[float, float] = (40.0, 150.0),
    **extra: Any,
) -> SceneSpec:
    """A scene of ``{name: (geometry, transform, semantic class)}``."""
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": sun[0], "solar_azimuth_deg": sun[1]},
            "ground": {"material": "m"},
            "materials": {"m": {"reflectance": 0.2}},
            "objects": {
                name: {
                    "geometry": geometry,
                    "transform": transform,
                    "material": "m",
                    "semantic_class": label,
                    "instance_id": k + 1,
                }
                for k, (name, (geometry, transform, label)) in enumerate(objects.items())
            },
            **extra,
        }
    )


def sensor(
    altitude_m: float = 120.0,
    gsd_m: float = 0.25,
    swath_m: float = 100.0,
    view_zenith_deg: float = 0.0,
    view_azimuth_deg: float = 0.0,
) -> SensorSpec:
    return SensorSpec.model_validate(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {
                "type": "regular",
                "start_nm": 500,
                "stop_nm": 600,
                "step_nm": 50,
                "fwhm_nm": 10,
            },
            "camera": {"type": "gsd", "gsd_m": gsd_m, "swath_m": swath_m},
            "platform": {
                "altitude_m": altitude_m,
                "view_zenith_deg": view_zenith_deg,
                "view_azimuth_deg": view_azimuth_deg,
            },
        }
    )


def check(
    objects: dict[str, tuple[dict[str, Any], dict[str, Any], str]],
    sun: tuple[float, float] = (40.0, 150.0),
    **camera: float,
) -> GeometryReport:
    return check_geometry(scene(objects, sun), sensor=sensor(**camera))


def codes(report: GeometryReport) -> list[str]:
    return [p.code for p in report.problems]


def message(report: GeometryReport, code: str) -> str:
    return next(p.message for p in report.problems if p.code == code)
