"""WP-8.3 review: what `orss check` says of objects and water."""

from typing import Any

import pytest

from orss.instrument.spec.models import SensorSpec
from orss.scene.spec.models import SceneSpec
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.models import GeometryReport

SQUARE = [[-3, -3], [3, -3], [3, 3], [-3, 3]]


def box(x_m: float, z_m: float, size_m: tuple[float, ...] = (1.0, 1.0, 1.0)) -> dict[str, Any]:
    return {
        "geometry": {"type": "box", "size_m": list(size_m)},
        "transform": {"translation_m": [x_m, 0.0, z_m]},
        "material": "m",
        "semantic_class": "thing",
        "instance_id": 1,
    }


def check(water: dict[str, Any], item: dict[str, Any], **kwargs: Any) -> GeometryReport:
    scene = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
            "ground": {"material": "m"},
            "materials": {"m": {"reflectance": 0.3}},
            "water": water,
            "objects": {"b": item},
        }
    )
    return check_geometry(scene, **kwargs)


def pool() -> dict[str, Any]:
    return {"outline": {"areas": [{"outer_m": SQUARE}]}, "bottom": {"depth": 3.0}}


def codes(report: GeometryReport) -> list[str]:
    return [p.code for p in report.problems]


@pytest.mark.parametrize(
    "item",
    [
        box(1.0, -1.5),
        box(3.3, -1.5),  # its middle beside the water, part of its footprint over it
        box(30.0, -1.0, (60.0, 40.0, 0.5)),  # middle and corners beside it, one end over it
    ],
)
def test_review_m2_an_object_wholly_under_water_is_said_to_be(item: dict[str, Any]) -> None:
    assert codes(check(pool(), item)) == ["under_water"]


def test_review_m2_what_is_beside_the_water_is_under_the_ground() -> None:
    assert codes(check(pool(), box(8.0, -1.5))) == ["below_ground"]
    # touching the edge from outside is not being over the water
    assert codes(check(pool(), box(3.5, -1.5))) == ["below_ground"]


def test_review_m2_under_water_and_hanging_are_judged_at_the_level() -> None:
    low = {"level_m": -5.0, "bottom": {"depth": 3.0}}
    report = check(low, box(0.0, 0.5))
    assert codes(report) == ["floating"]
    assert "hangs 5 m above the water" in report.problems[0].message
    assert codes(check(low, box(0.0, -4.5))) == []  # resting on the water, 4.5 m below z = 0
    assert codes(check(low, box(0.0, -7.0))) == ["under_water"]
    high = {"level_m": 2.0, "bottom": {"depth": 3.0}}
    assert codes(check(high, box(0.0, 0.5))) == ["under_water"]
    assert codes(check(high, box(0.0, 2.3))) == []  # floating in it


def test_review_l3_check_states_the_pixel_on_the_water() -> None:
    sensor = SensorSpec.model_validate(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {"type": "list", "items": [{"id": "b", "center_nm": 550, "fwhm_nm": 10}]},
            "camera": {"type": "gsd", "gsd_m": 0.2, "swath_m": 6.4},
            "platform": {"altitude_m": 30.0},
            "detector": {"integration_time_s": 0.001},
        }
    )
    water = {"level_m": -10.0, "bottom": {"depth": 3.0}}
    report = check(water, box(0.0, -9.5), sensor=sensor)
    assert any("0.27 m, not 0.2 m" in note for note in report.notes), report.notes
    assert not check(pool(), box(8.0, 0.5), sensor=sensor).notes
