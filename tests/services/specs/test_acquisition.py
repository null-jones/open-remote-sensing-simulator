"""WP-2.0a items 5 and 6: the acquisition block and the truth outputs."""

import copy
from datetime import UTC, datetime
from typing import Any

import pytest

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.instrument.spec.models import SensorSpec
from orss.scene.spec.models import SceneSpec
from orss.services.specs.acquisition import effective_acquisition
from orss.services.specs.crosscheck import validate_run_documents
from orss.services.specs.documents import check_data
from orss.services.specs.run import RunSpec
from orss.specs.codes import IssueCode

PLACE = {"latitude_deg": 51.5, "longitude_deg": 0.0, "height_m": 30}
RUN: dict[str, Any] = {
    "kind": "run",
    "schema_version": 0,
    "scene": {"path": "scene.yaml"},
    "sensor": {"preset": "sentinel2a_msi"},
    "atmosphere": {"preset": "us_standard_clear"},
    "seed": 1,
}
SCENE: dict[str, Any] = {
    "kind": "scene",
    "schema_version": 0,
    "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 100},
    "ground": {"material": "a"},
    "materials": {"a": {"reflectance": 0.1}},
}
TIMED = {**SCENE, "origin": PLACE, "sun": {"type": "time", "time_utc": "2024-06-21T10:00:00Z"}}
SENSOR: dict[str, Any] = {
    "kind": "sensor",
    "schema_version": 0,
    "bands": {"type": "list", "items": [{"id": "g", "center_nm": 550, "fwhm_nm": 20}]},
    "camera": {"type": "gsd", "gsd_m": 1, "swath_m": 100},
    "platform": {"altitude_m": 500, "view_zenith_deg": 5, "view_azimuth_deg": 40},
}


def models(
    acquisition: dict[str, Any] | None, scene: dict[str, Any] = SCENE, surface: float | None = None
) -> tuple[RunSpec, SceneSpec, SensorSpec, AtmosphereSpec]:
    run = {**RUN, **({"acquisition": acquisition} if acquisition is not None else {})}
    model: dict[str, Any] = {"type": "standard_profile", "profile": "us_standard_1976"}
    if surface is not None:
        model["surface_elevation_m"] = surface
    return (
        RunSpec.model_validate(run),
        SceneSpec.model_validate(scene),
        SensorSpec.model_validate(SENSOR),
        AtmosphereSpec.model_validate({"kind": "atmosphere", "schema_version": 0, "model": model}),
    )


def effective(acquisition: dict[str, Any] | None, scene: dict[str, Any] = SCENE) -> Any:
    run, s, sensor, _ = models(acquisition, scene)
    return effective_acquisition(run.acquisition, s, sensor)


def test_without_a_block_the_documents_values_are_used() -> None:
    """WP-2.0a item 5: defaults come from the scene and sensor, and say so."""
    values = effective(None)
    assert (values.solar_zenith_deg, values.solar_azimuth_deg) == (30, 100)
    assert values.earth_sun_distance_au == 1.0
    assert (values.view_zenith_deg, values.view_azimuth_deg, values.sensor_altitude_m) == (
        5,
        40,
        500,
    )
    assert values.scene_centre_offset_m == (0, 0)
    assert values.place is None
    assert values.sources["sensor_altitude_m"] == "sensor:/platform/altitude_m"
    assert values.sources["solar_zenith_deg"] == "scene:/sun/solar_zenith_deg"
    assert values.to_dict()["place"] is None
    timed = effective(None, TIMED)
    assert timed.time_utc == datetime(2024, 6, 21, 10, tzinfo=UTC)
    assert timed.solar_zenith_deg is None
    assert timed.sources["place"] == "scene:/origin"
    assert timed.to_dict()["time_utc"] == "2024-06-21T10:00:00Z"


def test_the_block_overrides_every_value() -> None:
    """WP-2.0a item 5: sun, view, altitude and offset are overridden and recorded."""
    values = effective(
        {
            "solar_zenith_deg": 45,
            "solar_azimuth_deg": 180,
            "view_zenith_deg": 0,
            "view_azimuth_deg": 0,
            "sensor_altitude_m": 120,
            "scene_centre_offset_m": [10, -5],
        },
        TIMED,
    )
    assert (values.time_utc, values.solar_zenith_deg, values.view_zenith_deg) == (None, 45, 0)
    assert values.earth_sun_distance_au == 1.0
    assert values.sensor_altitude_m == 120
    assert values.scene_centre_offset_m == (10, -5)
    assert values.sources["view_zenith_deg"] == "run:/acquisition/view_zenith_deg"
    timed = effective({"time_utc": "2025-01-01T12:00:00Z", "place": PLACE})
    assert timed.time_utc == datetime(2025, 1, 1, 12, tzinfo=UTC)
    assert timed.place.latitude_deg == 51.5
    assert timed.sources["place"] == "run:/acquisition/place"
    assert effective({"earth_sun_distance_au": 1.01}).earth_sun_distance_au == 1.01


@pytest.mark.parametrize(
    ("block", "path", "other"),
    [
        (
            {"time_utc": "2025-01-01T12:00:00Z", "solar_zenith_deg": 3, "solar_azimuth_deg": 3},
            "/acquisition/solar_zenith_deg",
            "/acquisition/time_utc",
        ),
        (
            {"time_utc": "2025-01-01T12:00:00Z", "earth_sun_distance_au": 1},
            "/acquisition/earth_sun_distance_au",
            "/acquisition/time_utc",
        ),
        (
            {"solar_zenith_deg": 3},
            "/acquisition/solar_azimuth_deg",
            "/acquisition/solar_zenith_deg",
        ),
    ],
)
def test_contradictions_within_the_block_name_both_places(
    block: dict[str, Any], path: str, other: str
) -> None:
    """WP-2.0a item 5: a contradiction names both fields."""
    result = check_data({**RUN, "acquisition": block}, "run")
    found = {i.path: i.message for i in result.errors}
    assert other in found[path]


def test_contradictions_across_documents() -> None:
    """WP-2.0a item 5: a time with no place, a distance against a timed sun, a wrong height."""
    (issue,) = validate_run_documents(*models({"time_utc": "2025-01-01T12:00:00Z"}))
    assert (issue.document, issue.path, issue.code) == (
        "run",
        "/acquisition/place",
        IssueCode.MISSING_DEPENDENCY,
    )
    assert "scene:/origin" in issue.message
    (issue,) = validate_run_documents(*models({"earth_sun_distance_au": 1.0}, TIMED))
    assert issue.code is IssueCode.CONFLICTING_FIELDS
    assert "scene:/sun" in issue.message
    (issue,) = validate_run_documents(*models({"place": PLACE}, surface=1500))
    assert issue.is_error
    assert "run:/acquisition/place/height_m" in issue.message
    scene = {**copy.deepcopy(SCENE), "origin": PLACE}
    (issue,) = validate_run_documents(*models(None, scene, surface=1500))
    assert not issue.is_error
    assert validate_run_documents(*models({"place": PLACE}, scene, surface=40)) == []


def test_high_angles_warn() -> None:
    """WP-2.0a item 5: the plane-parallel warning applies to the block too."""
    block = {"solar_zenith_deg": 85, "solar_azimuth_deg": 0, "view_zenith_deg": 81}
    result = check_data({**RUN, "acquisition": block}, "run")
    assert result.ok
    assert [(i.path, i.code) for i in result.warnings] == [
        ("/acquisition/solar_zenith_deg", IssueCode.HIGH_ZENITH),
        ("/acquisition/view_zenith_deg", IssueCode.HIGH_ZENITH),
    ]


def test_american_spelling_is_suggested() -> None:
    """WP-2.0a: an unknown field names the valid one."""
    block = {"scene_center_offset_m": [0, 0]}
    (issue,) = check_data({**RUN, "acquisition": block}, "run").errors
    assert "did you mean 'scene_centre_offset_m'" in issue.message


def test_truth_outputs() -> None:
    """WP-2.0a item 6: the truth layers can be requested."""
    outputs = ["abundance", "shadow_fraction", "height", "instance_id", "material_id"]
    assert check_data({**RUN, "outputs": outputs}, "run").ok
    (issue,) = check_data({**RUN, "outputs": ["depth"]}, "run").errors
    assert "shadow_fraction" in issue.message
