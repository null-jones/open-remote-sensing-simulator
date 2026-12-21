"""Atmosphere spec v0 (WP-1.2 AC4, AC6)."""

import copy
from typing import Any, get_args

import pytest

from orss.atmosphere.spec import AtmosphereSpec, NoAtmosphere, StandardProfileAtmosphere
from orss.atmosphere.spec.models import ProfileName
from orss.services.specs.documents import check_data
from orss.specs.codes import IssueCode

BASE: dict[str, Any] = {
    "kind": "atmosphere",
    "schema_version": 0,
    "model": {"type": "standard_profile", "profile": "midlatitude_summer"},
}


def atmosphere(**model_changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(BASE)
    doc["model"].update(model_changes)
    return doc


def found(doc: dict[str, Any]) -> list[tuple[str, IssueCode]]:
    result = check_data(doc, "atmosphere")
    assert result.spec is None
    return [(i.path, i.code) for i in result.issues]


def test_model_name_and_defaults() -> None:
    """WP-1.2 AC4: model name (profile), AOD at 550 nm and gas columns with documented defaults."""
    spec = AtmosphereSpec.model_validate(BASE)
    assert isinstance(spec.model, StandardProfileAtmosphere)
    assert (spec.model.profile, spec.model.aerosol_type, spec.model.aod_550nm) == (
        "midlatitude_summer",
        "continental",
        0.1,
    )
    assert (spec.model.water_vapour_cm, spec.model.ozone_du) == (None, None)
    assert (spec.model.surface_pressure_hpa, spec.model.surface_elevation_m) == (None, None)


def test_semantics_are_documented() -> None:
    """WP-1.2 AC4: field descriptions state columns above the surface and the defaults."""
    fields = StandardProfileAtmosphere.model_fields
    assert "above the surface" in (fields["water_vapour_cm"].description or "")
    assert "scene origin" in (fields["surface_elevation_m"].description or "")
    assert "Carbon dioxide" in (fields["profile"].description or "")
    assert "6S" not in (fields["aerosol_type"].description or "")  # no particular model promised


def test_all_fields() -> None:
    """WP-1.2 AC4: water vapour, ozone and surface pressure or elevation may be given."""
    spec = AtmosphereSpec.model_validate(
        atmosphere(aod_550nm=0.3, water_vapour_cm=2.5, ozone_du=320, surface_pressure_hpa=950)
    )
    assert isinstance(spec.model, StandardProfileAtmosphere)
    assert (spec.model.water_vapour_cm, spec.model.ozone_du) == (2.5, 320)


@pytest.mark.parametrize("profile", get_args(ProfileName))
def test_every_profile(profile: str) -> None:
    """WP-1.2 AC4: the six standard profiles are accepted."""
    AtmosphereSpec.model_validate(atmosphere(profile=profile))


@pytest.mark.parametrize(
    "changes",
    [
        {"aod_550nm": 0},
        {"aod_550nm": 5},
        {"water_vapour_cm": 10},
        {"ozone_du": 1000},
        {"surface_pressure_hpa": 300},
        {"surface_elevation_m": -500},
        {"surface_elevation_m": 9000},
    ],
)
def test_exact_bounds_accepted(changes: dict[str, Any]) -> None:
    """WP-1.2 AC4: values at their bounds are valid."""
    AtmosphereSpec.model_validate(atmosphere(**changes))


def test_no_atmosphere() -> None:
    """WP-1.2 AC4: a 'none' model for vacuum (validation cases)."""
    assert isinstance(
        AtmosphereSpec.model_validate({**BASE, "model": {"type": "none"}}).model, NoAtmosphere
    )


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        ({"aod_550nm": -0.01}, "/model/aod_550nm", IssueCode.OUT_OF_RANGE),
        ({"aod_550nm": 5.01}, "/model/aod_550nm", IssueCode.OUT_OF_RANGE),
        ({"aod_550nm": float("nan")}, "/model/aod_550nm", IssueCode.NOT_FINITE),
        ({"water_vapour_cm": 11}, "/model/water_vapour_cm", IssueCode.OUT_OF_RANGE),
        ({"ozone_du": -1}, "/model/ozone_du", IssueCode.OUT_OF_RANGE),
        ({"surface_pressure_hpa": 1200}, "/model/surface_pressure_hpa", IssueCode.OUT_OF_RANGE),
        ({"surface_elevation_m": 10000}, "/model/surface_elevation_m", IssueCode.OUT_OF_RANGE),
        ({"profile": "midlatitude_sumer"}, "/model/profile", IssueCode.INVALID_CHOICE),
        ({"aerosol_type": "volcanic"}, "/model/aerosol_type", IssueCode.INVALID_CHOICE),
        ({"visibility_km": 23}, "/model/visibility_km", IssueCode.UNKNOWN_FIELD),
        ({"type": "modtran"}, "/model/type", IssueCode.INVALID_CHOICE),
    ],
)
def test_errors(changes: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC4, AC6: every atmospheric quantity is bounded; names are from fixed lists."""
    assert found(atmosphere(**changes)) == [(path, code)]


def test_required_profile_and_no_parameters_on_none() -> None:
    """WP-1.2 AC4: the profile is required; the 'none' model has no parameters."""
    doc = copy.deepcopy(BASE)
    del doc["model"]["profile"]
    assert found(doc) == [("/model/profile", IssueCode.REQUIRED)]
    assert found({**BASE, "model": {"type": "none", "aod_550nm": 0.1}}) == [
        ("/model/aod_550nm", IssueCode.UNKNOWN_FIELD)
    ]


def test_pressure_or_elevation_not_both() -> None:
    """WP-1.2 AC4, AC6: surface pressure or elevation, not both, also alongside field errors."""
    assert found(atmosphere(surface_pressure_hpa=900, surface_elevation_m=1000)) == [
        ("/model/surface_elevation_m", IssueCode.CONFLICTING_FIELDS)
    ]
    assert found(atmosphere(surface_pressure_hpa=900, surface_elevation_m=1000, aod_550nm=-1)) == [
        ("/model/aod_550nm", IssueCode.OUT_OF_RANGE),
        ("/model/surface_elevation_m", IssueCode.CONFLICTING_FIELDS),
    ]


def test_aod_message_is_dimensionless() -> None:
    """WP-1.2 AC6: aod_550nm is dimensionless; '550nm' in its name is not a unit."""
    assert check_data(atmosphere(aod_550nm=7)).issues[0].message == "must be between 0 and 5; got 7"
