"""WP-1.12: the adapter from an atmosphere document to backend inputs."""

from pathlib import Path
from typing import Any

import pytest

from orss.atmosphere.solar_irradiance import (
    solar_irradiance_from_arrays,
    synthetic_solar_irradiance,
)
from orss.atmosphere.spec.models import AtmosphereSpec
from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.instrument.spec.models import Platform
from orss.scene.spec.models import GeodeticOrigin, SunAngles, SunFromTime
from orss.services.atmosphere import (
    AEROSOL_OPTICS,
    AtmosphereSetup,
    pressure_from_elevation_hpa,
    resolve_atmosphere,
)
from orss.services.specs.documents import load_text
from orss.services.specs.presets import list_presets, load_preset
from orss.specs.codes import IssueCode, Severity

EXAMPLES = Path(__file__).parents[2] / "examples" / "atmospheres"
SUN = SunAngles(type="angles", solar_zenith_deg=35, solar_azimuth_deg=150)
SPACE = Platform(type="fixed", altitude_m=786_000.0, view_zenith_deg=10, view_azimuth_deg=90)
SOLAR = synthetic_solar_irradiance()
GRID = SpectralGrid([550.0, 865.0, 1600.0])


def spec(**model: Any) -> AtmosphereSpec:
    model.setdefault("type", "standard_profile")
    if model["type"] == "standard_profile":
        model.setdefault("profile", "us_standard_1976")
    return AtmosphereSpec.model_validate(
        {"kind": "atmosphere", "schema_version": 0, "model": model}
    )


def resolve(atmosphere: AtmosphereSpec, **changes: Any) -> AtmosphereSetup:
    arguments: dict[str, Any] = {"sun": SUN, "platform": SPACE, "solar_1au": SOLAR}
    arguments.update(changes)
    return resolve_atmosphere(atmosphere, **arguments)


def paths(setup: AtmosphereSetup) -> dict[str, IssueCode]:
    assert all(issue.severity is Severity.WARNING for issue in setup.warnings)
    return {f"{issue.document}:{issue.path}": issue.code for issue in setup.warnings}


def all_documents() -> list[AtmosphereSpec]:
    presets = [load_preset("atmosphere", name) for name in list_presets("atmosphere")]
    files = [
        load_text(path.read_bytes(), kind="atmosphere", source=str(path))
        for path in sorted(EXAMPLES.glob("*.yaml"))
    ]
    assert len(presets) >= 6
    assert len(files) == 3
    return [*presets, *files]  # type: ignore[list-item]


@pytest.mark.parametrize("document", all_documents(), ids=lambda d: d.metadata.name)
def test_every_preset_and_example_resolves_and_computes(document: AtmosphereSpec) -> None:
    setup = resolve(document)
    tables = setup.compute_tables(GRID)
    none = document.model.type == "none"
    assert tables.approximation.startswith("none" if none else "single-scattering;")
    assert tables.geometry == setup.geometry
    assert tables.state == setup.state


def test_state_and_geometry_take_the_document_values() -> None:
    setup = resolve(spec(aerosol_type="urban", aod_550nm=0.3, surface_pressure_hpa=900))
    state, geometry = setup.state, setup.geometry
    assert state.aod_550nm == 0.3
    assert state.surface_pressure_hpa == 900
    assert (
        state.aerosol_single_scattering_albedo == AEROSOL_OPTICS["urban"].single_scattering_albedo
    )
    assert state.angstrom_exponent == AEROSOL_OPTICS["urban"].angstrom_exponent
    assert state.aerosol_asymmetry == AEROSOL_OPTICS["urban"].asymmetry
    assert (geometry.solar_zenith_deg, geometry.solar_azimuth_deg) == (35, 150)
    assert (geometry.view_zenith_deg, geometry.view_azimuth_deg) == (10, 90)
    assert geometry.sensor_altitude_m is None
    assert setup.backend.name == "analytic-single-scattering"


def test_warnings_name_everything_not_honoured() -> None:
    setup = resolve(spec(water_vapour_cm=3.5, ozone_du=290))
    assert paths(setup) == {
        "atmosphere:/model/profile": IssueCode.NOT_HONOURED,
        "atmosphere:/model/water_vapour_cm": IssueCode.NOT_HONOURED,
        "atmosphere:/model/ozone_du": IssueCode.NOT_HONOURED,
        "atmosphere:/model/aerosol_type": IssueCode.APPROXIMATED,
        "atmosphere:": IssueCode.APPROXIMATED,  # synthetic sun
    }
    assert "no gas absorption" in setup.warnings[0].message


def test_a_measured_sun_is_not_warned_about() -> None:
    measured = solar_irradiance_from_arrays([300.0, 2000.0], [1.0, 1.0], label="test data")
    assert "atmosphere:" not in paths(resolve(spec(), solar_1au=measured))


def test_no_atmosphere_has_no_warnings_but_the_sun() -> None:
    airborne = Platform(type="fixed", altitude_m=100.0)
    setup = resolve(spec(type="none"), platform=airborne)
    assert setup.backend.name == "no-atmosphere"
    assert paths(setup) == {"atmosphere:": IssueCode.APPROXIMATED}


def test_airborne_sensor_is_refused_unless_allowed() -> None:
    platform = Platform(type="fixed", altitude_m=2000.0)
    with pytest.raises(SpecValidationError) as caught:
        resolve(spec(), platform=platform)
    issue = caught.value.issues[0]
    assert (issue.document, issue.path) == ("sensor", "/platform/altitude_m")
    assert issue.code is IssueCode.UNSUPPORTED_BY_BACKEND
    setup = resolve(spec(), platform=platform, airborne_as_spaceborne=True)
    assert setup.geometry.sensor_altitude_m is None
    assert paths(setup)["sensor:/platform/altitude_m"] is IssueCode.NOT_HONOURED


@pytest.mark.parametrize(
    ("elevation_m", "pressure_hpa"),
    # U.S. Standard Atmosphere 1976, Table I (geometric altitude); 1e-4 covers its rounding.
    [(0, 1013.25), (1000, 898.76), (1500, 845.59), (5000, 540.48), (9000, 308.00)],
)
def test_pressure_follows_the_us_standard_atmosphere(
    elevation_m: float, pressure_hpa: float
) -> None:
    assert pressure_from_elevation_hpa(elevation_m) == pytest.approx(pressure_hpa, rel=1e-4, abs=0)


def test_pressure_range() -> None:
    with pytest.raises(ValueError, match="elevation_m"):
        pressure_from_elevation_hpa(12_000.0)


def test_elevation_sets_the_pressure() -> None:
    setup = resolve(spec(surface_elevation_m=1500))
    assert setup.state.surface_pressure_hpa == pressure_from_elevation_hpa(1500)
    assert "atmosphere:/model/surface_elevation_m" not in paths(setup)
    other = resolve(spec(profile="tropical", surface_elevation_m=1500))
    assert paths(other)["atmosphere:/model/surface_elevation_m"] is IssueCode.APPROXIMATED


def test_default_surface_is_the_scene_origin_then_sea_level() -> None:
    origin = GeodeticOrigin(latitude_deg=35.2, longitude_deg=-115.6, height_m=1500)
    setup = resolve(spec(), origin=origin)
    assert setup.state.surface_pressure_hpa == pressure_from_elevation_hpa(1500)
    assert paths(setup)["scene:/origin/height_m"] is IssueCode.APPROXIMATED
    assert resolve(spec()).state.surface_pressure_hpa == 1013.25


def test_a_surface_outside_the_range_is_refused() -> None:
    origin = GeodeticOrigin(latitude_deg=0, longitude_deg=0, height_m=9500)
    with pytest.raises(SpecValidationError, match="between -500 and 9000"):
        resolve(spec(), origin=origin)


def test_sun_from_time_and_origin() -> None:
    """Geolocated example: 19:00 UTC at 115.6 W is about 11:18 local solar time on the June
    solstice, so the sun is near 35.2 - 23.4 = 11.8 deg plus some hour angle, south-east."""
    origin = GeodeticOrigin(latitude_deg=35.2, longitude_deg=-115.6, height_m=1500)
    sun = SunFromTime(type="time", time_utc="2024-06-21T19:00:00Z")
    geometry = resolve(spec(), sun=sun, origin=origin).geometry
    assert 12.0 < geometry.solar_zenith_deg < 18.0
    assert 100.0 < geometry.solar_azimuth_deg < 170.0
    assert geometry.earth_sun_distance_au == pytest.approx(1.0163, abs=2e-3)


def test_sun_from_time_needs_an_origin_and_daylight() -> None:
    night = SunFromTime(type="time", time_utc="2024-06-21T08:00:00Z")
    with pytest.raises(SpecValidationError, match="origin"):
        resolve(spec(), sun=night)
    origin = GeodeticOrigin(latitude_deg=35.2, longitude_deg=-115.6)
    with pytest.raises(SpecValidationError, match="below the horizon"):
        resolve(spec(), sun=night, origin=origin)
