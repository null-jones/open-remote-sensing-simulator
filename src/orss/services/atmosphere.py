"""From an atmosphere document and the sun and view geometry to what a backend needs.

Nothing a document asks for is dropped silently: what the chosen backend cannot honour or
replaces becomes a warning :class:`~orss.specs.issues.Issue` (carried into the product's
provenance), and a request whose result would be meaningless is refused with a
:class:`~orss.errors.SpecValidationError`. ``docs/physics/assembly.md`` has the field table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from orss.atmosphere.analytic import AnalyticBackend
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    Backend,
    NoAtmosphereBackend,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.atmosphere.spec.models import AtmosphereSpec, NoAtmosphere, StandardProfileAtmosphere
from orss.atmosphere.sun import solar_position
from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.instrument.spec.models import Platform
from orss.scene.spec.models import GeodeticOrigin, SunAngles, SunFromTime
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = [
    "AEROSOL_OPTICS",
    "SPACE_ALTITUDE_M",
    "AerosolOptics",
    "AtmosphereSetup",
    "pressure_from_elevation_hpa",
    "resolve_atmosphere",
]

#: Sensors at or above this height, metres, are treated as above the whole atmosphere.
SPACE_ALTITUDE_M = 100_000.0

_SEA_LEVEL_PRESSURE_HPA = 1013.25
# US Standard Atmosphere 1976, troposphere: T0 = 288.15 K, lapse 6.5 K/km,
# g0 M / (R* L) = 5.25588, effective Earth radius 6356.766 km.
_LAPSE_PER_M = 6.5e-3 / 288.15
_PRESSURE_EXPONENT = 5.25588
_EARTH_RADIUS_M = 6_356_766.0


@dataclass(frozen=True, slots=True)
class AerosolOptics:
    """The three aerosol shape parameters the analytic backend needs."""

    angstrom_exponent: float
    single_scattering_albedo: float
    asymmetry: float


#: Nominal values chosen by ORSS for the four aerosol types of the atmosphere document. They
#: are NOT the 6S models the document names and have not been checked against a source; they
#: only order the types sensibly (urban absorbs most, maritime and desert are coarse).
AEROSOL_OPTICS: Mapping[str, AerosolOptics] = MappingProxyType(
    {
        "continental": AerosolOptics(1.3, 0.92, 0.70),
        "maritime": AerosolOptics(0.3, 0.99, 0.76),
        "urban": AerosolOptics(1.4, 0.82, 0.69),
        "desert": AerosolOptics(0.3, 0.90, 0.73),
    }
)


def pressure_from_elevation_hpa(elevation_m: float) -> float:
    """Pressure at a geometric height above mean sea level, US Standard Atmosphere 1976.

    Equation (troposphere): ``H = r z / (r + z)``;
    ``p = 1013.25 (1 - 6.5e-3 H / 288.15) ** 5.25588`` hPa.

    Args:
        elevation_m: geometric height, metres; valid from -500 to 11000.

    Returns:
        Pressure, hPa.

    Validity: the standard atmosphere only; the other AFGL profiles differ by a few hPa near
    the ground. Reference: U.S. Standard Atmosphere, 1976, NOAA/NASA/USAF, Part 1.

    Raises:
        ValueError: outside the valid range.
    """
    if not -500.0 <= elevation_m <= 11_000.0:
        raise ValueError(f"elevation_m must be in [-500, 11000] m, got {elevation_m!r}")
    height = _EARTH_RADIUS_M * elevation_m / (_EARTH_RADIUS_M + elevation_m)
    pressure: float = _SEA_LEVEL_PRESSURE_HPA * (1.0 - _LAPSE_PER_M * height) ** _PRESSURE_EXPONENT
    return pressure


@dataclass(frozen=True, kw_only=True)
class AtmosphereSetup:
    """A resolved atmosphere: what to compute tables with, and what was not honoured."""

    state: AtmosphereState
    geometry: SunViewGeometry
    backend: Backend
    warnings: tuple[Issue, ...]

    def compute_tables(self, grid: SpectralGrid) -> AtmosphereTables:
        """``backend.compute(state, geometry, grid)``; the backend's refusals propagate."""
        return self.backend.compute(self.state, self.geometry, grid)


def _warning(document: str, path: str, code: IssueCode, message: str, value: object) -> Issue:
    scalar = value if isinstance(value, str | int | float) else None
    return Issue(document, path, code, message, scalar, severity=Severity.WARNING)


def _refuse(document: str, path: str, message: str, value: float) -> SpecValidationError:
    return SpecValidationError(
        [Issue(document, path, IssueCode.UNSUPPORTED_BY_BACKEND, message, value)]
    )


def _geometry(
    sun: SunAngles | SunFromTime,
    origin: GeodeticOrigin | None,
    platform: Platform,
    sensor_altitude_m: float | None,
) -> SunViewGeometry:
    if isinstance(sun, SunAngles):
        return SunViewGeometry(
            solar_zenith_deg=sun.solar_zenith_deg,
            solar_azimuth_deg=sun.solar_azimuth_deg,
            view_zenith_deg=platform.view_zenith_deg,
            view_azimuth_deg=platform.view_azimuth_deg,
            earth_sun_distance_au=sun.earth_sun_distance_au,
            sensor_altitude_m=sensor_altitude_m,
        )
    if origin is None:
        raise SpecValidationError(
            [
                Issue(
                    "scene",
                    "/origin",
                    IssueCode.MISSING_DEPENDENCY,
                    "is required when the sun is given by a time",
                )
            ]
        )
    # The height only shifts the parallax; the algorithm accepts no less than -500 m.
    position = solar_position(
        sun.time_utc, origin.latitude_deg, origin.longitude_deg, max(origin.height_m, -500.0)
    )
    zenith = float(position.solar_zenith_deg)
    if zenith >= 90.0:
        raise _refuse(
            "scene", "/sun/time_utc", f"the sun is below the horizon (zenith {zenith:.2f})", zenith
        )
    return SunViewGeometry.from_solar_position(
        position,
        view_zenith_deg=platform.view_zenith_deg,
        view_azimuth_deg=platform.view_azimuth_deg,
        sensor_altitude_m=sensor_altitude_m,
    )


def _pressure(
    model: StandardProfileAtmosphere, origin: GeodeticOrigin | None, warnings: list[Issue]
) -> float:
    if model.surface_pressure_hpa is not None:
        return model.surface_pressure_hpa
    if model.surface_elevation_m is not None:
        document, path, elevation = (
            "atmosphere",
            "/model/surface_elevation_m",
            model.surface_elevation_m,
        )
    elif origin is not None:
        document, path, elevation = "scene", "/origin/height_m", origin.height_m
    else:
        return _SEA_LEVEL_PRESSURE_HPA
    # The state accepts 300 to 1100 hPa: about -500 to 9000 m.
    if not -500.0 <= elevation <= 9000.0:
        raise _refuse(document, path, "must be between -500 and 9000 m", elevation)
    pressure = pressure_from_elevation_hpa(elevation)
    if model.profile != "us_standard_1976" or document == "scene":
        source = " (height above the ellipsoid taken as above sea level)"
        warnings.append(
            _warning(
                document,
                path,
                IssueCode.APPROXIMATED,
                f"surface pressure {pressure:.1f} hPa follows the US Standard 1976 atmosphere, "
                f"not profile {model.profile}{source if document == 'scene' else ''}",
                elevation,
            )
        )
    return pressure


def resolve_atmosphere(
    atmosphere: AtmosphereSpec,
    *,
    sun: SunAngles | SunFromTime,
    platform: Platform,
    solar_1au: SolarSpectrum,
    origin: GeodeticOrigin | None = None,
    airborne_as_spaceborne: bool = False,
) -> AtmosphereSetup:
    """Resolve an atmosphere document for one acquisition.

    ``model.type: none`` uses the no-atmosphere backend; ``standard_profile`` uses the analytic
    single-scattering backend (no gas absorption), the only one so far.

    Args:
        atmosphere: the validated atmosphere document.
        sun: ``scene.sun``.
        platform: ``sensor.platform``; angles in degrees, ``altitude_m`` in metres above the
            scene.
        solar_1au: solar irradiance at 1 AU, W m^-2 nm^-1.
        origin: ``scene.origin``: needed for a time-given sun; its height (m) is the default
            surface elevation.
        airborne_as_spaceborne: for a sensor below :data:`SPACE_ALTITUDE_M`, compute as if it
            were above the atmosphere (with a warning) instead of refusing. The path radiance
            and attenuation are then those of the whole atmosphere: path radiance is 2 to 3
            times too high at 3 km and about 30 % too high at 10 km (see
            :class:`~orss.atmosphere.model.SunViewGeometry`).

    Returns:
        State, geometry, backend and warnings.

    Raises:
        SpecValidationError: a sensor inside the atmosphere (standard_profile, unless allowed),
            the sun below the horizon, a time-given sun without an origin, or a surface height
            outside -500 to 9000 m.
    """
    warnings: list[Issue] = []
    model = atmosphere.model
    backend: Backend
    airborne = platform.altitude_m < SPACE_ALTITUDE_M
    if isinstance(model, NoAtmosphere):
        backend = NoAtmosphereBackend(solar_1au)
        state = AtmosphereState(
            surface_pressure_hpa=_SEA_LEVEL_PRESSURE_HPA,
            aod_550nm=0.0,
            angstrom_exponent=0.0,
            aerosol_single_scattering_albedo=1.0,
            aerosol_asymmetry=0.0,
        )
        geometry = _geometry(sun, origin, platform, None)
    else:
        if airborne and not airborne_as_spaceborne:
            raise _refuse(
                "sensor",
                "/platform/altitude_m",
                f"the analytic atmosphere backend supports only a sensor above the atmosphere "
                f"(at least {SPACE_ALTITUDE_M:g} m); use an atmosphere of type none or allow "
                "airborne_as_spaceborne",
                platform.altitude_m,
            )
        if airborne:
            warnings.append(
                _warning(
                    "sensor",
                    "/platform/altitude_m",
                    IssueCode.NOT_HONOURED,
                    "computed as if the sensor were above the whole atmosphere: path radiance is "
                    "2 to 3 times too high at 3 km and about 30% too high at 10 km, and upward "
                    "attenuation is overstated",
                    platform.altitude_m,
                )
            )
        backend = AnalyticBackend(solar_1au)
        warnings.append(
            _warning(
                "atmosphere",
                "/model/profile",
                IssueCode.NOT_HONOURED,
                "no gas absorption: the analytic backend ignores the profile's gases and "
                "temperatures",
                model.profile,
            )
        )
        for name, value in (
            ("water_vapour_cm", model.water_vapour_cm),
            ("ozone_du", model.ozone_du),
        ):
            if value is not None:
                warnings.append(
                    _warning(
                        "atmosphere",
                        f"/model/{name}",
                        IssueCode.NOT_HONOURED,
                        "no gas absorption: the analytic backend ignores this column",
                        value,
                    )
                )
        optics = AEROSOL_OPTICS[model.aerosol_type]
        warnings.append(
            _warning(
                "atmosphere",
                "/model/aerosol_type",
                IssueCode.APPROXIMATED,
                f"nominal ORSS optics, not the 6S model: Angstrom exponent "
                f"{optics.angstrom_exponent}, single-scattering albedo "
                f"{optics.single_scattering_albedo}, asymmetry {optics.asymmetry}",
                model.aerosol_type,
            )
        )
        state = AtmosphereState(
            surface_pressure_hpa=_pressure(model, origin, warnings),
            aod_550nm=model.aod_550nm,
            angstrom_exponent=optics.angstrom_exponent,
            aerosol_single_scattering_albedo=optics.single_scattering_albedo,
            aerosol_asymmetry=optics.asymmetry,
        )
        geometry = _geometry(sun, origin, platform, None)
    if solar_1au.is_synthetic:
        warnings.append(
            _warning(
                "atmosphere",
                "",
                IssueCode.APPROXIMATED,
                f"the solar spectrum is synthetic, not measured: {solar_1au.label}",
                None,
            )
        )
    return AtmosphereSetup(
        state=state, geometry=geometry, backend=backend, warnings=tuple(warnings)
    )
