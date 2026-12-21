"""From an atmosphere document and the sun and view geometry to what a backend needs.

Nothing a document asks for is dropped silently: what the chosen backend cannot honour or
replaces becomes a warning :class:`~orss.specs.issues.Issue` (carried into the product's
provenance), and a request whose result would be meaningless is refused with a
:class:`~orss.errors.SpecValidationError`. ``docs/physics/assembly.md`` has the field table.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from orss.atmosphere.analytic import (
    MAX_SLANT_OPTICAL_DEPTH,
    MAX_WAVELENGTH_NM,
    MAX_ZENITH_DEG,
    MIN_WAVELENGTH_NM,
    AnalyticBackend,
    aerosol_optical_depth,
    rayleigh_optical_depth,
)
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


#: Aerosol optics at 550 nm for the four aerosol types of the atmosphere document, as read by
#: the WP-1.12 reviewer from Hess, Koepke and Schult 1998 (Bull. Amer. Meteor. Soc. 79, 831)
#: and Dubovik et al. 2002 (J. Atmos. Sci. 59, 590). They are representative values, not the
#: 6S models; "urban" is strongly absorbing. Plausible ranges (exponent, single-scattering
#: albedo, asymmetry): continental 1.1-1.8, 0.89-0.98, 0.63-0.71; maritime 0.05-0.8,
#: 0.97-1.00, 0.72-0.78; urban 1.2-1.9, 0.80-0.97, 0.60-0.70; desert 0-0.6, 0.92-0.98,
#: 0.66-0.74.
AEROSOL_OPTICS: Mapping[str, AerosolOptics] = MappingProxyType(
    {
        "continental": AerosolOptics(1.4, 0.925, 0.70),
        "maritime": AerosolOptics(0.3, 0.99, 0.76),
        "urban": AerosolOptics(1.4, 0.82, 0.69),
        "desert": AerosolOptics(0.2, 0.945, 0.70),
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
    the ground and by up to about 3 to 5 % at 5 km (not checked). Reference:
    U.S. Standard Atmosphere, 1976, NOAA/NASA/USAF, Part 1.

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

    grid: SpectralGrid

    state: AtmosphereState
    geometry: SunViewGeometry
    backend: Backend
    warnings: tuple[Issue, ...]

    def compute_tables(self, grid: SpectralGrid | None = None) -> AtmosphereTables:
        """``backend.compute(state, geometry, grid)``, on the resolved grid by default (pass a
        chunk of it to compute in chunks); the backend's refusals propagate."""
        return self.backend.compute(self.state, self.geometry, self.grid if grid is None else grid)


def _warning(document: str, path: str, code: IssueCode, message: str, value: object) -> Issue:
    scalar = value if isinstance(value, str | int | float) else None
    return Issue(document, path, code, message, scalar, severity=Severity.WARNING)


def _refuse(document: str, path: str, message: str, value: float) -> SpecValidationError:
    """A refusal as one structured error issue."""
    return SpecValidationError(
        [Issue(document, path, IssueCode.UNSUPPORTED_BY_BACKEND, message, value)]
    )


def _geometry(
    sun: SunAngles | SunFromTime,
    origin: GeodeticOrigin | None,
    platform: Platform,
) -> SunViewGeometry:
    """The geometry for a sensor above the atmosphere (``sensor_altitude_m=None``)."""
    if isinstance(sun, SunAngles):
        return SunViewGeometry(
            solar_zenith_deg=sun.solar_zenith_deg,
            solar_azimuth_deg=sun.solar_azimuth_deg,
            view_zenith_deg=platform.view_zenith_deg,
            view_azimuth_deg=platform.view_azimuth_deg,
            earth_sun_distance_au=sun.earth_sun_distance_au,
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


def _check_analytic_validity(
    state: AtmosphereState,
    geometry: SunViewGeometry,
    sun: SunAngles | SunFromTime,
    grid: SpectralGrid,
) -> None:
    """Refuse now what the analytic backend would refuse when computing the tables."""
    sun_path = "/sun/solar_zenith_deg" if isinstance(sun, SunAngles) else "/sun/time_utc"
    angles = (
        ("scene", sun_path, geometry.solar_zenith_deg),
        ("sensor", "/platform/view_zenith_deg", geometry.view_zenith_deg),
    )
    for document, path, zenith in angles:
        if zenith > MAX_ZENITH_DEG:
            raise _refuse(
                document,
                path,
                f"the analytic atmosphere accepts zenith angles up to {MAX_ZENITH_DEG:g} "
                f"degrees, got {zenith:.2f}",
                zenith,
            )
    if grid.start_nm < MIN_WAVELENGTH_NM or grid.stop_nm > MAX_WAVELENGTH_NM:
        raise _refuse(
            "run",
            "/spectral_grid",
            f"the analytic atmosphere covers {MIN_WAVELENGTH_NM:g} to {MAX_WAVELENGTH_NM:g} nm, "
            f"the grid runs from {grid.start_nm:g} to {grid.stop_nm:g} nm",
            grid.start_nm,
        )
    wavelength = grid.wavelength_nm
    molecules = rayleigh_optical_depth(wavelength, state.surface_pressure_hpa)
    shape = aerosol_optical_depth(wavelength, 1.0, state.angstrom_exponent)
    # The backend's rule: (molecular + aerosol depth) / cos(zenith) <= 1 at every wavelength.
    document, path, zenith = max(angles, key=lambda item: item[2])
    limit = MAX_SLANT_OPTICAL_DEPTH * math.cos(math.radians(zenith))
    if (molecules + state.aod_550nm * shape <= limit).all():
        return
    largest_aod = float(((limit - molecules) / shape).min())
    where = f"a zenith angle of {zenith:.1f} degrees from {grid.start_nm:g} nm"
    if largest_aod >= 0.0:
        accepted = math.floor(largest_aod * 1000.0) / 1000.0
        raise _refuse(
            "atmosphere",
            "/model/aod_550nm",
            f"too hazy for the single-scattering atmosphere at {where} (slant optical depth "
            f"above {MAX_SLANT_OPTICAL_DEPTH:g}); the largest accepted value is {accepted:.3f}",
            state.aod_550nm,
        )
    fitting = wavelength[molecules <= limit]
    start = (
        f"start the grid at {math.ceil(fitting[0])} nm or above"
        if fitting.size
        else "use longer wavelengths"
    )
    deepest = float(molecules.max())
    if deepest < MAX_SLANT_OPTICAL_DEPTH:
        below = math.floor(math.degrees(math.acos(deepest / MAX_SLANT_OPTICAL_DEPTH)))
        raise _refuse(
            document,
            path,
            f"no aerosol optical depth is accepted at {where}: the molecules alone exceed slant "
            f"optical depth {MAX_SLANT_OPTICAL_DEPTH:g}; keep the zenith below {below} degrees "
            f"(with no aerosol) or {start}",
            zenith,
        )
    raise _refuse(
        "run",
        "/spectral_grid",
        f"no aerosol optical depth is accepted at {where}: the molecules alone exceed slant "
        f"optical depth {MAX_SLANT_OPTICAL_DEPTH:g} at any angle; {start}",
        grid.start_nm,
    )


def resolve_atmosphere(
    atmosphere: AtmosphereSpec,
    *,
    sun: SunAngles | SunFromTime,
    platform: Platform,
    solar_1au: SolarSpectrum,
    grid: SpectralGrid,
    origin: GeodeticOrigin | None = None,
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
        grid: the run's spectral grid, nm; validity is checked for it now, before rendering.

    Returns:
        State, geometry, backend, grid and warnings.

    Raises:
        SpecValidationError: with ``standard_profile``, a sensor below
            :data:`SPACE_ALTITUDE_M`, a zenith angle above the backend's limit, a grid outside
            its wavelength range or too thick an atmosphere (the message says what would be
            accepted); with either type, the sun below the horizon, a time-given sun without
            an origin, or a surface height outside -500 to 9000 m.
    """
    warnings: list[Issue] = []
    model = atmosphere.model
    backend: Backend
    if isinstance(model, NoAtmosphere):
        backend = NoAtmosphereBackend(solar_1au)
        state = AtmosphereState(
            surface_pressure_hpa=_SEA_LEVEL_PRESSURE_HPA,
            aod_550nm=0.0,
            angstrom_exponent=0.0,
            aerosol_single_scattering_albedo=1.0,
            aerosol_asymmetry=0.0,
        )
        geometry = _geometry(sun, origin, platform)
    else:
        if platform.altitude_m < SPACE_ALTITUDE_M:
            raise _refuse(
                "sensor",
                "/platform/altitude_m",
                f"the analytic atmosphere works only for sensors above the atmosphere (at least "
                f"{SPACE_ALTITUDE_M:g} m). Choose a satellite sensor, or atmosphere type 'none', "
                "which costs all atmospheric effects: no sky light (black shadows), no haze or "
                "path radiance, unattenuated sun",
                platform.altitude_m,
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
                f"representative optics, not the 6S model: Angstrom exponent "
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
        geometry = _geometry(sun, origin, platform)
        _check_analytic_validity(state, geometry, sun, grid)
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
        state=state, geometry=geometry, backend=backend, grid=grid, warnings=tuple(warnings)
    )
