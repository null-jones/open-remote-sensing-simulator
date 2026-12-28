"""From an atmosphere document and the sun and view geometry to what a backend needs.

Nothing a document asks for is dropped silently: what the chosen backend cannot honour or
replaces becomes a warning :class:`~orss.specs.issues.Issue` (carried into the product's
provenance), and a request whose result would be meaningless is refused with a
:class:`~orss.errors.SpecValidationError`. ``docs/science/physics/assembly.md`` has the field table.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from orss.atmosphere.aerosol import angstrom_fit, spectral_value
from orss.atmosphere.analytic import (
    MAX_SLANT_OPTICAL_DEPTH,
    MAX_WAVELENGTH_NM,
    MAX_ZENITH_DEG,
    MIN_WAVELENGTH_NM,
    AnalyticBackend,
    aerosol_optical_depth,
    rayleigh_optical_depth,
    state_aerosol_optical_depth,
)
from orss.atmosphere.discrete_ordinates import DiscreteOrdinatesBackend, default_backend
from orss.atmosphere.gas import (
    GasTable,
    load_gas_table,
    profile_atmosphere,
    profile_columns,
    profile_pressure_hpa,
    profile_sea_level_pressure_hpa,
    wettest_level,
)
from orss.atmosphere.gas_tables import covering, gas_optical_depth
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    Backend,
    NoAtmosphereBackend,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.atmosphere.spec.models import (
    PRESET_OPTICS,
    AerosolAlbedoAt,
    AerosolAsymmetryAt,
    AtmosphereSpec,
    NoAtmosphere,
    StandardProfileAtmosphere,
)
from orss.atmosphere.sun import solar_position
from orss.atmosphere.views import ViewNode
from orss.core import SpectralGrid
from orss.errors import GasError, SpecValidationError
from orss.services.specs.acquisition import EffectiveAcquisition
from orss.services.specs.optical_range import beyond_simulated_range, grid_beyond_range
from orss.services.table_cache import (
    TABLE_CACHE_VARIABLE,
    cache_problem,
    cached_compute,
    cached_views,
    has_entry,
    has_view_entries,
)
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = [
    "AEROSOL_OPTICS",
    "GAS_TABLE_VARIABLE",
    "SPACE_ALTITUDE_M",
    "TABLE_CACHE_VARIABLE",
    "WORKERS_VARIABLE",
    "AerosolOptics",
    "AtmosphereSetup",
    "describe_air",
    "pressure_from_elevation_hpa",
    "resolve_atmosphere",
    "surface_pressure_of",
]

#: Sensors at or above this height, metres, are treated as above the whole atmosphere.
SPACE_ALTITUDE_M = 100_000.0

#: Environment variable naming the gas absorption table of a run that is given none.
GAS_TABLE_VARIABLE = "ORSS_GAS_TABLE"
#: Environment variable: processes used to solve gas absorption points, 1 to 8.
WORKERS_VARIABLE = "ORSS_ATMOSPHERE_WORKERS"

# Where the absorbers left out without a table are strong, nm.
_ABSORPTION_REGIONS = (
    (500, 700, "ozone"),
    (685, 695, "oxygen"),
    (715, 735, "water vapour"),
    (758, 770, "oxygen"),
    (810, 840, "water vapour"),
    (890, 990, "water vapour"),
    (1100, 1170, "water vapour"),
    (1260, 1280, "oxygen"),
    (1340, 1480, "water vapour"),
    (1800, 1970, "water vapour"),
    (1995, 2080, "carbon dioxide"),
    (2250, 2400, "methane and water vapour"),
)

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


#: Aerosol optics of the four aerosol types of the atmosphere document
#: (:data:`~orss.atmosphere.spec.models.PRESET_OPTICS`, with its sources).
AEROSOL_OPTICS: Mapping[str, AerosolOptics] = MappingProxyType(
    {name: AerosolOptics(*values) for name, values in PRESET_OPTICS.items()}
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

    @property
    def gas_table(self) -> GasTable | None:
        """The gas table in use, or ``None``."""
        table = getattr(self.backend, "gas_table", None)
        return table if isinstance(table, GasTable) else None

    @property
    def gas_table_sha256(self) -> str | None:
        """Checksum of the gas table in use, part of the identity of a run; else ``None``."""
        table = getattr(self.backend, "gas_table", None)
        return None if table is None else str(table.content_sha256)

    @property
    def gas_table_absent(self) -> tuple[str, ...]:
        """Absorbers the gas table in use says it does not hold; empty without a table."""
        table = getattr(self.backend, "gas_table", None)
        return () if table is None else tuple(table.absent)

    def tables_are_cached(self) -> bool:
        """Whether :meth:`compute_tables` on the setup's grid will read them from the cache."""
        return has_entry(self.backend, self.state, self.geometry, self.grid)

    def view_tables_are_cached(self, nodes: Iterable[ViewNode]) -> bool:
        """Whether :meth:`compute_view_tables` will read every node from the cache."""
        return has_view_entries(self.backend, self.state, self.geometry, self.grid, nodes)

    def compute_tables(self, grid: SpectralGrid | None = None) -> AtmosphereTables:
        """``backend.compute(state, geometry, grid)``, on the resolved grid by default (pass a
        chunk of it to compute in chunks); the backend's refusals propagate.

        Tables are kept in and reused from a cache (:mod:`orss.services.table_cache`; on by
        default, ``ORSS_TABLE_CACHE=off`` switches it off)."""
        wanted = self.grid if grid is None else grid
        return cached_compute(self.backend, self.state, self.geometry, wanted)

    def compute_view_tables(self, nodes: Iterable[ViewNode]) -> dict[ViewNode, AtmosphereTables]:
        """Tables at nodes of the view lattice, on the resolved grid, through the same cache;
        only the discrete-ordinates backend computes them (ADR-0005)."""
        assert isinstance(self.backend, DiscreteOrdinatesBackend)  # noqa: S101 - caller checks
        return cached_views(self.backend, self.state, self.geometry, self.grid, nodes)


def _warning(document: str, path: str, code: IssueCode, message: str, value: object) -> Issue:
    scalar = value if isinstance(value, str | int | float) else None
    return Issue(document, path, code, message, scalar, severity=Severity.WARNING)


def _refuse(document: str, path: str, message: str, value: float | str) -> SpecValidationError:
    """A refusal as one structured error issue."""
    return SpecValidationError(
        [Issue(document, path, IssueCode.UNSUPPORTED_BY_BACKEND, message, value)]
    )


def _source(acquisition: EffectiveAcquisition, name: str) -> tuple[str, str]:
    """The document and pointer a value of the acquisition came from."""
    document, _, path = acquisition.sources.get(name, "run:/acquisition/" + name).partition(":")
    return (document, path) if path else ("run", "/acquisition/" + name)


def _geometry(acquisition: EffectiveAcquisition) -> SunViewGeometry:
    """The sun and view of an acquisition; a sensor at :data:`SPACE_ALTITUDE_M` or above is
    above the atmosphere (``sensor_altitude_m=None``)."""
    altitude = acquisition.sensor_altitude_m
    sensor_altitude = None if altitude >= SPACE_ALTITUDE_M else altitude
    view_zenith = acquisition.view_zenith_deg
    view_azimuth = acquisition.view_azimuth_deg
    time = acquisition.time_utc
    if time is None:
        zenith, azimuth = acquisition.solar_zenith_deg, acquisition.solar_azimuth_deg
        distance = acquisition.earth_sun_distance_au
        assert zenith is not None  # noqa: S101 - angles come together
        assert azimuth is not None  # noqa: S101
        assert distance is not None  # noqa: S101
        return SunViewGeometry(
            solar_zenith_deg=zenith,
            solar_azimuth_deg=azimuth,
            view_zenith_deg=view_zenith,
            view_azimuth_deg=view_azimuth,
            earth_sun_distance_au=distance,
            sensor_altitude_m=sensor_altitude,
        )
    place = acquisition.place
    if place is None:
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
        time, place.latitude_deg, place.longitude_deg, max(place.height_m, -500.0)
    )
    zenith = float(position.solar_zenith_deg)
    if zenith >= 90.0:
        document, path = _source(acquisition, "time_utc")
        raise _refuse(document, path, f"the sun is below the horizon (zenith {zenith:.2f})", zenith)
    return SunViewGeometry.from_solar_position(
        position,
        view_zenith_deg=view_zenith,
        view_azimuth_deg=view_azimuth,
        sensor_altitude_m=sensor_altitude,
    )


def _pressure(
    model: StandardProfileAtmosphere, acquisition: EffectiveAcquisition, warnings: list[Issue]
) -> float:
    """The surface pressure, hPa: the document's, else that of the document's profile at the
    ground's height (the document's, else the scene origin's, else sea level)."""
    if model.surface_pressure_hpa is not None:
        return model.surface_pressure_hpa
    if model.surface_elevation_m is not None:
        document, path, elevation = (
            "atmosphere",
            "/model/surface_elevation_m",
            model.surface_elevation_m,
        )
    elif (origin := acquisition.place) is not None:
        document, path = _source(acquisition, "place")
        path, elevation = f"{path}/height_m", origin.height_m
    else:
        return profile_sea_level_pressure_hpa(model.profile)
    # The state accepts 300 to 1100 hPa: about -500 to 9000 m.
    if not -500.0 <= elevation <= 9000.0:
        raise _refuse(document, path, "must be between -500 and 9000 m", elevation)
    pressure = (
        pressure_from_elevation_hpa(elevation)
        if model.profile == "us_standard_1976"
        else profile_pressure_hpa(model.profile, elevation)
    )
    if not 300.0 <= pressure <= 1100.0:
        raise _refuse(
            document,
            path,
            f"profile {model.profile} has {pressure:.0f} hPa there; the atmosphere accepts 300 "
            "to 1100 hPa, so give a lower height or surface_pressure_hpa",
            elevation,
        )
    if document != "atmosphere":
        warnings.append(
            _warning(
                document,
                path,
                IssueCode.APPROXIMATED,
                f"surface pressure {pressure:.1f} hPa follows the atmosphere of profile "
                f"{model.profile} (height above the ellipsoid taken as above sea level)",
                elevation,
            )
        )
    return pressure


def _check_angles_and_grid(
    geometry: SunViewGeometry, acquisition: EffectiveAcquisition, grid: SpectralGrid
) -> tuple[tuple[str, str, float], ...]:
    """Refuse what either backend would refuse when computing the tables; returns where the
    two zenith angles came from."""
    sun_name = "time_utc" if acquisition.time_utc is not None else "solar_zenith_deg"
    angles = (
        (*_source(acquisition, sun_name), geometry.solar_zenith_deg),
        (*_source(acquisition, "view_zenith_deg"), geometry.view_zenith_deg),
    )
    for document, path, zenith in angles:
        if zenith > MAX_ZENITH_DEG:
            sun = (
                ""
                if path.endswith("view_zenith_deg")
                else f"the sun must be at least {90 - MAX_ZENITH_DEG:g} degrees above the horizon: "
            )
            raise _refuse(
                document,
                path,
                f"{sun}the atmosphere accepts zenith angles up to {MAX_ZENITH_DEG:g} degrees, "
                f"got {zenith:.2f}",
                zenith,
            )
    if grid.start_nm < MIN_WAVELENGTH_NM:
        raise _refuse(
            "run",
            "/spectral_grid",
            f"the atmosphere covers {MIN_WAVELENGTH_NM:g} to {MAX_WAVELENGTH_NM:g} nm, "
            f"the grid runs from {grid.start_nm:g} to {grid.stop_nm:g} nm",
            grid.start_nm,
        )
    return angles


def _check_analytic_validity(
    state: AtmosphereState,
    angles: tuple[tuple[str, str, float], ...],
    grid: SpectralGrid,
) -> None:
    """Refuse now what the single-scattering backend would refuse when computing the tables."""
    wavelength = grid.wavelength_nm
    molecules = rayleigh_optical_depth(wavelength, state.surface_pressure_hpa)
    shape = (
        state_aerosol_optical_depth(wavelength, state) / state.aod_550nm
        if state.aod_550nm > 0
        else aerosol_optical_depth(wavelength, 1.0, state.angstrom_exponent)
    )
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


def _gas_refusal(message: str) -> SpecValidationError:
    return SpecValidationError(
        [Issue("run", "", IssueCode.UNSUPPORTED_BY_BACKEND, message, severity=Severity.ERROR)]
    )


def _gas_table(source: GasTable | str | os.PathLike[str] | None) -> GasTable | None:
    """The table given, else the one ``ORSS_GAS_TABLE`` names, else none."""
    if isinstance(source, GasTable):
        return source
    name = "gas_table" if source is not None else GAS_TABLE_VARIABLE
    path = source if source is not None else os.environ.get(GAS_TABLE_VARIABLE)
    if not path:
        return None
    try:
        return load_gas_table(os.fspath(path))
    except GasError as exc:
        raise _gas_refusal(f"{name} = {os.fspath(path)}: {exc}") from None


def _workers() -> int:
    """``ORSS_ATMOSPHERE_WORKERS``, else the processors, at most 4."""
    given = os.environ.get(WORKERS_VARIABLE)
    if given is None:
        return min(os.cpu_count() or 1, 4)
    if given.strip() not in {str(n) for n in range(1, 9)}:
        raise _gas_refusal(f"{WORKERS_VARIABLE} must be an integer from 1 to 8, got {given!r}")
    return int(given)


def _no_gas_warnings(model: StandardProfileAtmosphere, grid: SpectralGrid) -> list[Issue]:
    """What leaving out the gases costs, naming the wavelengths of this run that suffer."""
    hit = [
        f"{low} to {high} nm ({gas})"
        for low, high, gas in _ABSORPTION_REGIONS
        if low <= grid.stop_nm and high >= grid.start_nm
    ]
    cost = (
        f"radiance is too high at {', '.join(hit)}"
        if hit
        else "no strong absorption lies on this grid"
    )
    warnings = [
        _warning(
            "atmosphere",
            "/model/profile",
            IssueCode.NOT_HONOURED,
            "no gas absorption (of the profile only the surface pressure is used, its gases "
            f"are ignored): {cost}. "
            "Gas absorption needs a gas table, and none is in use",
            model.profile,
        )
    ]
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
                    "no gas absorption: the atmosphere ignores this column",
                    value,
                )
            )
    return warnings


def _gas_warnings(model: StandardProfileAtmosphere, table: GasTable) -> list[Issue]:
    """What the gas table does not honour of the document."""
    warnings = []
    if "O3" not in table.cross_section_cm2 and model.ozone_du is not None:
        warnings.append(
            _warning(
                "atmosphere",
                "/model/ozone_du",
                IssueCode.NOT_HONOURED,
                "the gas table holds no ozone",
                model.ozone_du,
            )
        )
    if table.absent:
        warnings.append(
            _warning(
                "atmosphere",
                "/model/profile",
                IssueCode.APPROXIMATED,
                f"not in the gas table: {', '.join(table.absent)}",
                model.profile,
            )
        )
    return warnings


def _column_text(label: str, unit: str, given: float | None, own: float) -> str:
    origin = "from the document" if given is not None else "of the profile"
    return f"{label} {own if given is None else given:.3g} {unit} ({origin})"


def describe_air(
    model: StandardProfileAtmosphere,
    surface_pressure_hpa: float | None,
    *,
    verbose: bool = False,
) -> str:
    """One line naming the profile of an atmosphere document and the columns of water vapour
    and ozone a run with a gas table uses; with ``verbose`` also what the profile does.

    ``surface_pressure_hpa`` is that of the run; ``None`` where it is not known yet (terrain),
    and the profile's columns are then those above sea level, less over high ground.
    """
    water, ozone = profile_columns(model.profile, surface_pressure_hpa=surface_pressure_hpa)
    where = " above sea level, less over high ground" if surface_pressure_hpa is None else ""
    line = (
        f"air: profile {model.profile}; "
        f"{_column_text('water vapour', 'cm', model.water_vapour_cm, water)}, "
        f"{_column_text('ozone', 'DU', model.ozone_du, ozone)}{where}"
    )
    if not verbose:
        return line
    return (
        f"{line}. The profile sets the surface pressure where none is given, and with a gas "
        "table the gas temperatures, pressures, gas heights and default columns"
    )


def surface_pressure_of(
    model: StandardProfileAtmosphere, acquisition: EffectiveAcquisition
) -> float | None:
    """The surface pressure a run takes, hPa; ``None`` for a height outside the valid range."""
    try:
        return _pressure(model, acquisition, [])
    except SpecValidationError:
        return None


def _water_limit(
    model: StandardProfileAtmosphere, table: GasTable, pressure_hpa: float
) -> SpecValidationError | None:
    """The refusal of a water vapour column that takes the profile's mole fraction above the
    table's, naming the field and the largest column that fits."""
    given = model.water_vapour_cm
    nodes = table.water_mole_fraction
    if given is None or given <= 0 or nodes.size < 2:
        return None
    try:
        profile = profile_atmosphere(
            model.profile,
            surface_pressure_hpa=pressure_hpa,
            water_vapour_cm=min(given, 0.01),
        )
    except GasError:
        return None
    # the mole fraction is all but proportional to the column: look at a small one
    # the table is checked against the air of the thinnest layers, at most that of a level
    largest = float(profile.mole_fraction["H2O"].max())
    limit = math.floor(100.0 * min(given, 0.01) * float(nodes[-1]) / largest * 0.99) / 100.0
    if given <= limit:
        return None
    return _refuse(
        "atmosphere",
        "/model/water_vapour_cm",
        f"the gas table holds water vapour up to a mole fraction of {nodes[-1]:g}: with "
        f"profile {model.profile} at {pressure_hpa:.0f} hPa the valid range is 0 to {limit:g} cm, "
        f"got {given:g}",
        given,
    )


def _saturation_warning(model: StandardProfileAtmosphere, pressure_hpa: float) -> Issue | None:
    """The warning for more water vapour than the profile's air can hold: its column takes
    the relative humidity above 100 % (over liquid water) at some level."""
    profile = profile_atmosphere(
        model.profile,
        surface_pressure_hpa=pressure_hpa,
        water_vapour_cm=model.water_vapour_cm,
        ozone_du=model.ozone_du,
    )
    humidity, height_m = wettest_level(profile)
    if humidity <= 1.0:
        return None
    column = profile.water_vapour_cm()
    # Humidity is not quite proportional to the column: scale once more from the first answer.
    nearer = column / humidity
    nearer_humidity, _ = wettest_level(
        profile_atmosphere(
            model.profile,
            surface_pressure_hpa=pressure_hpa,
            water_vapour_cm=nearer,
            ozone_du=model.ozone_du,
        )
    )
    largest = math.floor(100.0 * nearer / nearer_humidity) / 100.0
    return _warning(
        "atmosphere",
        "/model/water_vapour_cm" if model.water_vapour_cm is not None else "/model/profile",
        IssueCode.APPROXIMATED,
        f"{column:.3g} cm of water vapour is more than the air of profile {model.profile} can "
        f"hold: relative humidity {100.0 * humidity:.0f} % at {height_m / 1000.0:.1f} km above "
        f"the ground (over liquid water); the largest column that stays below 100 % is "
        f"{largest:.2f} cm",
        model.water_vapour_cm,
    )


def _optic(
    label: str, given: float | tuple[AerosolAlbedoAt | AerosolAsymmetryAt, ...]
) -> tuple[float, tuple[tuple[float, float], ...] | None, str]:
    """An aerosol optic of the document: its value at 550 nm, its spectrum (``None`` for one
    number) and the words for the run's account."""
    if not isinstance(given, tuple):
        return given, None, f"{label} {given:g} at every wavelength"
    points = tuple((p.wavelength_nm, p.value) for p in given)
    listed = ", ".join(f"{v:g} at {w:g} nm" for w, v in points)
    return (
        float(spectral_value(550.0, points)),
        points,
        f"{label} {listed}, linear in wavelength between them and held at the nearest outside",
    )


def _state(
    model: StandardProfileAtmosphere, surface_pressure_hpa: float, warnings: list[Issue]
) -> AtmosphereState:
    """The state of a document: its preset's aerosol optics, or its own numbers."""
    measured: tuple[tuple[float, float], ...] | None = None
    ssa_spectrum: tuple[tuple[float, float], ...] | None = None
    asymmetry_spectrum: tuple[tuple[float, float], ...] | None = None
    if not model.measured_optics:
        optics = AEROSOL_OPTICS[model.aerosol_type]
        aod = model.aod_550nm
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
        exponent, albedo, asymmetry = (
            optics.angstrom_exponent,
            optics.single_scattering_albedo,
            optics.asymmetry,
        )
    else:
        # the document's validator has made sure all of these are there
        assert model.single_scattering_albedo is not None  # noqa: S101
        assert model.asymmetry_parameter is not None  # noqa: S101
        albedo, ssa_spectrum, albedo_text = _optic(
            "single-scattering albedo", model.single_scattering_albedo
        )
        asymmetry, asymmetry_spectrum, asymmetry_text = _optic(
            "asymmetry", model.asymmetry_parameter
        )
        given = model.aod_measured
        if given is not None and len(given) >= 2:
            measured = tuple((m.wavelength_nm, m.aod) for m in given)
            exponent = angstrom_fit(measured)
            aod = model.effective_aod_550nm()
            if not (-0.5 <= exponent <= 3.0 and aod <= 5.0):
                raise _refuse(
                    "atmosphere",
                    "/model/aod_measured",
                    f"the measurements give an Angstrom exponent of {exponent:.3g} (valid: "
                    f"-0.5 to 3) and {aod:.3g} at 550 nm (valid: 0 to 5)",
                    aod,
                )
            source = (
                f"measured at {measured[0][0]:g} to {measured[-1][0]:g} nm, {aod:.3g} at 550 "
                f"nm; outside that range the fitted Angstrom exponent {exponent:.3g} is used"
            )
        else:
            assert model.angstrom_exponent is not None  # noqa: S101
            exponent = model.angstrom_exponent
            aod = model.effective_aod_550nm()
            if given is not None and aod > 5.0:
                raise _refuse(
                    "atmosphere",
                    "/model/aod_measured",
                    f"with angstrom_exponent {exponent:g} this is {aod:.3g} at 550 nm; "
                    "valid: 0 to 5",
                    given[0].aod,
                )
            source = f"{aod:.3g} at 550 nm with Angstrom exponent {exponent:.3g}"
        warnings.append(
            _warning(
                "atmosphere",
                "/model/single_scattering_albedo",
                IssueCode.APPROXIMATED,
                f"aerosol of the document: optical depth {source}; {albedo_text}; "
                f"{asymmetry_text}; Henyey-Greenstein phase function",
                albedo,
            )
        )
    return AtmosphereState(
        surface_pressure_hpa=surface_pressure_hpa,
        aod_550nm=aod,
        angstrom_exponent=exponent,
        aerosol_single_scattering_albedo=albedo,
        aerosol_asymmetry=asymmetry,
        aod_measured=measured,
        ssa_spectrum=ssa_spectrum,
        asymmetry_spectrum=asymmetry_spectrum,
    )


def resolve_atmosphere(
    atmosphere: AtmosphereSpec,
    *,
    acquisition: EffectiveAcquisition,
    solar_1au: SolarSpectrum,
    grid: SpectralGrid,
    method: Literal["multiple_scattering", "single_scattering"] = "multiple_scattering",
    gas_table: GasTable | str | os.PathLike[str] | None = None,
    use_gas_table: bool = True,
) -> AtmosphereSetup:
    """Resolve an atmosphere document for one acquisition.

    ``model.type: none`` uses the no-atmosphere backend; ``standard_profile`` uses the
    discrete-ordinates backend (multiple scattering, sensors at any height), or on request the
    analytic single-scattering preview (sensors above the atmosphere only). The former has gas
    absorption if a table is given here or named by ``ORSS_GAS_TABLE``; without one, and
    always in the preview, gases are left out and a warning says where that matters.

    Args:
        atmosphere: the validated atmosphere document.
        acquisition: the sun, site and view of the run; issues name the document and field
            in its ``sources``.
        solar_1au: solar irradiance at 1 AU, W m^-2 nm^-1.
        grid: the run's spectral grid, nm; validity is checked for it now, before rendering.
        method: which scattering solution.
        gas_table: a loaded gas table or the path of one; ``None`` reads ``ORSS_GAS_TABLE``.
        use_gas_table: ``False`` leaves the gases out whatever is configured, for estimates
            where their absorption is negligible.

    Returns:
        State, geometry, backend, grid and warnings.

    Raises:
        SpecValidationError: with either type, a grid beyond 2600 nm, where the thermal emission
            that is not simulated matters; with ``standard_profile``, a zenith angle above 70
            degrees or a grid below 250 nm; with ``single_scattering`` also a sensor below
            :data:`SPACE_ALTITUDE_M` or too thick an atmosphere (the message says what would be
            accepted); a gas table that cannot be read, or does not cover the grid or the
            atmosphere; with either type, the sun below the horizon, a time-given sun without a
            place, or a surface height outside -500 to 9000 m.
    """
    if beyond_simulated_range(grid.stop_nm):
        raise SpecValidationError([grid_beyond_range(grid.stop_nm)])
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
        geometry = _geometry(acquisition)
    else:
        single = method == "single_scattering"
        if single and acquisition.sensor_altitude_m < SPACE_ALTITUDE_M:
            document, path = _source(acquisition, "sensor_altitude_m")
            raise _refuse(
                document,
                path,
                f"the single-scattering atmosphere works only for sensors above the atmosphere "
                f"(at least {SPACE_ALTITUDE_M:g} m); use the multiple-scattering atmosphere",
                acquisition.sensor_altitude_m,
            )
        height = model.aerosol_scale_height_m
        table = None if single or not use_gas_table else _gas_table(gas_table)
        backend = (
            AnalyticBackend(solar_1au)
            if single
            else default_backend(
                solar_1au,
                2000.0 if height is None else height,
                gas_table=table,
                water_vapour_cm=model.water_vapour_cm,
                ozone_du=model.ozone_du,
                gas_profile=model.profile,
                workers=1 if table is None else _workers(),
            )
        )
        if table is None:
            warnings.extend(_no_gas_warnings(model, grid))
        else:
            warnings.extend(_gas_warnings(model, table))
        state = _state(model, _pressure(model, acquisition, warnings), warnings)
        geometry = _geometry(acquisition)
        angles = _check_angles_and_grid(geometry, acquisition, grid)
        if single:
            for name, spectrum in (
                ("single_scattering_albedo", state.ssa_spectrum),
                ("asymmetry_parameter", state.asymmetry_spectrum),
            ):
                if spectrum is not None:
                    raise _refuse(
                        "atmosphere",
                        f"/model/{name}",
                        "the single-scattering atmosphere takes one number for every "
                        "wavelength; give one, or use the multiple-scattering atmosphere",
                        "a list",
                    )
            _check_analytic_validity(state, angles, grid)
        elif table is not None:
            assert isinstance(backend, DiscreteOrdinatesBackend)  # noqa: S101
            try:
                covering(table, grid)
            except GasError as exc:
                raise _gas_refusal(f"the gas table cannot serve this run: {exc}") from None
            try:
                gas_optical_depth(backend, state, geometry, grid)
            except GasError as exc:
                if refusal := _water_limit(model, table, state.surface_pressure_hpa):
                    raise refusal from None
                # the message names the quantity of the air, its value and the table's range
                raise _refuse(
                    "atmosphere",
                    "/model/profile",
                    f"the gas table cannot serve profile {model.profile} at "
                    f"{state.surface_pressure_hpa:.0f} hPa: {exc}",
                    model.profile,
                ) from None
            if saturated := _saturation_warning(model, state.surface_pressure_hpa):
                warnings.append(saturated)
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
    problem = cache_problem()
    if problem:
        warnings.append(_warning("atmosphere", "/", IssueCode.NOT_HONOURED, problem, None))
    return AtmosphereSetup(
        state=state, geometry=geometry, backend=backend, grid=grid, warnings=tuple(warnings)
    )
