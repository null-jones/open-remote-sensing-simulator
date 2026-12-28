"""Multiple-scattering clear-sky backend on the PythonicDISORT discrete-ordinates solver.

Plane-parallel layers of molecules (Rayleigh) and aerosol (Angstrom law, Henyey-Greenstein),
with the same column optical properties as :mod:`orss.atmosphere.analytic`, solved scalar
(polarisation is ignored) over a black surface, **without gas absorption**. Rayleigh optical
depth is distributed by the pressure of the US Standard Atmosphere 1976, aerosol exponentially
with a scale height. ``docs/science/physics/atmosphere.md`` derives the quantities and states the
errors.

Solver conventions (verified against the single-scattering formula in the tests): ``mu > 0``
travels up; ``phi`` is the azimuth of propagation, the sunlight propagating at ``phi0 = 0``;
``I0`` is the beam irradiance on a plane normal to it; phase-function moments are the unweighted
``chi_l`` (``g^l`` for Henyey-Greenstein).

The solver is PythonicDISORT (MIT licence), D. J. X. Ho, "PythonicDISORT: A Python
reimplementation of the Discrete Ordinate Radiative Transfer package DISORT", Journal of Open
Source Software 9(103), 6442 (2024), doi:10.21105/joss.06442 (citation not checked online).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from importlib.metadata import version as package_version

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike, NDArray
from PythonicDISORT.pydisort import pydisort
from scipy.interpolate import CubicSpline, PchipInterpolator

from orss.atmosphere._common import real_scalar
from orss.atmosphere._ground_lit import (
    GROUND_SHAPE_OFFSETS,
    PROFILE_COSINES,
    bounce_table,
    fit_weights,
    ground_lit_skies,
    normalised_profile,
)
from orss.atmosphere._sky_fit import SkyFit, bin_sky, mirror_table, sample_points
from orss.atmosphere.analytic import (
    MAX_ZENITH_DEG,
    RAYLEIGH_SECOND_MOMENT,
    rayleigh_optical_depth,
    state_aerosol_optical_depth,
    state_asymmetry,
    state_single_scattering_albedo,
)
from orss.atmosphere.gas import PROFILE_COLUMNS
from orss.atmosphere.gas.table import GasTable
from orss.atmosphere.gas_tables import compute_views_with_gas, compute_with_gas
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    IsotropicSky,
    SkyBasis,
    SunViewGeometry,
)
from orss.atmosphere.points import (
    ANCHOR_DEPTHS,
    ANCHOR_WAVELENGTHS_NM,
    POINT_STREAMS,
    PROFILE_SPLIT_M,
    SKY_SHAPE_ANCHORS,
    SKY_SHAPES_WITHOUT_GASES,
    PointSolution,
    anchor_shapes,
    solve_points,
)
from orss.atmosphere.sky import TabulatedSky
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.atmosphere.views import (
    RELATIVE_AZIMUTHS_DEG,
    VIEW_ZENITHS_DEG,
    ViewNode,
    view_nodes,
)
from orss.core import SpectralGrid
from orss.errors import (
    InvalidAnalyticArgumentError,
    InvalidAtmosphereStateError,
    InvalidGeometryError,
    OutsideAnalyticValidityError,
)

__all__ = [
    "MAX_ASYMMETRY",
    "TOP_OF_ATMOSPHERE_M",
    "DiscreteOrdinatesBackend",
    "LayeredAtmosphere",
    "default_backend",
    "standard_pressure_hpa",
]

FloatArray = NDArray[np.float64]

#: Height of the top of the model atmosphere above the surface, m.
TOP_OF_ATMOSPHERE_M = 100_000.0
#: Largest magnitude of the aerosol asymmetry parameter accepted.
MAX_ASYMMETRY = 0.95
#: Above this ``|g|`` the streams do not resolve the forward peak:
#: :meth:`~DiscreteOrdinatesBackend.compute` says so in its ``approximation``, and views are
#: refused.
MAX_VIEW_ASYMMETRY = 0.85
# The solver refuses a single-scattering albedo of 1; 1e-6 below it changes fluxes by about
# 1e-6 times the optical depth.
_MAX_OMEGA = 1.0 - 1e-6
_BASE_LEVELS_M = (0.0, 2e3, 5e3, 9e3, 15e3, 25e3, TOP_OF_ATMOSPHERE_M)
_AEROSOL_QUANTILES = (0.75, 0.5, 0.25, 0.1, 0.02)
_LEVEL_MERGE_M = 1.0

_SKY_ERROR_TEXT = (
    "sky radiance from fixed skies of the solver's own (to 60 degrees from the zenith within "
    "about 15 percent outside the gases' absorption bands, 60 percent and more inside the water "
    "vapour bands with a low sun; shaded walls mostly within 8 percent of their light, 50 "
    "percent off in deep bands; level ground within 1 percent); light thrown back by the ground "
    "has its own shape, over a uniform ground"
)

# US Standard Atmosphere 1976: base geopotential height (m) and lapse rate (K/m) of each layer.
_USSA_LAYERS = (
    (0.0, -6.5e-3),
    (11e3, 0.0),
    (20e3, 1.0e-3),
    (32e3, 2.8e-3),
    (47e3, 0.0),
    (51e3, -2.8e-3),
    (71e3, -2.0e-3),
)
_USSA_GM_OVER_R = 9.80665 * 0.0289644 / 8.31432  # K/m


def standard_pressure_hpa(altitude_m: float) -> float:
    """Pressure of the US Standard Atmosphere 1976 at ``altitude_m``, hPa.

    Equations, per layer of base ``h_b``, temperature ``T_b``, lapse ``L``::

        p = p_b (T_b / (T_b + L (h - h_b)))^(g0 M / (R L))       (L != 0)
        p = p_b exp(-g0 M (h - h_b) / (R T_b))                   (L == 0)

    with ``p(0) = 1013.25`` hPa and ``T(0) = 288.15`` K. The argument is used as a geopotential
    height (they differ by 1.6 % at 100 km, 0.2 % at 11 km), and the top layer is extrapolated
    above 84.852 km, where the pressure is below 0.004 hPa.

    Args:
        altitude_m: height above sea level, m, finite and >= 0.

    Raises:
        InvalidAnalyticArgumentError: ``altitude_m`` negative or not finite.

    Reference: U.S. Standard Atmosphere, 1976 (NOAA/NASA/USAF); constants recalled, checked in
    the tests against the tabulated layer-base pressures.
    """
    altitude = real_scalar(
        "altitude_m",
        altitude_m,
        lo=0.0,
        hi=None,
        lo_inclusive=True,
        hi_inclusive=False,
        error=InvalidAnalyticArgumentError,
    )
    pressure, temperature = 1013.25, 288.15
    for index, (base, lapse) in enumerate(_USSA_LAYERS):
        upper = _USSA_LAYERS[index + 1][0] if index + 1 < len(_USSA_LAYERS) else math.inf
        step = min(altitude, upper) - base
        if lapse == 0.0:
            pressure *= math.exp(-_USSA_GM_OVER_R * step / temperature)
        else:
            top = temperature + lapse * step
            pressure *= (temperature / top) ** (_USSA_GM_OVER_R / lapse)
            temperature = top
        if altitude <= upper:
            break
    return pressure


def default_backend(
    solar_1au: SolarSpectrum,
    aerosol_scale_height_m: float = 2000.0,
    *,
    gas_table: GasTable | None = None,
    water_vapour_cm: float | None = None,
    ozone_du: float | None = None,
    gas_profile: str = "us_standard_1976",
    workers: int = 1,
) -> DiscreteOrdinatesBackend:
    """The atmosphere backend to use unless a preview is asked for: multiple scattering.

    ``aerosol_scale_height_m`` is the atmosphere document's field of the same name; the other
    arguments are the settings of :class:`DiscreteOrdinatesBackend`.
    :class:`~orss.atmosphere.analytic.AnalyticBackend` is the explicit preview: faster, single
    scattering, and tens of percent low.
    """
    return DiscreteOrdinatesBackend(
        solar_1au,
        aerosol_scale_height_m=aerosol_scale_height_m,
        gas_table=gas_table,
        water_vapour_cm=water_vapour_cm,
        ozone_du=ozone_du,
        gas_profile=gas_profile,
        workers=workers,
    )


@dataclass(frozen=True)
class LayeredAtmosphere:
    """The vertical distribution: fractions of each column that lie below a height.

    Rayleigh: ``(p(h0) - p(h0 + h)) / (p(h0) - p(h0 + top))`` of :func:`standard_pressure_hpa`,
    with ``h0`` the height at which the standard atmosphere has the surface pressure (0 at
    1013.25 hPa and above), so that a high site sees the profile above itself. Aerosol, from
    the surface: ``(1 - exp(-h / H)) / (1 - exp(-top / H))``.

    Attributes:
        aerosol_scale_height_m: ``H``, m.
        surface_pressure_hpa: hPa, > 0.
    """

    aerosol_scale_height_m: float
    surface_pressure_hpa: float = 1013.25

    @property
    def site_altitude_m(self) -> float:
        """``h0``, m above sea level of the standard atmosphere, >= 0."""
        if self.surface_pressure_hpa >= standard_pressure_hpa(0.0):
            return 0.0
        low, high = 0.0, TOP_OF_ATMOSPHERE_M
        for _ in range(60):
            middle = 0.5 * (low + high)
            if standard_pressure_hpa(middle) > self.surface_pressure_hpa:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    def rayleigh_fraction_below(self, altitude_m: float) -> float:
        """Fraction of the Rayleigh optical depth below ``altitude_m`` (above the surface)."""
        site = self.site_altitude_m
        ground = standard_pressure_hpa(site)
        here = standard_pressure_hpa(site + min(altitude_m, TOP_OF_ATMOSPHERE_M))
        return (ground - here) / (ground - standard_pressure_hpa(site + TOP_OF_ATMOSPHERE_M))

    def aerosol_fraction_below(self, altitude_m: float) -> float:
        """Fraction of the aerosol optical depth below ``altitude_m``."""
        height = self.aerosol_scale_height_m
        return math.expm1(-min(altitude_m, TOP_OF_ATMOSPHERE_M) / height) / math.expm1(
            -TOP_OF_ATMOSPHERE_M / height
        )

    def levels_m(self, sensor_altitude_m: float | None) -> list[float]:
        """Layer boundaries, m, from the top down to the surface, including the sensor's."""
        levels = set(_BASE_LEVELS_M)
        levels.update(
            min(-self.aerosol_scale_height_m * math.log(q), TOP_OF_ATMOSPHERE_M)
            for q in _AEROSOL_QUANTILES
        )
        kept: list[float] = []
        for level in sorted(levels):
            if not kept or level - kept[-1] > _LEVEL_MERGE_M:
                kept.append(level)
        if (
            sensor_altitude_m is not None
            and sensor_altitude_m < TOP_OF_ATMOSPHERE_M
            and all(abs(sensor_altitude_m - k) > _LEVEL_MERGE_M for k in kept)
        ):
            kept.append(sensor_altitude_m)
        return sorted(kept, reverse=True)


@dataclass(frozen=True, slots=True)
class _Node:
    """Solver results at one wavelength, per unit extraterrestrial irradiance."""

    path: float | FloatArray
    diffuse_irradiance: float
    upward_diffuse: float | FloatArray
    spherical_albedo: float
    sky_bins: FloatArray
    #: :func:`~orss.atmosphere._sky_fit.mirror_table` of this sky; empty without ``sky``
    sky_mirror: FloatArray
    #: :func:`~orss.atmosphere._ground_lit.normalised_profile` of the sky lit from below
    lit_profile: FloatArray


def _interpolate(nodes_nm: FloatArray, values: FloatArray, wavelength_nm: FloatArray) -> FloatArray:
    """Interpolate a non-negative quantity in ``ln(wavelength)``: a cubic spline of its
    logarithm, or a monotone (shape-preserving) interpolant where it reaches zero."""
    if nodes_nm.size == wavelength_nm.size:
        return values
    x, target = np.log(nodes_nm), np.log(wavelength_nm)
    result: FloatArray
    if (values > 1e-12).all():
        result = np.exp(CubicSpline(x, np.log(values))(target))
    else:
        result = np.maximum(PchipInterpolator(x, values)(target), 0.0)
    return result


@dataclass(frozen=True)
class DiscreteOrdinatesBackend:
    """Scalar multiple-scattering clear-sky tables (no gas absorption, polarisation ignored).

    Each wavelength node takes two solves: the sunlit atmosphere (path radiance at the sensor
    level, sky radiance and diffuse irradiance at the surface) and the atmosphere lit from
    below by a unit isotropic radiance (total upward transmittance into the view direction and
    spherical albedo), both over a black surface. Nodes are spaced geometrically in wavelength
    and the results interpolated; direct transmittances are computed at every wavelength.

    The sky basis is the isotropic shape and ``sky_shapes``
    :class:`~orss.atmosphere.sky.TabulatedSky`, the solver's own sky at the wavelengths and
    absorption depths of :data:`~orss.atmosphere.points.SKY_SHAPE_ANCHORS`. Every wavelength is
    fitted to them with non-negative coefficients whose diffuse horizontal irradiance is the
    solver's.

    Attributes:
        solar_1au: solar irradiance at 1 AU (see
            :class:`~orss.atmosphere.analytic.AnalyticBackend`).
        aerosol_scale_height_m: scale height of the aerosol, m, in [100, 20000].
        streams: number of discrete ordinates, even, in [8, 64].
        wavelength_nodes: number of wavelengths solved, in [4, 4000]; a grid with no more
            wavelengths is solved at every one.
        sky_shapes: number of tabulated sky shapes, in [1, 12]; fewer than the default loses
            accuracy. Without a gas table at most 8 are used.
        gas_table: absorption data; ``None`` leaves gas absorption out. With a table, the
            tables hold the means of products formed at its points
            (:mod:`orss.atmosphere.gas_tables`), ``two_way_resolved`` and ``line_products``.
        water_vapour_cm: precipitable water, cm, for the gases; ``None`` takes that of
            ``gas_profile``. Ignored without a table.
        ozone_du: ozone column, Dobson units, likewise.
        gas_profile: the atmosphere whose temperatures, pressures and gas heights the gases
            take, a name of :data:`~orss.atmosphere.gas.PROFILE_COLUMNS`. Ignored without a
            table.
        workers: processes used to solve gas points, in [1, 8]; it does not change the result.

    Raises:
        InvalidAnalyticArgumentError: a setting outside its range.
    """

    solar_1au: SolarSpectrum
    aerosol_scale_height_m: float = 2000.0
    streams: int = 32
    wavelength_nodes: int = 32
    sky_shapes: int = 10
    gas_table: GasTable | None = None
    water_vapour_cm: float | None = None
    ozone_du: float | None = None
    gas_profile: str = "us_standard_1976"
    workers: int = 1

    def __post_init__(self) -> None:
        height = real_scalar(
            "aerosol_scale_height_m",
            self.aerosol_scale_height_m,
            lo=100.0,
            hi=20000.0,
            lo_inclusive=True,
            hi_inclusive=True,
            error=InvalidAnalyticArgumentError,
        )
        object.__setattr__(self, "aerosol_scale_height_m", height)
        for name, lo, hi in (
            ("streams", 8, 64),
            ("wavelength_nodes", 4, 4000),
            ("sky_shapes", 1, 12),
            ("workers", 1, 8),
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or not lo <= value <= hi:
                raise InvalidAnalyticArgumentError(
                    f"{name} must be an integer in [{lo}, {hi}], got {value!r}"
                )
        if self.gas_table is not None and not isinstance(self.gas_table, GasTable):
            raise InvalidAnalyticArgumentError("gas_table must be a GasTable or None")
        for name in ("water_vapour_cm", "ozone_du"):
            value = getattr(self, name)
            if value is None:
                continue
            checked = real_scalar(
                name,
                value,
                lo=0.0,
                hi=1000.0,
                lo_inclusive=True,
                hi_inclusive=True,
                error=InvalidAnalyticArgumentError,
            )
            object.__setattr__(self, name, checked)
        if self.gas_profile not in PROFILE_COLUMNS:
            raise InvalidAnalyticArgumentError(
                f"gas_profile must be one of {', '.join(PROFILE_COLUMNS)}, got {self.gas_profile!r}"
            )
        if self.streams % 2:
            raise InvalidAnalyticArgumentError(f"streams must be even, got {self.streams}")

    @property
    def name(self) -> str:
        """``"discrete-ordinates"``."""
        return "discrete-ordinates"

    @property
    def version(self) -> str:
        """Algorithm version, the solver's version, every setting that changes the output, and
        the solar digest."""
        base = (
            f"8+PythonicDISORT{package_version('PythonicDISORT')}"
            f"+H{self.aerosol_scale_height_m!r}+s{self.streams}+n{self.wavelength_nodes}+k{self.sky_shapes}"
            f"+{self.solar_1au.digest()[:12]}"
        )
        if self.gas_table is None:
            return base
        profile = "" if self.gas_profile == "us_standard_1976" else f"+p{self.gas_profile}"
        return (
            f"{base}+gas{self.gas_table.content_sha256[:16]}"
            f"+w{self.water_vapour_cm!r}+o{self.ozone_du!r}{profile}+g2"
        )

    def _approximation(self, sensor_altitude_m: float | None, asymmetry: float) -> str:
        """The tables' account of what was left out, with the sizes measured for it."""
        parts = [
            "multiple scattering (discrete ordinates)",
            "polarisation ignored (blue path radiance typically 2 to 4.5 percent low)",
            "no gas absorption"
            if self.gas_table is None
            else "gas absorption from a representative-point table",
            _SKY_ERROR_TEXT,
        ]
        if sensor_altitude_m is not None:
            parts.append(
                f"sensor inside the atmosphere, assumed aerosol scale height "
                f"{self.aerosol_scale_height_m:g} m"
            )
        if abs(asymmetry) > MAX_VIEW_ASYMMETRY:
            parts.append(
                f"aerosol asymmetry above {MAX_VIEW_ASYMMETRY:g}: too few streams for so sharp "
                "a forward peak, path radiance may be off by about 3 percent at 0.90 and 8 "
                "percent at 0.95"
            )
        return "; ".join(parts)

    def _case(
        self, state: AtmosphereState, geometry: SunViewGeometry
    ) -> tuple[LayeredAtmosphere, float | None]:
        """The vertical profile and the sensor's height (``None`` above the atmosphere) for
        inputs checked to be ones this backend can compute."""
        if not isinstance(state, AtmosphereState):
            raise InvalidAtmosphereStateError("state must be an AtmosphereState")
        if not isinstance(geometry, SunViewGeometry):
            raise InvalidGeometryError("geometry must be a SunViewGeometry")
        for label, zenith in (
            ("solar_zenith_deg", geometry.solar_zenith_deg),
            ("view_zenith_deg", geometry.view_zenith_deg),
        ):
            if zenith > MAX_ZENITH_DEG:
                raise OutsideAnalyticValidityError(
                    f"{label} must be at most {MAX_ZENITH_DEG:g} degrees (plane-parallel "
                    f"atmosphere), got {zenith!r}"
                )
        if state.largest_asymmetry > MAX_ASYMMETRY:
            raise OutsideAnalyticValidityError(
                f"aerosol_asymmetry must be in [-{MAX_ASYMMETRY}, {MAX_ASYMMETRY}] for the "
                f"discrete-ordinates backend, got {state.largest_asymmetry!r}"
            )
        profile = LayeredAtmosphere(self.aerosol_scale_height_m, state.surface_pressure_hpa)
        altitude = geometry.sensor_altitude_m
        if altitude is not None and altitude >= TOP_OF_ATMOSPHERE_M:
            altitude = None
        return profile, altitude

    def layer_boundaries_m(self, state: AtmosphereState, geometry: SunViewGeometry) -> FloatArray:
        """Boundaries of the solver's layers for this case, m above the surface, top first.

        These are the layers of the ``absorption`` argument of :meth:`solve_points`; pass them to
        :func:`orss.atmosphere.gas.layer_optical_depth`. A sensor inside the atmosphere is one
        of them.

        Raises:
            OutsideAnalyticValidityError, InvalidAtmosphereStateError, InvalidGeometryError:
                as :meth:`compute`.
        """
        profile, altitude = self._case(state, geometry)
        return np.array(profile.levels_m(altitude), dtype=np.float64)

    def solve_points(
        self,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        wavelength_nm: ArrayLike,
        absorption: ArrayLike,
        *,
        workers: int = 1,
    ) -> PointSolution:
        """Solve monochromatic points of an absorbing gas.

        Each point is solved with 8 streams and corrected by the ratio to ``streams`` streams
        interpolated from a few anchors (:mod:`orss.atmosphere.points`). Against ``streams``
        at every point the path radiance differs by well under 1 %. Scattering is that of
        :meth:`compute`; no transmittance is ever averaged here: average the results over a
        gas table's cells (:func:`orss.atmosphere.gas.cell_mean`) after forming products.

        Args:
            state: the atmosphere.
            geometry: sun, view and sensor.
            wavelength_nm: ``(n,)``, nm, in [250, 2600], any order.
            absorption: ``(n, n_layers)``, gas absorption optical depth (vertical,
                dimensionless, >= 0) of each layer between :meth:`layer_boundaries_m`, top
                first. The transpose of ``GasOpticalDepth.optical_depth``.
            workers: number of worker processes, 1 to 8; 1 solves in this process. With more,
                a script must guard its entry point with ``if __name__ == "__main__"``.

        Returns:
            Results per unit extraterrestrial irradiance, in the order of the input.

        Raises:
            InvalidAnalyticArgumentError: a bad array or ``workers``.
            OutsideAnalyticValidityError: as :meth:`compute`, or a wavelength outside the range.
        """
        return self._solve_points(state, geometry, wavelength_nm, absorption, workers, None)

    def _solve_points(
        self,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        wavelength_nm: ArrayLike,
        absorption: ArrayLike,
        workers: int,
        nodes: tuple[ViewNode, ...] | None,
    ) -> PointSolution:
        """:meth:`solve_points`, or with ``nodes`` the same for those views of the lattice at
        once: ``path_radiance`` and the upward transmittances are then ``(n_nodes, n)``."""
        profile, altitude = self._case(state, geometry)
        try:
            wavelength = np.asarray(wavelength_nm, dtype=np.float64)
            gas = np.asarray(absorption, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InvalidAnalyticArgumentError(
                f"wavelength_nm and absorption must be arrays of numbers: {exc}"
            ) from exc
        layers = len(profile.levels_m(altitude)) - 1
        if wavelength.ndim != 1 or wavelength.size == 0 or not np.isfinite(wavelength).all():
            raise InvalidAnalyticArgumentError("wavelength_nm must be a non-empty finite 1-D array")
        if (
            gas.shape != (wavelength.size, layers)
            or not np.isfinite(gas).all()
            or (gas < 0.0).any()
        ):
            raise InvalidAnalyticArgumentError(
                f"absorption must be ({wavelength.size}, {layers}) finite values >= 0 (points by "
                f"layers of layer_boundaries_m), got shape {gas.shape}"
            )
        if wavelength.min() < 250.0 or wavelength.max() > 2600.0:
            raise OutsideAnalyticValidityError("wavelength_nm must be in [250, 2600]")
        if not isinstance(workers, int) or not 1 <= workers <= 8:
            raise InvalidAnalyticArgumentError(f"workers must be in [1, 8], got {workers!r}")

        fine = _Solver(self, state, geometry, profile, altitude, nodes)
        coarse = _Solver(
            replace(self, streams=min(POINT_STREAMS, self.streams)),
            state,
            geometry,
            profile,
            altitude,
            nodes,
        )
        tau_r = rayleigh_optical_depth(wavelength, state.surface_pressure_hpa)
        tau_a = state_aerosol_optical_depth(wavelength, state)
        down = np.exp(-(tau_r + tau_a + gas.sum(axis=1)) / geometry.cos_solar_zenith)
        below = tau_r * fine.below_r + tau_a * fine.below_a + gas @ fine.below_share
        up = (
            np.exp(-below / geometry.cos_view_zenith)
            if nodes is None
            else np.stack([np.exp(-below / _cos_deg(node.view_zenith_deg)) for node in nodes])
        )
        return solve_points(
            fine,
            coarse,
            wavelength,
            gas,
            anchor_shapes(profile.levels_m(altitude)),
            np.asarray(profile.levels_m(altitude)[1:]) < PROFILE_SPLIT_M,
            self.sky_shapes,
            geometry.solar_azimuth_deg,
            down,
            up,
            workers,
        )

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        """Tables for ``state`` and ``geometry`` on ``grid``.

        A ``sensor_altitude_m`` of ``None`` or at least :data:`TOP_OF_ATMOSPHERE_M` is a sensor
        above the atmosphere. Below, path radiance and both upward transmittances are those
        between the surface and that height.

        Raises:
            InvalidSolarSpectrumError: the solar spectrum does not cover the bins of ``grid``.
            OutsideAnalyticValidityError: a zenith angle above 70 degrees (plane-parallel),
                ``|g|`` above :data:`MAX_ASYMMETRY`, or a wavelength outside 250-2600 nm.
        """
        profile, altitude = self._case(state, geometry)
        if self.gas_table is not None:
            return compute_with_gas(
                self, state, geometry, grid, self._approximation(altitude, state.largest_asymmetry)
            )
        return self._clear_tables(state, geometry, grid, profile, altitude, None)[0]

    def compute_views(
        self,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
        nodes: Iterable[ViewNode],
    ) -> dict[ViewNode, AtmosphereTables]:
        """Tables at nodes of the view lattice (:mod:`orss.atmosphere.views`), from one set of
        solves (ADR-0005).

        The tables of a node are those :meth:`compute` would give for ``node.geometry(geometry)``
        (to rounding: under 1e-10, relative): the solves do not depend on the view, and their
        result is evaluated at the whole lattice whichever nodes are asked for, so a node's
        tables do not depend on the others. Nodes above 70 degrees exist for interpolation
        only (:meth:`compute` refuses them).

        Args:
            state: the atmosphere.
            geometry: sun, Earth-Sun distance and sensor height; its view angles are ignored.
            grid: wavelengths, nm, as for :meth:`compute`.
            nodes: the lattice nodes wanted, at least one.

        Returns:
            Tables of each node, in lattice order, with the node's geometry.

        Raises:
            InvalidGeometryError: no node, or a bad one.
            InvalidSolarSpectrumError, OutsideAnalyticValidityError: as :meth:`compute`; also
                ``|g|`` above :data:`MAX_VIEW_ASYMMETRY`.
        """
        wanted = view_nodes(nodes)
        if not isinstance(geometry, SunViewGeometry):
            raise InvalidGeometryError("geometry must be a SunViewGeometry")
        base = replace(geometry, view_zenith_deg=0.0, view_azimuth_deg=0.0)
        profile, altitude = self._case(state, base)
        if state.largest_asymmetry > MAX_VIEW_ASYMMETRY:
            raise OutsideAnalyticValidityError(
                f"aerosol_asymmetry must be in [-{MAX_VIEW_ASYMMETRY}, {MAX_VIEW_ASYMMETRY}] for "
                f"compute_views, got {state.largest_asymmetry!r}: the streams do not resolve so "
                "sharp a forward peak and interpolation between views is off by up to 20 percent"
            )
        if self.gas_table is not None:
            note = self._approximation(altitude, state.largest_asymmetry)
            tables = compute_views_with_gas(self, state, base, grid, note, wanted)
        else:
            tables = self._clear_tables(state, base, grid, profile, altitude, wanted)
        return dict(zip(wanted, tables, strict=True))

    def _clear_tables(
        self,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        grid: SpectralGrid,
        profile: LayeredAtmosphere,
        altitude: float | None,
        nodes: tuple[ViewNode, ...] | None,
    ) -> list[AtmosphereTables]:
        """The tables without gases: of ``geometry``'s view, or of each node."""
        wavelength = grid.wavelength_nm
        toa = self.solar_1au.on_grid(grid).values / geometry.earth_sun_distance_au**2

        tau_r = rayleigh_optical_depth(wavelength, state.surface_pressure_hpa)
        tau_a = state_aerosol_optical_depth(wavelength, state)
        tau = tau_r + tau_a
        if altitude is None:
            tau_below = tau
        else:
            tau_below = tau_r * profile.rayleigh_fraction_below(altitude) + (
                tau_a * profile.aerosol_fraction_below(altitude)
            )
        mu0 = geometry.cos_solar_zenith
        direct = toa * np.exp(-tau / mu0)

        if wavelength.size <= self.wavelength_nodes:
            nodes_nm = np.asarray(wavelength, dtype=np.float64)
        else:
            nodes_nm = np.geomspace(wavelength[0], wavelength[-1], self.wavelength_nodes)
            nodes_nm[0], nodes_nm[-1] = wavelength[0], wavelength[-1]
        solver = _Solver(self, state, geometry, profile, altitude, nodes)
        solved = [solver.solve(float(node)) for node in nodes_nm]

        def spectral(values: list[float]) -> FloatArray:
            return _interpolate(nodes_nm, np.array(values), wavelength)

        e_diff = spectral([n.diffuse_irradiance for n in solved])
        # The shapes are solved for themselves, so that the grid has no say in them.
        levels = profile.levels_m(altitude)
        gases = anchor_shapes(levels)
        shaped = [
            solver.solve(
                ANCHOR_WAVELENGTHS_NM[p], None if q == 0 else ANCHOR_DEPTHS[q] * gases[r], sky=True
            )
            for p, q, r in SKY_SHAPE_ANCHORS[: min(self.sky_shapes, SKY_SHAPES_WITHOUT_GASES)]
        ]
        every = [*solved, *shaped]
        fit = SkyFit(
            np.stack([n.sky_bins for n in every]),
            np.array([n.diffuse_irradiance for n in every]),
            range(len(solved), len(every)),
            np.stack([n.sky_mirror for n in every]),
        )
        targets = fit.targets[: len(solved)]
        if nodes_nm.size != wavelength.size:
            targets = CubicSpline(np.log(nodes_nm), targets, axis=0)(np.log(wavelength))
        coeff = fit.coefficients(targets, e_diff)
        coeff = np.vstack([coeff, np.zeros((len(GROUND_SHAPE_OFFSETS), wavelength.size))])
        lit = np.stack([n.lit_profile for n in solved])
        if nodes_nm.size != wavelength.size:
            lit = CubicSpline(np.log(nodes_nm), lit, axis=0)(np.log(wavelength))
        bounce = bounce_table(fit_weights(lit), len(fit.shapes))
        azimuth = geometry.solar_azimuth_deg
        bases: tuple[SkyBasis, ...] = (
            IsotropicSky(),
            *(
                TabulatedSky(azimuth, shape.tolist(), mirror)
                for shape, mirror in zip(fit.shapes, fit.mirror_shapes, strict=True)
            ),
            *ground_lit_skies(azimuth),
        )

        if nodes is None:
            views = [(geometry, geometry.cos_view_zenith)]
        else:
            views = [(n.geometry(geometry), _cos_deg(n.view_zenith_deg)) for n in nodes]
        # (wavelength,) for one view, (wavelength, node) for several
        path = np.array([n.path for n in solved]).reshape(len(solved), -1)
        upward = np.array([n.upward_diffuse for n in solved]).reshape(len(solved), -1)
        coeff_w = coeff * toa
        albedo = np.clip(spectral([n.spherical_albedo for n in solved]), 0.0, 1.0)

        out = []
        for i, (view, mu) in enumerate(views):
            t_up = np.exp(-tau_below / mu)
            # The diffuse part alone is interpolated: the direct part is exact everywhere.
            t_diffuse = np.minimum(spectral(upward[:, i].tolist()), 1.0 - t_up)
            out.append(
                AtmosphereTables.from_simple_products(
                    grid=grid,
                    solar_irradiance_toa_w_m2_nm=toa,
                    direct_irradiance_normal_w_m2_nm=direct,
                    sky_bases=bases,
                    sky_radiance_coeff_w_m2_sr_nm=coeff_w,
                    transmittance_up=t_up,
                    transmittance_up_diffuse=t_diffuse,
                    path_radiance_w_m2_sr_nm=toa * spectral(path[:, i].tolist()),
                    spherical_albedo=albedo,
                    state=state,
                    geometry=view,
                    backend_name=self.name,
                    backend_version=self.version,
                    solar_label=self.solar_1au.label,
                    solar_is_synthetic=self.solar_1au.is_synthetic,
                    approximation=self._approximation(altitude, state.largest_asymmetry),
                    sky_bounce_weights=bounce,
                )
            )
        return out


class _Solver:
    """Everything that does not depend on wavelength, and the two solves at one wavelength."""

    def __init__(
        self,
        backend: DiscreteOrdinatesBackend,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        profile: LayeredAtmosphere,
        altitude_m: float | None,
        lattice: tuple[ViewNode, ...] | None = None,
    ) -> None:
        self.state = state
        self.streams = backend.streams
        self.altitude_m = altitude_m
        levels = profile.levels_m(altitude_m)
        below_r = np.array([profile.rayleigh_fraction_below(h) for h in levels])
        below_a = np.array([profile.aerosol_fraction_below(h) for h in levels])
        self.share_r = -np.diff(below_r)
        self.share_a = -np.diff(below_a)
        self.below_r = 1.0 if altitude_m is None else profile.rayleigh_fraction_below(altitude_m)
        self.below_a = 1.0 if altitude_m is None else profile.aerosol_fraction_below(altitude_m)
        # Share of each layer below the sensor, linear within a layer (for the gas seam).
        top, base = np.array(levels[:-1]), np.array(levels[1:])
        height = math.inf if altitude_m is None else altitude_m
        self.below_share = np.clip((height - base) / (top - base), 0.0, 1.0)

        self.mu0 = geometry.cos_solar_zenith
        nodes = 0.5 * (leggauss(self.streams // 2)[0] + 1.0)
        if np.min(np.abs(nodes - self.mu0)) < 1e-6:  # the solver is singular at a coincidence
            self.mu0 += 2e-6
        self.mu = geometry.cos_view_zenith
        # Azimuth of propagation of the view ray relative to that of the sunlight.
        self.view_phi = math.radians(
            geometry.view_azimuth_deg - geometry.solar_azimuth_deg - 180.0
        ) % (2.0 * math.pi)
        # With nodes, the whole lattice is evaluated and these picked from it.
        self.picked: NDArray[np.int64] | None = None
        if lattice is not None:
            across = len(RELATIVE_AZIMUTHS_DEG)
            self.picked = np.array(
                [n.zenith_index * across + n.azimuth_index for n in lattice], dtype=np.int64
            )

        if state.asymmetry_spectrum is None:
            self.moments_of = self._phase_moments(state.aerosol_asymmetry)

    def _phase_moments(self, g: float) -> tuple[FloatArray, FloatArray]:
        """Legendre moments of the aerosol's and the molecules' phase functions, as many as
        the aerosol's need (more, the sharper its forward peak)."""
        count = self.streams + 1
        if g != 0.0:
            count = max(count, math.ceil(math.log(1e-7) / math.log(abs(g))) + 1)
        molecules = np.zeros(count)
        molecules[0], molecules[2] = 1.0, RAYLEIGH_SECOND_MOMENT
        return g ** np.arange(count, dtype=np.float64), molecules

    def layers(
        self, wavelength_nm: float, absorption: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, float, FloatArray]:
        """The solver's inputs at one wavelength, from the top down: cumulative optical depth,
        single-scattering albedo, phase-function moments and delta-M fraction of each layer;
        then the column Rayleigh and aerosol optical depths and the layers' gas absorption."""
        state = self.state
        at = np.array([wavelength_nm])
        tau_r = float(rayleigh_optical_depth(at, state.surface_pressure_hpa)[0])
        tau_a = float(state_aerosol_optical_depth(at, state)[0])
        gas = np.zeros_like(self.share_r) if absorption is None else absorption
        layer_r = tau_r * self.share_r
        layer_a = tau_a * self.share_a
        extinction = layer_r + layer_a + gas
        albedo = (
            state.aerosol_single_scattering_albedo
            if state.ssa_spectrum is None
            else float(state_single_scattering_albedo(at, state)[0])
        )
        chi_a, chi_r = (
            self.moments_of
            if state.asymmetry_spectrum is None
            else self._phase_moments(float(state_asymmetry(at, state)[0]))
        )
        scatter_a = albedo * layer_a
        scatter = layer_r + scatter_a
        boundaries = np.cumsum(extinction)
        omega = np.minimum(scatter / extinction, _MAX_OMEGA)
        moments = (np.outer(layer_r, chi_r) + np.outer(scatter_a, chi_a)) / scatter[:, np.newaxis]
        moments[:, 0] = 1.0
        forward = np.maximum(moments[:, self.streams], 0.0)

        return boundaries, omega, moments, forward, tau_r, tau_a, gas

    def solve(
        self, wavelength_nm: float, absorption: FloatArray | None = None, *, sky: bool = True
    ) -> _Node:
        """Both solves at one wavelength, or at one monochromatic point of an absorbing gas.

        ``absorption`` is the gas absorption optical depth of each layer, from the top down
        (the layers of ``LayeredAtmosphere.levels_m(sensor altitude)``), or ``None``. With
        ``sky=False`` the sky radiance, the costly part, is left out (``sky_bins`` is empty).
        """
        boundaries, omega, moments, forward, tau_r, tau_a, gas = self.layers(
            wavelength_nm, absorption
        )
        bottom = float(boundaries[-1])
        below = tau_r * self.below_r + tau_a * self.below_a + float(gas @ self.below_share)
        sensor_tau = 0.0 if self.altitude_m is None else min(max(bottom - below, 0.0), bottom)

        sun = pydisort(
            boundaries,
            omega,
            moments,
            self.mu0,
            1.0,
            0.0,
            self.streams,
            f_arr=forward,
            NT_cor=True,
            interpolate_mu=True,
        )
        lit = pydisort(
            boundaries,
            omega,
            moments,
            self.mu0,
            0.0,
            0.0,
            self.streams,
            b_pos=1.0,
            f_arr=forward,
            NFourier=1,
            interpolate_mu=True,
        )
        # A sensor on the surface looks at the surface through nothing.
        on_ground = self.altitude_m is not None and self.altitude_m <= 0.0
        path: float | FloatArray = 0.0
        upward_diffuse: float | FloatArray = 0.0
        if self.picked is not None:
            path, upward_diffuse = self._lattice(sun[4], lit[4], sensor_tau, below, on_ground)
        elif not on_ground:
            path = max(_value(sun[4](self.mu, sensor_tau, self.view_phi)), 0.0)
            # All the light seen from the unit source, less what arrives unscattered.
            total = min(_value(lit[4](self.mu, sensor_tau, 0.0)), 1.0)
            upward_diffuse = max(total - math.exp(-below / self.mu), 0.0)
        diffuse = max(float(np.ravel(sun[2](bottom)[0])[0]), 0.0)
        albedo = min(max(float(np.ravel(lit[2](bottom)[0])[0]) / math.pi, 0.0), 1.0)

        lit_profile = normalised_profile(
            np.ravel(np.asarray(lit[4](-PROFILE_COSINES, bottom, 0.0), dtype=np.float64)),
            float(np.ravel(lit[2](bottom)[0])[0]),
        )
        sky_bins, sky_mirror = np.empty(0), np.empty(0)
        if sky:
            mu, from_sun, _, _ = sample_points()
            radiance = np.asarray(sun[4](-mu, bottom, from_sun), dtype=np.float64)
            samples = np.maximum(radiance.reshape(mu.size, from_sun.size), 0.0)
            sky_bins = bin_sky(samples)
            # straight up, where every azimuth is the same direction
            zenith = max(_value(sun[4](-1.0, bottom, 0.0)), 0.0)
            sky_mirror = mirror_table(samples, zenith)
        return _Node(path, diffuse, upward_diffuse, albedo, sky_bins, sky_mirror, lit_profile)

    def _lattice(
        self,
        sun: Callable[..., object],
        lit: Callable[..., object],
        sensor_tau: float,
        below: float,
        on_ground: bool,
    ) -> tuple[FloatArray, FloatArray]:
        """Path radiance and diffuse upward transmittance at the picked nodes, as
        :meth:`solve` forms them for one view, from the whole lattice evaluated at once."""
        picked = self.picked
        assert picked is not None  # noqa: S101
        if on_ground:
            return np.zeros(picked.size), np.zeros(picked.size)
        mu = [_cos_deg(zenith) for zenith in VIEW_ZENITHS_DEG]
        phi = [math.radians(d - 180.0) % (2.0 * math.pi) for d in RELATIVE_AZIMUTHS_DEG]
        shape = (len(mu), len(phi))
        radiance = np.asarray(sun(np.array(mu), sensor_tau, np.array(phi)), dtype=np.float64)
        path = np.maximum(radiance.reshape(shape), 0.0).ravel()
        total = np.asarray(lit(np.array(mu), sensor_tau, 0.0), dtype=np.float64).reshape(len(mu))
        unscattered = np.array([math.exp(-below / m) for m in mu])
        diffuse = np.maximum(np.minimum(total, 1.0) - unscattered, 0.0)
        return path[picked], np.repeat(diffuse, len(phi))[picked]


def _cos_deg(zenith_deg: float) -> float:
    """As :attr:`SunViewGeometry.cos_view_zenith`."""
    return math.cos(math.radians(zenith_deg))


def _value(array: object) -> float:
    return float(np.ravel(np.asarray(array, dtype=np.float64))[0])
