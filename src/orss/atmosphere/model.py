"""The atmosphere data model: state, geometry, sky bases, tables and the backend protocol.

These types are the contract between every atmosphere code (analytic, libRadtran, ...) and
the renderer. Per ADR-0001 (as amended) the renderer produces per-pixel scene transfer
``K_dir`` (response to a unit-irradiance sun) and ``K_sky,j`` (response to unit-radiance sky
basis function ``j``). With ``L_surf = E_dir K_dir + sum_j E_sky,j K_sky,j`` the surface-leaving
radiance, the at-sensor radiance is assembled afterwards as::

    L_sensor = L_path + T_dir * L_surf' + t_d * <L_surf'>_env

with ``L_surf'`` the surface radiance under the sky increment from surface-atmosphere coupling
(spherical albedo ``s``) and ``<.>_env`` an environment average; see the ADR for the exact
form and for the unit conventions (``K_dir`` per unit irradiance on a plane normal to the beam,
``K_sky,j`` per unit *radiance*, sky coefficients are radiances).

:class:`AtmosphereTables` holds the atmosphere's side of that assembly on one
:class:`~orss.core.SpectralGrid`. Everything here is immutable, validated at construction,
survives pickling and copying without losing either property, and carries its unit in every
numeric name.
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere._common import (
    pack_floats,
    real_scalar,
    refuse_state_restore,
    require_exact_type,
    require_text,
    update_array,
    update_text,
)
from orss.atmosphere.aerosol import angstrom_fit, measured_optical_depth, spectral_value
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.atmosphere.sun import SolarPosition, direction_vector
from orss.core import SpectralGrid
from orss.errors import (
    AtmosphereError,
    InvalidAtmosphereStateError,
    InvalidGeometryError,
    InvalidSkyBasisSpecError,
    InvalidSolarSpectrumError,
    SkyBasisRegistryError,
    SpectralError,
    TableConsistencyError,
    TableShapeError,
    TableValueError,
    UnsupportedArrayTypeError,
    UnsupportedSkyBasisError,
)

__all__ = [
    "TABLE_ARRAY_FIELDS",
    "AtmosphereState",
    "AtmosphereTables",
    "Backend",
    "IsotropicSky",
    "LineProducts",
    "NoAtmosphereBackend",
    "SkyBasis",
    "SunViewGeometry",
    "register_sky_basis",
    "sky_basis_from_spec",
]

FloatArray = NDArray[np.float64]

# Slack for the "never exceeds" consistency rules, relative to the larger value: a backend
# that forms T * E in floating point may land a few ulp above E when T is 1.
_CONSISTENCY_RTOL = 1e-12
_TABLES_HASH_TAG = "orss.atmosphere.tables.v2"
_METADATA_VERSION = 1
# Version of the no-atmosphere algorithm; part of NoAtmosphereBackend.version.
_NO_ATMOSPHERE_ALGORITHM_VERSION = "2"

#: Names of the nine array fields of :class:`AtmosphereTables`, in hash and serialisation order.
TABLE_ARRAY_FIELDS = (
    "solar_irradiance_toa_w_m2_nm",
    "direct_irradiance_normal_w_m2_nm",
    "sky_radiance_coeff_w_m2_sr_nm",
    "transmittance_up",
    "transmittance_up_diffuse",
    "path_radiance_w_m2_sr_nm",
    "spherical_albedo",
    "two_way_direct_w_m2_nm",
    "two_way_sky_w_m2_sr_nm",
)


#: Names of the arrays of :class:`LineProducts`, in hash and serialisation order.
LINE_ARRAY_FIELDS = (
    "adjacent_direct_w_m2_nm",
    "adjacent_sky_w_m2_sr_nm",
    "coupling_direct",
    "coupling_diffuse",
)


@dataclass(frozen=True, kw_only=True, eq=False)
class LineProducts:
    """The products with gas line structure that assembly needs besides the two-way fields.

    Each is formed at the backend's own spectral resolution before averaging to the grid,
    because the mean of a product is not the product of the means (ADR-0001, Amendment 1).
    ``E_k`` is ``E_dir`` for ``k = 0`` and the sky coefficient ``E_sky,k-1`` above it, ``s``
    the spherical albedo and ``r0`` the reference reflectance.

    Attributes:
        gas_absorption: what absorption data were used, for provenance (table hash included).
        reference_reflectance: ``r0`` in [0, 1].
        adjacent_direct_w_m2_nm: mean of ``t_d E_dir``, ``(n,)``.
        adjacent_sky_w_m2_sr_nm: mean of ``t_d E_sky,j``, ``(n_bases, n)``.
        coupling_direct: mean of ``T_dir E_k (s / (1 - s r0))**m``, ``m = 1..order``, shape
            ``(order, 1 + n_bases, n)``.
        coupling_diffuse: the same with ``t_d``.

    Raises:
        TableShapeError, TableValueError, UnsupportedArrayTypeError: a bad value.
    """

    gas_absorption: str
    reference_reflectance: float
    adjacent_direct_w_m2_nm: FloatArray
    adjacent_sky_w_m2_sr_nm: FloatArray
    coupling_direct: FloatArray
    coupling_diffuse: FloatArray

    def __post_init__(self) -> None:
        require_text("gas_absorption", self.gas_absorption, error=TableValueError)
        r0 = real_scalar(
            "reference_reflectance",
            self.reference_reflectance,
            lo=0.0,
            hi=1.0,
            lo_inclusive=True,
            hi_inclusive=True,
            error=TableValueError,
        )
        object.__setattr__(self, "reference_reflectance", r0)
        adjacent = _to_float_array("adjacent_sky_w_m2_sr_nm", self.adjacent_sky_w_m2_sr_nm)
        coupling = _to_float_array("coupling_direct", self.coupling_direct)
        if adjacent.ndim != 2 or coupling.ndim != 3 or coupling.shape[0] < 1:
            raise TableShapeError(
                "adjacent_sky_w_m2_sr_nm must be (bases, n) and coupling_direct "
                "(order, 1 + bases, n)"
            )
        bases, n = adjacent.shape
        shapes = (
            (n,),
            (bases, n),
            (coupling.shape[0], 1 + bases, n),
            (coupling.shape[0], 1 + bases, n),
        )
        for name, shape in zip(LINE_ARRAY_FIELDS, shapes, strict=True):
            array = _frozen(name, getattr(self, name), shape)
            _require_non_negative(name, array)
            object.__setattr__(self, name, array)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LineProducts):
            return NotImplemented
        return (
            self.gas_absorption == other.gas_absorption
            and self.reference_reflectance == other.reference_reflectance
            and all(np.array_equal(getattr(self, n), getattr(other, n)) for n in LINE_ARRAY_FIELDS)
        )

    __hash__ = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------- state


def _rebuild_state(kwargs: dict[str, Any]) -> AtmosphereState:
    try:
        return AtmosphereState(**kwargs)
    except TypeError as exc:
        raise InvalidAtmosphereStateError(f"cannot rebuild an AtmosphereState: {exc}") from exc


@dataclass(frozen=True, slots=True, kw_only=True)
class AtmosphereState:
    """The atmospheric state that the clear-sky tables depend on (besides geometry).

    There are deliberately no defaults: pressure and optical depth are site and day
    specific, and the aerosol shape parameters (Angstrom exponent, single-scattering albedo,
    asymmetry) have no single conventional value that is not a modelling choice; the caller
    should state them. The constructor is keyword-only, so that a transposed argument cannot
    pass silently.

    Attributes:
        surface_pressure_hpa: surface pressure, hPa, in [300, 1100] (the range from the
            highest inhabited plateaus to deep low-pressure sea level).
        aod_550nm: aerosol optical depth at 550 nm, dimensionless, in [0, 5].
        angstrom_exponent: Angstrom exponent ``alpha`` of ``tau(lambda) = tau_550 *
            (lambda / 550 nm)^-alpha``, dimensionless, in [-0.5, 3].
        aerosol_single_scattering_albedo: aerosol single-scattering albedo, in [0, 1].
        aerosol_asymmetry: Henyey-Greenstein asymmetry parameter ``g``, strictly in (-1, 1).
        aod_measured: ``None``, or the aerosol optical depth measured at two or more
            wavelengths, ``((wavelength_nm, optical_depth), ...)`` with wavelengths strictly
            increasing in [250, 2600] and depths in (0, 5]. The optical depth at every
            wavelength then comes from these (:mod:`orss.atmosphere.aerosol`), and
            ``aod_550nm`` and ``angstrom_exponent`` must be its value at 550 nm and its fitted
            exponent.
        ssa_spectrum, asymmetry_spectrum: ``None``, or the single-scattering albedo or the
            asymmetry parameter at two or more wavelengths, taken as
            :func:`orss.atmosphere.aerosol.spectral_value` says; the scalar field must be the
            value at 550 nm.

    Every value must be a finite real scalar (Python or NumPy ``int`` or ``float``); bools,
    strings, complex numbers, ``None``, arrays, integers too large for a float and NaN or
    infinities are refused. ``-0.0`` is stored as ``0.0``.

    The object survives ``pickle`` through its constructor (a tampered pickle fails
    validation on load) and ``copy.copy`` / ``copy.deepcopy`` return the object itself.

    Raises:
        InvalidAtmosphereStateError: a value is not a finite real number in its range.
    """

    surface_pressure_hpa: float
    aod_550nm: float
    angstrom_exponent: float
    aerosol_single_scattering_albedo: float
    aerosol_asymmetry: float
    aod_measured: tuple[tuple[float, float], ...] | None = None
    ssa_spectrum: tuple[tuple[float, float], ...] | None = None
    asymmetry_spectrum: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        for name, lo, hi, lo_inc, hi_inc in (
            ("surface_pressure_hpa", 300.0, 1100.0, True, True),
            ("aod_550nm", 0.0, 5.0, True, True),
            ("angstrom_exponent", -0.5, 3.0, True, True),
            ("aerosol_single_scattering_albedo", 0.0, 1.0, True, True),
            ("aerosol_asymmetry", -1.0, 1.0, False, False),
        ):
            value = real_scalar(
                name,
                getattr(self, name),
                lo=lo,
                hi=hi,
                lo_inclusive=lo_inc,
                hi_inclusive=hi_inc,
                error=InvalidAtmosphereStateError,
            )
            object.__setattr__(self, name, value)
        if self.aod_measured is not None:
            self._check_measured()
        self._check_spectrum("ssa_spectrum", "aerosol_single_scattering_albedo", 0.0, 1.0)
        self._check_spectrum("asymmetry_spectrum", "aerosol_asymmetry", -0.999, 0.999)

    def _check_spectrum(self, name: str, scalar: str, lo: float, hi: float) -> None:
        given = getattr(self, name)
        if given is None:
            return
        try:
            points = tuple((float(w), float(v)) for w, v in given)
        except (TypeError, ValueError) as exc:
            raise InvalidAtmosphereStateError(f"{name} must be pairs of numbers: {exc}") from exc
        wavelengths = [w for w, _ in points]
        if len(points) < 2 or not all(a < b for a, b in itertools.pairwise(wavelengths)):
            raise InvalidAtmosphereStateError(
                f"{name} needs two or more wavelengths, strictly increasing"
            )
        if not all(250.0 <= w <= 2600.0 and lo <= v <= hi for w, v in points):
            raise InvalidAtmosphereStateError(
                f"{name} needs wavelengths in [250, 2600] nm and values in [{lo:g}, {hi:g}]"
            )
        object.__setattr__(self, name, points)
        at_550 = float(spectral_value(550.0, points))
        if not math.isclose(getattr(self, scalar), at_550, rel_tol=1e-9, abs_tol=1e-12):
            raise InvalidAtmosphereStateError(
                f"{scalar} must be that of {name} at 550 nm: {at_550!r}"
            )

    @property
    def largest_asymmetry(self) -> float:
        """The largest ``|g|`` at any wavelength."""
        if self.asymmetry_spectrum is None:
            return abs(self.aerosol_asymmetry)
        return max(abs(value) for _, value in self.asymmetry_spectrum)

    def _check_measured(self) -> None:
        try:
            measured = tuple((float(w), float(t)) for w, t in self.aod_measured or ())
        except (TypeError, ValueError) as exc:
            raise InvalidAtmosphereStateError(
                f"aod_measured must be pairs of numbers: {exc}"
            ) from exc
        wavelengths = [w for w, _ in measured]
        if len(measured) < 2 or not all(a < b for a, b in itertools.pairwise(wavelengths)):
            raise InvalidAtmosphereStateError(
                "aod_measured needs two or more wavelengths, strictly increasing"
            )
        if not all(250.0 <= w <= 2600.0 and 0.0 < t <= 5.0 for w, t in measured):
            raise InvalidAtmosphereStateError(
                "aod_measured needs wavelengths in [250, 2600] nm and depths in (0, 5]"
            )
        object.__setattr__(self, "aod_measured", measured)
        at_550 = float(measured_optical_depth(550.0, measured))
        if not (
            math.isclose(self.aod_550nm, at_550, rel_tol=1e-9)
            and math.isclose(self.angstrom_exponent, angstrom_fit(measured), abs_tol=1e-9)
        ):
            raise InvalidAtmosphereStateError(
                "aod_550nm and angstrom_exponent must be those of aod_measured: "
                f"{at_550!r} and {angstrom_fit(measured)!r}"
            )

    def canonical_bytes(self) -> bytes:
        """The five numbers in declaration order, each a little-endian float64 (``-0.0`` as
        ``0.0``), then those of ``aod_measured`` if it is given, then for each spectrum that is
        given -1 (single-scattering albedo) or -2 (asymmetry), its length and its pairs (no
        wavelength is negative, so the encoding is unambiguous): the encoding used by
        :meth:`AtmosphereTables.content_hash` and the cache key."""
        numbers = [getattr(self, f.name) for f in fields(self)[:5]]
        for pair in self.aod_measured or ():
            numbers.extend(pair)
        for marker, spectrum in ((-1.0, self.ssa_spectrum), (-2.0, self.asymmetry_spectrum)):
            if spectrum is not None:
                numbers.extend((marker, float(len(spectrum))))
                for pair in spectrum:
                    numbers.extend(pair)
        return pack_floats(*numbers)

    def __reduce__(self) -> tuple[Callable[[dict[str, Any]], AtmosphereState], tuple[Any, ...]]:
        """Pickle through the constructor, so that unpickling validates. A subclass is refused
        (it would come back as ``AtmosphereState``)."""
        require_exact_type(self, AtmosphereState)
        return (_rebuild_state, ({f.name: getattr(self, f.name) for f in fields(self)},))

    def __setstate__(self, state: object) -> None:
        raise refuse_state_restore("AtmosphereState")

    def __copy__(self) -> AtmosphereState:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> AtmosphereState:
        return self


# -------------------------------------------------------------------------- geometry


def _rebuild_geometry(kwargs: dict[str, Any]) -> SunViewGeometry:
    try:
        return SunViewGeometry(**kwargs)
    except TypeError as exc:
        raise InvalidGeometryError(f"cannot rebuild a SunViewGeometry: {exc}") from exc


@dataclass(frozen=True, slots=True, kw_only=True)
class SunViewGeometry:
    """Sun and sensor directions at the scene, the Earth-Sun distance and the sensor height.

    **Conventions.** Local frame east-north-up, z up. Azimuth is measured clockwise from
    north (north 0, east 90). ``solar_azimuth_deg`` is the direction *towards the sun*;
    ``view_azimuth_deg`` is the direction *from the scene towards the sensor*. Zenith angles
    are geometric (no atmospheric refraction). With ``s`` the unit vector towards the sun and
    ``v`` the unit vector towards the sensor (:attr:`sun_vector`, :attr:`view_vector`)::

        (east, north, up) = (sin z sin a, sin z cos a, cos z)

    **Sensor position.** ``sensor_altitude_m`` is the height of the sensor above the scene.
    ``None`` means the sensor is above the whole atmosphere (a satellite). The upward
    transmittance and the path radiance in any :class:`AtmosphereTables` are for a sensor at
    this position. The multiple-scattering backend takes any height (at or above the top of its
    atmosphere is the same as ``None``); the analytic backend refuses any value but ``None``; the
    no-atmosphere backend does not depend on it. A finite altitude is
    refused because top-of-atmosphere tables are badly wrong for an airborne sensor: the path
    radiance would be 2 to 3 times too high for a sensor at 3 km and about 30 % too high at
    10 km (reviewer's two-layer multiple-scattering calculation, AOD 0.1, sun 30 degrees, nadir).

    The constructor is keyword-only. Every number must be a finite real scalar (Python or
    NumPy ``int`` or ``float``); bools, strings, complex numbers, arrays, integers too large
    for a float and NaN or infinities are refused. ``-0.0`` is stored as ``0.0``. The object
    survives ``pickle`` through its constructor and ``copy`` returns the object itself.

    Attributes:
        solar_zenith_deg: in [0, 90): the sun is above the horizon.
        solar_azimuth_deg: in [0, 360).
        view_zenith_deg: in [0, 90): the sensor is above the horizon of the scene; 0 is
            nadir viewing.
        view_azimuth_deg: in [0, 360).
        earth_sun_distance_au: in [0.97, 1.03] (the Earth's annual range is about 0.983 to
            1.017).
        sensor_altitude_m: ``None`` (above the atmosphere) or the height above the scene,
            metres, finite and >= 0.

    Raises:
        InvalidGeometryError: a value is not a finite real number in its range.
    """

    solar_zenith_deg: float
    solar_azimuth_deg: float
    view_zenith_deg: float
    view_azimuth_deg: float
    earth_sun_distance_au: float
    sensor_altitude_m: float | None = None

    def __post_init__(self) -> None:
        for name, lo, hi, hi_inc in (
            ("solar_zenith_deg", 0.0, 90.0, False),
            ("solar_azimuth_deg", 0.0, 360.0, False),
            ("view_zenith_deg", 0.0, 90.0, False),
            ("view_azimuth_deg", 0.0, 360.0, False),
            ("earth_sun_distance_au", 0.97, 1.03, True),
        ):
            value = real_scalar(
                name,
                getattr(self, name),
                lo=lo,
                hi=hi,
                lo_inclusive=True,
                hi_inclusive=hi_inc,
                error=InvalidGeometryError,
            )
            object.__setattr__(self, name, value)
        if self.sensor_altitude_m is not None:
            altitude = real_scalar(
                "sensor_altitude_m",
                self.sensor_altitude_m,
                lo=0.0,
                hi=None,
                lo_inclusive=True,
                hi_inclusive=False,
                error=InvalidGeometryError,
            )
            object.__setattr__(self, "sensor_altitude_m", altitude)

    @classmethod
    def from_solar_position(
        cls,
        position: SolarPosition,
        *,
        view_zenith_deg: float,
        view_azimuth_deg: float,
        sensor_altitude_m: float | None = None,
    ) -> SunViewGeometry:
        """Build a geometry from the result of :func:`~orss.atmosphere.sun`.

        Takes the solar zenith, azimuth and Earth-Sun distance from ``position`` and the
        sensor direction and height from the arguments.

        Args:
            position: the result of ``solar_position`` for **one** time and **one** site (all
                three fields scalars); the sun must be above the horizon.
            view_zenith_deg: view zenith angle, degrees, in [0, 90).
            view_azimuth_deg: view azimuth (towards the sensor), degrees, in [0, 360).
            sensor_altitude_m: ``None`` or the sensor height above the scene, metres.

        Raises:
            InvalidGeometryError: ``position`` is not a ``SolarPosition``, holds arrays (the
                result of a vectorised call), or has the sun at or below the horizon
                (solar zenith 90 degrees or more); or any value is out of range.
        """
        if not isinstance(position, SolarPosition):
            raise InvalidGeometryError(
                f"position must be the result of solar_position(), got {type(position).__name__}"
            )
        for name in ("solar_zenith_deg", "solar_azimuth_deg", "earth_sun_distance_au"):
            value = getattr(position, name)
            if np.ndim(value) != 0:
                raise InvalidGeometryError(
                    f"from_solar_position needs the scalar result of solar_position() for one "
                    f"time and one site, but {name} is an array of shape {np.shape(value)}; "
                    "call solar_position once per time and site, or index the result"
                )
        zenith = position.solar_zenith_deg
        if (
            isinstance(zenith, int | float | np.integer | np.floating)
            and not isinstance(zenith, bool)
            and float(zenith) >= 90.0
        ):
            raise InvalidGeometryError(
                f"the sun is at or below the horizon (solar zenith {float(zenith)!r} deg, "
                "must be below 90): a geometry needs the sun above the horizon"
            )
        return cls(
            solar_zenith_deg=position.solar_zenith_deg,  # type: ignore[arg-type]
            solar_azimuth_deg=position.solar_azimuth_deg,  # type: ignore[arg-type]
            view_zenith_deg=view_zenith_deg,
            view_azimuth_deg=view_azimuth_deg,
            earth_sun_distance_au=position.earth_sun_distance_au,  # type: ignore[arg-type]
            sensor_altitude_m=sensor_altitude_m,
        )

    @property
    def cos_solar_zenith(self) -> float:
        """Cosine of the solar zenith angle (> 0)."""
        return math.cos(math.radians(self.solar_zenith_deg))

    @property
    def cos_view_zenith(self) -> float:
        """Cosine of the view zenith angle (> 0)."""
        return math.cos(math.radians(self.view_zenith_deg))

    @property
    def sun_vector(self) -> FloatArray:
        """Unit vector ``s`` from the scene towards the sun, (east, north, up), shape (3,)."""
        return direction_vector(self.solar_zenith_deg, self.solar_azimuth_deg)

    @property
    def view_vector(self) -> FloatArray:
        """Unit vector ``v`` from the scene towards the sensor, (east, north, up), shape (3,)."""
        return direction_vector(self.view_zenith_deg, self.view_azimuth_deg)

    @property
    def scattering_angle_deg(self) -> float:
        """Scattering angle ``Theta`` in degrees, in [0, 180].

        The angle between the direction of propagation of the incoming sunlight (``-s``) and
        the direction of the light travelling towards the sensor (``v``)::

            cos(Theta) = -(s . v)

        so a sensor with the sun directly behind its line of sight sees backscatter
        (``Theta = 180``) and looking straight towards the sun is forward scatter
        (``Theta = 0``). Evaluated as ``atan2(|s x v|, -s . v)``, which stays accurate near
        0 and 180 degrees where ``arccos`` loses half its digits.
        """
        sun = self.sun_vector
        view = self.view_vector
        dot = float(np.dot(sun, view))
        cross_norm = float(np.linalg.norm(np.cross(sun, view)))
        return math.degrees(math.atan2(cross_norm, -dot))

    def canonical_bytes(self) -> bytes:
        """The encoding used by :meth:`AtmosphereTables.content_hash` and the cache key: the
        five numeric fields in declaration order, each a little-endian float64 (``-0.0`` as
        ``0.0``), then ``sensor_altitude_m`` as one byte ``0`` for ``None``, or one byte ``1``
        followed by the little-endian float64."""
        head = pack_floats(
            self.solar_zenith_deg,
            self.solar_azimuth_deg,
            self.view_zenith_deg,
            self.view_azimuth_deg,
            self.earth_sun_distance_au,
        )
        if self.sensor_altitude_m is None:
            return head + b"\x00"
        return head + b"\x01" + pack_floats(self.sensor_altitude_m)

    def __reduce__(
        self,
    ) -> tuple[Callable[[dict[str, Any]], SunViewGeometry], tuple[Any, ...]]:
        """Pickle through the constructor, so that unpickling validates. A subclass is refused
        (it would come back as ``SunViewGeometry``)."""
        require_exact_type(self, SunViewGeometry)
        return (_rebuild_geometry, ({f.name: getattr(self, f.name) for f in fields(self)},))

    def __setstate__(self, state: object) -> None:
        raise refuse_state_restore("SunViewGeometry")

    def __copy__(self) -> SunViewGeometry:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> SunViewGeometry:
        return self


# ----------------------------------------------------------------------------- sky


@runtime_checkable
class SkyBasis(Protocol):
    """A dimensionless angular shape over the upper hemisphere.

    The sky radiance is ``L_sky(lambda, direction) = sum_j coeff_j(lambda) * basis_j(direction)``
    where ``direction`` is the direction *from which* the light arrives.

    A basis is a frozen value object that must be **exactly reproducible from the registry**:
    ``sky_basis_from_spec(basis.name, basis.to_spec())`` must return an object of the same type
    that compares equal to the basis (register a factory with :func:`register_sky_basis`).
    Its ``name``, ``to_spec()`` and ``horizontal_irradiance_factor`` are what enter
    :meth:`AtmosphereTables.content_hash`, so two bases that behave differently can never
    share a hash or a cache entry.
    """

    @property
    def name(self) -> str:
        """Registered identifier of the basis class (non-empty); parameters go in the spec."""
        ...

    @property
    def horizontal_irradiance_factor(self) -> float:
        """``integral over the upper hemisphere of basis * cos(zenith) d(omega)``, in sr."""
        ...

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """Basis values (dimensionless) at the given directions; the arguments broadcast."""
        ...

    def to_spec(self) -> dict[str, Any]:
        """The parameters that, with ``name``, rebuild this basis: a JSON-serialisable dict
        (str keys; str, finite numbers, bool, None, lists, dicts). Empty if there are none."""
        ...


@dataclass(frozen=True, slots=True)
class IsotropicSky:
    """The isotropic basis: value 1 in every direction.

    ``horizontal_irradiance_factor = integral_0^{2 pi} integral_0^{pi/2} cos(z) sin(z) dz da
    = pi`` sr, so a sky radiance of ``L`` W m^-2 sr^-1 nm^-1 gives a horizontal irradiance
    ``pi L``. Registered under the name ``"isotropic"`` with an empty spec.
    """

    @property
    def name(self) -> str:
        """``"isotropic"``."""
        return "isotropic"

    @property
    def horizontal_irradiance_factor(self) -> float:
        """``pi`` sr."""
        return math.pi

    def to_spec(self) -> dict[str, Any]:
        """The empty spec: the basis has no parameters."""
        return {}

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """Ones, broadcast to the common shape of the arguments.

        Args:
            zenith_deg: zenith angle of the direction, degrees, finite, in [0, 90].
            azimuth_deg: azimuth, degrees, finite (unused by this basis).

        Raises:
            InvalidGeometryError: a zenith outside [0, 90], a non-finite or non-real angle.
        """
        try:
            zenith = np.asarray(zenith_deg, dtype=np.float64)
            azimuth = np.asarray(azimuth_deg, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidGeometryError(f"zenith_deg and azimuth_deg must be real: {exc}") from exc
        if not (np.isfinite(zenith).all() and np.isfinite(azimuth).all()):
            raise InvalidGeometryError("zenith_deg and azimuth_deg must be finite")
        if ((zenith < 0.0) | (zenith > 90.0)).any():
            raise InvalidGeometryError(
                "zenith_deg must be in [0, 90] for an upper-hemisphere basis"
            )
        return np.ones(np.broadcast_shapes(zenith.shape, azimuth.shape), dtype=np.float64)


SkyBasisFactory = Callable[[dict[str, Any]], SkyBasis]

_SKY_BASIS_FACTORIES: dict[str, SkyBasisFactory] = {}


_MAX_SPEC_DEPTH = 64


def _check_json(value: object, where: str, depth: int = 0) -> None:
    """Raise InvalidSkyBasisSpecError unless ``value`` is JSON data with str dict keys, nested
    at most :data:`_MAX_SPEC_DEPTH` deep (which also refuses a self-referencing container)."""
    if depth > _MAX_SPEC_DEPTH:
        raise InvalidSkyBasisSpecError(
            f"sky basis spec is nested deeper than {_MAX_SPEC_DEPTH} levels at {where[:60]}... "
            "(a self-referencing spec is refused for the same reason)"
        )
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InvalidSkyBasisSpecError(
                f"sky basis spec value {where} is text with a lone surrogate"
            ) from exc
        return
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidSkyBasisSpecError(f"sky basis spec value {where} must be finite")
        return
    if isinstance(value, list | tuple):
        for i, item in enumerate(value):
            _check_json(item, f"{where}[{i}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidSkyBasisSpecError(
                    f"sky basis spec keys must be strings, got {key!r} at {where}"
                )
            _check_json(key, f"key {key!r} of {where}", depth + 1)
            _check_json(item, f"{where}[{key!r}]", depth + 1)
        return
    raise InvalidSkyBasisSpecError(
        f"sky basis spec value {where} is not JSON-serialisable: {type(value).__name__}"
    )


def _canonical_spec(spec: object) -> dict[str, Any]:
    """A deep copy of ``spec`` normalised through JSON (tuples become lists)."""
    if not isinstance(spec, dict):
        raise InvalidSkyBasisSpecError(f"sky basis spec must be a dict, got {type(spec).__name__}")
    _check_json(spec, "spec")
    try:
        result: dict[str, Any] = json.loads(json.dumps(spec, allow_nan=False))
    except (ValueError, OverflowError, RecursionError, TypeError) as exc:
        raise InvalidSkyBasisSpecError(f"sky basis spec cannot be encoded as JSON: {exc}") from exc
    return result


def _spec_text(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _basis_spec(basis: SkyBasis) -> dict[str, Any]:
    """The canonical spec of ``basis``; any exception from its ``to_spec()`` becomes
    :class:`~orss.errors.InvalidSkyBasisSpecError`."""
    try:
        raw = basis.to_spec()
    except Exception as exc:
        raise InvalidSkyBasisSpecError(
            f"sky basis {type(basis).__name__}.to_spec() raised {type(exc).__name__}: {exc}"
        ) from exc
    return _canonical_spec(raw)


def register_sky_basis(name: str, factory: SkyBasisFactory) -> None:
    """Register how to rebuild a sky basis class from its name and spec.

    ``factory(spec)`` must return a basis ``b`` such that ``b.name == name`` and, for every
    basis ``x`` of that class, ``factory(x.to_spec()) == x`` (and of the same type). Tables
    refuse any basis that the registry cannot reproduce exactly, because the content hash and
    the cache identify a basis by ``(name, spec)`` only.

    Registering the same factory again is a no-op; registering a different factory under a
    name that is taken raises.

    **Register a custom basis when the module that defines it is imported** (at module level,
    next to the class), not in a ``main()`` or a test body. The registry is per process: a
    worker process started with ``spawn`` (or ``forkserver``) unpickles tables, and the cache
    reads entries, only for bases registered in that process, and a spawned worker has only
    what importing the modules did. A process that has not registered a basis sees a cache
    entry that uses it as a miss (the file is kept, :class:`~orss.errors.\
UnsupportedSkyBasisError` internally) and cannot unpickle such tables.

    Args:
        name: the basis name, a non-empty string.
        factory: callable taking the spec dict and returning a :class:`SkyBasis`.

    Raises:
        SkyBasisRegistryError: empty or non-string name, a factory that is not callable, or
            the name is already registered with a different factory.
    """
    if not isinstance(name, str) or not name.strip():
        raise SkyBasisRegistryError(f"sky basis name must be a non-empty string, got {name!r}")
    if not callable(factory):
        raise SkyBasisRegistryError(f"the factory for {name!r} must be callable")
    existing = _SKY_BASIS_FACTORIES.get(name)
    if existing is not None:
        if existing is factory:
            return
        raise SkyBasisRegistryError(
            f"sky basis {name!r} is already registered with a different factory"
        )
    _SKY_BASIS_FACTORIES[name] = factory


def sky_basis_from_spec(name: str, spec: Mapping[str, Any]) -> SkyBasis:
    """Rebuild a sky basis from its registered name and its spec.

    Args:
        name: a name given to :func:`register_sky_basis` (``"isotropic"`` is built in).
        spec: the basis's ``to_spec()``: a JSON-serialisable dict. A copy is passed to the
            factory.

    Raises:
        UnsupportedSkyBasisError: the name is not registered, or the factory did not return
            a sky basis carrying that name.
        InvalidSkyBasisSpecError: the spec is not a JSON-serialisable dict, or the factory
            rejected it.
    """
    if isinstance(name, str) and name not in _SKY_BASIS_FACTORIES:
        # The shapes of the multiple-scattering backend register themselves when imported; a
        # process that only reads cached or pickled tables has not imported them.
        importlib.import_module("orss.atmosphere.sky")
    factory = _SKY_BASIS_FACTORIES.get(name) if isinstance(name, str) else None
    if factory is None:
        raise UnsupportedSkyBasisError(
            f"sky basis {name!r} is not registered (registered: {sorted(_SKY_BASIS_FACTORIES)}); "
            "register it with orss.atmosphere.register_sky_basis(name, factory)"
        )
    canonical = _canonical_spec(dict(spec) if isinstance(spec, Mapping) else spec)
    try:
        basis = factory(canonical)
    except AtmosphereError:
        raise
    except Exception as exc:
        raise InvalidSkyBasisSpecError(
            f"the factory for sky basis {name!r} rejected the spec {canonical!r}: {exc}"
        ) from exc
    if not isinstance(basis, SkyBasis):
        raise UnsupportedSkyBasisError(
            f"the factory for sky basis {name!r} returned {type(basis).__name__}, not a SkyBasis"
        )
    if basis.name != name:
        raise UnsupportedSkyBasisError(
            f"the factory registered as {name!r} returned a basis named {basis.name!r}; "
            "a factory must build bases that carry the name it is registered under"
        )
    return basis


def _isotropic_factory(spec: dict[str, Any]) -> SkyBasis:
    if spec:
        raise InvalidSkyBasisSpecError(f"the isotropic sky basis takes no parameters, got {spec!r}")
    return IsotropicSky()


register_sky_basis("isotropic", _isotropic_factory)


_PROBE_ZENITH_DEG = (0.0, 30.0, 60.0, 90.0, 15.0, 75.0, 45.0)
_PROBE_AZIMUTH_DEG = (0.0, 90.0, 180.0, 270.0, 45.0, 315.0, 200.0)


def _basis_key(basis: SkyBasis) -> tuple[str, str, float]:
    """``(name, canonical spec text, horizontal irradiance factor)``: what the content hash
    uses to identify a basis, and therefore what table equality compares."""
    return (
        basis.name,
        _spec_text(_basis_spec(basis)),
        real_scalar(
            f"sky basis {basis.name!r}: horizontal_irradiance_factor",
            basis.horizontal_irradiance_factor,
            lo=0.0,
            hi=None,
            lo_inclusive=False,
            hi_inclusive=False,
            error=TableValueError,
        ),
    )


def _probe(basis: SkyBasis) -> FloatArray:
    """The basis evaluated at fixed directions (to compare a basis with its rebuilt twin)."""
    try:
        return np.asarray(
            basis.evaluate(np.array(_PROBE_ZENITH_DEG), np.array(_PROBE_AZIMUTH_DEG)),
            dtype=np.float64,
        )
    except Exception as exc:
        raise TableValueError(
            f"sky basis {basis.name!r} ({type(basis).__name__}).evaluate failed at the probe "
            f"directions: {type(exc).__name__}: {exc}"
        ) from exc


def _checked_basis_values(name: str, values: FloatArray) -> FloatArray:
    """``values`` of a basis, which must be finite and >= 0 (a radiance shape)."""
    if not np.isfinite(values).all():
        raise TableValueError(f"sky basis {name!r} returned non-finite values")
    if (values < 0.0).any():
        raise TableValueError(
            f"sky basis {name!r} returned negative values (smallest {float(values.min())!r}); "
            "a basis is a non-negative angular shape"
        )
    return values


def _validated_basis(basis: object) -> SkyBasis:
    """Check that ``basis`` is a well-formed basis that the registry reproduces exactly.

    Identity is ``(name, canonical spec text, horizontal irradiance factor)``, the data the
    content hash uses, plus the values at fixed probe directions, so a basis whose ``__eq__``
    lies or that carries hidden state that the spec does not capture is refused.
    """
    if not isinstance(basis, SkyBasis):
        raise TableValueError(
            "sky_bases must contain only sky basis objects (with name, "
            "horizontal_irradiance_factor, evaluate and to_spec)"
        )
    name = basis.name
    require_text("sky_bases: a basis name", name, error=TableValueError)
    key = _basis_key(basis)
    rebuilt = sky_basis_from_spec(name, json.loads(key[1]))
    try:
        same = (
            type(rebuilt) is type(basis)
            and bool(rebuilt == basis)
            and _basis_key(rebuilt) == key
            and np.array_equal(
                _checked_basis_values(name, _probe(rebuilt)),
                _checked_basis_values(name, _probe(basis)),
            )
        )
    except AtmosphereError:
        raise
    except Exception:
        same = False
    if not same:
        raise UnsupportedSkyBasisError(
            f"sky basis {name!r} ({type(basis).__name__}) is not reproduced by the registered "
            f"factory: sky_basis_from_spec({name!r}, basis.to_spec()) gave "
            f"{type(rebuilt).__name__}, which differs from the basis. Register the basis with "
            "orss.atmosphere.register_sky_basis(name, factory) so that the factory rebuilds "
            "it exactly (the name is not enough: the content hash and the cache identify a "
            "basis only by name, spec and irradiance factor)"
        )
    return basis


# --------------------------------------------------------------------------- tables


def _to_float_array(name: str, value: object) -> FloatArray:
    """``value`` as a float64 array, refusing what NumPy would silently damage."""
    if isinstance(value, np.ma.MaskedArray):
        raise UnsupportedArrayTypeError(
            f"{name} is a masked array: its hidden values would be used silently. "
            "Fill or drop the masked elements and pass a plain array"
        )
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TableValueError(f"{name} must be an array of real numbers: {exc}") from exc
    if raw.dtype.kind == "c":
        raise UnsupportedArrayTypeError(
            f"{name} is a complex array: its imaginary part would be dropped. Pass the real values"
        )
    if raw.dtype.kind in "USmMV":
        raise TableValueError(f"{name} must be an array of real numbers, got dtype {raw.dtype}")
    try:
        return raw.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TableValueError(f"{name} must be an array of real numbers: {exc}") from exc


def _frozen(name: str, value: object, shape: tuple[int, ...]) -> FloatArray:
    """A private read-only float64 copy of ``value``, checked to be finite and of ``shape``."""
    array = _to_float_array(name, value)
    if array.shape != shape:
        raise TableShapeError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise TableValueError(f"{name} must be finite (found NaN or infinity)")
    # Backed by an immutable bytes object: neither the array nor its .base can be made
    # writeable again, and the caller's array is not aliased.
    return np.frombuffer(array.tobytes(order="C"), dtype=np.float64).reshape(shape)


def _require_non_negative(name: str, array: FloatArray) -> None:
    if (array < 0.0).any():
        raise TableValueError(f"{name} must be >= 0, smallest value is {float(array.min())!r}")


def _require_fraction(name: str, array: FloatArray) -> None:
    if (array < 0.0).any() or (array > 1.0).any():
        raise TableValueError(
            f"{name} must be in [0, 1], got values from {float(array.min())!r} "
            f"to {float(array.max())!r}"
        )


def _require_not_above(name: str, array: FloatArray, bound_name: str, bound: FloatArray) -> None:
    excess = array - bound
    slack = _CONSISTENCY_RTOL * np.maximum(np.abs(array), np.abs(bound))
    if (excess > slack).any():
        raise TableConsistencyError(f"{name} must not exceed {bound_name} at any wavelength")


def _rebuild_tables(
    wavelength_nm: FloatArray, arrays: dict[str, FloatArray], metadata: dict[str, Any]
) -> AtmosphereTables:
    try:
        grid = SpectralGrid(wavelength_nm)
    except SpectralError as exc:
        raise TableValueError(f"cannot rebuild the tables' grid: {exc}") from exc
    return AtmosphereTables.from_arrays_and_metadata(arrays, metadata, grid)


def _same_weights(one: FloatArray | None, other: FloatArray | None) -> bool:
    if one is None or other is None:
        return one is other
    return np.array_equal(one, other)


@dataclass(frozen=True, eq=False, kw_only=True, slots=True)
class AtmosphereTables:
    """The atmosphere's side of the ADR-0001 assembly, on one spectral grid.

    Every array is read-only float64 of length ``grid.size`` (``(n_bases, n)`` for the sky
    arrays) and is a private copy of the argument. Array-likes (lists, other dtypes that
    convert exactly) are accepted; masked arrays and complex arrays are refused.

    Attributes:
        grid: wavelength grid, nm, shared by all arrays.
        solar_irradiance_toa_w_m2_nm: extraterrestrial irradiance at the actual Earth-Sun
            distance on a plane normal to the beam, W m^-2 nm^-1, >= 0.
        direct_irradiance_normal_w_m2_nm: ``E_dir``, direct beam at the surface on a plane
            normal to the beam, W m^-2 nm^-1, in [0, toa].
        sky_bases: the angular basis objects ``basis_j``; each must be exactly reproducible
            from the registry (see :class:`SkyBasis`).
        sky_radiance_coeff_w_m2_sr_nm: ``coeff``, shape ``(n_bases, n)``, W m^-2 sr^-1 nm^-1,
            >= 0, so that ``L_sky(lambda, direction) = sum_j coeff[j] * basis_j(direction)``.
            These are radiances, not irradiances.
        transmittance_up: ``T_dir``, direct transmittance from the surface to the sensor along
            the view path, fraction in [0, 1].
        transmittance_up_diffuse: ``t_d``, diffuse upward transmittance for the view geometry:
            the fraction of the light leaving the surface in *other* directions that is
            scattered into the line of sight, in [0, 1]. Together with ``transmittance_up`` it
            cannot exceed 1: ``T_dir + t_d <= 1`` (within the relative slack below).
        path_radiance_w_m2_sr_nm: ``L_path`` for this sun-view geometry, W m^-2 sr^-1 nm^-1,
            >= 0.
        spherical_albedo: atmospheric spherical albedo ``s``, fraction in [0, 1].
        two_way_direct_w_m2_nm: the backend's own ``T_dir * E_dir``, W m^-2 nm^-1, in
            [0, E_dir].
        two_way_sky_w_m2_sr_nm: the backend's own ``T_dir * coeff[j]``, shape ``(n_bases, n)``,
            W m^-2 sr^-1 nm^-1, in [0, coeff].
        two_way_resolved: True if the backend formed the two-way products at higher spectral
            resolution than ``grid`` (needed when gas absorption lines are narrower than the
            grid), False if they are plain products of the tabulated values.
        state: the atmosphere state the tables were computed for.
        geometry: the sun-view geometry, including the sensor position the upward
            transmittance and path radiance are for.
        backend_name: name of the backend that produced the tables.
        backend_version: its version (the content of the tables must be a function of name,
            version, state, geometry and grid).
        solar_label: provenance label of the solar spectrum that produced the tables.
        solar_is_synthetic: True if that spectrum is synthetic (not a measurement).
        approximation: non-empty text naming the method that produced the tables, so that
            products can state it, for example ``"none"``. A backend with a known error also
            states an estimate of it here (the analytic backend's starts with
            ``"single-scattering; estimated accuracy"``); it is prose, not for parsing.

    The two-way products are stored, not computed here: a line-resolving backend must form
    ``T_dir * E_dir`` at its own resolution *before* averaging to ``grid``, because the average
    of a product is not the product of averages (0.6 % at 95 % mean transmittance, 29 % at
    50 %, ADR-0001). :meth:`from_simple_products` forms them from the tabulated values and is
    correct only for a backend without spectral structure finer than the grid.

    The "never exceeds" rules (``E_dir <= toa``, two-way <= un-attenuated, ``T_dir + t_d <= 1``)
    tolerate a relative excess of 1e-12 for floating-point rounding.

    The tables survive ``pickle`` through the constructor (immutable, validated) and
    ``copy.copy`` / ``copy.deepcopy`` return the object itself.

    Raises:
        TableShapeError: an array has the wrong shape, or ``sky_bases`` and the coefficient
            rows differ in number.
        UnsupportedArrayTypeError: an array is masked or complex.
        TableValueError: an array is not real, not finite, negative, or outside [0, 1] where
            a fraction is required; ``sky_bases`` holds a non-basis; text fields are empty;
            a flag is not a bool.
        TableConsistencyError: ``E_dir`` exceeds ``toa``, a two-way product exceeds its
            un-attenuated counterpart, or ``T_dir + t_d`` exceeds 1.
        UnsupportedSkyBasisError: a basis is not reproduced exactly by the registry.
    """

    grid: SpectralGrid
    solar_irradiance_toa_w_m2_nm: FloatArray
    direct_irradiance_normal_w_m2_nm: FloatArray
    sky_bases: tuple[SkyBasis, ...]
    sky_radiance_coeff_w_m2_sr_nm: FloatArray
    transmittance_up: FloatArray
    transmittance_up_diffuse: FloatArray
    path_radiance_w_m2_sr_nm: FloatArray
    spherical_albedo: FloatArray
    two_way_direct_w_m2_nm: FloatArray
    two_way_sky_w_m2_sr_nm: FloatArray
    two_way_resolved: bool
    state: AtmosphereState
    geometry: SunViewGeometry
    backend_name: str
    backend_version: str
    solar_label: str
    solar_is_synthetic: bool
    approximation: str
    line_products: LineProducts | None = None
    #: ``(n_bases, n)``: how the light the surroundings throw back falls from the sky, as
    #: weights of the bases that add up to 1 at every wavelength (some may be negative).
    #: ``None``: as a level sky, basis 0 alone.
    sky_bounce_weights: FloatArray | None = None
    # Private, computed at construction (the tables are immutable): the identity of each basis
    # and the content hash, cached on first use.
    _basis_keys: tuple[tuple[str, str, float], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _content_hash: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.grid, SpectralGrid):
            raise TableValueError(f"grid must be a SpectralGrid, got {type(self.grid).__name__}")
        if not isinstance(self.state, AtmosphereState):
            raise TableValueError("state must be an AtmosphereState")
        if not isinstance(self.geometry, SunViewGeometry):
            raise TableValueError("geometry must be a SunViewGeometry")
        for flag in ("two_way_resolved", "solar_is_synthetic"):
            if not isinstance(getattr(self, flag), bool):
                raise TableValueError(f"{flag} must be a bool")
        for text in ("backend_name", "backend_version", "solar_label", "approximation"):
            require_text(text, getattr(self, text), error=TableValueError)
        try:
            candidates = tuple(self.sky_bases)
        except TypeError as exc:
            raise TableValueError("sky_bases must be a sequence of sky basis objects") from exc
        bases = tuple(_validated_basis(b) for b in candidates)
        object.__setattr__(self, "sky_bases", bases)
        object.__setattr__(self, "_basis_keys", tuple(_basis_key(b) for b in bases))

        n = self.grid.size
        k = len(bases)
        lines = self.line_products
        if lines is not None and (
            not isinstance(lines, LineProducts) or lines.adjacent_sky_w_m2_sr_nm.shape != (k, n)
        ):
            raise TableShapeError(f"line_products must be LineProducts for {k} bases and {n} bins")
        if lines is not None and not self.two_way_resolved:
            raise TableValueError("tables with line_products have two_way_resolved = True")
        vector = (n,)
        matrix = (k, n)
        arrays = {
            name: _frozen(name, getattr(self, name), matrix if "sky" in name else vector)
            for name in TABLE_ARRAY_FIELDS
        }
        toa = arrays["solar_irradiance_toa_w_m2_nm"]
        direct = arrays["direct_irradiance_normal_w_m2_nm"]
        coeff = arrays["sky_radiance_coeff_w_m2_sr_nm"]
        t_up = arrays["transmittance_up"]
        t_diff = arrays["transmittance_up_diffuse"]
        two_direct = arrays["two_way_direct_w_m2_nm"]
        two_sky = arrays["two_way_sky_w_m2_sr_nm"]

        for name in (
            "solar_irradiance_toa_w_m2_nm",
            "direct_irradiance_normal_w_m2_nm",
            "sky_radiance_coeff_w_m2_sr_nm",
            "path_radiance_w_m2_sr_nm",
            "two_way_direct_w_m2_nm",
            "two_way_sky_w_m2_sr_nm",
        ):
            _require_non_negative(name, arrays[name])
        for name in ("transmittance_up", "transmittance_up_diffuse", "spherical_albedo"):
            _require_fraction(name, arrays[name])
        _require_not_above(
            "direct_irradiance_normal_w_m2_nm",
            direct,
            "solar_irradiance_toa_w_m2_nm",
            toa,
        )
        _require_not_above(
            "two_way_direct_w_m2_nm", two_direct, "direct_irradiance_normal_w_m2_nm", direct
        )
        _require_not_above(
            "two_way_sky_w_m2_sr_nm", two_sky, "sky_radiance_coeff_w_m2_sr_nm", coeff
        )
        _require_not_above(
            "transmittance_up + transmittance_up_diffuse (direct plus diffuse upward "
            "transmittance)",
            t_up + t_diff,
            "1",
            np.ones(n),
        )
        for name, array in arrays.items():
            object.__setattr__(self, name, array)
        if self.sky_bounce_weights is not None:
            weights = _frozen("sky_bounce_weights", self.sky_bounce_weights, matrix)
            if not np.allclose(weights.sum(axis=0), 1.0, rtol=0.0, atol=1e-9):
                raise TableValueError("sky_bounce_weights must add up to 1 over the bases")
            object.__setattr__(self, "sky_bounce_weights", weights)

    @classmethod
    def from_simple_products(
        cls,
        *,
        grid: SpectralGrid,
        solar_irradiance_toa_w_m2_nm: ArrayLike,
        direct_irradiance_normal_w_m2_nm: ArrayLike,
        sky_bases: tuple[SkyBasis, ...],
        sky_radiance_coeff_w_m2_sr_nm: ArrayLike,
        transmittance_up: ArrayLike,
        transmittance_up_diffuse: ArrayLike,
        path_radiance_w_m2_sr_nm: ArrayLike,
        spherical_albedo: ArrayLike,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        backend_name: str,
        backend_version: str,
        solar_label: str,
        solar_is_synthetic: bool,
        approximation: str,
        sky_bounce_weights: ArrayLike | None = None,
    ) -> AtmosphereTables:
        """Build tables whose two-way products are the element-wise products
        ``T_dir * E_dir`` and ``T_dir * coeff[j]`` of the tabulated values, with
        ``two_way_resolved = False``.

        **This is correct only for a backend with no spectral structure finer than ``grid``**
        (no gas absorption lines): the average of a product is not the product of the
        averages, so for a line-resolving backend these products are biased, by 0.6 % at 95 %
        mean transmittance and 29 % at 50 % (ADR-0001). Such a backend must compute the
        products at its own resolution and call the constructor. Whatever the source of the
        tables, **assembly must always use the two-way fields**
        (``two_way_direct_w_m2_nm``, ``two_way_sky_w_m2_sr_nm``), never form ``T_dir * E_dir``
        itself.

        Raises:
            TableShapeError, TableValueError, UnsupportedArrayTypeError,
            TableConsistencyError: as for the constructor.
        """
        toa = _to_float_array("solar_irradiance_toa_w_m2_nm", solar_irradiance_toa_w_m2_nm)
        direct = _to_float_array(
            "direct_irradiance_normal_w_m2_nm", direct_irradiance_normal_w_m2_nm
        )
        coeff = _to_float_array("sky_radiance_coeff_w_m2_sr_nm", sky_radiance_coeff_w_m2_sr_nm)
        t_up = _to_float_array("transmittance_up", transmittance_up)
        t_diff = _to_float_array("transmittance_up_diffuse", transmittance_up_diffuse)
        path = _to_float_array("path_radiance_w_m2_sr_nm", path_radiance_w_m2_sr_nm)
        albedo = _to_float_array("spherical_albedo", spherical_albedo)
        try:
            two_direct = direct * t_up
            two_sky = coeff * t_up
        except ValueError as exc:
            raise TableShapeError(f"could not form the two-way products: {exc}") from exc
        return cls(
            grid=grid,
            solar_irradiance_toa_w_m2_nm=toa,
            direct_irradiance_normal_w_m2_nm=direct,
            sky_bases=sky_bases,
            sky_radiance_coeff_w_m2_sr_nm=coeff,
            transmittance_up=t_up,
            transmittance_up_diffuse=t_diff,
            path_radiance_w_m2_sr_nm=path,
            spherical_albedo=albedo,
            two_way_direct_w_m2_nm=two_direct,
            two_way_sky_w_m2_sr_nm=two_sky,
            two_way_resolved=False,
            state=state,
            geometry=geometry,
            backend_name=backend_name,
            backend_version=backend_version,
            solar_label=solar_label,
            solar_is_synthetic=solar_is_synthetic,
            approximation=approximation,
            sky_bounce_weights=None
            if sky_bounce_weights is None
            else _to_float_array("sky_bounce_weights", sky_bounce_weights),
        )

    def diffuse_horizontal_irradiance_w_m2_nm(self) -> FloatArray:
        """Diffuse (sky) irradiance on a horizontal plane, W m^-2 nm^-1, shape ``(n,)``.

        ``E_diff(lambda) = sum_j coeff[j](lambda) * F_j`` with ``F_j`` the basis's
        ``horizontal_irradiance_factor`` (sr).
        """
        factors = np.array([key[2] for key in self._basis_keys], dtype=float)
        result: FloatArray = factors @ self.sky_radiance_coeff_w_m2_sr_nm
        return result

    def direct_horizontal_irradiance_w_m2_nm(self) -> FloatArray:
        """Direct irradiance on a horizontal plane, W m^-2 nm^-1: ``E_dir * cos(solar zenith)``."""
        result: FloatArray = self.direct_irradiance_normal_w_m2_nm * self.geometry.cos_solar_zenith
        return result

    def global_horizontal_irradiance_w_m2_nm(self) -> FloatArray:
        """Global horizontal irradiance, W m^-2 nm^-1: direct plus diffuse horizontal."""
        return (
            self.direct_horizontal_irradiance_w_m2_nm()
            + self.diffuse_horizontal_irradiance_w_m2_nm()
        )

    def sky_radiance_w_m2_sr_nm(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """Sky radiance arriving from a direction, W m^-2 sr^-1 nm^-1.

        Equation: ``L_sky(lambda, z, a) = sum_j coeff[j](lambda) * basis_j(z, a)``.

        Args:
            zenith_deg: zenith angle of the direction the light comes *from*, degrees, in
                [0, 90]; scalar or array.
            azimuth_deg: its azimuth, degrees clockwise from north; scalar or array,
                broadcast against ``zenith_deg``.

        Returns:
            Array of shape ``(*D, n)``: the broadcast direction shape ``D`` (empty for scalar
            directions), then the wavelength axis.

        Raises:
            InvalidGeometryError: a direction outside the upper hemisphere or non-finite
                (raised by the basis).
            TableShapeError: a basis returned values of the wrong shape.
        """
        zenith = np.asarray(zenith_deg)
        azimuth = np.asarray(azimuth_deg)
        shape = np.broadcast_shapes(zenith.shape, azimuth.shape)
        result = np.zeros((*shape, self.grid.size))
        for j, basis in enumerate(self.sky_bases):
            values = np.asarray(basis.evaluate(zenith_deg, azimuth_deg), dtype=np.float64)
            if values.shape != shape:
                raise TableShapeError(
                    f"sky basis {basis.name!r} returned values of shape {values.shape} for "
                    f"directions of shape {shape}"
                )
            _checked_basis_values(basis.name, values)
            result += values[..., np.newaxis] * self.sky_radiance_coeff_w_m2_sr_nm[j]
        return result

    # ------------------------------------------------------------------ serialisation

    def to_arrays(self) -> dict[str, FloatArray]:
        """The nine table arrays by field name (:data:`TABLE_ARRAY_FIELDS`), read-only.

        Together with :meth:`to_metadata` and the grid they are everything needed to rebuild
        the tables with :meth:`from_arrays_and_metadata`.
        """
        arrays: dict[str, FloatArray] = {name: getattr(self, name) for name in TABLE_ARRAY_FIELDS}
        if self.line_products is not None:
            arrays |= {n: getattr(self.line_products, n) for n in LINE_ARRAY_FIELDS}
        if self.sky_bounce_weights is not None:
            arrays["sky_bounce_weights"] = self.sky_bounce_weights
        return arrays

    def to_metadata(self) -> dict[str, Any]:
        """Everything except the arrays and the grid, as JSON-serialisable values.

        Keys: ``metadata_version``, ``backend_name``, ``backend_version``, ``state`` (a dict
        of the state fields), ``geometry`` (a dict of the six geometry fields,
        ``sensor_altitude_m`` null for a sensor above the atmosphere), ``sky_bases`` (a list
        of ``{"name", "spec"}``), ``two_way_resolved``, ``solar_label``,
        ``solar_is_synthetic`` and ``approximation``.
        """
        lines = self.line_products
        extra = (
            {}
            if lines is None
            else {
                "line_products": {
                    "gas_absorption": lines.gas_absorption,
                    "reference_reflectance": lines.reference_reflectance,
                }
            }
        )
        return {
            **extra,
            "metadata_version": _METADATA_VERSION,
            "backend_name": self.backend_name,
            "backend_version": self.backend_version,
            "state": {f.name: getattr(self.state, f.name) for f in fields(self.state)},
            "geometry": {f.name: getattr(self.geometry, f.name) for f in fields(self.geometry)},
            "sky_bases": [
                {"name": name, "spec": json.loads(spec_text)}
                for name, spec_text, _factor in self._basis_keys
            ],
            "two_way_resolved": self.two_way_resolved,
            "solar_label": self.solar_label,
            "solar_is_synthetic": self.solar_is_synthetic,
            "approximation": self.approximation,
        }

    @classmethod
    def from_arrays_and_metadata(
        cls,
        arrays: Mapping[str, ArrayLike],
        metadata: Mapping[str, Any],
        grid: SpectralGrid,
    ) -> AtmosphereTables:
        """Rebuild tables from :meth:`to_arrays`, :meth:`to_metadata` and a grid.

        Goes through the normal constructor, so every validation runs: the result is as
        trustworthy as freshly computed tables, and equal (with an equal content hash) to the
        tables the arrays and metadata came from. Sky bases are rebuilt from the registry.

        Raises:
            TableValueError: ``arrays`` or ``metadata`` have missing, extra or ill-typed
                entries, or an unknown ``metadata_version``.
            UnsupportedSkyBasisError, InvalidSkyBasisSpecError: a basis cannot be rebuilt.
            AtmosphereError: (subclasses) as for the constructor and for state and geometry.
        """
        with_lines = isinstance(metadata, Mapping) and "line_products" in metadata
        names = TABLE_ARRAY_FIELDS + (LINE_ARRAY_FIELDS if with_lines else ())
        if isinstance(arrays, Mapping) and "sky_bounce_weights" in arrays:
            names += ("sky_bounce_weights",)
        if not isinstance(arrays, Mapping) or set(arrays) != set(names):
            got = sorted(arrays) if isinstance(arrays, Mapping) else type(arrays).__name__
            raise TableValueError(
                f"arrays must have exactly the keys {TABLE_ARRAY_FIELDS}, got {got}"
            )
        expected_keys = {
            "metadata_version",
            "backend_name",
            "backend_version",
            "state",
            "geometry",
            "sky_bases",
            "two_way_resolved",
            "solar_label",
            "solar_is_synthetic",
            "approximation",
        }
        if with_lines:
            expected_keys.add("line_products")
        if not isinstance(metadata, Mapping) or set(metadata) != expected_keys:
            got = sorted(metadata) if isinstance(metadata, Mapping) else type(metadata).__name__
            raise TableValueError(
                f"metadata must have exactly the keys {sorted(expected_keys)}, got {got}"
            )
        version = metadata["metadata_version"]
        if (
            not isinstance(version, int)
            or isinstance(version, bool)
            or version != _METADATA_VERSION
        ):
            raise TableValueError(
                f"unsupported metadata_version {version!r}; this version reads the integer "
                f"{_METADATA_VERSION}"
            )
        state_data, geometry_data = metadata["state"], metadata["geometry"]
        if not isinstance(state_data, Mapping) or not isinstance(geometry_data, Mapping):
            raise TableValueError("metadata['state'] and metadata['geometry'] must be mappings")
        try:
            state = AtmosphereState(**state_data)
            geometry = SunViewGeometry(**geometry_data)
        except TypeError as exc:
            raise TableValueError(f"metadata state or geometry has wrong keys: {exc}") from exc
        entries = metadata["sky_bases"]
        if not isinstance(entries, list | tuple) or not all(
            isinstance(e, Mapping) and set(e) == {"name", "spec"} for e in entries
        ):
            raise TableValueError("metadata['sky_bases'] must be a list of {'name', 'spec'}")
        bases = tuple(sky_basis_from_spec(e["name"], e["spec"]) for e in entries)
        array_kwargs: dict[str, Any] = {name: arrays[name] for name in TABLE_ARRAY_FIELDS}
        array_kwargs["sky_bounce_weights"] = arrays.get("sky_bounce_weights")
        if with_lines:
            record = metadata["line_products"]
            if not isinstance(record, Mapping) or set(record) != {
                "gas_absorption",
                "reference_reflectance",
            }:
                raise TableValueError(
                    "metadata['line_products'] must hold gas_absorption and reference_reflectance"
                )
            line_arrays: dict[str, Any] = {name: arrays[name] for name in LINE_ARRAY_FIELDS}
            array_kwargs["line_products"] = LineProducts(
                gas_absorption=record["gas_absorption"],
                reference_reflectance=record["reference_reflectance"],
                **line_arrays,
            )
        return cls(
            grid=grid,
            sky_bases=bases,
            two_way_resolved=metadata["two_way_resolved"],
            state=state,
            geometry=geometry,
            backend_name=metadata["backend_name"],
            backend_version=metadata["backend_version"],
            solar_label=metadata["solar_label"],
            solar_is_synthetic=metadata["solar_is_synthetic"],
            approximation=metadata["approximation"],
            **array_kwargs,
        )

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[FloatArray, dict[str, FloatArray], dict[str, Any]], AtmosphereTables],
        tuple[Any, ...],
    ]:
        """Pickle through the constructor (via :meth:`from_arrays_and_metadata`), so that
        unpickled tables are validated and immutable. A subclass is refused (it would come back
        as ``AtmosphereTables``)."""
        require_exact_type(self, AtmosphereTables)
        return (
            _rebuild_tables,
            (np.array(self.grid.wavelength_nm), dict(self.to_arrays()), self.to_metadata()),
        )

    def __setstate__(self, state: object) -> None:
        raise refuse_state_restore("AtmosphereTables")

    def __copy__(self) -> AtmosphereTables:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> AtmosphereTables:
        return self

    def content_hash(self) -> str:
        """SHA-256 hex digest of a canonical byte encoding of all content.

        Encoding (version tag ``orss.atmosphere.tables.v2``): every text is UTF-8 prefixed by
        its byte length (u64 big-endian); every array is its shape (u64 count of axes, then
        each extent) followed by its values as little-endian IEEE-754 float64 with ``-0.0``
        normalised to ``0.0``; every scalar is a little-endian float64; booleans are one byte.
        The order is:

        1. the tag text;
        2. the grid wavelengths (array);
        3. the nine arrays in :data:`TABLE_ARRAY_FIELDS` order (``solar_irradiance_toa``,
           ``direct_irradiance_normal``, ``sky_radiance_coeff``, ``transmittance_up``,
           ``transmittance_up_diffuse``, ``path_radiance``, ``spherical_albedo``,
           ``two_way_direct``, ``two_way_sky``);
        4. the basis count (u64 big-endian) and, for each basis, its name (text), its spec
           (text: ``json.dumps(spec, sort_keys=True, separators=(",", ":"))``) and its
           ``horizontal_irradiance_factor`` (float64);
        5. ``two_way_resolved`` and ``solar_is_synthetic`` (one byte each);
        6. the state fields (:meth:`AtmosphereState.canonical_bytes`);
        7. the geometry (:meth:`SunViewGeometry.canonical_bytes`: five float64, then the
           sensor altitude as a presence byte and, if present, a float64);
        8. ``backend_name``, ``backend_version``, ``solar_label`` and ``approximation`` (texts);
        9. with line products, their tag, text, scalar and arrays; with sky bounce weights, their
           tag and array.

        It does not depend on ``PYTHONHASHSEED``, the platform's byte order or the process.
        The value is computed once and kept (the tables are immutable).
        """
        cached = self._content_hash
        if cached is not None:
            return cached
        digest = hashlib.sha256()
        update_text(digest, _TABLES_HASH_TAG)
        update_array(digest, self.grid.wavelength_nm)
        for name in TABLE_ARRAY_FIELDS:
            update_array(digest, getattr(self, name))
        digest.update(struct.pack(">Q", len(self.sky_bases)))
        for name, spec_text, factor in self._basis_keys:
            update_text(digest, name)
            update_text(digest, spec_text)
            digest.update(pack_floats(factor))
        digest.update(b"\x01" if self.two_way_resolved else b"\x00")
        digest.update(b"\x01" if self.solar_is_synthetic else b"\x00")
        digest.update(self.state.canonical_bytes())
        digest.update(self.geometry.canonical_bytes())
        update_text(digest, self.backend_name)
        update_text(digest, self.backend_version)
        update_text(digest, self.solar_label)
        update_text(digest, self.approximation)
        if self.line_products is not None:
            # Appended, so that tables without line products keep their hash.
            update_text(digest, "line_products")
            update_text(digest, self.line_products.gas_absorption)
            digest.update(pack_floats(self.line_products.reference_reflectance))
            for name in LINE_ARRAY_FIELDS:
                update_array(digest, getattr(self.line_products, name))
        if self.sky_bounce_weights is not None:
            update_text(digest, "sky_bounce_weights")
            update_array(digest, self.sky_bounce_weights)
        result = digest.hexdigest()
        object.__setattr__(self, "_content_hash", result)
        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtmosphereTables):
            return NotImplemented
        return (
            self.grid == other.grid
            and all(np.array_equal(getattr(self, n), getattr(other, n)) for n in TABLE_ARRAY_FIELDS)
            and self._basis_keys == other._basis_keys
            and self.two_way_resolved == other.two_way_resolved
            and self.state == other.state
            and self.geometry == other.geometry
            and self.backend_name == other.backend_name
            and self.backend_version == other.backend_version
            and self.solar_label == other.solar_label
            and self.solar_is_synthetic == other.solar_is_synthetic
            and self.approximation == other.approximation
            and self.line_products == other.line_products
            and _same_weights(self.sky_bounce_weights, other.sky_bounce_weights)
        )

    def __hash__(self) -> int:
        return hash(self.content_hash())


# -------------------------------------------------------------------------- backends


@runtime_checkable
class Backend(Protocol):
    """An atmosphere code that turns a state and a geometry into tables.

    ``name`` and ``version`` identify the backend in cache keys and provenance: the tables
    must be a pure function of ``(name, version, state, geometry, grid)``, so any
    configuration that changes the output must change ``version``. A backend that supports
    only a sensor above the atmosphere must refuse a geometry whose ``sensor_altitude_m`` is
    not ``None``.
    """

    @property
    def name(self) -> str:
        """Backend name."""
        ...

    @property
    def version(self) -> str:
        """Backend version."""
        ...

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        """Compute the tables for ``state`` and ``geometry`` on ``grid``."""
        ...


@dataclass(frozen=True)
class NoAtmosphereBackend:
    """The no-atmosphere limit: the sun's beam arrives unattenuated and the sky is dark.

    Tables: ``E_dir = E_toa``, zero sky coefficients on one :class:`IsotropicSky` basis,
    ``T_dir = 1``, ``t_d = 0``, ``L_path = 0``, spherical albedo 0, approximation ``"none"``.
    The atmosphere state is accepted but ignored (there is no atmosphere), so the result
    depends on the geometry only through the Earth-Sun distance; the sensor altitude does not
    matter either, and any value is accepted.

    Equation: ``E_toa(lambda) = E_1AU(lambda) / d^2``, ``d`` in AU. This is the **only**
    place the Earth-Sun distance is applied: ``solar_1au`` is the spectrum at 1 AU.

    Attributes:
        solar_1au: the solar irradiance at 1 AU; brought onto the requested grid with
            :meth:`~orss.atmosphere.solar_irradiance.SolarSpectrum.on_grid` (so it must
            cover every bin of the grid, half a step beyond each end, if it is tabulated; an
            analytic Planck spectrum covers any grid).
    """

    solar_1au: SolarSpectrum

    def __post_init__(self) -> None:
        if not isinstance(self.solar_1au, SolarSpectrum):
            raise InvalidSolarSpectrumError(
                f"solar_1au must be a SolarSpectrum, got {type(self.solar_1au).__name__}"
            )

    @property
    def name(self) -> str:
        """``"no-atmosphere"``."""
        return "no-atmosphere"

    @property
    def version(self) -> str:
        """The algorithm version plus a digest of the solar spectrum, so that a different
        spectrum gives a different cache key."""
        return f"{_NO_ATMOSPHERE_ALGORITHM_VERSION}+{self.solar_1au.digest()[:12]}"

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        """Tables for the no-atmosphere limit on ``grid``.

        Raises:
            InvalidSolarSpectrumError: the solar spectrum does not cover the grid's bins.
            InvalidAtmosphereStateError, InvalidGeometryError: wrong argument types.
        """
        if not isinstance(state, AtmosphereState):
            raise InvalidAtmosphereStateError(
                f"state must be an AtmosphereState, got {type(state).__name__}"
            )
        if not isinstance(geometry, SunViewGeometry):
            raise InvalidGeometryError(
                f"geometry must be a SunViewGeometry, got {type(geometry).__name__}"
            )
        at_1au = self.solar_1au.on_grid(grid)
        toa = at_1au.values / geometry.earth_sun_distance_au**2
        n = grid.size
        return AtmosphereTables.from_simple_products(
            grid=grid,
            solar_irradiance_toa_w_m2_nm=toa,
            direct_irradiance_normal_w_m2_nm=toa,
            sky_bases=(IsotropicSky(),),
            sky_radiance_coeff_w_m2_sr_nm=np.zeros((1, n)),
            transmittance_up=np.ones(n),
            transmittance_up_diffuse=np.zeros(n),
            path_radiance_w_m2_sr_nm=np.zeros(n),
            spherical_albedo=np.zeros(n),
            state=state,
            geometry=geometry,
            backend_name=self.name,
            backend_version=self.version,
            solar_label=self.solar_1au.label,
            solar_is_synthetic=self.solar_1au.is_synthetic,
            approximation="none",
        )
