"""The atmosphere data model: state, geometry, sky bases, tables and the backend protocol.

These types are the contract between every atmosphere code (analytic, libRadtran, ...) and
the renderer. Per ADR-0001 the renderer produces per-pixel scene transfer ``K_dir`` (response
to a unit-irradiance sun) and ``K_sky,j`` (response to unit-radiance sky basis function
``j``). The at-sensor signal in band ``b`` is assembled afterwards as::

    S_b = integral SRF_b(lambda) * [ L_path + T_up * ( E_dir * K_dir
                                                      + sum_j E_sky,j * K_sky,j ) ] d lambda

:class:`AtmosphereTables` holds the atmosphere's side of that equation on one
:class:`~orss.core.SpectralGrid`. Everything here is immutable, validated at construction and
carries its unit in every numeric name.
"""

from __future__ import annotations

import hashlib
import math
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere.solar_irradiance import SolarSpectrum, _to_grid
from orss.core import SpectralGrid
from orss.errors import (
    InvalidAtmosphereStateError,
    InvalidGeometryError,
    InvalidSolarSpectrumError,
    TableConsistencyError,
    TableShapeError,
    TableValueError,
)

__all__ = [
    "AtmosphereState",
    "AtmosphereTables",
    "Backend",
    "IsotropicSky",
    "NoAtmosphereBackend",
    "SkyBasis",
    "SkyBasisBase",
    "SunViewGeometry",
]

FloatArray = NDArray[np.float64]

# Slack for the "never exceeds" consistency rules, relative to the larger value: a backend
# that forms T * E in floating point may land a few ulp above E when T is 1.
_CONSISTENCY_RTOL = 1e-12


def _real(
    name: str,
    value: object,
    lo: float,
    hi: float,
    *,
    lo_inclusive: bool,
    hi_inclusive: bool,
    error: type[InvalidAtmosphereStateError] | type[InvalidGeometryError],
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise error(f"{name} must be a real number, got {value!r}")
    number = float(value)
    left = "[" if lo_inclusive else "("
    right = "]" if hi_inclusive else ")"
    valid = f"{left}{lo:g}, {hi:g}{right}"
    if not math.isfinite(number):
        raise error(f"{name} must be finite and in {valid}, got {number!r}")
    below = number < lo if lo_inclusive else number <= lo
    above = number > hi if hi_inclusive else number >= hi
    if below or above:
        raise error(f"{name} must be in {valid}, got {number!r}")
    return number


@dataclass(frozen=True, slots=True)
class AtmosphereState:
    """The atmospheric state that the clear-sky tables depend on (besides geometry).

    There are deliberately no defaults: pressure and optical depth are site and day
    specific, and the aerosol shape parameters (Angstrom exponent, single-scattering albedo,
    asymmetry) have no single conventional value that is not a modelling choice; the caller
    should state them.

    Attributes:
        surface_pressure_hpa: surface pressure, hPa, in [300, 1100] (the range from the
            highest inhabited plateaus to deep low-pressure sea level).
        aod_550nm: aerosol optical depth at 550 nm, dimensionless, in [0, 5].
        angstrom_exponent: Angstrom exponent ``alpha`` of ``tau(lambda) = tau_550 *
            (lambda / 550 nm)^-alpha``, dimensionless, in [-0.5, 3].
        aerosol_single_scattering_albedo: aerosol single-scattering albedo, in [0, 1].
        aerosol_asymmetry: Henyey-Greenstein asymmetry parameter ``g``, strictly in (-1, 1).

    Raises:
        InvalidAtmosphereStateError: a value is not a finite real number in its range.
    """

    surface_pressure_hpa: float
    aod_550nm: float
    angstrom_exponent: float
    aerosol_single_scattering_albedo: float
    aerosol_asymmetry: float

    def __post_init__(self) -> None:
        err = InvalidAtmosphereStateError
        for name, lo, hi, lo_inc, hi_inc in (
            ("surface_pressure_hpa", 300.0, 1100.0, True, True),
            ("aod_550nm", 0.0, 5.0, True, True),
            ("angstrom_exponent", -0.5, 3.0, True, True),
            ("aerosol_single_scattering_albedo", 0.0, 1.0, True, True),
            ("aerosol_asymmetry", -1.0, 1.0, False, False),
        ):
            value = _real(
                name,
                getattr(self, name),
                lo,
                hi,
                lo_inclusive=lo_inc,
                hi_inclusive=hi_inc,
                error=err,
            )
            object.__setattr__(self, name, value)


def _unit_vector(zenith_deg: float, azimuth_deg: float) -> tuple[float, float, float]:
    """Unit vector (east, north, up) of a direction with the given zenith angle and azimuth
    (clockwise from north), in the local east-north-up frame."""
    zenith_rad = math.radians(zenith_deg)
    azimuth_rad = math.radians(azimuth_deg)
    return (
        math.sin(zenith_rad) * math.sin(azimuth_rad),
        math.sin(zenith_rad) * math.cos(azimuth_rad),
        math.cos(zenith_rad),
    )


@dataclass(frozen=True, slots=True)
class SunViewGeometry:
    """Sun and sensor directions at the scene, and the Earth-Sun distance.

    **Conventions.** Local frame east-north-up, z up. Azimuth is measured clockwise from
    north (north 0, east 90). ``solar_azimuth_deg`` is the direction *towards the sun*;
    ``view_azimuth_deg`` is the direction *from the scene towards the sensor*. Zenith angles
    are geometric (no atmospheric refraction). With ``s`` the unit vector towards the sun and
    ``v`` the unit vector towards the sensor::

        (east, north, up) = (sin z sin a, sin z cos a, cos z)

    Attributes:
        solar_zenith_deg: in [0, 90): the sun is above the horizon.
        solar_azimuth_deg: in [0, 360).
        view_zenith_deg: in [0, 90): the sensor is above the horizon of the scene; 0 is
            nadir viewing.
        view_azimuth_deg: in [0, 360).
        earth_sun_distance_au: in [0.97, 1.03] (the Earth's annual range is about 0.983 to
            1.017).

    Raises:
        InvalidGeometryError: a value is not a finite real number in its range.
    """

    solar_zenith_deg: float
    solar_azimuth_deg: float
    view_zenith_deg: float
    view_azimuth_deg: float
    earth_sun_distance_au: float

    def __post_init__(self) -> None:
        for name, lo, hi, hi_inc in (
            ("solar_zenith_deg", 0.0, 90.0, False),
            ("solar_azimuth_deg", 0.0, 360.0, False),
            ("view_zenith_deg", 0.0, 90.0, False),
            ("view_azimuth_deg", 0.0, 360.0, False),
            ("earth_sun_distance_au", 0.97, 1.03, True),
        ):
            value = _real(
                name,
                getattr(self, name),
                lo,
                hi,
                lo_inclusive=True,
                hi_inclusive=hi_inc,
                error=InvalidGeometryError,
            )
            object.__setattr__(self, name, value)

    @property
    def cos_solar_zenith(self) -> float:
        """Cosine of the solar zenith angle (> 0)."""
        return math.cos(math.radians(self.solar_zenith_deg))

    @property
    def cos_view_zenith(self) -> float:
        """Cosine of the view zenith angle (> 0)."""
        return math.cos(math.radians(self.view_zenith_deg))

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
        sun = _unit_vector(self.solar_zenith_deg, self.solar_azimuth_deg)
        view = _unit_vector(self.view_zenith_deg, self.view_azimuth_deg)
        dot = sum(a * b for a, b in zip(sun, view, strict=True))
        cross = (
            sun[1] * view[2] - sun[2] * view[1],
            sun[2] * view[0] - sun[0] * view[2],
            sun[0] * view[1] - sun[1] * view[0],
        )
        cross_norm = math.sqrt(sum(c * c for c in cross))
        return math.degrees(math.atan2(cross_norm, -dot))


@runtime_checkable
class SkyBasis(Protocol):
    """A dimensionless angular shape over the upper hemisphere.

    The sky radiance is ``L_sky(lambda, direction) = sum_j coeff_j(lambda) * basis_j(direction)``
    where ``direction`` is the direction *from which* the light arrives. A basis is a frozen
    value object; ``name`` must identify it completely (including any parameters), because
    the name is what enters :meth:`AtmosphereTables.content_hash`.
    """

    @property
    def name(self) -> str:
        """Stable identifier, unique to this basis and its parameters."""
        ...

    @property
    def horizontal_irradiance_factor(self) -> float:
        """``integral over the upper hemisphere of basis * cos(zenith) d(omega)``, in sr."""
        ...

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """Basis values (dimensionless) at the given directions; the arguments broadcast."""
        ...


class SkyBasisBase(ABC):
    """Optional abstract base for sky bases (the protocol is :class:`SkyBasis`)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier."""

    @property
    @abstractmethod
    def horizontal_irradiance_factor(self) -> float:
        """Hemispheric cosine-weighted integral, sr."""

    @abstractmethod
    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """Basis values at the given directions."""


@dataclass(frozen=True, slots=True)
class IsotropicSky(SkyBasisBase):
    """The isotropic basis: value 1 in every direction.

    ``horizontal_irradiance_factor = integral_0^{2 pi} integral_0^{pi/2} cos(z) sin(z) dz da
    = pi`` sr, so a sky radiance of ``L`` W m^-2 sr^-1 nm^-1 gives a horizontal irradiance
    ``pi L``.
    """

    @property
    def name(self) -> str:
        return "isotropic"

    @property
    def horizontal_irradiance_factor(self) -> float:
        return math.pi

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """Ones, broadcast to the common shape of the arguments.

        Args:
            zenith_deg: zenith angle of the direction, degrees, finite, in [0, 90].
            azimuth_deg: azimuth, degrees, finite (unused by this basis).

        Raises:
            InvalidGeometryError: a zenith outside [0, 90] or a non-finite angle.
        """
        zenith = np.asarray(zenith_deg, dtype=np.float64)
        azimuth = np.asarray(azimuth_deg, dtype=np.float64)
        if not (np.isfinite(zenith).all() and np.isfinite(azimuth).all()):
            raise InvalidGeometryError("zenith_deg and azimuth_deg must be finite")
        if ((zenith < 0.0) | (zenith > 90.0)).any():
            raise InvalidGeometryError(
                "zenith_deg must be in [0, 90] for an upper-hemisphere basis"
            )
        return np.ones(np.broadcast_shapes(zenith.shape, azimuth.shape), dtype=np.float64)


def _frozen(name: str, value: ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    """A private read-only float64 copy of ``value``, checked to be finite and of ``shape``."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TableValueError(f"{name} must be an array of real numbers: {exc}") from exc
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


@dataclass(frozen=True, eq=False, kw_only=True)
class AtmosphereTables:
    """The atmosphere's side of the ADR-0001 assembly equation, on one spectral grid.

    Every array is read-only float64 of length ``grid.size`` (``(n_bases, n)`` for the sky
    arrays) and is a private copy of the argument.

    Attributes:
        grid: wavelength grid, nm, shared by all arrays.
        solar_irradiance_toa_w_m2_nm: extraterrestrial irradiance at the actual Earth-Sun
            distance on a plane normal to the beam, W m^-2 nm^-1, >= 0.
        direct_irradiance_normal_w_m2_nm: ``E_dir``, direct beam at the surface on a plane
            normal to the beam, W m^-2 nm^-1, in [0, toa].
        sky_bases: the angular basis objects ``basis_j``.
        sky_radiance_coeff_w_m2_sr_nm: ``coeff``, shape ``(n_bases, n)``, W m^-2 sr^-1 nm^-1,
            >= 0, so that ``L_sky(lambda, direction) = sum_j coeff[j] * basis_j(direction)``.
        transmittance_up: ``T_up``, direct transmittance from the surface to the sensor along
            the view path, fraction in [0, 1].
        path_radiance_w_m2_sr_nm: ``L_path`` for this sun-view geometry, W m^-2 sr^-1 nm^-1,
            >= 0.
        spherical_albedo: atmospheric spherical albedo, fraction in [0, 1].
        two_way_direct_w_m2_nm: the backend's own ``T_up * E_dir``, W m^-2 nm^-1, in
            [0, E_dir].
        two_way_sky_w_m2_sr_nm: the backend's own ``T_up * coeff[j]``, shape ``(n_bases, n)``,
            W m^-2 sr^-1 nm^-1, in [0, coeff].
        two_way_resolved: True if the backend formed the two-way products at higher spectral
            resolution than ``grid`` (needed when gas absorption lines are narrower than the
            grid), False if they are plain products of the tabulated values.
        state: the atmosphere state the tables were computed for.
        geometry: the sun-view geometry.
        backend_name: name of the backend that produced the tables.
        backend_version: its version (the content of the tables must be a function of name,
            version, state, geometry and grid).

    The two-way products are stored, not computed here: a line-resolving backend must form
    ``T_up * E_dir`` at its own resolution *before* averaging to ``grid``, because the average
    of a product is not the product of averages (0.6 % at 95 % mean transmittance, 29 % at
    50 %, ADR-0001). Use :meth:`from_simple_products` when there is no line structure.

    The "never exceeds" rules (``E_dir <= toa``, two-way <= un-attenuated) tolerate a relative
    excess of 1e-12 for floating-point rounding.

    Raises:
        TableShapeError: an array has the wrong shape, or ``sky_bases`` and the coefficient
            rows differ in number.
        TableValueError: an array is not real, not finite, negative, or outside [0, 1] where
            a fraction is required; ``sky_bases`` holds a non-basis; text fields are empty.
        TableConsistencyError: ``E_dir`` exceeds ``toa``, or a two-way product exceeds its
            un-attenuated counterpart.
    """

    grid: SpectralGrid
    solar_irradiance_toa_w_m2_nm: FloatArray
    direct_irradiance_normal_w_m2_nm: FloatArray
    sky_bases: tuple[SkyBasis, ...]
    sky_radiance_coeff_w_m2_sr_nm: FloatArray
    transmittance_up: FloatArray
    path_radiance_w_m2_sr_nm: FloatArray
    spherical_albedo: FloatArray
    two_way_direct_w_m2_nm: FloatArray
    two_way_sky_w_m2_sr_nm: FloatArray
    two_way_resolved: bool
    state: AtmosphereState
    geometry: SunViewGeometry
    backend_name: str
    backend_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.grid, SpectralGrid):
            raise TableValueError(f"grid must be a SpectralGrid, got {type(self.grid).__name__}")
        if not isinstance(self.state, AtmosphereState):
            raise TableValueError("state must be an AtmosphereState")
        if not isinstance(self.geometry, SunViewGeometry):
            raise TableValueError("geometry must be a SunViewGeometry")
        if not isinstance(self.two_way_resolved, bool):
            raise TableValueError("two_way_resolved must be a bool")
        for name in ("backend_name", "backend_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TableValueError(f"{name} must be a non-empty string, got {value!r}")
        bases = tuple(self.sky_bases)
        if not all(isinstance(b, SkyBasis) for b in bases):
            raise TableValueError("sky_bases must contain only sky basis objects")
        object.__setattr__(self, "sky_bases", bases)

        n = self.grid.size
        k = len(bases)
        vector = (n,)
        matrix = (k, n)
        toa = _frozen("solar_irradiance_toa_w_m2_nm", self.solar_irradiance_toa_w_m2_nm, vector)
        direct = _frozen(
            "direct_irradiance_normal_w_m2_nm", self.direct_irradiance_normal_w_m2_nm, vector
        )
        coeff = _frozen("sky_radiance_coeff_w_m2_sr_nm", self.sky_radiance_coeff_w_m2_sr_nm, matrix)
        t_up = _frozen("transmittance_up", self.transmittance_up, vector)
        path = _frozen("path_radiance_w_m2_sr_nm", self.path_radiance_w_m2_sr_nm, vector)
        albedo = _frozen("spherical_albedo", self.spherical_albedo, vector)
        two_direct = _frozen("two_way_direct_w_m2_nm", self.two_way_direct_w_m2_nm, vector)
        two_sky = _frozen("two_way_sky_w_m2_sr_nm", self.two_way_sky_w_m2_sr_nm, matrix)

        _require_non_negative("solar_irradiance_toa_w_m2_nm", toa)
        _require_non_negative("direct_irradiance_normal_w_m2_nm", direct)
        _require_non_negative("sky_radiance_coeff_w_m2_sr_nm", coeff)
        _require_fraction("transmittance_up", t_up)
        _require_non_negative("path_radiance_w_m2_sr_nm", path)
        _require_fraction("spherical_albedo", albedo)
        _require_non_negative("two_way_direct_w_m2_nm", two_direct)
        _require_non_negative("two_way_sky_w_m2_sr_nm", two_sky)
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
        for name, array in (
            ("solar_irradiance_toa_w_m2_nm", toa),
            ("direct_irradiance_normal_w_m2_nm", direct),
            ("sky_radiance_coeff_w_m2_sr_nm", coeff),
            ("transmittance_up", t_up),
            ("path_radiance_w_m2_sr_nm", path),
            ("spherical_albedo", albedo),
            ("two_way_direct_w_m2_nm", two_direct),
            ("two_way_sky_w_m2_sr_nm", two_sky),
        ):
            object.__setattr__(self, name, array)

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
        path_radiance_w_m2_sr_nm: ArrayLike,
        spherical_albedo: ArrayLike,
        state: AtmosphereState,
        geometry: SunViewGeometry,
        backend_name: str,
        backend_version: str,
    ) -> AtmosphereTables:
        """Build tables whose two-way products are the element-wise products
        ``T_up * E_dir`` and ``T_up * coeff[j]`` of the tabulated values, with
        ``two_way_resolved = False``. For backends with no spectral line structure.

        Raises:
            TableShapeError, TableValueError, TableConsistencyError: as for the constructor.
        """
        try:
            t_up = np.asarray(transmittance_up, dtype=np.float64)
            two_direct = np.asarray(direct_irradiance_normal_w_m2_nm, dtype=np.float64) * t_up
            two_sky = np.asarray(sky_radiance_coeff_w_m2_sr_nm, dtype=np.float64) * t_up
        except (TypeError, ValueError) as exc:
            raise TableShapeError(f"could not form the two-way products: {exc}") from exc
        return cls(
            grid=grid,
            solar_irradiance_toa_w_m2_nm=solar_irradiance_toa_w_m2_nm,  # type: ignore[arg-type]
            direct_irradiance_normal_w_m2_nm=direct_irradiance_normal_w_m2_nm,  # type: ignore[arg-type]
            sky_bases=sky_bases,
            sky_radiance_coeff_w_m2_sr_nm=sky_radiance_coeff_w_m2_sr_nm,  # type: ignore[arg-type]
            transmittance_up=transmittance_up,  # type: ignore[arg-type]
            path_radiance_w_m2_sr_nm=path_radiance_w_m2_sr_nm,  # type: ignore[arg-type]
            spherical_albedo=spherical_albedo,  # type: ignore[arg-type]
            two_way_direct_w_m2_nm=two_direct,
            two_way_sky_w_m2_sr_nm=two_sky,
            two_way_resolved=False,
            state=state,
            geometry=geometry,
            backend_name=backend_name,
            backend_version=backend_version,
        )

    def diffuse_horizontal_irradiance_w_m2_nm(self) -> FloatArray:
        """Diffuse (sky) irradiance on a horizontal plane, W m^-2 nm^-1, shape ``(n,)``.

        ``E_diff(lambda) = sum_j coeff[j](lambda) * F_j`` with ``F_j`` the basis's
        ``horizontal_irradiance_factor`` (sr).
        """
        factors = np.array([b.horizontal_irradiance_factor for b in self.sky_bases], dtype=float)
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

    def content_hash(self) -> str:
        """SHA-256 hex digest of a canonical byte encoding of all content.

        Encoding (version tag ``orss.atmosphere.tables.v1``): every text is UTF-8 prefixed by
        its byte length (u64 big-endian); every array is its shape (u64 count of axes, then
        each extent) followed by its values as little-endian IEEE-754 float64 with ``-0.0``
        normalised to ``0.0``; every scalar is a little-endian float64; booleans are one byte.
        The order is: grid, the eight arrays in field order, basis count and names, the
        ``two_way_resolved`` flag, state fields, geometry fields, backend name and version.
        It does not depend on ``PYTHONHASHSEED``, the platform's byte order or the process.
        """
        digest = hashlib.sha256()

        def text(value: str) -> None:
            raw = value.encode("utf-8")
            digest.update(struct.pack(">Q", len(raw)))
            digest.update(raw)

        def array(value: FloatArray) -> None:
            digest.update(struct.pack(">Q", value.ndim))
            for extent in value.shape:
                digest.update(struct.pack(">Q", extent))
            digest.update((value + 0.0).astype("<f8").tobytes(order="C"))

        text("orss.atmosphere.tables.v1")
        array(self.grid.wavelength_nm)
        for name in _ARRAY_FIELDS:
            array(getattr(self, name))
        digest.update(struct.pack(">Q", len(self.sky_bases)))
        for basis in self.sky_bases:
            text(basis.name)
        digest.update(b"\x01" if self.two_way_resolved else b"\x00")
        for group in (self.state, self.geometry):
            for f in fields(group):
                digest.update(struct.pack("<d", getattr(group, f.name) + 0.0))
        text(self.backend_name)
        text(self.backend_version)
        return digest.hexdigest()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtmosphereTables):
            return NotImplemented
        return (
            self.grid == other.grid
            and all(np.array_equal(getattr(self, n), getattr(other, n)) for n in _ARRAY_FIELDS)
            and self.sky_bases == other.sky_bases
            and self.two_way_resolved == other.two_way_resolved
            and self.state == other.state
            and self.geometry == other.geometry
            and self.backend_name == other.backend_name
            and self.backend_version == other.backend_version
        )

    def __hash__(self) -> int:
        return hash(self.content_hash())


_ARRAY_FIELDS = (
    "solar_irradiance_toa_w_m2_nm",
    "direct_irradiance_normal_w_m2_nm",
    "sky_radiance_coeff_w_m2_sr_nm",
    "transmittance_up",
    "path_radiance_w_m2_sr_nm",
    "spherical_albedo",
    "two_way_direct_w_m2_nm",
    "two_way_sky_w_m2_sr_nm",
)


@runtime_checkable
class Backend(Protocol):
    """An atmosphere code that turns a state and a geometry into tables.

    ``name`` and ``version`` identify the backend in cache keys and provenance: the tables
    must be a pure function of ``(name, version, state, geometry, grid)``, so any
    configuration that changes the output must change ``version``.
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
    ``T_up = 1``, ``L_path = 0``, spherical albedo 0. The atmosphere state is accepted but
    ignored (there is no atmosphere), so the result depends on the geometry only through the
    Earth-Sun distance.

    Equation: ``E_toa(lambda) = E_1AU(lambda) / d^2``, ``d`` in AU.

    Attributes:
        solar_1au: the solar irradiance at 1 AU; resampled onto the requested grid with the
            rule of :func:`~orss.atmosphere.solar_irradiance.solar_irradiance_from_arrays`.
            Its grid must span the requested grid.
    """

    solar_1au: SolarSpectrum

    @property
    def name(self) -> str:
        return "no-atmosphere"

    @property
    def version(self) -> str:
        """``"1"`` plus a digest of the solar spectrum, so that a different spectrum gives a
        different cache key."""
        digest = hashlib.sha256()
        digest.update(self.solar_1au.label.encode("utf-8"))
        digest.update(self.solar_1au.spectrum.grid.wavelength_nm.astype("<f8").tobytes())
        digest.update(self.solar_1au.spectrum.values.astype("<f8").tobytes())
        return f"1+{digest.hexdigest()[:12]}"

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        """Tables for the no-atmosphere limit on ``grid``.

        Raises:
            InvalidSolarSpectrumError: the solar spectrum does not span ``grid``.
        """
        source = self.solar_1au.spectrum
        if source.grid.start_nm > grid.start_nm or source.grid.stop_nm < grid.stop_nm:
            raise InvalidSolarSpectrumError(
                f"the solar spectrum spans {source.grid.start_nm!r}-{source.grid.stop_nm!r} nm "
                f"but the grid spans {grid.start_nm!r}-{grid.stop_nm!r} nm"
            )
        at_1au = source if source.grid == grid else _to_grid(source, grid)
        toa = at_1au.values / geometry.earth_sun_distance_au**2
        n = grid.size
        return AtmosphereTables.from_simple_products(
            grid=grid,
            solar_irradiance_toa_w_m2_nm=toa,
            direct_irradiance_normal_w_m2_nm=toa,
            sky_bases=(IsotropicSky(),),
            sky_radiance_coeff_w_m2_sr_nm=np.zeros((1, n)),
            transmittance_up=np.ones(n),
            path_radiance_w_m2_sr_nm=np.zeros(n),
            spherical_albedo=np.zeros(n),
            state=state,
            geometry=geometry,
            backend_name=self.name,
            backend_version=self.version,
        )
