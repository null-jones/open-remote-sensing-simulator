"""Analytic clear-sky atmosphere backend (a preview): single scattering, no gas absorption.

The default backend is :func:`orss.atmosphere.discrete_ordinates.default_backend`; ask for
this one explicitly, for previews and tests.

The atmosphere is one homogeneous, plane-parallel layer that contains molecules (Rayleigh
scattering) and aerosol (Angstrom extinction law, Henyey-Greenstein phase function) and
scatters but does not otherwise absorb light, except for the aerosol's own absorption. Light is
scattered at most once. The model is meant for tests, previews and the first validation suite;
``docs/science/physics/atmosphere.md`` derives every equation and lists what it leaves out (gas
absorption, multiple scattering, polarisation, sky anisotropy, adjacency, refraction,
sphericity).

Notation: ``lambda`` wavelength; ``mu0 = cos(solar zenith)``; ``mu = cos(view zenith)``;
``Theta`` scattering angle; ``E0`` extraterrestrial irradiance on a plane normal to the beam at
the actual Earth-Sun distance; ``tau`` total optical depth; ``omega`` single-scattering albedo
of the layer; ``P`` its phase function, normalised so that ``(1 / 4 pi)`` times the integral
over the sphere is 1.

The model is valid only for thin layers and moderate angles; :class:`AnalyticBackend` raises
:class:`~orss.errors.OutsideAnalyticValidityError` outside the limits
:data:`MAX_SLANT_OPTICAL_DEPTH`, :data:`MAX_ZENITH_DEG`, :data:`MAX_ABS_ASYMMETRY` and the
wavelength range of the Rayleigh fit. Those are refusal limits, not accuracy guarantees: see
the class docstring of :class:`AnalyticBackend` for the measured accuracy.

Every public function checks its arguments against the range in its docstring and raises
:class:`~orss.errors.InvalidAnalyticArgumentError` (naming the argument and the valid range)
rather than returning NaN or infinity.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import chebyshev
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike, NDArray
from scipy.special import ellipe

from orss._site import doc_url
from orss.atmosphere._common import real_scalar
from orss.atmosphere.aerosol import measured_optical_depth, spectral_value
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    IsotropicSky,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.core import SpectralGrid
from orss.errors import (
    InvalidAnalyticArgumentError,
    InvalidAtmosphereStateError,
    OutsideAnalyticValidityError,
)

__all__ = [
    "MAX_ABS_ASYMMETRY",
    "MAX_SLANT_OPTICAL_DEPTH",
    "MAX_WAVELENGTH_NM",
    "MAX_ZENITH_DEG",
    "MIN_WAVELENGTH_NM",
    "RAYLEIGH_SECOND_MOMENT",
    "AnalyticBackend",
    "LayerOptics",
    "aerosol_optical_depth",
    "diffuse_horizontal_irradiance",
    "diffuse_radiance_downward",
    "diffuse_upward_transmittance",
    "direct_irradiance",
    "henyey_greenstein_phase_function",
    "layer_optics",
    "path_radiance",
    "rayleigh_optical_depth",
    "rayleigh_phase_function",
    "spherical_albedo",
    "state_aerosol_optical_depth",
    "state_asymmetry",
    "state_single_scattering_albedo",
    "upward_transmittance",
]

FloatArray = NDArray[np.float64]

#: Reference pressure of the Rayleigh fit, hPa (1 mb = 1 hPa).
REFERENCE_PRESSURE_HPA = 1013.25
#: Largest slant optical depth ``tau / cos(zenith)`` the backend accepts, at any wavelength.
MAX_SLANT_OPTICAL_DEPTH = 1.0
#: Largest solar or view zenith angle the backend accepts, degrees (plane-parallel air mass
#: ``sec z`` exceeds a spherical-shell value by about 1 % there; see
#: docs/science/physics/atmosphere.md).
MAX_ZENITH_DEG = 70.0
#: Largest magnitude of the aerosol asymmetry parameter the angular quadratures are verified
#: for (spherical albedo and diffuse irradiance agree with brute-force integration to better
#: than 1e-7 relative for every ``|g| <= 0.999``; see docs/science/physics/atmosphere.md). The data
#: model allows any ``g`` in (-1, 1); the backend refuses the rest.
MAX_ABS_ASYMMETRY = 0.999
#: Wavelength range accepted by the backend, nm. The Rayleigh fit is stated for 250-1000 nm
#: (to 0.05 %); above 1000 nm it is an extrapolation whose absolute error is below 3e-5 (10.1 %
#: above a first-principles calculation at 2600 nm).
MIN_WAVELENGTH_NM = 250.0
MAX_WAVELENGTH_NM = 2600.0

# Bodhaine et al. (1999), Eq. (30): tau_R(sea level, 45 N, 1013.25 mb, 360 ppm CO2) with
# lambda in micrometres.
_BWDS_PREFACTOR = 0.0021520
_BWDS_A = 1.0455996
_BWDS_B = -341.29061  # coefficient of lambda^-2 in the numerator
_BWDS_C = -0.90230850  # coefficient of lambda^2 in the numerator
_BWDS_D = 0.0027059889  # coefficient of lambda^-2 in the denominator
_BWDS_E = -85.968563  # coefficient of lambda^2 in the denominator

_ANGSTROM_REFERENCE_NM = 550.0

#: Second Legendre moment of the molecular phase function with depolarisation (dry air,
#: depolarisation factor about 0.028): ``0.1 (1 - d) / (1 + d / 2)``. Without it, 0.1.
RAYLEIGH_SECOND_MOMENT = 0.096
# P_R = A + B cos^2(Theta) = 1 + 5 chi_2 P_2(cos Theta).
_RAYLEIGH_A = 1.0 - 2.5 * RAYLEIGH_SECOND_MOMENT
_RAYLEIGH_B = 7.5 * RAYLEIGH_SECOND_MOMENT

# Estimated shortfall of the single-scattering path radiance against a scalar multiple-scattering
# solver, (slant optical depth, percent low), for the accuracy note of the tables. An envelope of
# the reference cases in docs/science/physics/atmosphere.md section 5, linear in between; not a
# bound.
_PATH_BIAS_SLANT = (0.0, 0.03, 0.08, 0.23, 0.34, 0.69, 0.98)
_PATH_BIAS_PERCENT = (0.0, 6.0, 11.0, 21.0, 31.0, 52.0, 64.0)

# Default quadrature: Gauss-Legendre panels graded geometrically towards the sun's cosine.
_DEFAULT_NODES_PER_PANEL = 8
_DEFAULT_REFINEMENTS = 20
_DEFAULT_ALBEDO_NODES = 6
_DEFAULT_ALBEDO_REFINEMENTS = 14
_DEFAULT_INTERPOLATION_NODES = 32
_MAX_INTERPOLATION_DOUBLINGS = 2
_INTERPOLATION_TAIL_TOLERANCE = 1e-9
_DEFAULT_ALBEDO_DIAGONAL_REFINEMENTS = 14
_ALBEDO_CHUNK = 128


def _wavelength_array(wavelength_nm: ArrayLike) -> FloatArray:
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    if not np.isfinite(wavelength).all():
        raise OutsideAnalyticValidityError("wavelength_nm must be finite")
    if ((wavelength < MIN_WAVELENGTH_NM) | (wavelength > MAX_WAVELENGTH_NM)).any():
        raise OutsideAnalyticValidityError(
            f"wavelength_nm must be in [{MIN_WAVELENGTH_NM:g}, {MAX_WAVELENGTH_NM:g}] nm, the "
            f"range of the Rayleigh fit and its extrapolation; got values from "
            f"{float(wavelength.min())!r} to {float(wavelength.max())!r}"
        )
    return wavelength


def _scalar(
    name: str,
    value: object,
    *,
    lo: float | None,
    hi: float | None,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    """A finite real scalar in a range, or :class:`InvalidAnalyticArgumentError`."""
    return real_scalar(
        name,
        value,
        lo=lo,
        hi=hi,
        lo_inclusive=lo_inclusive,
        hi_inclusive=hi_inclusive,
        error=InvalidAnalyticArgumentError,
    )


def _range_text(lo: float | None, hi: float | None, lo_inclusive: bool, hi_inclusive: bool) -> str:
    left = "(-inf" if lo is None else f"{'[' if lo_inclusive else '('}{lo:g}"
    right = "inf)" if hi is None else f"{hi:g}{']' if hi_inclusive else ')'}"
    return f"{left}, {right}"


def _array(
    name: str,
    value: ArrayLike,
    *,
    lo: float | None = 0.0,
    hi: float | None = None,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> FloatArray:
    """A finite float64 array whose every element lies in a range, or
    :class:`InvalidAnalyticArgumentError` naming ``name`` and the range."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidAnalyticArgumentError(
            f"{name} must be an array of real numbers: {exc}"
        ) from exc
    valid = _range_text(lo, hi, lo_inclusive, hi_inclusive)
    if not np.isfinite(array).all():
        raise InvalidAnalyticArgumentError(
            f"{name} must be finite and in {valid}, found NaN or inf"
        )
    below = np.zeros(array.shape, dtype=bool)
    above = np.zeros(array.shape, dtype=bool)
    if lo is not None:
        below = array < lo if lo_inclusive else array <= lo
    if hi is not None:
        above = array > hi if hi_inclusive else array >= hi
    bad = below | above
    if bad.any():
        raise InvalidAnalyticArgumentError(
            f"{name} must be in {valid}, got {float(array[bad].flat[0])!r}"
            + (f" (and {int(bad.sum()) - 1} more)" if bad.sum() > 1 else "")
        )
    return array


def _same_shape(**arrays: FloatArray) -> None:
    """Raise :class:`InvalidAnalyticArgumentError` unless the arrays broadcast together."""
    try:
        np.broadcast_shapes(*(a.shape for a in arrays.values()))
    except ValueError as exc:
        shapes = ", ".join(f"{k}{v.shape}" for k, v in arrays.items())
        raise InvalidAnalyticArgumentError(
            f"arguments must have the same shape (or broadcast): {shapes}"
        ) from exc


def _positive_integer(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < minimum:
        raise InvalidAnalyticArgumentError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _require_verified_asymmetry(asymmetry: float) -> None:
    """Refuse an aerosol asymmetry outside the range the angular quadratures are verified for."""
    if abs(asymmetry) > MAX_ABS_ASYMMETRY:
        raise OutsideAnalyticValidityError(
            f"aerosol_asymmetry must be in [-{MAX_ABS_ASYMMETRY:g}, {MAX_ABS_ASYMMETRY:g}] for the "
            "analytic backend (the angular quadratures are verified by brute-force integration "
            f"only inside that range), got {asymmetry!r}"
        )


def rayleigh_optical_depth(wavelength_nm: ArrayLike, surface_pressure_hpa: float) -> FloatArray:
    """Rayleigh (molecular scattering) optical depth of the whole atmosphere above the surface.

    Equation (Bodhaine et al. 1999, Eq. 30, with ``x = lambda`` in micrometres)::

        tau_R(x, P0) = 0.0021520 * (1.0455996 - 341.29061 x^-2 - 0.90230850 x^2)
                                 / (1 + 0.0027059889 x^-2 - 85.968563 x^2)

    for dry air with 360 ppm CO2 at sea level, 1013.25 hPa and 45 degrees latitude, scaled
    linearly with the column of air, which is proportional to pressure at fixed gravity and
    composition::

        tau_R(x, P) = tau_R(x, P0) * P / 1013.25 hPa

    The variation of gravity with latitude and height (Bodhaine et al. Eqs. 9-11) is not
    modelled: it is at most about 0.5 % over the globe.

    Args:
        wavelength_nm: wavelength, nm, finite, in [250, 2600]; scalar or array.
        surface_pressure_hpa: surface pressure, hPa, finite and >= 0.

    Returns:
        Optical depth, dimensionless, same shape as ``wavelength_nm``.

    Validity: **the fit is stated for 250-1000 nm**: it reproduces the cross-section data of
    the paper to better than 0.01 % over 250-850 nm and better than 0.05 % to 1000 nm. Above
    1000 nm up to the 2600 nm limit of this function it is an **extrapolation**: the paper
    states no accuracy there, and the fit overestimates a first-principles calculation by up to
    about 9 % at 2500 nm. The absolute error is negligible, because beyond 1000 nm the optical
    depth is below 0.0087 and falls steeply (values at 1013.25 hPa: 0.00864 at 1000 nm,
    0.00132 at 1600 nm, 0.000238 at 2500 nm; an absolute error of about 2e-5 at 2500 nm).

    Raises:
        OutsideAnalyticValidityError: a wavelength outside [250, 2600] nm or non-finite.
        InvalidAtmosphereStateError: ``surface_pressure_hpa`` negative or non-finite.

    Reference: B. A. Bodhaine, N. B. Wood, E. G. Dutton and J. R. Slusser, "On Rayleigh optical
    depth calculations", J. Atmos. Oceanic Technol. 16, 1854-1861 (1999),
    doi:10.1175/1520-0426(1999)016<1854:ORODC>2.0.CO;2.
    """
    if not math.isfinite(surface_pressure_hpa) or surface_pressure_hpa < 0.0:
        raise InvalidAtmosphereStateError(
            f"surface_pressure_hpa must be finite and >= 0, got {surface_pressure_hpa}"
        )
    x = _wavelength_array(wavelength_nm) * 1e-3
    x2 = x * x
    numerator = _BWDS_A + _BWDS_B / x2 + _BWDS_C * x2
    denominator = 1.0 + _BWDS_D / x2 + _BWDS_E * x2
    tau_ref: FloatArray = _BWDS_PREFACTOR * numerator / denominator
    return tau_ref * (surface_pressure_hpa / REFERENCE_PRESSURE_HPA)


def aerosol_optical_depth(
    wavelength_nm: ArrayLike, aod_550nm: float, angstrom_exponent: float
) -> FloatArray:
    """Aerosol extinction optical depth by the Angstrom law.

    Equation: ``tau_a(lambda) = AOD_550 * (lambda / 550 nm)^(-alpha)``.

    Args:
        wavelength_nm: wavelength, nm, finite and > 0.
        aod_550nm: optical depth at 550 nm, dimensionless, >= 0.
        angstrom_exponent: ``alpha``, dimensionless (typically 0 to 2.5).

    Returns:
        Extinction optical depth, dimensionless, same shape as ``wavelength_nm``.

    Validity: an empirical power law, good to within a few tens of percent over 400-2500 nm
    for a single aerosol mode; real aerosol spectra curve.

    Raises:
        InvalidAnalyticArgumentError: a wavelength not finite and > 0, ``aod_550nm`` not
            finite and >= 0, or ``angstrom_exponent`` not finite.

    Reference: none consulted; the law is the standard empirical aerosol parameterisation.
    """
    wavelength = _array("wavelength_nm", wavelength_nm, lo=0.0, lo_inclusive=False)
    aod = _scalar("aod_550nm", aod_550nm, lo=0.0, hi=None)
    alpha = _scalar("angstrom_exponent", angstrom_exponent, lo=None, hi=None)
    result: FloatArray = aod * (wavelength / _ANGSTROM_REFERENCE_NM) ** (-alpha)
    return result


def state_aerosol_optical_depth(wavelength_nm: ArrayLike, state: AtmosphereState) -> FloatArray:
    """Aerosol optical depth of ``state`` at ``wavelength_nm``: from its measurements where it
    holds them (:func:`orss.atmosphere.aerosol.measured_optical_depth`), else
    :func:`aerosol_optical_depth` of its optical depth at 550 nm and Angstrom exponent."""
    if state.aod_measured is None:
        return aerosol_optical_depth(wavelength_nm, state.aod_550nm, state.angstrom_exponent)
    return measured_optical_depth(_wavelength_array(wavelength_nm), state.aod_measured)


def rayleigh_phase_function(scattering_angle_deg: ArrayLike) -> FloatArray:
    """Rayleigh phase function for unpolarised light.

    Equation: ``P_R(Theta) = 1 + 5 chi_2 P_2(cos Theta) = 0.76 + 0.72 cos^2 Theta`` with
    ``chi_2 =`` :data:`RAYLEIGH_SECOND_MOMENT`, normalised so that
    ``(1 / 4 pi) * integral over the sphere = 1``. Dimensionless.

    Args:
        scattering_angle_deg: scattering angle, degrees.

    Validity: the depolarisation of air is one constant, its variation with wavelength (below
    1 percent in the phase function) is ignored.

    Raises:
        InvalidAnalyticArgumentError: an angle that is not finite.

    Reference: B. A. Bodhaine et al. (1999) discuss the depolarisation (King) factor; the value
    0.096 was not read from a source. The normalisation is verified by quadrature.
    """
    angle = _array("scattering_angle_deg", scattering_angle_deg, lo=None)
    cos_theta = np.cos(np.radians(angle))
    result: FloatArray = _RAYLEIGH_A + _RAYLEIGH_B * cos_theta * cos_theta
    return result


def henyey_greenstein_phase_function(
    scattering_angle_deg: ArrayLike, asymmetry: float
) -> FloatArray:
    """Henyey-Greenstein phase function.

    Equation: ``P_HG(Theta) = (1 - g^2) / (1 + g^2 - 2 g cos Theta)^(3/2)``, normalised so that
    ``(1 / 4 pi) * integral over the sphere = 1`` and the mean of ``cos Theta`` is ``g``.

    Args:
        scattering_angle_deg: scattering angle, degrees.
        asymmetry: ``g``, dimensionless, strictly in (-1, 1).

    Validity: a one-parameter empirical shape; it has no rainbow or glory, and real aerosol
    backscatter is typically larger than the HG value for the same ``g``.

    Reference: L. G. Henyey and J. L. Greenstein, "Diffuse radiation in the galaxy",
    Astrophys. J. 93, 70-83 (1941), doi:10.1086/144246 (the DOI resolves; the paper itself was not
    read: the equation is tested for normalisation and asymmetry).

    Raises:
        InvalidAnalyticArgumentError: ``asymmetry`` not in (-1, 1) (at ``g = 1`` the
            expression divides by zero in the forward direction) or an angle not finite.
    """
    g = _scalar("asymmetry", asymmetry, lo=-1.0, hi=1.0, lo_inclusive=False, hi_inclusive=False)
    angle = _array("scattering_angle_deg", scattering_angle_deg, lo=None)
    cos_theta = np.cos(np.radians(angle))
    denominator = 1.0 + g * g - 2.0 * g * cos_theta
    result: FloatArray = (1.0 - g * g) / (denominator * np.sqrt(denominator))
    return result


@dataclass(frozen=True, slots=True)
class LayerOptics:
    """The optical properties of the layer at each wavelength of a grid.

    Attributes:
        tau_rayleigh: Rayleigh optical depth (all scattering), dimensionless, >= 0.
        tau_aerosol: aerosol extinction optical depth (scattering plus absorption), >= 0.
        aerosol_single_scattering_albedo: ``omega_a``, in [0, 1].
        aerosol_asymmetry: Henyey-Greenstein ``g``, in (-1, 1).

    Raises:
        InvalidAnalyticArgumentError: on construction, a value outside the ranges above, or
            arrays that are not 1-D of the same length.
    """

    tau_rayleigh: FloatArray
    tau_aerosol: FloatArray
    aerosol_single_scattering_albedo: float
    aerosol_asymmetry: float

    def __post_init__(self) -> None:
        tau_r = _array("tau_rayleigh", self.tau_rayleigh)
        tau_a = _array("tau_aerosol", self.tau_aerosol)
        if tau_r.ndim != 1 or tau_r.shape != tau_a.shape:
            raise InvalidAnalyticArgumentError(
                "tau_rayleigh and tau_aerosol must be 1-D arrays of the same length, got shapes "
                f"{tau_r.shape} and {tau_a.shape}"
            )
        omega_a = _scalar(
            "aerosol_single_scattering_albedo",
            self.aerosol_single_scattering_albedo,
            lo=0.0,
            hi=1.0,
        )
        g = _scalar(
            "aerosol_asymmetry",
            self.aerosol_asymmetry,
            lo=-1.0,
            hi=1.0,
            lo_inclusive=False,
            hi_inclusive=False,
        )
        object.__setattr__(self, "tau_rayleigh", tau_r)
        object.__setattr__(self, "tau_aerosol", tau_a)
        object.__setattr__(self, "aerosol_single_scattering_albedo", omega_a)
        object.__setattr__(self, "aerosol_asymmetry", g)

    @property
    def optical_depth(self) -> FloatArray:
        """Total extinction ``tau = tau_R + tau_a``."""
        result: FloatArray = self.tau_rayleigh + self.tau_aerosol
        return result

    @property
    def scattering_optical_depth(self) -> FloatArray:
        """``tau_s = tau_R + omega_a tau_a``."""
        result: FloatArray = (
            self.tau_rayleigh + self.aerosol_single_scattering_albedo * self.tau_aerosol
        )
        return result

    @property
    def single_scattering_albedo(self) -> FloatArray:
        """``omega = tau_s / tau``, defined as 0 where ``tau = 0``."""
        tau = self.optical_depth
        safe = np.where(tau > 0.0, tau, 1.0)
        result: FloatArray = np.where(tau > 0.0, self.scattering_optical_depth / safe, 0.0)
        return result

    def phase_function(self, scattering_angle_deg: float) -> FloatArray:
        """Layer phase function at one scattering angle, per wavelength.

        Equation: ``P = (tau_R P_R + omega_a tau_a P_HG) / tau_s``, the Rayleigh phase
        function where ``tau_s = 0``. Dimensionless.
        """
        tau_s = self.scattering_optical_depth
        p_r = float(rayleigh_phase_function(scattering_angle_deg))
        p_hg = float(henyey_greenstein_phase_function(scattering_angle_deg, self.aerosol_asymmetry))
        numerator = (
            self.tau_rayleigh * p_r
            + self.aerosol_single_scattering_albedo * self.tau_aerosol * p_hg
        )
        safe = np.where(tau_s > 0.0, tau_s, 1.0)
        result: FloatArray = np.where(tau_s > 0.0, numerator / safe, p_r)
        return result

    def scattering_weights(self) -> tuple[FloatArray, FloatArray]:
        """``(tau_R / tau, omega_a tau_a / tau)``: ``omega * P`` equals ``w_R P_R + w_a P_HG``.

        Both are 0 where ``tau = 0``.
        """
        tau = self.optical_depth
        safe = np.where(tau > 0.0, tau, 1.0)
        w_r = np.where(tau > 0.0, self.tau_rayleigh / safe, 0.0)
        w_a = np.where(
            tau > 0.0, self.aerosol_single_scattering_albedo * self.tau_aerosol / safe, 0.0
        )
        return w_r, w_a


def state_single_scattering_albedo(wavelength_nm: ArrayLike, state: AtmosphereState) -> FloatArray:
    """The aerosol's single-scattering albedo of ``state`` at ``wavelength_nm`` (nm), in
    [0, 1]: its one number, or :func:`orss.atmosphere.aerosol.spectral_value` of its
    spectrum."""
    wavelength = _wavelength_array(wavelength_nm)
    if state.ssa_spectrum is None:
        return np.full_like(wavelength, state.aerosol_single_scattering_albedo)
    return spectral_value(wavelength, state.ssa_spectrum)


def state_asymmetry(wavelength_nm: ArrayLike, state: AtmosphereState) -> FloatArray:
    """The aerosol's asymmetry parameter ``g`` of ``state`` at ``wavelength_nm`` (nm),
    dimensionless: as :func:`state_single_scattering_albedo`."""
    wavelength = _wavelength_array(wavelength_nm)
    if state.asymmetry_spectrum is None:
        return np.full_like(wavelength, state.aerosol_asymmetry)
    return spectral_value(wavelength, state.asymmetry_spectrum)


def layer_optics(wavelength_nm: ArrayLike, state: AtmosphereState) -> LayerOptics:
    """The layer's optical depths and aerosol parameters for ``state`` at ``wavelength_nm``."""
    return LayerOptics(
        tau_rayleigh=rayleigh_optical_depth(wavelength_nm, state.surface_pressure_hpa),
        tau_aerosol=state_aerosol_optical_depth(wavelength_nm, state),
        aerosol_single_scattering_albedo=state.aerosol_single_scattering_albedo,
        aerosol_asymmetry=state.aerosol_asymmetry,
    )


def direct_irradiance(
    solar_irradiance_w_m2_nm: ArrayLike, optical_depth: ArrayLike, cos_solar_zenith: float
) -> FloatArray:
    """Direct beam at the surface on a plane normal to the beam (Beer-Lambert).

    Equation: ``E_dir = E0 exp(-tau / mu0)``, W m^-2 nm^-1. The factor ``1 / mu0`` is the
    plane-parallel air mass ``m = 1 / cos(zenith)``, valid to about 1 % up to 70 degrees.

    Args:
        solar_irradiance_w_m2_nm: ``E0``, W m^-2 nm^-1.
        optical_depth: total extinction ``tau``, dimensionless, >= 0.
        cos_solar_zenith: ``mu0``, in (0, 1].

    Raises:
        InvalidAnalyticArgumentError: an argument outside the range above (or not finite).
    """
    e0 = _array("solar_irradiance_w_m2_nm", solar_irradiance_w_m2_nm)
    tau = _array("optical_depth", optical_depth)
    mu0 = _scalar("cos_solar_zenith", cos_solar_zenith, lo=0.0, hi=1.0, lo_inclusive=False)
    _same_shape(solar_irradiance_w_m2_nm=e0, optical_depth=tau)
    result: FloatArray = e0 * np.exp(-tau / mu0)
    return result


def upward_transmittance(optical_depth: ArrayLike, cos_view_zenith: float) -> FloatArray:
    """Direct transmittance along the view path: ``T_up = exp(-tau / mu)``, in [0, 1].

    Args:
        optical_depth: total extinction ``tau``, dimensionless, finite and >= 0.
        cos_view_zenith: ``mu``, in (0, 1].

    Raises:
        InvalidAnalyticArgumentError: an argument outside the range above.
    """
    tau = _array("optical_depth", optical_depth)
    mu = _scalar("cos_view_zenith", cos_view_zenith, lo=0.0, hi=1.0, lo_inclusive=False)
    result: FloatArray = np.exp(-tau / mu)
    return result


def path_radiance(
    solar_irradiance_w_m2_nm: ArrayLike,
    optical_depth: ArrayLike,
    single_scattering_albedo: ArrayLike,
    phase_function: ArrayLike,
    cos_solar_zenith: float,
    cos_view_zenith: float,
) -> FloatArray:
    """Single-scattered radiance leaving the top of the layer towards a sensor (no surface).

    Equation (derived in docs/science/physics/atmosphere.md; Grainger, Eq. 6.65)::

        L_path = (E0 / 4 pi) * omega * P(Theta) * mu0 / (mu0 + mu)
                 * [1 - exp(-tau (1 / mu0 + 1 / mu))]

    Args:
        solar_irradiance_w_m2_nm: ``E0`` on a plane normal to the beam, W m^-2 nm^-1.
        optical_depth: total ``tau``, >= 0.
        single_scattering_albedo: ``omega``, in [0, 1].
        phase_function: ``P(Theta)`` of the layer at the sun-view scattering angle (sr^-1 is
            carried by the ``1 / 4 pi``; ``P`` itself is dimensionless).
        cos_solar_zenith: ``mu0``, in (0, 1].
        cos_view_zenith: ``mu``, in (0, 1].

    Returns:
        ``L_path``, W m^-2 sr^-1 nm^-1.

    Raises:
        InvalidAnalyticArgumentError: an argument outside the ranges above (arrays finite;
            ``E0``, ``tau`` and ``P`` >= 0).

    Validity: single scattering, plane-parallel; accuracy degrades as ``tau / mu`` approaches 1
    (the multiply-scattered part is then of order ``tau`` times the result).

    Reference: R. G. Grainger, "An Atmospheric Radiative Transfer Primer", Oxford lecture notes,
    Eq. 6.65 (consulted online, chapter 6).
    """
    e0 = _array("solar_irradiance_w_m2_nm", solar_irradiance_w_m2_nm)
    tau = _array("optical_depth", optical_depth)
    omega = _array("single_scattering_albedo", single_scattering_albedo, hi=1.0)
    phase = _array("phase_function", phase_function)
    mu0 = _scalar("cos_solar_zenith", cos_solar_zenith, lo=0.0, hi=1.0, lo_inclusive=False)
    mu = _scalar("cos_view_zenith", cos_view_zenith, lo=0.0, hi=1.0, lo_inclusive=False)
    _same_shape(
        solar_irradiance_w_m2_nm=e0,
        optical_depth=tau,
        single_scattering_albedo=omega,
        phase_function=phase,
    )
    slant = 1.0 / mu0 + 1.0 / mu
    result: FloatArray = (
        e0 / (4.0 * math.pi) * omega * phase * (mu0 / (mu0 + mu)) * -np.expm1(-tau * slant)
    )
    return result


def _transmission_kernel(
    optical_depth: FloatArray, cos_solar_zenith: float, cos_down: FloatArray
) -> FloatArray:
    """``mu0 / (mu0 - mu_d) * [exp(-tau / mu0) - exp(-tau / mu_d)]``, shape ``(n_tau, n_mu)``.

    Written as ``exp(-tau / mu0) * (tau / mu_d) * g(x)`` with ``x = tau (1 / mu_d - 1 / mu0)``
    and ``g(x) = (1 - exp(-x)) / x`` (``g(0) = 1``), which is exact algebra and has no
    division by ``mu0 - mu_d``, so the removable singularity at ``mu_d = mu0`` needs no
    special case beyond ``x = 0``.
    """
    tau = optical_depth[:, np.newaxis]
    mu_d = cos_down[np.newaxis, :]
    x = tau * (1.0 / mu_d - 1.0 / cos_solar_zenith)
    safe_x = np.where(x == 0.0, 1.0, x)
    g = np.where(x == 0.0, 1.0, -np.expm1(-x) / safe_x)
    result: FloatArray = np.exp(-tau / cos_solar_zenith) * (tau / mu_d) * g
    return result


def diffuse_radiance_downward(
    solar_irradiance_w_m2_nm: ArrayLike,
    optical_depth: ArrayLike,
    single_scattering_albedo: ArrayLike,
    phase_function: ArrayLike,
    cos_solar_zenith: float,
    cos_down: float,
) -> FloatArray:
    """Single-scattered radiance arriving at the bottom of the layer from one direction.

    Equation (derived in docs/science/physics/atmosphere.md; Grainger, Eqs. 6.73 and 6.76)::

        I_down = (E0 / 4 pi) * omega * P(Theta_d) * mu0 / (mu0 - mu_d)
                 * [exp(-tau / mu0) - exp(-tau / mu_d)]            (mu_d != mu0)
        I_down = (E0 / 4 pi) * omega * P(Theta_d) * (tau / mu0) * exp(-tau / mu0)  (mu_d = mu0)

    ``mu_d`` is the cosine of the zenith angle of the sky direction, and ``Theta_d`` the
    angle between the sun direction and that sky direction. The singular point is handled by
    the algebraically identical, non-singular form given in :func:`_transmission_kernel`.

    Args:
        solar_irradiance_w_m2_nm: ``E0``, W m^-2 nm^-1 (array over wavelength).
        optical_depth: ``tau`` (same shape).
        single_scattering_albedo: ``omega`` (same shape).
        phase_function: ``P(Theta_d)`` (same shape).
        cos_solar_zenith: ``mu0``, in (0, 1].
        cos_down: ``mu_d``, in (0, 1].

    Returns:
        W m^-2 sr^-1 nm^-1, shape of ``optical_depth`` (1-D).

    Raises:
        InvalidAnalyticArgumentError: an argument outside the ranges above (arrays finite;
            ``E0``, ``tau`` and ``P`` >= 0; ``omega`` in [0, 1]).
    """
    e0 = _array("solar_irradiance_w_m2_nm", solar_irradiance_w_m2_nm)
    tau = np.atleast_1d(_array("optical_depth", optical_depth))
    omega = _array("single_scattering_albedo", single_scattering_albedo, hi=1.0)
    phase = _array("phase_function", phase_function)
    mu0 = _scalar("cos_solar_zenith", cos_solar_zenith, lo=0.0, hi=1.0, lo_inclusive=False)
    mu_d = _scalar("cos_down", cos_down, lo=0.0, hi=1.0, lo_inclusive=False)
    _same_shape(
        solar_irradiance_w_m2_nm=e0,
        optical_depth=tau,
        single_scattering_albedo=omega,
        phase_function=phase,
    )
    kernel = _transmission_kernel(tau, mu0, np.array([mu_d]))[:, 0]
    result: FloatArray = e0 / (4.0 * math.pi) * omega * phase * kernel
    return result


def _azimuth_mean_phases(
    cos_a: FloatArray, sin_b: FloatArray, asymmetry: float
) -> tuple[FloatArray, FloatArray]:
    """Azimuthal means of the Rayleigh and Henyey-Greenstein phase functions.

    For directions whose scattering angle satisfies ``cos Theta = A + B cos(phi)`` (with
    ``A = cos_a``, ``B = sin_b``), returns ``(1 / 2 pi) integral_0^{2 pi} P dphi`` for both
    phase functions.

    Rayleigh: ``0.76 + 0.72 (A^2 + B^2 / 2)``.
    Henyey-Greenstein: with ``a = 1 + g^2 - 2 g A`` and ``b = 2 g B``, the mean of
    ``(a - b cos phi)^(-3/2)`` is ``(2 / pi) E(m) / ((a - b) sqrt(a + b))`` with
    ``m = 2 b / (a + b)`` and ``E`` the complete elliptic integral of the second kind
    (parameter ``m``), times ``1 - g^2``. Exact, so no azimuth quadrature is needed.
    """
    p_r = _RAYLEIGH_A + _RAYLEIGH_B * (cos_a * cos_a + 0.5 * sin_b * sin_b)
    g = asymmetry
    a = 1.0 + g * g - 2.0 * g * cos_a
    b = 2.0 * g * sin_b
    # Sign of g is carried by a and b; b may be negative, the mean depends on |b| only.
    b_abs = np.abs(b)
    m = 2.0 * b_abs / (a + b_abs)
    p_hg = (1.0 - g * g) * (2.0 / math.pi) * ellipe(m) / ((a - b_abs) * np.sqrt(a + b_abs))
    return p_r, p_hg


def _graded_gauss_legendre(
    centre: float, nodes_per_panel: int, refinements: int
) -> tuple[FloatArray, FloatArray]:
    """Gauss-Legendre nodes and weights on (0, 1], panels graded towards 0 and ``centre``.

    Two features need resolving. The forward peak of a phase function sits at ``mu = centre``
    (the sun's cosine). The transmission kernel changes character at ``mu ~ tau``, which for a
    thin layer is a tiny cosine near 0 (``tau`` is about 1e-4 in the short-wave infrared).
    Panel edges are therefore ``centre * 2^-k`` (towards 0) and ``centre * (1 - 2^-k)`` and
    ``centre + (1 - centre) * 2^-k`` (towards ``centre`` from either side),
    ``k = 1 .. refinements``, plus 0, ``centre`` and 1.
    """
    ks = range(1, refinements + 1)
    edges_set = {0.0, centre, 1.0}
    edges_set.update(centre * 0.5**k for k in ks)
    edges_set.update(centre * (1.0 - 0.5**k) for k in ks)
    if centre < 1.0:
        edges_set.update(centre + (1.0 - centre) * 0.5**k for k in ks)
    edges = sorted(edges_set)
    unit_nodes, unit_weights = leggauss(nodes_per_panel)
    nodes = []
    weights = []
    for left, right in itertools.pairwise(edges):
        half = 0.5 * (right - left)
        nodes.append(0.5 * (right + left) + half * unit_nodes)
        weights.append(half * unit_weights)
    return np.concatenate(nodes), np.concatenate(weights)


def _unit_diffuse_irradiance(
    layer: LayerOptics, zenith_deg: float, nodes_per_panel: int, refinements: int
) -> FloatArray:
    """``E_diff / E0`` (dimensionless) for a beam at ``zenith_deg``: the shared quadrature of
    :func:`diffuse_horizontal_irradiance` and :func:`diffuse_upward_transmittance`."""
    _require_verified_asymmetry(layer.aerosol_asymmetry)
    mu0 = math.cos(math.radians(zenith_deg))
    sin0 = math.sin(math.radians(zenith_deg))
    mu_d, weights = _graded_gauss_legendre(mu0, nodes_per_panel, refinements)
    sin_d = np.sqrt(np.clip(1.0 - mu_d * mu_d, 0.0, None))
    p_r, p_hg = _azimuth_mean_phases(mu0 * mu_d, sin0 * sin_d, layer.aerosol_asymmetry)
    w_r, w_a = layer.scattering_weights()
    tau = layer.optical_depth
    kernel = _transmission_kernel(tau, mu0, mu_d)  # (n, n_mu)
    radial = kernel * (mu_d * weights)[np.newaxis, :]
    result: FloatArray = 0.5 * (w_r * (radial @ p_r) + w_a * (radial @ p_hg))
    return result


def diffuse_horizontal_irradiance(
    solar_irradiance_w_m2_nm: ArrayLike,
    layer: LayerOptics,
    solar_zenith_deg: float,
    *,
    nodes_per_panel: int = _DEFAULT_NODES_PER_PANEL,
    refinements: int = _DEFAULT_REFINEMENTS,
) -> FloatArray:
    """Single-scattered diffuse irradiance on a horizontal surface at the bottom of the layer.

    Equation: the integral of :func:`diffuse_radiance_downward` over the downward hemisphere,
    weighted by ``mu_d``::

        E_diff = integral_0^{2 pi} dphi integral_0^1 dmu_d  mu_d I_down(mu_d, phi)
               = (E0 / 2) integral_0^1 dmu_d  mu_d  omega P_bar(mu_d) K(mu_d)

    with ``K = mu0 / (mu0 - mu_d) [exp(-tau / mu0) - exp(-tau / mu_d)]`` and ``P_bar`` the
    mean of the layer phase function over azimuth (the scattering angle between the sun and the
    sky direction satisfies ``cos Theta = mu0 mu_d + sin(z0) sin(z_d) cos(phi)``). The azimuth
    mean is exact (an elliptic integral for Henyey-Greenstein); the ``mu_d`` integral is by
    Gauss-Legendre panels graded towards ``mu_d = 0`` (where the kernel varies on the scale
    ``tau``) and towards ``mu_d = mu0`` (the forward peak).
    Accuracy of the default nodes, measured against a brute-force ``scipy.integrate.quad``
    integral of the phase function itself (docs/science/physics/atmosphere.md): relative error below
    1e-11 for ``|g| <= 0.99`` and below 2e-9 for ``|g| <= 0.999``, at solar zenith angles 0, 45
    and 70 degrees and ``tau`` from 1e-4 to 0.3 (the integral is not oscillatory; the error
    comes from resolving the forward peak).

    Args:
        solar_irradiance_w_m2_nm: ``E0``, W m^-2 nm^-1, shape ``(n,)``, finite and >= 0.
        layer: the layer's optics on the same ``n`` wavelengths; ``|g|`` at most
            :data:`MAX_ABS_ASYMMETRY`.
        solar_zenith_deg: solar zenith angle, degrees, in [0, 90).
        nodes_per_panel: Gauss-Legendre nodes per panel, integer >= 1.
        refinements: number of geometric panel refinements on each side of ``mu_d = mu0``,
            integer >= 0.

    Returns:
        ``E_diff``, W m^-2 nm^-1, shape ``(n,)``.

    Raises:
        InvalidAnalyticArgumentError: an argument outside the ranges above, or ``E0`` and
            ``layer`` of different lengths.
        OutsideAnalyticValidityError: ``|g|`` of the layer above :data:`MAX_ABS_ASYMMETRY`.

    Validity: as :func:`path_radiance`. The angular distribution of the sky is a result of
    this calculation but is discarded by the backend, which keeps only ``E_diff``.
    """
    e0 = _array("solar_irradiance_w_m2_nm", solar_irradiance_w_m2_nm)
    zenith = _scalar("solar_zenith_deg", solar_zenith_deg, lo=0.0, hi=90.0, hi_inclusive=False)
    nodes = _positive_integer("nodes_per_panel", nodes_per_panel, minimum=1)
    levels = _positive_integer("refinements", refinements, minimum=0)
    if e0.shape != layer.tau_rayleigh.shape:
        raise InvalidAnalyticArgumentError(
            f"solar_irradiance_w_m2_nm must have the layer's shape {layer.tau_rayleigh.shape}, "
            f"got {e0.shape}"
        )
    result: FloatArray = e0 * _unit_diffuse_irradiance(layer, zenith, nodes, levels)
    return result


def diffuse_upward_transmittance(
    layer: LayerOptics,
    view_zenith_deg: float,
    *,
    nodes_per_panel: int = _DEFAULT_NODES_PER_PANEL,
    refinements: int = _DEFAULT_REFINEMENTS,
) -> FloatArray:
    """Diffuse upward transmittance ``t_d`` of the single-scattering layer.

    Definition (ADR-0001, Amendment 1): the fraction of the radiance leaving a uniform
    Lambertian surround in all upward directions that is scattered once into the view
    direction and reaches the top of the layer, so that the environment contributes
    ``t_d * <L_surface>`` to the radiance at the sensor.

    Equation (derived in docs/science/physics/atmosphere.md)::

        t_d = (omega / (2 mu)) integral_0^1 dmu_u  mu_u  P_bar(mu_u) K(mu_u; mu)

        K = mu / (mu - mu_u) [exp(-tau / mu) - exp(-tau / mu_u)]

    with ``mu = cos(view zenith)``, ``mu_u`` the cosine of the zenith angle of an upward
    direction, and ``P_bar`` the azimuth mean of the layer phase function for ``cos Theta =
    mu mu_u + sin(z) sin(z_u) cos(phi)``. By reciprocity this is exactly
    ``E_diff(sun at the view zenith) / (E0 mu)``: the diffuse horizontal irradiance of
    :func:`diffuse_horizontal_irradiance` for a unit beam incident along the view direction,
    divided by that beam's horizontal irradiance ``E0 mu`` at the top of the layer. The two
    integrands are identical, so this function evaluates that form (same quadrature, same
    accuracy: see :func:`diffuse_horizontal_irradiance`).

    Limits: ``t_d = 0`` for ``tau = 0``. For ``tau`` much smaller than ``mu``,
    ``K -> tau / mu_u`` and ``t_d -> (omega tau / (2 mu)) integral_0^1 P_bar dmu_u``; the
    integral is 1 for the Rayleigh and the isotropic phase function (the upward hemisphere
    holds half of the scattered light), so a conservative thin Rayleigh or isotropic layer has
    ``t_d = tau / (2 mu)``.

    Args:
        layer: the layer's optics, ``n`` wavelengths; ``|g|`` at most :data:`MAX_ABS_ASYMMETRY`.
        view_zenith_deg: view zenith angle, degrees, in [0, 90).
        nodes_per_panel: as :func:`diffuse_horizontal_irradiance`.
        refinements: as :func:`diffuse_horizontal_irradiance`.

    Returns:
        ``t_d``, dimensionless, shape ``(n,)``.

    Raises:
        InvalidAnalyticArgumentError, OutsideAnalyticValidityError: as
            :func:`diffuse_horizontal_irradiance`.

    Validity: single scattering, plane-parallel, uniform Lambertian surround (the radiance
    from the surface is the same in every direction and at every point under the layer);
    accuracy degrades as ``tau / mu`` approaches 1. Together with the direct transmittance,
    ``T_up + t_d <= 1`` throughout the backend's validity range (tested).
    """
    zenith = _scalar("view_zenith_deg", view_zenith_deg, lo=0.0, hi=90.0, hi_inclusive=False)
    nodes = _positive_integer("nodes_per_panel", nodes_per_panel, minimum=1)
    levels = _positive_integer("refinements", refinements, minimum=0)
    mu = math.cos(math.radians(zenith))
    result: FloatArray = _unit_diffuse_irradiance(layer, zenith, nodes, levels) / mu
    return result


def _albedo_quadrature(
    asymmetry: float, nodes_per_panel: int, refinements: int, diagonal_refinements: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Flattened quadrature of the spherical-albedo double integral over ``(mu_u, mu_d)``.

    The integrand is symmetric under ``mu_u <-> mu_d``, so the integral is twice that over the
    triangle ``mu_u <= mu_d``. The triangle is mapped to a square by ``mu_d = x``,
    ``mu_u = x t`` (``dmu_u dmu_d = x dx dt``) so that the diagonal ``mu_u = mu_d``, where the
    azimuth-mean phase function of a backscattering aerosol has its peak (``cos Theta = -1``
    when the two directions coincide), is the edge ``t = 1`` and can be graded towards.

    Returns ``(geometric, inverse_sum, weight_r, weight_a)``, each of shape ``(n_pairs,)``:
    ``geometric = mu_u mu_d / (mu_u + mu_d)``, ``inverse_sum = 1 / mu_u + 1 / mu_d``, and the
    quadrature weights (including the factor 2, the Jacobian and the azimuth-mean phase
    function) for the Rayleigh and the aerosol phase function.
    """
    x, wx = _graded_gauss_legendre(1.0, nodes_per_panel, refinements)
    t, wt = _graded_gauss_legendre(1.0, nodes_per_panel, diagonal_refinements)
    mu_d = np.repeat(x, t.size)
    mu_u = (x[:, np.newaxis] * t[np.newaxis, :]).ravel()
    weight = (2.0 * (wx * x)[:, np.newaxis] * wt[np.newaxis, :]).ravel()
    sin_d = np.sqrt(np.clip(1.0 - mu_d * mu_d, 0.0, None))
    sin_u = np.sqrt(np.clip(1.0 - mu_u * mu_u, 0.0, None))
    p_r, p_hg = _azimuth_mean_phases(-mu_u * mu_d, sin_u * sin_d, asymmetry)
    return mu_u * mu_d / (mu_u + mu_d), 1.0 / mu_u + 1.0 / mu_d, weight * p_r, weight * p_hg


def _albedo_integrals(
    tau: FloatArray, quadrature: tuple[FloatArray, FloatArray, FloatArray, FloatArray]
) -> tuple[FloatArray, FloatArray]:
    """The Rayleigh and aerosol albedo integrals ``S_R(tau)`` and ``S_a(tau)`` at every ``tau``.

    ``s = w_R S_R(tau) + w_a S_a(tau)`` with ``w_R = tau_R / tau`` and ``w_a = omega_a tau_a /
    tau``; the integrals depend on the wavelength only through ``tau``.
    """
    geo, inv, vec_r, vec_a = quadrature
    out_r = np.empty_like(tau)
    out_a = np.empty_like(tau)
    # The kernel K has shape (n_tau, n_pairs); the sum over (u, d) is a matrix product.
    # Chunk over tau to bound memory.
    for start in range(0, tau.size, _ALBEDO_CHUNK):
        sl = slice(start, start + _ALBEDO_CHUNK)
        kernel = geo[np.newaxis, :] * -np.expm1(-tau[sl, np.newaxis] * inv[np.newaxis, :])
        out_r[sl] = kernel @ vec_r
        out_a[sl] = kernel @ vec_a
    return out_r, out_a


def _chebyshev_interpolated_integrals(
    tau: FloatArray,
    quadrature: tuple[FloatArray, FloatArray, FloatArray, FloatArray],
    nodes: int,
) -> tuple[FloatArray, FloatArray] | None:
    """``S_R`` and ``S_a`` at ``tau`` (sorted ascending, all > 0, distinct) from Chebyshev
    interpolation in ``ln tau`` of ``S / tau``, or ``None`` if it did not converge.

    ``S(tau) / tau`` is smooth in ``ln tau`` (it tends to a constant as ``tau -> 0``), so the
    interpolant converges geometrically. The number of nodes is doubled (at most
    :data:`_MAX_INTERPOLATION_DOUBLINGS` times) until the last three Chebyshev coefficients are
    below :data:`_INTERPOLATION_TAIL_TOLERANCE` of the largest: for a geometrically converging
    series that bounds the truncation error of the interpolant to within a small factor of the
    tail, and the tests compare with direct evaluation.
    """
    lo = math.log(float(tau[0]))
    hi = math.log(float(tau[-1]))
    x = (2.0 * np.log(tau) - (hi + lo)) / (hi - lo)  # in [-1, 1]
    for _ in range(_MAX_INTERPOLATION_DOUBLINGS + 1):
        k = np.arange(nodes)
        angle = math.pi * (k + 0.5) / nodes
        node_tau = np.exp(0.5 * (hi + lo) + 0.5 * (hi - lo) * np.cos(angle))
        values = _albedo_integrals(node_tau, quadrature)
        # Chebyshev coefficients of the interpolant at the Chebyshev points (a DCT-II).
        basis = np.cos(np.outer(np.arange(nodes), angle))
        converged = True
        results = []
        for samples in values:
            coeff = (2.0 / nodes) * (basis @ (samples / node_tau))
            coeff[0] *= 0.5
            tail = float(np.abs(coeff[-3:]).max() / np.abs(coeff).max())
            converged = converged and tail <= _INTERPOLATION_TAIL_TOLERANCE
            results.append(chebyshev.chebval(x, coeff) * tau)
        if converged:
            return results[0], results[1]
        nodes *= 2
    return None


def spherical_albedo(
    layer: LayerOptics,
    *,
    nodes_per_panel: int = _DEFAULT_ALBEDO_NODES,
    refinements: int = _DEFAULT_ALBEDO_REFINEMENTS,
    diagonal_refinements: int = _DEFAULT_ALBEDO_DIAGONAL_REFINEMENTS,
    interpolation_nodes: int | None = _DEFAULT_INTERPOLATION_NODES,
) -> FloatArray:
    """Single-scattering estimate of the layer's spherical albedo for light from below.

    Definition used: for radiance ``L0`` incident isotropically on the bottom of the layer from
    the surface (flux ``pi L0``), ``s`` is the fraction of that flux that, scattered once in the
    layer, returns to the bottom boundary. Derivation (docs/science/physics/atmosphere.md)::

        s = omega * integral_0^1 dmu_u integral_0^1 dmu_d  P_bar(mu_u, mu_d)
            * mu_u mu_d / (mu_u + mu_d) * [1 - exp(-tau (1 / mu_u + 1 / mu_d))]

    with ``P_bar`` the azimuth mean of the phase function for ``cos Theta = -mu_u mu_d +
    sin(z_u) sin(z_d) cos(dphi)`` (upward-travelling light scattered into a downward-travelling
    direction). Thin limit: ``s = omega tau`` for an isotropic phase function.

    Method. ``omega P`` is ``w_R P_R + w_a P_HG`` with weights that depend on wavelength, so
    ``s = w_R S_R(tau) + w_a S_a(tau)``, where the integrals ``S`` depend on wavelength only
    through ``tau``. The double integral is evaluated by Gauss-Legendre panels on the triangle
    ``mu_u <= mu_d`` (the integrand is symmetric), mapped to a square so that the diagonal
    ``mu_u = mu_d``, the backscatter peak of the azimuth-mean phase function, is graded towards
    (see :func:`_albedo_quadrature`). With more distinct ``tau`` than ``interpolation_nodes``,
    ``S_R`` and ``S_a`` are evaluated at Chebyshev nodes in ``ln tau`` and interpolated (see
    :func:`_chebyshev_interpolated_integrals`): relative change from direct evaluation below
    1e-8 for ``tau`` up to 1 (tested; it degrades beyond: 7e-9 at ``tau`` 50, 1.1e-6 at 1000,
    far outside what :class:`AnalyticBackend` accepts); with fewer distinct ``tau``, or with
    ``interpolation_nodes=None``, every ``tau`` is evaluated directly.

    Accuracy of the default quadrature, against a brute-force ``scipy.integrate.quad`` integral
    over both cosines and the azimuth of the phase function itself (table in
    docs/science/physics/atmosphere.md): relative error below 1e-7 for ``|g| <= 0.999`` and ``tau``
    from 1e-4 to 1.

    Args:
        layer: the layer's optics, ``n`` wavelengths; ``|g|`` at most
            :data:`MAX_ABS_ASYMMETRY`.
        nodes_per_panel: Gauss-Legendre nodes per panel on each cosine axis, integer >= 1.
        refinements: geometric panel refinements towards 0 and 1 of ``mu_d``, integer >= 0.
        diagonal_refinements: the same for the ratio ``mu_u / mu_d`` (towards the diagonal at
            1, and towards 0), integer >= 0.
        interpolation_nodes: initial number of Chebyshev nodes, integer >= 8, or ``None`` to
            evaluate every wavelength directly.

    Returns:
        ``s``, shape ``(n,)``, dimensionless.

    Raises:
        InvalidAnalyticArgumentError: an integer argument out of range.
        OutsideAnalyticValidityError: ``|g|`` above :data:`MAX_ABS_ASYMMETRY`.

    Validity: a **low-accuracy approximation**: multiple scattering, which dominates the albedo
    of a thick layer, is omitted (``s`` is 16 % low for pure Rayleigh at depth 0.10, 31 % for
    the reference case at 550 nm and 58 % at ``aod_550nm`` 0.5; see the document, 5.8). It
    matters only for a bright surface, where the surface-atmosphere coupling is ``1 / (1 - rho
    s)``. Not checked against a published value; checked against an independent quadrature and
    the thin limit.
    """
    nodes = _positive_integer("nodes_per_panel", nodes_per_panel, minimum=1)
    levels = _positive_integer("refinements", refinements, minimum=0)
    diagonal = _positive_integer("diagonal_refinements", diagonal_refinements, minimum=0)
    interp = (
        None
        if interpolation_nodes is None
        else _positive_integer("interpolation_nodes", interpolation_nodes, minimum=8)
    )
    _require_verified_asymmetry(layer.aerosol_asymmetry)
    quadrature = _albedo_quadrature(layer.aerosol_asymmetry, nodes, levels, diagonal)
    tau = layer.optical_depth
    w_r, w_a = layer.scattering_weights()
    int_r = np.zeros_like(tau)
    int_a = np.zeros_like(tau)
    positive = tau > 0.0
    unique, inverse = np.unique(tau[positive], return_inverse=True)
    if unique.size:
        pair = None
        if interp is not None and unique.size > interp:
            pair = _chebyshev_interpolated_integrals(unique, quadrature, interp)
        if pair is None:
            pair = _albedo_integrals(unique, quadrature)
        int_r[positive] = pair[0][inverse]
        int_a[positive] = pair[1][inverse]
    result: FloatArray = w_r * int_r + w_a * int_a
    return result


def _accuracy_note(slant_optical_depth: float) -> str:
    """The tables' ``approximation`` text: the method and an estimate of its error at the
    largest slant optical depth ``tau / min(mu0, mu)`` of the grid."""
    percent = float(np.interp(slant_optical_depth, _PATH_BIAS_SLANT, _PATH_BIAS_PERCENT))
    return (
        f"single-scattering; estimated accuracy (not a bound): path radiance about {percent:.0f}% "
        f"low at slant optical depth {slant_optical_depth:.2f}, the largest on this grid "
        f"(section 5 of {doc_url('science/physics/atmosphere.md')})"
    )


@dataclass(frozen=True)
class AnalyticBackend:
    """The analytic single-scattering clear-sky backend (no gas absorption).

    **This backend is for previews and tests, not for quantitative work.** Its limits
    (:data:`MAX_ZENITH_DEG`, :data:`MAX_SLANT_OPTICAL_DEPTH`, :data:`MAX_ABS_ASYMMETRY` and the
    wavelength range) are *refusal limits*, not accuracy guarantees. The slant-depth limit only
    stops the error from growing without bound: inside it the error is still large (at the limit
    path radiance is about 64 % low, a factor of nearly 3).

    Measured accuracy (single against scalar multiple scattering, project review of 2026-12-20;
    specific cases, not bounds). Reference case: ``aod_550nm`` 0.1, sun zenith 30 degrees, nadir
    view; "slant depth" is ``tau / min(mu0, mu)``:

    - path radiance is 21 % low at 550 nm and 30 % low at 450 nm in the reference case, about
      50 % low at slant depth 0.7 and 64 % low at the limit;
    - at slant depth 0.23 and above: sky (diffuse) irradiance is 16 to 42 % low, the diffuse
      upward transmittance ``t_d`` 15 to 39 % low and the spherical albedo ``s`` 31 to 66 % low;
    - at-sensor radiance of a uniform scene (reflectance 0.05 to 0.3) is 7 to 12 % low at 550 nm
      in the reference case, rising to about 50 % at the limit;
    - the isotropic sky misstates the diffuse irradiance on a 30 degree slope by 20 to 65 %
      and in shadow by a factor of 2 to 4.

    The table of cases is in ``docs/science/physics/atmosphere.md`` section 5. The returned tables'
    ``approximation`` text carries an estimate of the path radiance error for their own slant
    optical depth.

    Single scattering omits multiple scattering (largest in the blue and for thick layers),
    gas absorption, polarisation, sphericity and refraction; the isotropic sky discards the
    angular distribution of the sky. ``docs/science/physics/atmosphere.md`` lists the cases.

    Implements :class:`~orss.atmosphere.model.Backend`. The tables are built with
    :meth:`AtmosphereTables.from_simple_products` (there is no line structure, so the
    products of tabulated values are exact for this backend).

    Attributes:
        solar_1au: the solar irradiance at 1 AU, brought onto the requested grid with
            :meth:`~orss.atmosphere.solar_irradiance.SolarSpectrum.on_grid` (it must cover
            every bin of the grid, half a step beyond each end, if it is tabulated; an analytic
            Planck spectrum covers any grid); the backend applies the Earth-Sun distance, once.
    """

    solar_1au: SolarSpectrum

    @property
    def name(self) -> str:
        return "analytic-single-scattering"

    @property
    def version(self) -> str:
        """``"3"`` plus a digest of the solar spectrum, so a different spectrum gives a
        different cache key.

        The algorithm version is bumped whenever an output value changes. ``"4"`` (WP-1.4j): the
        molecular phase function includes depolarisation. ``"3"`` (WP-1.4i): the
        ``approximation`` text carries an estimated accuracy. ``"2"`` (WP-1.4f):
        the spherical albedo of backscattering aerosol (``g < 0``) is corrected, the diffuse
        upward transmittance is no longer zero, and the albedo is evaluated by interpolation
        (changes below 1e-8 relative)."""
        return f"4+{self.solar_1au.digest()[:12]}"

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        """Tables for ``state`` and ``geometry`` on ``grid``.

        The sky is **isotropic** with coefficient ``E_diff / pi``, so that
        ``AtmosphereTables.diffuse_horizontal_irradiance_w_m2_nm()`` returns the single-scattered
        diffuse horizontal irradiance ``E_diff``. The angular distribution of the real sky
        (brighter near the sun and the horizon) is discarded; only its horizontal irradiance is
        kept.

        The diffuse upward transmittance is :func:`diffuse_upward_transmittance` at the view
        zenith.

        ``approximation`` is ``"single-scattering; estimated accuracy (not a bound): path radiance
        about N% low at slant optical depth X, ..."``, with ``X`` the largest ``tau / min(mu0,
        mu)`` on ``grid`` (so it depends on the grid as well as the atmosphere and geometry).

        Raises:
            InvalidSolarSpectrumError: the solar spectrum does not cover the bins of ``grid``.
            OutsideAnalyticValidityError: ``geometry.sensor_altitude_m`` is not ``None`` (only
                a sensor above the atmosphere is supported), and the cases below.
            OutsideAnalyticValidityError: a zenith angle above :data:`MAX_ZENITH_DEG`, an
                aerosol asymmetry with ``|g|`` above :data:`MAX_ABS_ASYMMETRY`, a wavelength
                outside the supported range, or a slant optical depth ``tau / cos(zenith)``
                above :data:`MAX_SLANT_OPTICAL_DEPTH` at any wavelength.

        No other exception and no warning escapes for any valid ``state``, ``geometry`` and
        ``grid`` (property-tested).
        """
        at_1au = self.solar_1au.on_grid(grid)
        if geometry.sensor_altitude_m is not None:
            raise OutsideAnalyticValidityError(
                "the analytic backend supports only a sensor above the whole atmosphere "
                f"(sensor_altitude_m=None), got {geometry.sensor_altitude_m!r} m"
            )
        for label, zenith in (
            ("solar_zenith_deg", geometry.solar_zenith_deg),
            ("view_zenith_deg", geometry.view_zenith_deg),
        ):
            if zenith > MAX_ZENITH_DEG:
                raise OutsideAnalyticValidityError(
                    f"{label} must be at most {MAX_ZENITH_DEG:g} degrees for the analytic "
                    f"backend (plane-parallel air mass, single scattering), got {zenith!r}"
                )
        if state.ssa_spectrum is not None or state.asymmetry_spectrum is not None:
            raise InvalidAtmosphereStateError(
                "the single-scattering backend takes one single-scattering albedo and one "
                "asymmetry parameter for every wavelength; use the discrete-ordinates backend"
            )
        _require_verified_asymmetry(state.aerosol_asymmetry)
        layer = layer_optics(grid.wavelength_nm, state)
        tau = layer.optical_depth
        mu0 = geometry.cos_solar_zenith
        mu = geometry.cos_view_zenith
        slant = tau / min(mu0, mu)
        worst = int(np.argmax(slant))
        if float(slant[worst]) > MAX_SLANT_OPTICAL_DEPTH:
            raise OutsideAnalyticValidityError(
                f"slant optical depth tau / cos(zenith) must be at most "
                f"{MAX_SLANT_OPTICAL_DEPTH:g} at every wavelength for the single-scattering "
                f"backend; it is {float(slant[worst])!r} at "
                f"{float(grid.wavelength_nm[worst])!r} nm "
                "(use a thinner atmosphere, smaller zenith angles or a longer wavelength range)"
            )

        toa = at_1au.values / geometry.earth_sun_distance_au**2
        omega = layer.single_scattering_albedo
        phase = layer.phase_function(geometry.scattering_angle_deg)
        e_diff = diffuse_horizontal_irradiance(toa, layer, geometry.solar_zenith_deg)
        t_diffuse = diffuse_upward_transmittance(layer, geometry.view_zenith_deg)
        return AtmosphereTables.from_simple_products(
            grid=grid,
            solar_irradiance_toa_w_m2_nm=toa,
            direct_irradiance_normal_w_m2_nm=direct_irradiance(toa, tau, mu0),
            sky_bases=(IsotropicSky(),),
            sky_radiance_coeff_w_m2_sr_nm=(e_diff / math.pi)[np.newaxis, :],
            transmittance_up=upward_transmittance(tau, mu),
            transmittance_up_diffuse=t_diffuse,
            path_radiance_w_m2_sr_nm=path_radiance(toa, tau, omega, phase, mu0, mu),
            spherical_albedo=spherical_albedo(layer),
            state=state,
            geometry=geometry,
            backend_name=self.name,
            backend_version=self.version,
            solar_label=self.solar_1au.label,
            solar_is_synthetic=self.solar_1au.is_synthetic,
            approximation=_accuracy_note(float(slant[worst])),
        )
