"""Analytic clear-sky atmosphere backend: a single-scattering layer with no gas absorption.

The atmosphere is one homogeneous, plane-parallel layer that contains molecules (Rayleigh
scattering) and aerosol (Angstrom extinction law, Henyey-Greenstein phase function) and
scatters but does not otherwise absorb light, except for the aerosol's own absorption. Light is
scattered at most once. The model is meant for tests, previews and the first validation suite;
``docs/physics/atmosphere.md`` derives every equation and lists what it leaves out (gas
absorption, multiple scattering, polarisation, sky anisotropy, adjacency, refraction,
sphericity).

Notation: ``lambda`` wavelength; ``mu0 = cos(solar zenith)``; ``mu = cos(view zenith)``;
``Theta`` scattering angle; ``E0`` extraterrestrial irradiance on a plane normal to the beam at
the actual Earth-Sun distance; ``tau`` total optical depth; ``omega`` single-scattering albedo
of the layer; ``P`` its phase function, normalised so that ``(1 / 4 pi)`` times the integral
over the sphere is 1.

The model is valid only for thin layers and moderate angles; :class:`AnalyticBackend` raises
:class:`~orss.errors.OutsideAnalyticValidityError` outside the limits
:data:`MAX_SLANT_OPTICAL_DEPTH`, :data:`MAX_ZENITH_DEG` and the wavelength range of the
Rayleigh fit.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike, NDArray
from scipy.special import ellipe

from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    IsotropicSky,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.core import SpectralGrid
from orss.errors import InvalidAtmosphereStateError, OutsideAnalyticValidityError

__all__ = [
    "MAX_SLANT_OPTICAL_DEPTH",
    "MAX_WAVELENGTH_NM",
    "MAX_ZENITH_DEG",
    "MIN_WAVELENGTH_NM",
    "AnalyticBackend",
    "LayerOptics",
    "aerosol_optical_depth",
    "diffuse_horizontal_irradiance",
    "diffuse_radiance_downward",
    "direct_irradiance",
    "henyey_greenstein_phase_function",
    "layer_optics",
    "path_radiance",
    "rayleigh_optical_depth",
    "rayleigh_phase_function",
    "spherical_albedo",
    "upward_transmittance",
]

FloatArray = NDArray[np.float64]

#: Reference pressure of the Rayleigh fit, hPa (1 mb = 1 hPa).
REFERENCE_PRESSURE_HPA = 1013.25
#: Largest slant optical depth ``tau / cos(zenith)`` the backend accepts, at any wavelength.
MAX_SLANT_OPTICAL_DEPTH = 1.0
#: Largest solar or view zenith angle the backend accepts, degrees (plane-parallel air mass
#: ``sec z`` exceeds a spherical-shell value by about 1 % there; see docs/physics/atmosphere.md).
MAX_ZENITH_DEG = 70.0
#: Wavelength range accepted by the backend, nm. The Rayleigh fit is stated for 250-1000 nm
#: (to 0.05 %); above 1000 nm it is an extrapolation whose absolute error is below 3e-5.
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

# Default quadrature: Gauss-Legendre panels graded geometrically towards the sun's cosine.
_DEFAULT_NODES_PER_PANEL = 8
_DEFAULT_REFINEMENTS = 20
_DEFAULT_ALBEDO_NODES = 6
_DEFAULT_ALBEDO_REFINEMENTS = 14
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

    Validity: the fit reproduces the cross-section data of the paper to better than 0.01 %
    over 250-850 nm and better than 0.05 % to 1000 nm. Above 1000 nm the paper states no
    accuracy; the fit then overestimates a first-principles calculation by up to about 9 % at
    2500 nm (an absolute error of 2e-5 on tau_R of 2.4e-4 at 1013.25 hPa).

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

    Reference: none consulted; the law is the standard empirical aerosol parameterisation.
    """
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    result: FloatArray = aod_550nm * (wavelength / _ANGSTROM_REFERENCE_NM) ** (-angstrom_exponent)
    return result


def rayleigh_phase_function(scattering_angle_deg: ArrayLike) -> FloatArray:
    """Rayleigh phase function for unpolarised light.

    Equation: ``P_R(Theta) = (3 / 4) (1 + cos^2 Theta)``, normalised so that
    ``(1 / 4 pi) * integral over the sphere = 1``. Dimensionless.

    Args:
        scattering_angle_deg: scattering angle, degrees.

    Validity: isotropic molecules; the depolarisation of real air (King factor, 1.05) changes
    the shape by about 1 %, which is ignored (it is included in the cross section).

    Reference: none consulted for the equation; its normalisation is verified by quadrature in
    the tests. The depolarisation (King) factor is discussed in Bodhaine et al. (1999).
    """
    cos_theta = np.cos(np.radians(np.asarray(scattering_angle_deg, dtype=np.float64)))
    result: FloatArray = 0.75 * (1.0 + cos_theta * cos_theta)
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
    """
    g = asymmetry
    cos_theta = np.cos(np.radians(np.asarray(scattering_angle_deg, dtype=np.float64)))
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
    """

    tau_rayleigh: FloatArray
    tau_aerosol: FloatArray
    aerosol_single_scattering_albedo: float
    aerosol_asymmetry: float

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


def layer_optics(wavelength_nm: ArrayLike, state: AtmosphereState) -> LayerOptics:
    """The layer's optical depths and aerosol parameters for ``state`` at ``wavelength_nm``."""
    return LayerOptics(
        tau_rayleigh=rayleigh_optical_depth(wavelength_nm, state.surface_pressure_hpa),
        tau_aerosol=aerosol_optical_depth(wavelength_nm, state.aod_550nm, state.angstrom_exponent),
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
    """
    result: FloatArray = np.asarray(solar_irradiance_w_m2_nm, dtype=np.float64) * np.exp(
        -np.asarray(optical_depth, dtype=np.float64) / cos_solar_zenith
    )
    return result


def upward_transmittance(optical_depth: ArrayLike, cos_view_zenith: float) -> FloatArray:
    """Direct transmittance along the view path: ``T_up = exp(-tau / mu)``, in [0, 1]."""
    result: FloatArray = np.exp(-np.asarray(optical_depth, dtype=np.float64) / cos_view_zenith)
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

    Equation (derived in docs/physics/atmosphere.md; Grainger, Eq. 6.65)::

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

    Validity: single scattering, plane-parallel; accuracy degrades as ``tau / mu`` approaches 1
    (the multiply-scattered part is then of order ``tau`` times the result).

    Reference: R. G. Grainger, "An Atmospheric Radiative Transfer Primer", Oxford lecture notes,
    Eq. 6.65 (consulted online, chapter 6).
    """
    tau = np.asarray(optical_depth, dtype=np.float64)
    slant = 1.0 / cos_solar_zenith + 1.0 / cos_view_zenith
    result: FloatArray = (
        np.asarray(solar_irradiance_w_m2_nm, dtype=np.float64)
        / (4.0 * math.pi)
        * np.asarray(single_scattering_albedo, dtype=np.float64)
        * np.asarray(phase_function, dtype=np.float64)
        * (cos_solar_zenith / (cos_solar_zenith + cos_view_zenith))
        * -np.expm1(-tau * slant)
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

    Equation (derived in docs/physics/atmosphere.md; Grainger, Eqs. 6.73 and 6.76)::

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
    """
    tau = np.atleast_1d(np.asarray(optical_depth, dtype=np.float64))
    kernel = _transmission_kernel(tau, cos_solar_zenith, np.array([cos_down]))[:, 0]
    result: FloatArray = (
        np.asarray(solar_irradiance_w_m2_nm, dtype=np.float64)
        / (4.0 * math.pi)
        * np.asarray(single_scattering_albedo, dtype=np.float64)
        * np.asarray(phase_function, dtype=np.float64)
        * kernel
    )
    return result


def _azimuth_mean_phases(
    cos_a: FloatArray, sin_b: FloatArray, asymmetry: float
) -> tuple[FloatArray, FloatArray]:
    """Azimuthal means of the Rayleigh and Henyey-Greenstein phase functions.

    For directions whose scattering angle satisfies ``cos Theta = A + B cos(phi)`` (with
    ``A = cos_a``, ``B = sin_b``), returns ``(1 / 2 pi) integral_0^{2 pi} P dphi`` for both
    phase functions.

    Rayleigh: ``(3 / 4) (1 + A^2 + B^2 / 2)``.
    Henyey-Greenstein: with ``a = 1 + g^2 - 2 g A`` and ``b = 2 g B``, the mean of
    ``(a - b cos phi)^(-3/2)`` is ``(2 / pi) E(m) / ((a - b) sqrt(a + b))`` with
    ``m = 2 b / (a + b)`` and ``E`` the complete elliptic integral of the second kind
    (parameter ``m``), times ``1 - g^2``. Exact, so no azimuth quadrature is needed.
    """
    p_r = 0.75 * (1.0 + cos_a * cos_a + 0.5 * sin_b * sin_b)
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
    The default nodes converge to better than 1e-6 relative for ``|g| <= 0.95`` (tested).

    Args:
        solar_irradiance_w_m2_nm: ``E0``, W m^-2 nm^-1, shape ``(n,)``.
        layer: the layer's optics on the same ``n`` wavelengths.
        solar_zenith_deg: solar zenith angle, degrees, in [0, 90).
        nodes_per_panel: Gauss-Legendre nodes per panel, >= 1.
        refinements: number of geometric panel refinements on each side of ``mu_d = mu0``.

    Returns:
        ``E_diff``, W m^-2 nm^-1, shape ``(n,)``.

    Validity: as :func:`path_radiance`. The angular distribution of the sky is a result of
    this calculation but is discarded by the backend, which keeps only ``E_diff``.
    """
    mu0 = math.cos(math.radians(solar_zenith_deg))
    sin0 = math.sin(math.radians(solar_zenith_deg))
    mu_d, weights = _graded_gauss_legendre(mu0, nodes_per_panel, refinements)
    sin_d = np.sqrt(np.clip(1.0 - mu_d * mu_d, 0.0, None))
    p_r, p_hg = _azimuth_mean_phases(mu0 * mu_d, sin0 * sin_d, layer.aerosol_asymmetry)
    w_r, w_a = layer.scattering_weights()
    tau = layer.optical_depth
    kernel = _transmission_kernel(tau, mu0, mu_d)  # (n, n_mu)
    radial = kernel * (mu_d * weights)[np.newaxis, :]
    integral = w_r * (radial @ p_r) + w_a * (radial @ p_hg)
    result: FloatArray = 0.5 * np.asarray(solar_irradiance_w_m2_nm, dtype=np.float64) * integral
    return result


def spherical_albedo(
    layer: LayerOptics,
    *,
    nodes_per_panel: int = _DEFAULT_ALBEDO_NODES,
    refinements: int = _DEFAULT_ALBEDO_REFINEMENTS,
) -> FloatArray:
    """Single-scattering estimate of the layer's spherical albedo for light from below.

    Definition used: for radiance ``L0`` incident isotropically on the bottom of the layer from
    the surface (flux ``pi L0``), ``s`` is the fraction of that flux that, scattered once in the
    layer, returns to the bottom boundary. Derivation (docs/physics/atmosphere.md)::

        s = omega * integral_0^1 dmu_u integral_0^1 dmu_d  P_bar(mu_u, mu_d)
            * mu_u mu_d / (mu_u + mu_d) * [1 - exp(-tau (1 / mu_u + 1 / mu_d))]

    with ``P_bar`` the azimuth mean of the phase function for ``cos Theta = -mu_u mu_d +
    sin(z_u) sin(z_d) cos(dphi)`` (upward-travelling light scattered into a downward-travelling
    direction). Thin limit: ``s = omega tau`` for an isotropic phase function.

    Args:
        layer: the layer's optics, ``n`` wavelengths.
        nodes_per_panel: Gauss-Legendre nodes per panel on each cosine axis, >= 1.
        refinements: geometric panel refinements towards 0 and 1 on each axis.

    Returns:
        ``s``, shape ``(n,)``, dimensionless.

    Validity: a **low-accuracy approximation**: multiple scattering, which dominates the
    albedo of a thick layer, is omitted. It matters only for a bright surface, where the
    surface-atmosphere coupling is ``1 / (1 - rho s)``. Not checked against a published
    value; checked against an independent quadrature and the thin limit.
    """
    mu, weight = _graded_gauss_legendre(1.0, nodes_per_panel, refinements)
    sin = np.sqrt(1.0 - mu * mu)
    mu_u = mu[:, np.newaxis]
    mu_d = mu[np.newaxis, :]
    p_r, p_hg = _azimuth_mean_phases(
        -mu_u * mu_d, sin[:, np.newaxis] * sin[np.newaxis, :], layer.aerosol_asymmetry
    )
    pair_weight = weight[:, np.newaxis] * weight[np.newaxis, :]
    geometric = mu_u * mu_d / (mu_u + mu_d)
    inv_sum = 1.0 / mu_u + 1.0 / mu_d
    tau = layer.optical_depth
    vec_r = (pair_weight * p_r).ravel()
    vec_a = (pair_weight * p_hg).ravel()
    geo = geometric.ravel()
    inv = inv_sum.ravel()
    w_r, w_a = layer.scattering_weights()
    result = np.empty_like(tau)
    # The kernel K has shape (n_lambda, nodes * nodes); the sum over (u, d) is a matrix product.
    # Chunk over wavelength to bound memory.
    for start in range(0, tau.size, _ALBEDO_CHUNK):
        sl = slice(start, start + _ALBEDO_CHUNK)
        kernel = geo[np.newaxis, :] * -np.expm1(-tau[sl, np.newaxis] * inv[np.newaxis, :])
        result[sl] = w_r[sl] * (kernel @ vec_r) + w_a[sl] * (kernel @ vec_a)
    return result


@dataclass(frozen=True)
class AnalyticBackend:
    """The analytic single-scattering clear-sky backend (no gas absorption).

    Implements :class:`~orss.atmosphere.model.Backend`. The tables are built with
    :meth:`AtmosphereTables.from_simple_products` (there is no line structure, so the
    products of tabulated values are exact for this backend).

    Attributes:
        solar_1au: the solar irradiance at 1 AU, brought onto the requested grid with
            :meth:`~orss.atmosphere.solar_irradiance.SolarSpectrum.on_grid` (it must cover
            every bin of the grid, half a step beyond each end, unless it is already on the
            grid); the backend applies the Earth-Sun distance, once.
    """

    solar_1au: SolarSpectrum

    @property
    def name(self) -> str:
        return "analytic-single-scattering"

    @property
    def version(self) -> str:
        """``"1"`` plus a digest of the solar spectrum, so a different spectrum gives a
        different cache key."""
        return f"1+{self.solar_1au.digest()[:12]}"

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        """Tables for ``state`` and ``geometry`` on ``grid``.

        The sky is **isotropic** with coefficient ``E_diff / pi``, so that
        ``AtmosphereTables.diffuse_horizontal_irradiance_w_m2_nm()`` returns the single-scattered
        diffuse horizontal irradiance ``E_diff``. The angular distribution of the real sky
        (brighter near the sun and the horizon) is discarded; only its horizontal irradiance is
        kept.

        Raises:
            InvalidSolarSpectrumError: the solar spectrum does not cover the bins of ``grid``.
            OutsideAnalyticValidityError: ``geometry.sensor_altitude_m`` is not ``None`` (only
                a sensor above the atmosphere is supported), and the cases below.
            OutsideAnalyticValidityError: a zenith angle above :data:`MAX_ZENITH_DEG`, a
                wavelength outside the supported range, or a slant optical depth
                ``tau / cos(zenith)`` above :data:`MAX_SLANT_OPTICAL_DEPTH` at any wavelength.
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
        return AtmosphereTables.from_simple_products(
            grid=grid,
            solar_irradiance_toa_w_m2_nm=toa,
            direct_irradiance_normal_w_m2_nm=direct_irradiance(toa, tau, mu0),
            sky_bases=(IsotropicSky(),),
            sky_radiance_coeff_w_m2_sr_nm=(e_diff / math.pi)[np.newaxis, :],
            transmittance_up=upward_transmittance(tau, mu),
            # TODO(WP-1.4f): the diffuse upward transmittance of the single-scattering model.
            transmittance_up_diffuse=np.zeros(grid.size),
            path_radiance_w_m2_sr_nm=path_radiance(toa, tau, omega, phase, mu0, mu),
            spherical_albedo=spherical_albedo(layer),
            state=state,
            geometry=geometry,
            backend_name=self.name,
            backend_version=self.version,
            solar_label=self.solar_1au.label,
            solar_is_synthetic=self.solar_1au.is_synthetic,
            approximation="single-scattering",
        )
