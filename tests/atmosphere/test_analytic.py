"""WP-1.4 AC7, AC8, AC10: the analytic single-scattering backend.

Every physical expectation here comes from an independent oracle: a published table, a closed
form written out in the test, or a numerical integral (``scipy.integrate``, or a brute-force
grid) of the underlying physical statement, never from the function under test itself.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy import constants
from scipy.integrate import quad

from orss.atmosphere.analytic import (
    MAX_SLANT_OPTICAL_DEPTH,
    MAX_ZENITH_DEG,
    AnalyticBackend,
    LayerOptics,
    aerosol_optical_depth,
    diffuse_horizontal_irradiance,
    diffuse_radiance_downward,
    direct_irradiance,
    henyey_greenstein_phase_function,
    layer_optics,
    path_radiance,
    rayleigh_optical_depth,
    rayleigh_phase_function,
    spherical_albedo,
    upward_transmittance,
)
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    Backend,
    IsotropicSky,
    NoAtmosphereBackend,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import (
    solar_irradiance_from_arrays,
    synthetic_solar_irradiance,
)
from orss.core import SpectralGrid
from orss.errors import (
    AtmosphereError,
    InvalidAtmosphereStateError,
    InvalidSolarSpectrumError,
    OutsideAnalyticValidityError,
)

FloatArray = NDArray[np.float64]

# Deterministic, file-free hypothesis runs.
HYPOTHESIS = settings(max_examples=60, deadline=None, database=None, derandomize=True)

CITATION = (
    "B. A. Bodhaine, N. B. Wood, E. G. Dutton, J. R. Slusser, J. Atmos. Oceanic Technol. 16, "
    "1854-1861 (1999), Table 3 (sea level, 1013.25 mb, 360 ppm CO2)"
)

# --------------------------------------------------------------------- independent oracles


def p_rayleigh(cos_theta: FloatArray | float) -> FloatArray | float:
    return 0.76 + 0.72 * np.square(cos_theta)


def p_hg(cos_theta: FloatArray | float, g: float) -> FloatArray | float:
    return np.asarray((1.0 - g * g) / (1.0 + g * g - 2.0 * g * np.asarray(cos_theta)) ** 1.5)


def omega_p(
    cos_theta: FloatArray | float, tau_r: float, tau_a: float, omega_a: float, g: float
) -> float:
    """``omega * P`` of the layer: ``(tau_R P_R + omega_a tau_a P_HG) / tau``."""
    tau = tau_r + tau_a
    return float((tau_r * p_rayleigh(cos_theta) + omega_a * tau_a * p_hg(cos_theta, g)) / tau)


def bodhaine_formula(wavelength_um: float) -> float:
    """Eq. (30) of Bodhaine et al. (1999), re-typed here for the reference-case assembly check."""
    x2 = wavelength_um**2
    return (
        0.0021520
        * (1.0455996 - 341.29061 / x2 - 0.90230850 * x2)
        / (1.0 + 0.0027059889 / x2 - 85.968563 * x2)
    )


def planck_irradiance_oracle(wavelength_nm: float, temperature_k: float, tsi: float) -> float:
    """TSI * pi * B(lambda, T) / (sigma T^4), per nm, from the Planck law written out."""
    lam = wavelength_nm * 1e-9
    b_per_m = (
        2.0
        * constants.h
        * constants.c**2
        / lam**5
        / math.expm1(constants.h * constants.c / (lam * constants.k * temperature_k))
    )
    return tsi * math.pi * b_per_m * 1e-9 / (constants.sigma * temperature_k**4)


GRID = SpectralGrid.regular(450.0, 2500.0, 50.0)
SOLAR = synthetic_solar_irradiance()
BACKEND = AnalyticBackend(SOLAR)


def state(**overrides: float) -> AtmosphereState:
    values = {
        "surface_pressure_hpa": 1013.25,
        "aod_550nm": 0.1,
        "angstrom_exponent": 1.3,
        "aerosol_single_scattering_albedo": 0.95,
        "aerosol_asymmetry": 0.7,
    }
    values.update(overrides)
    return AtmosphereState(**values)


def zero_pressure_state() -> AtmosphereState:
    """A state with no air and no aerosol. ``AtmosphereState`` validates pressure to
    [300, 1100] hPa, so a zero-pressure state can only be made by bypassing its constructor;
    this is done here to test the backend's limit (see the report: the model's lower bound
    makes the no-atmosphere limit unreachable through the public constructor)."""
    result = state(aod_550nm=0.0)
    object.__setattr__(result, "surface_pressure_hpa", 0.0)
    return result


def geometry(**overrides: float) -> SunViewGeometry:
    values = {
        "solar_zenith_deg": 30.0,
        "solar_azimuth_deg": 20.0,
        "view_zenith_deg": 20.0,
        "view_azimuth_deg": 100.0,
        "earth_sun_distance_au": 1.0,
    }
    values.update(overrides)
    return SunViewGeometry(**values)


# ----------------------------------------------------------------- 1. Rayleigh optical depth

# (wavelength in micrometres, tau_R at 1013.25 mb) from Table 3 of Bodhaine et al. (1999).
BODHAINE_TABLE_3 = [
    (0.300, 1.2164),
    (0.400, 0.36022),
    (0.450, 0.22111),
    (0.500, 0.14336),
    (0.550, 0.097069),
    (0.600, 0.068092),
    (0.700, 0.036424),
    (0.800, 0.021228),
    (0.900, 0.013200),
    (1.000, 0.0086366),
]


@pytest.mark.parametrize(("wavelength_um", "published"), BODHAINE_TABLE_3)
def test_rayleigh_optical_depth_matches_the_published_table(
    wavelength_um: float, published: float
) -> None:
    """WP-1.4 AC8: against Table 3 of Bodhaine et al. (1999).

    Tolerance: the paper states that its Eq. (30) fit reproduces the table to 0.01 % over
    250-850 nm and 0.05 % to 1000 nm. Added to that, the table is printed to five significant
    digits and the prefactor of Eq. (30) to five (relative rounding up to 2e-5 each), so the
    tolerance is 2e-4 up to 850 nm and 7e-4 beyond.
    """
    tolerance = 2e-4 if wavelength_um <= 0.85 else 7e-4
    value = rayleigh_optical_depth(wavelength_um * 1e3, 1013.25)
    assert float(value) == pytest.approx(published, rel=tolerance, abs=0), CITATION


def test_rayleigh_optical_depth_scales_linearly_with_pressure() -> None:
    """WP-1.4 AC7: tau_R(P) = tau_R(1013.25 hPa) * P / 1013.25 hPa."""
    wavelength = np.array([450.0, 700.0, 1600.0])
    base = rayleigh_optical_depth(wavelength, 1013.25)
    for pressure in (300.0, 680.0, 1100.0):
        scaled = rayleigh_optical_depth(wavelength, pressure)
        assert scaled == pytest.approx(base * pressure / 1013.25, rel=1e-12, abs=0)
    assert np.all(rayleigh_optical_depth(wavelength, 0.0) == 0.0)
    # Mauna Loa, 680 mb: Table 3 gives 6.0698e-02 at 0.560 um and 0.090188 at sea level; the
    # ratio is the pressure ratio times the small difference in gravity (0.2 %), so the
    # linear scaling agrees with the paper's own MLO column to 0.3 %.
    ratio = 6.0698e-02 / 9.0188e-02
    assert ratio == pytest.approx(680.0 / 1013.25, rel=3e-3, abs=0)


def test_rayleigh_optical_depth_is_close_to_a_minus_four_power_law() -> None:
    """WP-1.4 AC8: tau_R(400 nm) / tau_R(800 nm) is near 16, a little above.

    A pure lambda^-4 law gives 2^4 = 16. The refractive index of air falls with wavelength
    and the King factor rises towards the blue, so the effective exponent is about 4.08 and
    the ratio about 16.9. The published values give 0.36022 / 0.021228 = 16.969.
    """
    ratio = float(rayleigh_optical_depth(400.0, 1013.25) / rayleigh_optical_depth(800.0, 1013.25))
    assert 16.0 < ratio < 17.5
    assert ratio == pytest.approx(0.36022 / 0.021228, rel=5e-4, abs=0)


def test_rayleigh_optical_depth_is_tiny_but_positive_in_the_swir() -> None:
    """The extrapolation beyond the fit's stated range stays small and positive."""
    tau = rayleigh_optical_depth(np.array([1100.0, 1600.0, 2200.0, 2500.0]), 1013.25)
    assert np.all(tau > 0.0)
    assert np.all(np.diff(tau) < 0.0)
    assert float(tau[-1]) < 3e-4


@pytest.mark.parametrize("bad", [200.0, 3000.0, float("nan")])
def test_rayleigh_optical_depth_rejects_wavelengths_outside_the_range(bad: float) -> None:
    with pytest.raises(OutsideAnalyticValidityError, match="wavelength_nm"):
        rayleigh_optical_depth(np.array([500.0, bad]), 1013.25)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_rayleigh_optical_depth_rejects_bad_pressure(bad: float) -> None:
    with pytest.raises(ValueError, match="surface_pressure_hpa"):
        rayleigh_optical_depth(550.0, bad)
    # WP-1.4e item 7: and it is the package's own error (still a ValueError)
    with pytest.raises(InvalidAtmosphereStateError, match="surface_pressure_hpa"):
        rayleigh_optical_depth(550.0, bad)


# --------------------------------------------------------------------- 2. aerosol optical depth


def test_aerosol_law_is_exact_at_550_nm_and_matches_a_hand_value() -> None:
    """WP-1.4 AC7: tau_a = AOD_550 (lambda / 550)^-alpha."""
    assert float(aerosol_optical_depth(550.0, 0.37, 1.3)) == pytest.approx(0.37, rel=1e-14, abs=0)
    # Hand value: 0.2 * 2^-1.3, 2^-1.3 = 0.406126 (ln 2 * 1.3 = 0.90109, exp(-0.90109) = 0.40613).
    assert float(aerosol_optical_depth(1100.0, 0.2, 1.3)) == pytest.approx(
        0.2 * 0.406126, rel=2e-6, abs=0
    )
    # A negative exponent makes the spectrum rise with wavelength.
    assert float(aerosol_optical_depth(1100.0, 0.2, -0.5)) == pytest.approx(
        0.2 * math.sqrt(2.0), rel=1e-12, abs=0
    )


def test_aerosol_law_with_zero_exponent_is_flat() -> None:
    wavelength = np.array([400.0, 550.0, 1000.0, 2500.0])
    tau = aerosol_optical_depth(wavelength, 0.25, 0.0)
    assert np.all(tau == 0.25)
    # Not trivially flat: the same wavelengths with alpha = 1 are not.
    assert np.ptp(aerosol_optical_depth(wavelength, 0.25, 1.0)) > 0.1


# ------------------------------------------------------------------------- 3. phase functions

G_VALUES = (-0.5, 0.0, 0.3, 0.7, 0.9)


@pytest.mark.parametrize("g", G_VALUES)
def test_henyey_greenstein_is_normalised_and_has_asymmetry_g(g: float) -> None:
    """(1/4pi) * integral over the sphere = 1 and <cos Theta> = g, by quadrature."""

    def integrate(weight: float) -> float:
        def integrand(theta: float) -> float:
            value = float(henyey_greenstein_phase_function(math.degrees(theta), g))
            return float(value * math.cos(theta) ** weight * math.sin(theta))

        # 2 pi sin(theta) dtheta / (4 pi) = sin(theta) dtheta / 2.
        value, _ = quad(integrand, 0.0, math.pi, epsabs=1e-13, epsrel=1e-10, limit=200)
        return 0.5 * value

    assert integrate(0) == pytest.approx(1.0, rel=1e-9, abs=0)
    # <cos Theta> = g; for g = 0 the mean is 0 so compare against an absolute bound.
    if g == 0.0:
        assert abs(integrate(1)) < 1e-12
    else:
        assert integrate(1) == pytest.approx(g, rel=1e-9, abs=0)


def test_rayleigh_phase_function_is_normalised_and_has_known_values() -> None:
    def integrand(theta: float) -> float:
        return float(rayleigh_phase_function(math.degrees(theta))) * math.sin(theta)

    value, _ = quad(integrand, 0.0, math.pi, epsabs=0, epsrel=1e-12)
    assert 0.5 * value == pytest.approx(1.0, rel=1e-10, abs=0)
    assert rayleigh_phase_function(np.array([0.0, 90.0, 180.0])) == pytest.approx(
        [1.48, 0.76, 1.48], rel=1e-12, abs=0
    )


def test_henyey_greenstein_is_forward_peaked_for_positive_g() -> None:
    forward = float(henyey_greenstein_phase_function(0.0, 0.7))
    backward = float(henyey_greenstein_phase_function(180.0, 0.7))
    assert forward == pytest.approx((1 - 0.49) / (1 - 0.7) ** 3, rel=1e-12, abs=0)
    assert backward == pytest.approx((1 - 0.49) / (1 + 0.7) ** 3, rel=1e-12, abs=0)
    assert forward > 100.0 * backward


# ----------------------------------------------------------------- layer optics and mixing


def test_layer_optics_combines_rayleigh_and_aerosol_as_specified() -> None:
    """tau = tau_R + tau_a; tau_s = tau_R + omega_a tau_a; omega = tau_s / tau; P mixed by
    scattering optical depth. Hand numbers: tau_R = 0.2, tau_a = 0.1, omega_a = 0.9, g = 0."""
    layer = LayerOptics(np.array([0.2]), np.array([0.1]), 0.9, 0.0)
    assert layer.optical_depth == pytest.approx([0.3], rel=1e-14, abs=0)
    assert layer.scattering_optical_depth == pytest.approx([0.29], rel=1e-14, abs=0)
    assert layer.single_scattering_albedo == pytest.approx([0.29 / 0.3], rel=1e-14, abs=0)
    # At Theta = 90 deg: P_R = 0.76 and P_HG(g = 0) = 1.
    expected = (0.2 * 0.76 + 0.9 * 0.1 * 1.0) / 0.29
    assert layer.phase_function(90.0) == pytest.approx([expected], rel=1e-12, abs=0)


def test_layer_optics_edge_cases_without_scattering() -> None:
    """omega = 0 where tau = 0; the Rayleigh phase function where tau_s = 0."""
    empty = LayerOptics(np.zeros(2), np.zeros(2), 0.5, 0.7)
    assert np.all(empty.single_scattering_albedo == 0.0)
    assert empty.phase_function(60.0) == pytest.approx(
        [float(rayleigh_phase_function(60.0))] * 2, rel=1e-12, abs=0
    )
    absorbing = LayerOptics(np.zeros(1), np.array([0.2]), 0.0, 0.7)  # tau > 0, tau_s = 0
    assert absorbing.single_scattering_albedo[0] == 0.0
    assert absorbing.phase_function(60.0)[0] == pytest.approx(
        float(rayleigh_phase_function(60.0)), rel=1e-12, abs=0
    )
    w_r, w_a = empty.scattering_weights()
    assert np.all(w_r == 0.0)
    assert np.all(w_a == 0.0)


def test_layer_optics_follows_the_state() -> None:
    wavelength = np.array([450.0, 550.0, 865.0])
    layer = layer_optics(wavelength, state())
    assert layer.tau_rayleigh == pytest.approx(
        [bodhaine_formula(w * 1e-3) for w in wavelength], rel=1e-12, abs=0
    )
    assert layer.tau_aerosol == pytest.approx(
        [0.1 * (w / 550.0) ** -1.3 for w in wavelength], rel=1e-12, abs=0
    )
    assert layer.aerosol_single_scattering_albedo == 0.95
    assert layer.aerosol_asymmetry == 0.7


# -------------------------------------------------------- 4. direct beam and transmittance


def test_direct_beam_and_upward_transmittance_closed_forms() -> None:
    """WP-1.4 AC8: Beer-Lambert closed forms for chosen tau and angles."""
    e0 = np.array([1.5, 0.8])
    tau = np.array([0.3, 0.05])
    mu0 = math.cos(math.radians(40.0))  # 0.766044...
    mu = math.cos(math.radians(25.0))  # 0.906307...
    e_dir = direct_irradiance(e0, tau, mu0)
    assert e_dir == pytest.approx(
        [1.5 * math.exp(-0.3 / 0.7660444431189780), 0.8 * math.exp(-0.05 / 0.7660444431189780)],
        rel=1e-12,
        abs=0,
    )
    assert upward_transmittance(tau, mu) == pytest.approx(
        [math.exp(-0.3 / 0.9063077870366499), math.exp(-0.05 / 0.9063077870366499)],
        rel=1e-12,
        abs=0,
    )


def test_no_scatterers_means_an_unattenuated_beam() -> None:
    """Zero pressure and zero aerosol: E_dir = E0 and T_up = 1 exactly."""
    wavelength = np.array([450.0, 1000.0, 2200.0])
    layer = layer_optics(wavelength, zero_pressure_state())
    e0 = np.array([1.9, 1.2, 0.3])
    assert np.array_equal(direct_irradiance(e0, layer.optical_depth, 0.6), e0)
    assert np.all(upward_transmittance(layer.optical_depth, 0.6) == 1.0)


# ---------------------------------------------------------- 5. path radiance against quadrature

PATH_CASES = [
    # (tau, mu0, mu, omega, P)
    (0.05, 0.9, 0.95, 0.9, 0.8),
    (0.3, 0.5, 0.8, 1.0, 1.7),
    (0.3, 0.8, 0.8, 0.95, 0.3),  # mu0 = mu
    (0.8, 0.4, 0.3, 0.7, 2.5),
    (1.5, 0.2, 0.9, 1.0, 0.6),  # beyond the backend's limit: the formula is still exact
    (0.01, 0.99, 0.1, 0.5, 1.1),
    (2.0, 0.6, 0.6, 0.85, 5.0),
]


@pytest.mark.parametrize(("tau", "mu0", "mu", "omega", "phase"), PATH_CASES)
def test_path_radiance_closed_form_equals_the_source_integral(
    tau: float, mu0: float, mu: float, omega: float, phase: float
) -> None:
    """WP-1.4 AC8: integrate the single-scattering source function over optical depth t.

    The beam reaching depth t is E0 exp(-t / mu0); scattering towards the sensor adds
    omega P / (4 pi) per unit optical depth along the slant path dt / mu; the path is
    attenuated by exp(-t / mu). Tolerance 1e-9: quad is asked for 1e-12 relative accuracy.
    """
    e0 = 1.7

    def integrand(t: float) -> float:
        return e0 / (4.0 * math.pi) * omega * phase * math.exp(-t / mu0) * math.exp(-t / mu) / mu

    reference, _ = quad(integrand, 0.0, tau, epsabs=0, epsrel=1e-12)
    value = path_radiance(np.array([e0]), np.array([tau]), omega, phase, mu0, mu)
    assert float(value[0]) == pytest.approx(reference, rel=1e-9, abs=0)


def test_path_radiance_thin_limit_and_first_correction() -> None:
    """For tau << 1: L = (E0 / 4 pi) omega P tau / mu * (1 - x / 2 + x^2 / 6 ...), where
    x = tau (1 / mu0 + 1 / mu).

    With tau = 1e-3, mu0 = 0.8, mu = 0.6: x = 2.9e-3, the relative size of the neglected
    term after the first correction is x / 3 = 1e-3, so the tolerance on the correction -x/2
    (1.45e-3) is 5 % of it.
    """
    tau, mu0, mu, omega, phase, e0 = 1e-3, 0.8, 0.6, 0.9, 1.3, 2.0
    leading = e0 / (4.0 * math.pi) * omega * phase * tau / mu
    value = float(path_radiance(np.array([e0]), np.array([tau]), omega, phase, mu0, mu)[0])
    x = tau * (1.0 / mu0 + 1.0 / mu)
    assert value == pytest.approx(
        leading, rel=2 * x / 2, abs=0
    )  # within the size of the correction
    assert value / leading - 1.0 == pytest.approx(-x / 2.0, rel=0.05, abs=0)


# ------------------------------------------------------------------------------ 6. diffuse sky


@pytest.mark.parametrize(
    ("tau", "mu0", "mu_d"),
    [
        (0.3, 0.6, 0.2),
        (0.3, 0.6, 0.95),
        (0.05, 0.9, 0.35),
        (1.0, 0.5, 0.05),
        (0.3, 0.6, 0.6 * (1.0 + 1e-7)),  # very close to the removable singularity
        (0.3, 0.6, 0.6 * (1.0 - 1e-5)),
    ],
)
def test_downward_radiance_closed_form_equals_the_source_integral(
    tau: float, mu0: float, mu_d: float
) -> None:
    """The beam at depth t, E0 exp(-t / mu0), is scattered towards the surface with strength
    omega P / (4 pi) dt / mu_d and attenuated over the remaining depth by exp(-(tau - t) / mu_d)."""
    e0, omega, phase = 1.4, 0.9, 1.2

    def integrand(t: float) -> float:
        return (
            e0
            / (4.0 * math.pi)
            * omega
            * phase
            * math.exp(-t / mu0)
            * math.exp(-(tau - t) / mu_d)
            / mu_d
        )

    reference, _ = quad(integrand, 0.0, tau, epsabs=0, epsrel=1e-12)
    value = diffuse_radiance_downward(np.array([e0]), np.array([tau]), omega, phase, mu0, mu_d)
    # 1e-9 relative: quad is asked for 1e-12; the closed form itself is evaluated without
    # cancellation near mu_d = mu0 (the 1e-7 case would lose 7 digits in the naive form).
    assert float(value[0]) == pytest.approx(reference, rel=1e-9, abs=0)


def test_downward_radiance_at_the_singular_point_uses_the_limit() -> None:
    """mu_d = mu0: I = (E0 / 4 pi) omega P (tau / mu0) exp(-tau / mu0), with no warning."""
    tau, mu0 = 0.4, 0.7
    with warnings.catch_warnings(), np.errstate(divide="raise", invalid="raise", over="raise"):
        warnings.simplefilter("error")
        value = diffuse_radiance_downward(
            np.array([1.0, 0.0]), np.array([tau, 0.0]), 1.0, 1.0, mu0, mu0
        )
    expected = tau / mu0 * math.exp(-tau / mu0) / (4.0 * math.pi)
    assert float(value[0]) == pytest.approx(expected, rel=1e-13, abs=0)
    assert value[1] == 0.0  # no optical depth, no scattering, and no 0 / 0


def brute_force_diffuse_irradiance(
    e0: float, tau_r: float, tau_a: float, omega_a: float, g: float, zenith_deg: float
) -> float:
    """Hemisphere integral of the closed-form radiance, on a dense grid, written out here.

    Gauss-Legendre (300 nodes) in mu_d on each side of mu0 and 512 azimuth nodes; the kernel is
    evaluated in its textbook form (no singular handling is needed because no node sits at mu0).
    """
    mu0 = math.cos(math.radians(zenith_deg))
    sin0 = math.sin(math.radians(zenith_deg))
    tau = tau_r + tau_a
    x, w = leggauss(300)
    nodes = 0.5 * mu0 * (x + 1.0)
    weights = 0.5 * mu0 * w
    if mu0 < 1.0:
        nodes = np.concatenate([nodes, mu0 + 0.5 * (1.0 - mu0) * (x + 1.0)])
        weights = np.concatenate([weights, 0.5 * (1.0 - mu0) * w])
    n_phi = 512
    phi = (np.arange(n_phi) + 0.5) * (2.0 * math.pi / n_phi)
    mu_d = nodes[:, None]
    cos_theta = mu0 * mu_d + sin0 * np.sqrt(1.0 - mu_d**2) * np.cos(phi)[None, :]
    kernel = mu0 / (mu0 - mu_d) * (np.exp(-tau / mu0) - np.exp(-tau / mu_d))
    radiance = (
        e0
        / (4.0 * math.pi)
        * ((tau_r * p_rayleigh(cos_theta) + omega_a * tau_a * p_hg(cos_theta, g)) / tau)
        * kernel
    )
    return float(np.sum(radiance * mu_d * weights[:, None]) * (2.0 * math.pi / n_phi))


@pytest.mark.parametrize(("zenith", "g"), [(0.0, 0.7), (35.0, 0.7), (60.0, -0.4), (35.0, 0.9)])
def test_diffuse_irradiance_matches_a_brute_force_hemisphere_integral(
    zenith: float, g: float
) -> None:
    """WP-1.4 AC7: E_diff by the module (exact azimuth mean, graded panels) against the 2-D
    brute-force grid above. The grid error is below 1e-9 (checked by doubling the nodes and the
    azimuth points), so the tolerance is 1e-7 relative."""
    tau_r = np.array([0.2, 0.01, 0.0005])
    tau_a = np.array([0.1, 0.08, 0.0003])
    layer = LayerOptics(tau_r, tau_a, 0.9, g)
    e0 = np.array([1.0, 1.5, 0.7])
    value = diffuse_horizontal_irradiance(e0, layer, zenith)
    reference = [
        brute_force_diffuse_irradiance(e0[i], tau_r[i], tau_a[i], 0.9, g, zenith) for i in range(3)
    ]
    assert value == pytest.approx(reference, rel=1e-7, abs=0)


def test_diffuse_irradiance_quadrature_is_converged() -> None:
    """WP-1.4 AC7: converged to 1e-6 relative; compared with far more nodes and panels, over
    the aerosol asymmetries the state allows in practice, thin and thick layers, and angles."""
    for g in (-0.9, 0.0, 0.7, 0.95):
        layer = LayerOptics(np.array([2e-4, 0.05, 0.5]), np.array([1e-4, 0.1, 0.4]), 0.9, g)
        for zenith in (0.0, 30.0, 70.0):
            e0 = np.ones(3)
            default = diffuse_horizontal_irradiance(e0, layer, zenith)
            fine = diffuse_horizontal_irradiance(
                e0, layer, zenith, nodes_per_panel=24, refinements=30
            )
            coarse = diffuse_horizontal_irradiance(
                e0, layer, zenith, nodes_per_panel=4, refinements=6
            )
            assert default == pytest.approx(fine, rel=1e-6, abs=0)
            # Not trivially converged: a coarse rule is visibly worse for the thin layers.
            if g == 0.95 and zenith == 30.0:
                assert abs(coarse[0] / fine[0] - 1.0) > 1e-5


def test_diffuse_irradiance_thin_limit_for_rayleigh_is_half_of_the_scattered_beam() -> None:
    """For pure Rayleigh scattering the fraction scattered into the downward hemisphere is
    one half; as tau -> 0 at mu0 = 1, E_diff / (E0 tau_s) -> 0.5.

    The first correction is not proportional to tau: its integrand, proportional to
    1 / mu_d over the sky, diverges logarithmically at the horizon, so the deficit is of order
    tau ln(1/tau). The tolerance is 1.5 tau (1 + ln(1/tau)); the observed deficit is about
    0.5 tau ln(1/tau) at these optical depths.
    """
    for tau in (1e-2, 1e-3, 1e-4):
        layer = LayerOptics(np.array([tau]), np.zeros(1), 1.0, 0.0)
        ratio = float(diffuse_horizontal_irradiance(np.ones(1), layer, 0.0)[0]) / tau
        assert ratio < 0.5  # attenuation only removes light
        assert ratio == pytest.approx(0.5, abs=1.5 * tau * (1.0 + math.log(1.0 / tau)), rel=0)
    # The same limit at an oblique sun (the hemisphere fraction is 1/2 for every incidence
    # because the quadrupole term of the Rayleigh function integrates to the same on any
    # hemisphere): E_diff / (E0 mu0 ... ) is not asked, only the per-beam fraction E_diff /
    # (E0 tau): the diffuse flux on the horizontal plane per unit normal-beam scattering.
    layer = LayerOptics(np.array([1e-4]), np.zeros(1), 1.0, 0.0)
    oblique = float(diffuse_horizontal_irradiance(np.ones(1), layer, 60.0)[0]) / 1e-4
    assert oblique == pytest.approx(0.5, abs=1.5e-4 * (1.0 + math.log(1e4)), rel=0)


def test_diffuse_irradiance_vanishes_without_scattering() -> None:
    layer = LayerOptics(np.zeros(3), np.zeros(3), 0.9, 0.7)
    assert np.all(diffuse_horizontal_irradiance(np.ones(3), layer, 45.0) == 0.0)
    absorbing = LayerOptics(np.zeros(1), np.array([0.2]), 0.0, 0.7)
    assert np.all(diffuse_horizontal_irradiance(np.ones(1), absorbing, 45.0) == 0.0)


# -------------------------------------------------------------------- 7. energy conservation


def upward_flux_fraction(
    layer_tau_r: float, layer_tau_a: float, g: float, zenith_deg: float
) -> float:
    """Single-scattered flux leaving the top of a conservative layer, divided by E0 mu0.

    The closed-form path radiance (written out here) integrated over the upward hemisphere:
    Gauss-Legendre (96 nodes) in mu and the periodic trapezoid rule (192 nodes) in azimuth.
    """
    mu0 = math.cos(math.radians(zenith_deg))
    sin0 = math.sin(math.radians(zenith_deg))
    tau = layer_tau_r + layer_tau_a
    x, w = leggauss(96)
    mu = 0.5 * (x + 1.0)[:, None]
    weight = 0.5 * w[:, None]
    n_phi = 192
    phi = (np.arange(n_phi) + 0.5) * (2.0 * math.pi / n_phi)
    # cos Theta between the incoming beam direction (-s) and the outgoing direction (v).
    cos_theta = -(mu0 * mu + sin0 * np.sqrt(1.0 - mu**2) * np.cos(phi)[None, :])
    phase = (
        layer_tau_r * p_rayleigh(cos_theta) + layer_tau_a * p_hg(cos_theta, g)
    ) / tau  # omega = 1
    radiance = (
        1.0
        / (4.0 * math.pi)
        * phase
        * mu0
        / (mu0 + mu)
        * (1.0 - np.exp(-tau * (1.0 / mu0 + 1.0 / mu)))
    )
    flux = np.sum(radiance * mu * weight) * (2.0 * math.pi / n_phi)
    return float(flux / mu0)


def energy_residual(tau: float, zenith_deg: float = 35.0, g: float = 0.7) -> float:
    """(E0 mu0 - direct - diffuse down - diffuse up) / (E0 mu0) for a conservative layer
    with 60 % of the optical depth molecular and 40 % aerosol (single-scattering albedo 1)."""
    tau_r, tau_a = 0.6 * tau, 0.4 * tau
    mu0 = math.cos(math.radians(zenith_deg))
    layer = LayerOptics(np.array([tau_r]), np.array([tau_a]), 1.0, g)
    diffuse = float(diffuse_horizontal_irradiance(np.ones(1), layer, zenith_deg)[0]) / mu0
    direct = math.exp(-tau / mu0)
    return 1.0 - direct - diffuse - upward_flux_fraction(tau_r, tau_a, g, zenith_deg)


def test_energy_is_conserved_up_to_the_doubly_scattered_remainder() -> None:
    """WP-1.4 AC8: direct + single-scattered diffuse down + single-scattered flux up equals the
    incident horizontal irradiance except for light that is scattered a second time.

    That remainder R(tau) is non-negative (single-scattered light can only be attenuated on
    its way out) and second order in tau up to a logarithm: it is not exactly proportional to
    tau^2, because the single-scattered light leaving near the horizon travels a path 1 / mu
    long and the integral of that over directions diverges logarithmically until mu ~ tau, so
    R ~ c tau^2 ln(1/tau). Observed here (tau = 0.2, 0.1, 0.05): R(2 tau) / R(tau) is 3.11
    and 3.30, below the pure-tau^2 value 4 and rising towards it, and R / (tau^2 ln(1/tau))
    is 0.74, 0.66, 0.62, changing by 7 % per halving (0.51 at tau = 0.001).
    Tolerances: the ratios must lie in [3.0, 3.5], increase, and R / (tau^2 ln(1/tau)) must lie
    in [0.55, 0.8] and decrease.
    """
    taus = (0.2, 0.1, 0.05)
    residuals = [energy_residual(tau) for tau in taus]
    assert all(r > 0.0 for r in residuals)
    first = residuals[0] / residuals[1]
    second = residuals[1] / residuals[2]
    assert 3.0 < first < 3.5
    assert 3.0 < second < 3.5
    assert second > first
    scaled = [r / (tau**2 * math.log(1.0 / tau)) for r, tau in zip(residuals, taus, strict=True)]
    assert all(0.55 < v < 0.8 for v in scaled)
    assert scaled[0] > scaled[1] > scaled[2]
    # An exact tau^2 law (ratio 4) is excluded: the observed ratios are 15 % below it.
    assert second < 3.7


def test_the_doubly_scattered_remainder_is_a_large_fraction_at_the_validity_limit() -> None:
    """The remainder as a fraction of the first-order scattered flux E0 mu0 (1 - exp(-tau/mu0))
    is about 20 % at tau = 0.2 and 55 % at tau = 1 (overhead sun): single scattering
    under-represents the sky there. Documented in docs/science/physics/atmosphere.md."""
    thin = energy_residual(0.2, 0.0) / (1.0 - math.exp(-0.2))
    limit = energy_residual(1.0, 0.0) / (1.0 - math.exp(-1.0))
    assert thin == pytest.approx(0.20, abs=0.02, rel=0)
    assert limit == pytest.approx(0.55, abs=0.03, rel=0)


@pytest.mark.parametrize("zenith", [0.0, 35.0, 65.0])
def test_energy_residual_is_non_negative_for_other_angles(zenith: float) -> None:
    for tau in (0.3, 0.1, 0.02):
        # 1e-7: the quadratures are converged to better than 1e-8 absolute (checked by
        # doubling nodes), far below the smallest residual, about 3e-5 for tau = 0.02.
        assert energy_residual(tau, zenith) > 1e-7


@given(
    tau_r=st.floats(0.0, 1.0),
    tau_a=st.floats(0.0, 1.0),
    omega_a=st.floats(0.0, 1.0),
    g=st.floats(-0.95, 0.95),
    zenith=st.floats(0.0, 85.0),
)
@HYPOTHESIS
def test_direct_plus_diffuse_never_exceeds_the_incident_horizontal_irradiance(
    tau_r: float, tau_a: float, omega_a: float, g: float, zenith: float
) -> None:
    """WP-1.4 AC8: E_dir mu0 + E_diff <= E0 mu0, over the valid range and beyond."""
    mu0 = math.cos(math.radians(zenith))
    layer = LayerOptics(np.array([tau_r]), np.array([tau_a]), omega_a, g)
    direct = float(direct_irradiance(np.ones(1), layer.optical_depth, mu0)[0]) * mu0
    diffuse = float(diffuse_horizontal_irradiance(np.ones(1), layer, zenith)[0])
    assert direct >= 0.0
    assert diffuse >= 0.0
    # 1e-9 absolute-relative slack for the quadrature's own error (about 1e-12 here).
    assert direct + diffuse <= mu0 * (1.0 + 1e-9)


# --------------------------------------------------------------------------- spherical albedo


def brute_force_albedo(tau_r: float, tau_a: float, omega_a: float, g: float) -> float:
    """Single-scattering back-return of isotropic upward light, written out as a 3-D integral.

    s = omega/(4 pi^2) * integral dOmega_d dOmega_u P(Theta) mu_u mu_d / (mu_u + mu_d)
        * [1 - exp(-tau (1/mu_u + 1/mu_d))],   cos Theta = -mu_u mu_d + sin sin cos(dphi)
    evaluated with 3 x 60 Gauss-Legendre nodes per cosine axis (panels [0, .01], [.01, .1],
    [.1, 1]) and 128 azimuth nodes.
    """
    tau = tau_r + tau_a
    x, w = leggauss(60)
    pieces = [(0.0, 0.01), (0.01, 0.1), (0.1, 1.0)]
    mu = np.concatenate([0.5 * (b - a) * (x + 1.0) + a for a, b in pieces])
    weight = np.concatenate([0.5 * (b - a) * w for a, b in pieces])
    sin = np.sqrt(1.0 - mu**2)
    n_phi = 128
    phi = (np.arange(n_phi) + 0.5) * (2.0 * math.pi / n_phi)
    mu_u = mu[:, None, None]
    mu_d = mu[None, :, None]
    cos_theta = -mu_u * mu_d + sin[:, None, None] * sin[None, :, None] * np.cos(phi)[None, None, :]
    omega_phase = (tau_r * p_rayleigh(cos_theta) + omega_a * tau_a * p_hg(cos_theta, g)) / tau
    kernel = mu_u * mu_d / (mu_u + mu_d) * (1.0 - np.exp(-tau * (1.0 / mu_u + 1.0 / mu_d)))
    pair = weight[:, None, None] * weight[None, :, None]
    # (1 / 4 pi^2) * (2 pi from the azimuth difference) * (2 pi / n_phi) per node * n_phi nodes
    return float(
        np.sum(omega_phase * kernel * pair)
        * (2.0 * math.pi / n_phi)
        * 2.0
        * math.pi
        / (4.0 * math.pi**2)
    )


def test_spherical_albedo_matches_the_triple_integral() -> None:
    """The albedo quadrature against the explicit three-fold integral (a different grid).

    Tolerance 1e-7 relative: both rules are converged to better than 3e-8 (checked by
    doubling the nodes and panels: 3e-11 for the module, 3e-8 for the grid at g = 0.9)."""
    tau_r = np.array([0.2, 0.05, 0.001])
    tau_a = np.array([0.15, 0.1, 0.0005])
    layer = LayerOptics(tau_r, tau_a, 0.9, 0.7)
    value = spherical_albedo(layer)
    reference = [brute_force_albedo(tau_r[i], tau_a[i], 0.9, 0.7) for i in range(3)]
    assert value == pytest.approx(reference, rel=1e-7, abs=0)


def test_spherical_albedo_thin_limit_is_omega_tau() -> None:
    """For Rayleigh, half of the single-scattered light goes to the downward hemisphere
    whatever the incident direction, so s -> omega tau as tau -> 0. As for the diffuse
    irradiance the first correction is of order tau ln(1/tau); tolerance 2 tau (1 + ln(1/tau))
    absolute, relative to tau."""
    for tau in (1e-3, 1e-4):
        layer = LayerOptics(np.array([tau]), np.zeros(1), 1.0, 0.0)
        s = float(spherical_albedo(layer)[0])
        assert s < tau
        assert s / tau == pytest.approx(1.0, abs=2.0 * tau * (1.0 + math.log(1.0 / tau)), rel=0)


def test_spherical_albedo_is_a_fraction_and_grows_with_optical_depth() -> None:
    taus = np.array([0.0, 0.01, 0.1, 0.5, 1.0])
    layer = LayerOptics(taus * 0.7, taus * 0.3, 0.95, 0.7)
    s = spherical_albedo(layer)
    assert s[0] == 0.0
    assert np.all(np.diff(s) > 0.0)
    assert float(s[-1]) < 1.0


# ----------------------------------------------------------------------- 8. backend behaviour


def test_backend_identity_and_protocol() -> None:
    assert isinstance(BACKEND, Backend)
    assert BACKEND.name == "analytic-single-scattering"
    same = AnalyticBackend(synthetic_solar_irradiance())
    other = AnalyticBackend(synthetic_solar_irradiance(temperature_k=5800.0))
    assert BACKEND.version == same.version
    assert BACKEND.version != other.version


def test_backend_tables_have_the_documented_structure() -> None:
    tables = BACKEND.compute(state(), geometry(), GRID)
    assert tables.backend_name == "analytic-single-scattering"
    assert tables.backend_version == BACKEND.version
    assert tables.two_way_resolved is False
    assert tables.sky_bases == (IsotropicSky(),)
    assert tables.sky_radiance_coeff_w_m2_sr_nm.shape == (1, GRID.size)
    # simple products: the stored two-way terms are the plain products
    assert np.array_equal(
        tables.two_way_direct_w_m2_nm,
        tables.direct_irradiance_normal_w_m2_nm * tables.transmittance_up,
    )
    # the isotropic coefficient is E_diff / pi, so the tables return E_diff
    e_diff = diffuse_horizontal_irradiance(
        tables.solar_irradiance_toa_w_m2_nm, layer_optics(GRID.wavelength_nm, state()), 30.0
    )
    assert tables.diffuse_horizontal_irradiance_w_m2_nm() == pytest.approx(e_diff, rel=1e-12, abs=0)
    assert tables.sky_radiance_coeff_w_m2_sr_nm[0] == pytest.approx(
        e_diff / math.pi, rel=1e-12, abs=0
    )


def test_no_atmosphere_limit_reproduces_the_no_atmosphere_backend() -> None:
    """WP-1.4 AC8: zero pressure and zero aerosol give the extraterrestrial beam, zero sky,
    zero path radiance, unit transmittance and zero spherical albedo."""
    s = zero_pressure_state()
    g = geometry(earth_sun_distance_au=1.013)
    analytic = BACKEND.compute(s, g, GRID)
    reference = NoAtmosphereBackend(SOLAR).compute(s, g, GRID)
    for name in (
        "solar_irradiance_toa_w_m2_nm",
        "direct_irradiance_normal_w_m2_nm",
        "sky_radiance_coeff_w_m2_sr_nm",
        "transmittance_up",
        "path_radiance_w_m2_sr_nm",
        "spherical_albedo",
        "two_way_direct_w_m2_nm",
        "two_way_sky_w_m2_sr_nm",
    ):
        assert np.array_equal(getattr(analytic, name), getattr(reference, name)), name
    assert analytic.backend_name != reference.backend_name


def test_azimuths_enter_only_through_their_difference() -> None:
    base = BACKEND.compute(state(), geometry(solar_azimuth_deg=20.0, view_azimuth_deg=100.0), GRID)
    shifted = BACKEND.compute(
        state(), geometry(solar_azimuth_deg=140.0, view_azimuth_deg=220.0), GRID
    )
    # rel 1e-9: the scattering angle is formed from unit vectors, so rotating both azimuths
    # changes the last few bits only.
    for name in ("path_radiance_w_m2_sr_nm", "sky_radiance_coeff_w_m2_sr_nm", "transmittance_up"):
        assert getattr(shifted, name) == pytest.approx(getattr(base, name), rel=1e-9, abs=0)
    # Not trivially invariant: changing only the view azimuth does change the path radiance.
    turned = BACKEND.compute(state(), geometry(view_azimuth_deg=200.0), GRID)
    change = np.abs(turned.path_radiance_w_m2_sr_nm / base.path_radiance_w_m2_sr_nm - 1.0)
    assert float(change.max()) > 0.1


def test_more_aerosol_means_less_direct_beam_and_less_transmittance() -> None:
    clear = BACKEND.compute(state(aod_550nm=0.05), geometry(), GRID)
    hazy = BACKEND.compute(state(aod_550nm=0.2), geometry(), GRID)
    assert np.all(
        hazy.direct_irradiance_normal_w_m2_nm < 0.98 * clear.direct_irradiance_normal_w_m2_nm
    )
    assert np.all(hazy.transmittance_up < 0.98 * clear.transmittance_up)


def test_pure_rayleigh_path_radiance_per_unit_irradiance_falls_with_wavelength() -> None:
    tables = BACKEND.compute(state(aod_550nm=0.0), geometry(), GRID)
    ratio = tables.path_radiance_w_m2_sr_nm / tables.solar_irradiance_toa_w_m2_nm
    assert np.all(np.diff(ratio) < 0.0)
    # Roughly lambda^-4 where the layer is thin: 800 nm to 1600 nm (indices 7 and 23) is a
    # factor near 16.9 (see the optical-depth test), less the saturation factor
    # [1 - exp(-x tau)] / (x tau), which is within 2 % at tau = 0.02 and the angles used.
    assert 15.5 < ratio[7] / ratio[23] < 18.0


def test_earth_sun_distance_scales_irradiances_and_radiances_by_inverse_square() -> None:
    near = BACKEND.compute(state(), geometry(earth_sun_distance_au=0.985), GRID)
    far = BACKEND.compute(state(), geometry(earth_sun_distance_au=1.015), GRID)
    scale = (1.015 / 0.985) ** 2
    for name in (
        "solar_irradiance_toa_w_m2_nm",
        "direct_irradiance_normal_w_m2_nm",
        "sky_radiance_coeff_w_m2_sr_nm",
        "path_radiance_w_m2_sr_nm",
        "two_way_direct_w_m2_nm",
        "two_way_sky_w_m2_sr_nm",
    ):
        assert getattr(near, name) == pytest.approx(getattr(far, name) * scale, rel=1e-12, abs=0)
    for name in ("transmittance_up", "spherical_albedo"):
        assert np.array_equal(getattr(near, name), getattr(far, name))
    # and 1/d^2 is absolute: against the solar spectrum at 1 AU
    assert near.solar_irradiance_toa_w_m2_nm == pytest.approx(
        SOLAR.on_grid(GRID).values / 0.985**2, rel=1e-12, abs=0
    )


valid_states = st.builds(
    AtmosphereState,
    surface_pressure_hpa=st.floats(300.0, 1100.0),
    aod_550nm=st.floats(0.0, 0.1),
    angstrom_exponent=st.floats(-0.5, 2.5),
    aerosol_single_scattering_albedo=st.floats(0.0, 1.0),
    aerosol_asymmetry=st.floats(-0.95, 0.95),
)
valid_geometries = st.builds(
    SunViewGeometry,
    solar_zenith_deg=st.floats(0.0, 60.0),
    solar_azimuth_deg=st.floats(0.0, 359.9),
    view_zenith_deg=st.floats(0.0, 60.0),
    view_azimuth_deg=st.floats(0.0, 359.9),
    earth_sun_distance_au=st.floats(0.97, 1.03),
)


@given(s=valid_states, g=valid_geometries)
@HYPOTHESIS
def test_tables_are_valid_and_finite_over_valid_states_and_geometries(
    s: AtmosphereState, g: SunViewGeometry
) -> None:
    """The slant optical depth is at most 0.22 + 0.17 = 0.4 over a path of cos >= 0.5, which is
    inside the limit; construction of AtmosphereTables validates every field."""
    tables = BACKEND.compute(s, g, GRID)
    assert isinstance(tables, AtmosphereTables)
    for name in (
        "direct_irradiance_normal_w_m2_nm",
        "sky_radiance_coeff_w_m2_sr_nm",
        "transmittance_up",
        "path_radiance_w_m2_sr_nm",
        "spherical_albedo",
    ):
        assert np.isfinite(getattr(tables, name)).all()
    direct = tables.direct_horizontal_irradiance_w_m2_nm()
    toa_horizontal = tables.solar_irradiance_toa_w_m2_nm * g.cos_solar_zenith
    assert np.all(
        direct + tables.diffuse_horizontal_irradiance_w_m2_nm() <= toa_horizontal * (1 + 1e-9)
    )


@given(
    s=st.builds(
        AtmosphereState,
        surface_pressure_hpa=st.floats(300.0, 1100.0),
        aod_550nm=st.floats(0.0, 5.0),
        angstrom_exponent=st.floats(-0.5, 3.0),
        aerosol_single_scattering_albedo=st.floats(0.0, 1.0),
        aerosol_asymmetry=st.floats(-0.99, 0.99),
    ),
    g=st.builds(
        SunViewGeometry,
        solar_zenith_deg=st.floats(0.0, 89.9),
        solar_azimuth_deg=st.floats(0.0, 359.9),
        view_zenith_deg=st.floats(0.0, 89.9),
        view_azimuth_deg=st.floats(0.0, 359.9),
        earth_sun_distance_au=st.floats(0.97, 1.03),
    ),
)
@HYPOTHESIS
def test_everywhere_in_the_state_space_the_result_is_valid_or_a_validity_error(
    s: AtmosphereState, g: SunViewGeometry
) -> None:
    """Outside the validity limits the backend refuses; inside, the tables are valid."""
    try:
        tables = BACKEND.compute(s, g, GRID)
    except OutsideAnalyticValidityError:
        return
    assert np.isfinite(tables.path_radiance_w_m2_sr_nm).all()
    assert (tables.spherical_albedo <= 1.0).all()


# ------------------------------------------------------------------------ 9. validity errors


def test_zenith_angles_beyond_the_limit_are_refused() -> None:
    assert MAX_ZENITH_DEG == 70.0
    for field in ("solar_zenith_deg", "view_zenith_deg"):
        with pytest.raises(OutsideAnalyticValidityError, match=field):
            BACKEND.compute(
                state(aod_550nm=0.0, surface_pressure_hpa=300.0), geometry(**{field: 80.0}), GRID
            )
    # clearly inside, with both a large sun and view angle
    BACKEND.compute(
        state(aod_550nm=0.0, surface_pressure_hpa=300.0),
        geometry(solar_zenith_deg=60.0, view_zenith_deg=60.0),
        GRID,
    )


def test_thick_layers_are_refused_and_the_message_names_the_wavelength() -> None:
    assert MAX_SLANT_OPTICAL_DEPTH == 1.0
    # tau(450 nm) = 0.2 + 0.1 * 1.3 + ... = 0.33 at the zenith: slant 0.33, inside
    BACKEND.compute(state(), geometry(solar_zenith_deg=0.0, view_zenith_deg=0.0), GRID)
    # AOD 2 gives tau(450 nm) = 0.2 + 2.6 = 2.8 at the zenith: slant 2.8, outside
    with pytest.raises(OutsideAnalyticValidityError, match=r"450\.0 nm"):
        BACKEND.compute(
            state(aod_550nm=2.0), geometry(solar_zenith_deg=0.0, view_zenith_deg=0.0), GRID
        )
    # a moderate layer at a large view angle: tau 0.33 / cos(65 deg) = 0.78 inside (view),
    # but with the sun at 65 deg and AOD 0.3: 0.2 + 0.39 = 0.6 / 0.42 = 1.4 outside
    with pytest.raises(OutsideAnalyticValidityError, match="slant optical depth"):
        BACKEND.compute(state(aod_550nm=0.3), geometry(solar_zenith_deg=65.0), GRID)
    BACKEND.compute(state(), geometry(solar_zenith_deg=0.0, view_zenith_deg=65.0), GRID)


def test_validity_error_is_an_atmosphere_error() -> None:
    assert issubclass(OutsideAnalyticValidityError, AtmosphereError)


def test_wavelengths_outside_the_supported_range_are_refused() -> None:
    wide = SpectralGrid.regular(200.0, 600.0, 10.0)
    backend = AnalyticBackend(synthetic_solar_irradiance())
    with pytest.raises(OutsideAnalyticValidityError, match="wavelength_nm"):
        backend.compute(state(), geometry(), wide)


def test_the_solar_spectrum_must_span_the_grid() -> None:
    narrow = SpectralGrid.regular(500.0, 600.0, 10.0)
    tabulated = solar_irradiance_from_arrays(
        narrow.wavelength_nm, synthetic_solar_irradiance().on_grid(narrow).values, label="n"
    )
    with pytest.raises(InvalidSolarSpectrumError, match="spans"):
        AnalyticBackend(tabulated).compute(state(), geometry(), GRID)


def test_a_solar_spectrum_on_a_finer_grid_is_resampled() -> None:
    fine = SpectralGrid.regular(400.0, 2600.0, 1.0)
    analytic = synthetic_solar_irradiance()
    tabulated = solar_irradiance_from_arrays(
        fine.wavelength_nm, analytic.on_grid(fine).values, label="fine Planck"
    )
    tables = AnalyticBackend(tabulated).compute(state(), geometry(), GRID)
    reference = BACKEND.compute(state(), geometry(), GRID)
    # Bin averages (50 nm bins) against point values of a smooth Planck curve: the difference
    # is the curvature term w^2 f'' / (24 f), about 0.5 % at 450 nm and below 0.1 % beyond
    # 600 nm. The two end bins are half bins and differ more, so they are excluded.
    assert tables.solar_irradiance_toa_w_m2_nm[1:-1] == pytest.approx(
        reference.solar_irradiance_toa_w_m2_nm[1:-1], rel=1e-2, abs=0
    )


def test_the_zenith_limit_matches_a_spherical_shell_air_mass() -> None:
    """Justification of MAX_ZENITH_DEG = 70: the plane-parallel air mass sec z against the air
    mass of an exponential atmosphere (scale height 8 km, Earth radius 6371 km, no refraction)
    obtained by integrating the density along the ray. The excess is about 1 % at 70 degrees,
    0.97 % for 8.4 km, and 1.8 % at 75 degrees (this is why the limit is not 75)."""
    radius_km, scale_height_km = 6371.0, 8.0

    def air_mass(zenith_deg: float) -> float:
        z = math.radians(zenith_deg)

        def density(s: float) -> float:
            h = math.sqrt(radius_km**2 + s**2 + 2.0 * radius_km * s * math.cos(z)) - radius_km
            return math.exp(-h / scale_height_km)

        value, _ = quad(density, 0.0, 300.0, points=[1.0, 10.0, 50.0], limit=500)
        return value / scale_height_km

    excess_70 = (1.0 / math.cos(math.radians(70.0))) / air_mass(70.0) - 1.0
    excess_75 = (1.0 / math.cos(math.radians(75.0))) / air_mass(75.0) - 1.0
    assert excess_70 == pytest.approx(0.009, abs=0.002, rel=0)
    assert excess_75 > 0.015
    assert excess_70 < 0.0105 < excess_75


# -------------------------------------------------------------------- 10. reference case table

REFERENCE_WAVELENGTHS_NM = [450.0, 550.0, 865.0, 1610.0, 2200.0]


def reference_case() -> dict[str, FloatArray]:
    """Every output of the reference case from independent straightforward code.

    P = 1013.25 hPa, AOD_550 = 0.1, alpha = 1.3, omega_a = 0.95, g = 0.7, solar zenith 30,
    view zenith 0, both azimuths 0, d = 1 AU, synthetic solar spectrum (5772 K, TSI 1361).
    """
    mu0 = math.cos(math.radians(30.0))
    mu = 1.0
    theta = math.pi - math.radians(30.0)  # sun behind the sensor's shoulder: nadir view,
    cos_theta = math.cos(theta)  # beam travels down, light travels up: Theta = 180 - 30
    rows: dict[str, list[float]] = {
        k: [] for k in ("e0", "tau_r", "tau_a", "e_dir", "t_up", "l_path", "e_diff", "albedo")
    }
    wl_all = np.array(REFERENCE_WAVELENGTHS_NM)
    edges = np.empty(wl_all.size + 1)
    edges[1:-1] = 0.5 * (wl_all[:-1] + wl_all[1:])
    edges[0] = wl_all[0] - 0.5 * (wl_all[1] - wl_all[0])
    edges[-1] = wl_all[-1] + 0.5 * (wl_all[-1] - wl_all[-2])
    for i, wl in enumerate(REFERENCE_WAVELENGTHS_NM):
        tau_r = bodhaine_formula(wl * 1e-3)
        tau_a = 0.1 * (wl / 550.0) ** -1.3
        tau = tau_r + tau_a
        # The solar input is the mean of the Planck spectrum over the point's full bin (WP-1.4h
        # item 2), by adaptive quadrature of the oracle: independent of the closed form.
        e0 = quad(
            lambda x: planck_irradiance_oracle(x, 5772.0, 1361.0),
            edges[i],
            edges[i + 1],
            epsabs=0,
            epsrel=1e-13,
        )[0] / (edges[i + 1] - edges[i])

        # path radiance: quad of the source function over optical depth
        def source(t: float, e0: float = e0, tau_r: float = tau_r, tau_a: float = tau_a) -> float:
            return (
                e0
                / (4.0 * math.pi)
                * omega_p(cos_theta, tau_r, tau_a, 0.95, 0.7)
                * math.exp(-t / mu0)
                * math.exp(-t / mu)
                / mu
            )

        l_path, _ = quad(source, 0.0, tau, epsabs=0, epsrel=1e-12)
        rows["e0"].append(e0)
        rows["tau_r"].append(tau_r)
        rows["tau_a"].append(tau_a)
        rows["e_dir"].append(e0 * math.exp(-tau / mu0))
        rows["t_up"].append(math.exp(-tau / mu))
        rows["l_path"].append(l_path)
        rows["e_diff"].append(brute_force_diffuse_irradiance(e0, tau_r, tau_a, 0.95, 0.7, 30.0))
        rows["albedo"].append(brute_force_albedo(tau_r, tau_a, 0.95, 0.7))
    return {k: np.array(v) for k, v in rows.items()}


def test_reference_case_table() -> None:
    """WP-1.4 AC7: one fully specified case, every output against independent code.

    Tolerances: 1e-12 for closed forms; 1e-9 for the path radiance (quad at 1e-12); 1e-7 for
    E_diff and the albedo (brute-force grids, see their docstrings)."""
    grid = SpectralGrid(REFERENCE_WAVELENGTHS_NM)
    solar = synthetic_solar_irradiance()
    geom = SunViewGeometry(
        solar_zenith_deg=30.0,
        solar_azimuth_deg=0.0,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
    )
    tables = AnalyticBackend(solar).compute(state(), geom, grid)
    ref = reference_case()
    assert geom.scattering_angle_deg == pytest.approx(150.0, rel=1e-12, abs=0)
    assert tables.solar_irradiance_toa_w_m2_nm == pytest.approx(ref["e0"], rel=1e-11, abs=0)
    layer = layer_optics(grid.wavelength_nm, state())
    assert layer.tau_rayleigh == pytest.approx(ref["tau_r"], rel=1e-12, abs=0)
    assert layer.tau_aerosol == pytest.approx(ref["tau_a"], rel=1e-12, abs=0)
    assert tables.direct_irradiance_normal_w_m2_nm == pytest.approx(ref["e_dir"], rel=1e-11, abs=0)
    assert tables.transmittance_up == pytest.approx(ref["t_up"], rel=1e-12, abs=0)
    assert tables.path_radiance_w_m2_sr_nm == pytest.approx(ref["l_path"], rel=1e-9, abs=0)
    assert tables.diffuse_horizontal_irradiance_w_m2_nm() == pytest.approx(
        ref["e_diff"], rel=1e-7, abs=0
    )
    assert tables.spherical_albedo == pytest.approx(ref["albedo"], rel=1e-7, abs=0)


# ------------------------------------------------------------- WP-1.4e: model changes


def test_a_finite_sensor_altitude_is_refused() -> None:
    """WP-1.4e item 10: the backend supports only a sensor above the atmosphere; a geometry
    with a finite sensor_altitude_m raises the backend's validity error, any value."""
    for altitude in (0.0, 700.0, 1e6):
        with pytest.raises(OutsideAnalyticValidityError, match="sensor_altitude_m"):
            BACKEND.compute(state(), geometry(sensor_altitude_m=altitude), GRID)
    assert BACKEND.compute(state(), geometry(sensor_altitude_m=None), GRID) is not None


def test_tables_carry_the_new_fields() -> None:
    """WP-1.4e item 10: the approximation and the solar provenance are set; (WP-1.4f item 3)
    the diffuse upward transmittance is no longer zero: it is positive for a state with
    scatterers."""
    tables = BACKEND.compute(state(), geometry(), GRID)
    assert tables.approximation.startswith("single-scattering; estimated accuracy")
    assert tables.solar_label == SOLAR.label
    assert tables.solar_is_synthetic is True
    assert (tables.transmittance_up_diffuse > 0.0).all()
    assert tables.transmittance_up_diffuse.shape == (GRID.size,)


def test_version_is_the_algorithm_version_plus_the_spectrum_digest() -> None:
    """WP-1.4e item 1/10: the backend version uses SolarSpectrum.digest(). WP-1.4f: the
    algorithm version is 2 because output values changed (finding 1 and 3); 3 since WP-1.4i
    changed the approximation text."""
    assert BACKEND.version == f"4+{SOLAR.digest()[:12]}"


def test_the_earth_sun_distance_is_applied_once() -> None:
    """WP-1.4e item 1: the top-of-atmosphere irradiance is the 1 AU spectrum over d^2."""
    tables = BACKEND.compute(state(), geometry(earth_sun_distance_au=0.983), GRID)
    # One division per element: rounding 1e-16; 1e-14 is margin.
    assert tables.solar_irradiance_toa_w_m2_nm == pytest.approx(
        SOLAR.on_grid(GRID).values / 0.983**2, rel=1e-14, abs=0
    )
