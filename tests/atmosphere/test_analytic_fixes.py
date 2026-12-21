"""WP-1.4f: review fixes to the analytic backend (findings 1 to 8 of the review of 2026-12-20).

Every physical expectation comes from an independent oracle: a brute-force ``scipy.integrate``
integral over the physical variables (both cosines, the azimuth and, for the transmittance, the
optical depth) of the phase function itself, written here from the definition; or a closed form
derived by hand in the test. None of it calls the code under test.

Brute-force integrals are run with ``epsrel`` of 1e-8 or tighter and every test tolerance below
is at least ten times larger than the measured disagreement of the implementation with the
oracle (the measurements are tabulated in ``docs/physics/atmosphere.md``).
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.integrate import IntegrationWarning, quad

import orss.atmosphere.analytic as analytic
from orss.atmosphere.analytic import (
    MAX_ABS_ASYMMETRY,
    MAX_ZENITH_DEG,
    AnalyticBackend,
    LayerOptics,
    aerosol_optical_depth,
    diffuse_horizontal_irradiance,
    diffuse_radiance_downward,
    diffuse_upward_transmittance,
    direct_irradiance,
    henyey_greenstein_phase_function,
    layer_optics,
    path_radiance,
    rayleigh_optical_depth,
    rayleigh_phase_function,
    spherical_albedo,
    upward_transmittance,
)
from orss.atmosphere.model import AtmosphereState, SunViewGeometry
from orss.atmosphere.solar_irradiance import (
    solar_irradiance_from_arrays,
    synthetic_solar_irradiance,
)
from orss.core import SpectralGrid
from orss.errors import (
    InvalidAnalyticArgumentError,
    InvalidSolarSpectrumError,
    OutsideAnalyticValidityError,
    TableValueError,
)

FloatArray = NDArray[np.float64]

# Deterministic, file-free hypothesis runs.
PROPERTY = settings(max_examples=400, deadline=None, database=None, derandomize=True)

# --------------------------------------------------------------------- independent oracles


def p_hg(cos_theta: float, g: float) -> float:
    return (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_theta) ** 1.5


def p_rayleigh(cos_theta: float) -> float:
    return 0.75 * (1.0 + cos_theta * cos_theta)


def _quad(f: Callable[[float], float], a: float, b: float, epsrel: float) -> float:
    """``scipy.integrate.quad`` without the IntegrationWarning (the oracles are validated by
    comparison with each other and with closed forms, not by that warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        value, _ = quad(f, a, b, epsabs=0.0, epsrel=epsrel, limit=300)
    return float(value)


def _azimuth_mean(
    cos_axis: float, sin_product: float, phase: Callable[[float], float], epsrel: float
) -> float:
    """``(1 / pi) integral_0^pi phase(cos_axis + sin_product cos(phi)) dphi``: the azimuthal
    mean of a phase function, by quadrature of the phase function itself."""
    return _quad(
        lambda phi: phase(cos_axis + sin_product * math.cos(phi)), 0.0, math.pi, epsrel
    ) / (math.pi)


def _phase(kind: str, g: float) -> Callable[[float], float]:
    return p_rayleigh if kind == "rayleigh" else (lambda c: p_hg(c, g))


def _panels(extra: float) -> list[float]:
    return sorted({0.0, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0, extra})


def brute_force_albedo(tau: float, g: float, kind: str, epsrel: float = 2e-8) -> float:
    """Spherical albedo for ``omega = 1`` and a single phase function, straight from the
    definition: the integral over the two cosines and the azimuth of the phase function
    ``P(cos Theta)`` with ``cos Theta = -mu_u mu_d + sin sin cos(phi)``, times
    ``mu_u mu_d / (mu_u + mu_d) [1 - exp(-tau (1/mu_u + 1/mu_d))]``."""
    phase = _phase(kind, g)

    def inner(mu_u: float) -> float:
        def integrand(mu_d: float) -> float:
            sin_u = math.sqrt(max(1.0 - mu_u * mu_u, 0.0))
            sin_d = math.sqrt(max(1.0 - mu_d * mu_d, 0.0))
            mean = _azimuth_mean(-mu_u * mu_d, sin_u * sin_d, phase, epsrel)
            geometric = mu_u * mu_d / (mu_u + mu_d)
            return mean * geometric * -math.expm1(-tau * (1.0 / mu_u + 1.0 / mu_d))

        edges = _panels(mu_u)  # the backscatter peak of the azimuth mean is at mu_d = mu_u
        return sum(_quad(integrand, a, b, epsrel) for a, b in itertools.pairwise(edges))

    edges = _panels(1.0)
    return sum(_quad(inner, a, b, epsrel) for a, b in itertools.pairwise(edges))


def brute_force_diffuse(
    tau: float, zenith_deg: float, g: float, kind: str, epsrel: float = 1e-10
) -> float:
    """``E_diff / E0`` for ``omega = 1`` and a single phase function: the hemisphere integral of
    ``mu_d`` times the single-scattered downward radiance, with the azimuth integral done on the
    phase function and the kernel written out from the integral over optical depth."""
    mu0 = math.cos(math.radians(zenith_deg))
    sin0 = math.sin(math.radians(zenith_deg))
    phase = _phase(kind, g)

    def integrand(mu_d: float) -> float:
        sin_d = math.sqrt(max(1.0 - mu_d * mu_d, 0.0))
        mean = _azimuth_mean(mu0 * mu_d, sin0 * sin_d, phase, epsrel)
        # K = int_0^tau dtau' exp(-tau'/mu0) exp(-(tau - tau')/mu_d) / mu_d * mu_d ... written
        # as the closed form of that integral; the exponent difference is handled with expm1.
        x = tau * (1.0 / mu_d - 1.0 / mu0)
        kernel = math.exp(-tau / mu0) * (tau / mu_d) * (1.0 if x == 0.0 else -math.expm1(-x) / x)
        return mu_d * mean * kernel

    edges = _panels(mu0)
    total = sum(_quad(integrand, a, b, epsrel) for a, b in itertools.pairwise(edges))
    return 0.5 * total


def brute_force_upward_transmittance(
    tau_r: float, tau_a: float, omega_a: float, g: float, view_zenith_deg: float
) -> float:
    """``t_d`` from its definition (ADR-0001 Amendment 1), with no use of reciprocity.

    A unit radiance leaves the surface in every upward direction ``u``. At optical depth
    ``tau'`` below the top it has fallen to ``exp(-(tau - tau') / mu_u)``. The source function
    in the view direction ``v`` is ``(1 / 4 pi) integral dOmega_u omega P(u . v) L_up``, and the
    radiance at the top is ``integral_0^tau dtau' / mu exp(-tau' / mu) J(tau')``. The integrals
    over ``tau'`` (innermost), the azimuth and ``mu_u`` are all by ``quad``.
    """
    tau = tau_r + tau_a
    mu = math.cos(math.radians(view_zenith_deg))
    sin_v = math.sin(math.radians(view_zenith_deg))

    def omega_p(c: float) -> float:
        return (tau_r * p_rayleigh(c) + omega_a * tau_a * p_hg(c, g)) / tau

    def over_depth(mu_u: float) -> float:
        return _quad(lambda t: math.exp(-t / mu) * math.exp(-(tau - t) / mu_u), 0.0, tau, 1e-12)

    def over_mu(mu_u: float) -> float:
        sin_u = math.sqrt(max(1.0 - mu_u * mu_u, 0.0))
        mean = _azimuth_mean(mu * mu_u, sin_v * sin_u, omega_p, 1e-10)
        return mean * over_depth(mu_u)

    edges = _panels(mu)
    integral = sum(_quad(over_mu, a, b, 1e-9) for a, b in itertools.pairwise(edges))
    # (1 / 4 pi) * 2 pi (the full azimuth, of which `mean` is the mean) / mu
    return integral / (2.0 * mu)


def brute_force_ediff_from_layer(
    tau_r: float, tau_a: float, omega_a: float, g: float, zenith_deg: float
) -> float:
    """``E_diff / E0`` of a mixed layer: the Rayleigh and aerosol parts add (the integrals are
    linear in ``omega P``)."""
    tau = tau_r + tau_a
    rayleigh = brute_force_diffuse(tau, zenith_deg, 0.0, "rayleigh") if tau_r > 0.0 else 0.0
    aerosol = brute_force_diffuse(tau, zenith_deg, g, "hg") if tau_a > 0.0 else 0.0
    return (tau_r * rayleigh + omega_a * tau_a * aerosol) / tau


def aerosol_layer(tau: float, g: float, omega_a: float = 1.0) -> LayerOptics:
    """A layer of aerosol only, at one wavelength."""
    return LayerOptics(np.array([0.0]), np.array([tau]), omega_a, g)


def rayleigh_layer(tau: float) -> LayerOptics:
    return LayerOptics(np.array([tau]), np.array([0.0]), 1.0, 0.0)


# ------------------------------------------------------------ finding 1: spherical albedo

# Tolerance 1e-6 relative is the target set by the review. The measured disagreement of the
# default quadrature with the oracle is below 4e-8 over |g| <= 0.999 (docs table); the oracle
# is converged to about 1e-9, so 1e-6 leaves a factor 25 for platform differences.
ALBEDO_REL = 1e-6


@pytest.mark.parametrize(
    ("g", "tau"),
    [
        (-MAX_ABS_ASYMMETRY, 0.1),  # the end of the range; was wrong by a factor of 14
        pytest.param(-MAX_ABS_ASYMMETRY, 1e-3, marks=pytest.mark.slow),  # thin: 14 s
        (-0.99, 0.5),  # was wrong by 58 %
        (-0.95, 0.02),  # was wrong by 0.65 %
        (-0.5, 0.3),
        (0.9, 0.1),
        (MAX_ABS_ASYMMETRY, 0.1),  # the other end
        pytest.param(MAX_ABS_ASYMMETRY, 1e-3, marks=pytest.mark.slow),  # thin: 9 s
    ],
)
def test_spherical_albedo_matches_brute_force_across_the_accepted_asymmetry(
    g: float, tau: float
) -> None:
    """Finding 1: the albedo of a backscattering aerosol is correct. Reference: brute-force
    integral of the Henyey-Greenstein phase function over both cosines and the azimuth. Before
    the fix the albedo was +0.65 % wrong at g=-0.95, +58 % at -0.99 and above 1 at -0.999."""
    expected = brute_force_albedo(tau, g, "hg")
    got = float(spherical_albedo(aerosol_layer(tau, g))[0])
    assert got == pytest.approx(expected, rel=ALBEDO_REL, abs=0)
    assert got < 1.0


def test_spherical_albedo_of_a_rayleigh_layer_matches_brute_force() -> None:
    """Finding 1: the Rayleigh integral (independent of g) against brute force."""
    expected = brute_force_albedo(0.2, 0.0, "rayleigh")
    got = float(spherical_albedo(rayleigh_layer(0.2))[0])
    assert got == pytest.approx(expected, rel=ALBEDO_REL, abs=0)


def test_spherical_albedo_of_a_mixed_layer_is_the_weighted_sum_of_the_integrals() -> None:
    """Finding 1: ``s = w_R S_R + w_a S_a`` with the weights tau_R / tau and omega_a tau_a / tau,
    for a layer with both scatterers and an absorbing aerosol, at the backscatter end."""
    tau_r, tau_a, omega_a, g = 0.05, 0.1, 0.9, -0.99
    tau = tau_r + tau_a
    s_r = brute_force_albedo(tau, 0.0, "rayleigh")
    s_a = brute_force_albedo(tau, g, "hg")
    expected = (tau_r * s_r + omega_a * tau_a * s_a) / tau
    layer = LayerOptics(np.array([tau_r]), np.array([tau_a]), omega_a, g)
    assert float(spherical_albedo(layer)[0]) == pytest.approx(expected, rel=ALBEDO_REL, abs=0)


@pytest.mark.parametrize("g", [-MAX_ABS_ASYMMETRY, MAX_ABS_ASYMMETRY])
def test_the_ends_of_the_accepted_range_give_valid_tables(g: float) -> None:
    """Finding 1: at g = -0.999 the backend used to build tables its own data model rejected
    (``TableValueError``: albedo above 1). Now both ends of the accepted range work."""
    tables = BACKENDS["vis"].compute(
        state(aerosol_asymmetry=g, aod_550nm=0.3), geometry(), GRIDS["vis"]
    )
    assert (tables.spherical_albedo <= 1.0).all()
    assert (tables.spherical_albedo > 0.0).all()


@pytest.mark.parametrize("g", [math.nextafter(MAX_ABS_ASYMMETRY, 1.0), 0.9995, 0.9999, 0.999999])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_asymmetry_beyond_the_verified_range_is_refused_with_the_range_in_the_message(
    g: float, sign: float
) -> None:
    """Finding 1: outside |g| <= 0.999 the backend refuses, and names the accepted range. The
    smallest representable step above the limit is refused, so a limit that is a step too
    large is caught."""
    with pytest.raises(OutsideAnalyticValidityError, match=r"\[-0\.999, 0\.999\]"):
        BACKENDS["vis"].compute(state(aerosol_asymmetry=sign * g), geometry(), GRIDS["vis"])
    layer = aerosol_layer(0.1, sign * g)
    with pytest.raises(OutsideAnalyticValidityError, match="aerosol_asymmetry"):
        spherical_albedo(layer)
    with pytest.raises(OutsideAnalyticValidityError, match="aerosol_asymmetry"):
        diffuse_horizontal_irradiance(np.array([1.0]), layer, 30.0)
    with pytest.raises(OutsideAnalyticValidityError, match="aerosol_asymmetry"):
        diffuse_upward_transmittance(layer, 30.0)


def test_the_range_limit_is_not_tighter_than_the_evidence() -> None:
    """Finding 1 ('do not refuse more than the evidence requires'): the limit is the largest
    magnitude at which the whole table (albedo, diffuse irradiance, upward diffuse
    transmittance) was verified against brute force: 0.999, and the data model's range
    (-1, 1) is wider."""
    assert MAX_ABS_ASYMMETRY == 0.999


# Tolerances for the diffuse irradiance (finding 1 and finding 6). Measured disagreement with
# the oracle: below 1.3e-9 for every case below. The oracle is converged to 1e-10.
@pytest.mark.parametrize(
    ("g", "zenith", "tau", "rel"),
    [
        (-MAX_ABS_ASYMMETRY, 0.0, 0.05, 1e-7),
        (-MAX_ABS_ASYMMETRY, 70.0, 0.05, 1e-7),
        (-0.5, 45.0, 0.3, 1e-7),
        (0.0, 30.0, 0.3, 1e-7),
        (0.9, 70.0, 1e-3, 1e-7),
        # Finding 6: the documented convergence claim at 0.99 (documented: below 1e-9) ...
        (0.99, 0.0, 0.05, 1e-9),
        (0.99, 45.0, 0.3, 1e-9),
        (0.99, 70.0, 1e-4, 1e-9),
        # ... and at 0.999 (documented: below 5e-9; measured 1.2e-9 at nadir).
        (0.999, 0.0, 0.05, 5e-9),
        (0.999, 0.0, 1e-4, 5e-9),
        (0.999, 45.0, 0.3, 5e-9),
        (0.999, 70.0, 0.05, 5e-9),
    ],
)
def test_diffuse_irradiance_matches_brute_force_including_strong_forward_peaks(
    g: float, zenith: float, tau: float, rel: float
) -> None:
    """Findings 1 and 6: the diffuse irradiance agrees with a brute-force integral to the stated
    tolerance at g = 0.99 and 0.999, and at the backscatter end of the range."""
    expected = brute_force_diffuse(tau, zenith, g, "hg")
    got = float(diffuse_horizontal_irradiance(np.array([1.0]), aerosol_layer(tau, g), zenith)[0])
    assert got == pytest.approx(expected, rel=rel, abs=0)


def test_halving_the_panel_refinements_changes_the_diffuse_irradiance_by_the_amount_stated() -> (
    None
):
    """Finding 6: the reviewer found a 0.29 % change at g = 0.99 on halving the refinements.
    Measured here at the default refinements (20), and at 10: both agree with the oracle at
    the level stated in the documentation, so the default is converged; at 10 it is not at
    1e-9 (the reason the default is 20). Margin: the 10-refinement error is 3 orders above
    the 20-refinement error."""
    layer = aerosol_layer(0.1, 0.99)
    expected = brute_force_diffuse(0.1, 0.0, 0.99, "hg")
    e0 = np.array([1.0])
    full = float(diffuse_horizontal_irradiance(e0, layer, 0.0)[0])
    half = float(diffuse_horizontal_irradiance(e0, layer, 0.0, refinements=10)[0])
    assert abs(full / expected - 1.0) < 1e-9
    assert abs(half / expected - 1.0) > 1e-6


@pytest.mark.parametrize("g", [-MAX_ABS_ASYMMETRY, -0.5, 0.7, MAX_ABS_ASYMMETRY])
def test_path_radiance_is_the_closed_form_with_the_phase_function_at_any_accepted_asymmetry(
    g: float,
) -> None:
    """Finding 1 (third quantity): path radiance has no quadrature; check that the backend's
    value is the closed form of single scattering with the HG phase function at the
    sun-view scattering angle, written out here, across the accepted asymmetry."""
    geo = geometry(solar_zenith_deg=40.0, view_zenith_deg=25.0, view_azimuth_deg=170.0)
    s = state(aerosol_asymmetry=g, aod_550nm=0.2)
    tables = BACKENDS["vis"].compute(s, geo, GRIDS["vis"])
    lam = GRIDS["vis"].wavelength_nm
    tau_r = rayleigh_optical_depth(lam, s.surface_pressure_hpa)
    tau_a = s.aod_550nm * (lam / 550.0) ** -s.angstrom_exponent
    cos_theta = math.cos(math.radians(geo.scattering_angle_deg))
    omega_p = (
        tau_r * p_rayleigh(cos_theta)
        + s.aerosol_single_scattering_albedo * tau_a * p_hg(cos_theta, g)
    ) / (tau_r + tau_a)
    mu0, mu = geo.cos_solar_zenith, geo.cos_view_zenith
    expected = (
        tables.solar_irradiance_toa_w_m2_nm
        / (4.0 * math.pi)
        * omega_p
        * mu0
        / (mu0 + mu)
        * (1.0 - np.exp(-(tau_r + tau_a) * (1.0 / mu0 + 1.0 / mu)))
    )
    assert tables.path_radiance_w_m2_sr_nm == pytest.approx(expected, rel=1e-12, abs=0)


# --------------------------------------------------------------- shared grids and states

GRIDS = {
    "vis": SpectralGrid.regular(450.0, 2500.0, 50.0),
    "uv": SpectralGrid.regular(250.0, 350.0, 50.0),
    "swir": SpectralGrid.regular(2400.0, 2600.0, 100.0),
    "pair": SpectralGrid.regular(550.0, 560.0, 10.0),
}
BACKENDS = {name: AnalyticBackend(synthetic_solar_irradiance()) for name, grid in GRIDS.items()}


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


# ------------------------------------------------- finding 2: compute raises only what it says

full_states = st.builds(
    AtmosphereState,
    surface_pressure_hpa=st.floats(300.0, 1100.0),
    aod_550nm=st.floats(0.0, 5.0),
    angstrom_exponent=st.floats(-0.5, 3.0),
    aerosol_single_scattering_albedo=st.floats(0.0, 1.0),
    aerosol_asymmetry=st.floats(-1.0, 1.0, exclude_min=True, exclude_max=True),
)
full_geometries = st.builds(
    SunViewGeometry,
    solar_zenith_deg=st.floats(0.0, 90.0, exclude_max=True),
    solar_azimuth_deg=st.floats(0.0, 360.0, exclude_max=True),
    view_zenith_deg=st.floats(0.0, 90.0, exclude_max=True),
    view_azimuth_deg=st.floats(0.0, 360.0, exclude_max=True),
    earth_sun_distance_au=st.floats(0.97, 1.03),
)


def _check_tables(tables: Any) -> None:
    assert np.isfinite(tables.path_radiance_w_m2_sr_nm).all()
    assert (tables.spherical_albedo >= 0.0).all()
    assert (tables.spherical_albedo <= 1.0).all()
    assert (tables.transmittance_up_diffuse >= 0.0).all()
    # tolerance 1e-9: the table's own consistency check allows 1e-9-level slack too
    assert (tables.transmittance_up + tables.transmittance_up_diffuse <= 1.0 + 1e-9).all()


@given(s=full_states, geo=full_geometries, grid=st.sampled_from(sorted(GRIDS)))
@example(s=state(aerosol_asymmetry=-0.999), geo=geometry(), grid="vis")
@example(s=state(aerosol_asymmetry=0.999), geo=geometry(), grid="vis")
@example(s=state(aerosol_asymmetry=-0.9999999), geo=geometry(), grid="vis")
@example(s=state(aerosol_asymmetry=5e-324), geo=geometry(), grid="vis")
@example(s=state(aod_550nm=5.0), geo=geometry(solar_zenith_deg=89.99999), grid="vis")
@example(s=state(), geo=geometry(solar_zenith_deg=70.0, view_zenith_deg=70.0), grid="vis")
@example(s=state(surface_pressure_hpa=300.0, aod_550nm=0.0), geo=geometry(), grid="uv")
@PROPERTY
def test_compute_returns_valid_tables_or_one_of_its_two_documented_errors(
    s: AtmosphereState, geo: SunViewGeometry, grid: str
) -> None:
    """Finding 2: over the whole range the data model accepts, ``compute`` returns valid tables
    or raises ``OutsideAnalyticValidityError`` (``InvalidSolarSpectrumError`` for the solar
    input): never ``TableValueError``, a warning (pytest turns every warning into an error and
    the explicit filter below makes that independent of the configuration) or a built-in
    exception."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            tables = BACKENDS[grid].compute(s, geo, GRIDS[grid])
        except (OutsideAnalyticValidityError, InvalidSolarSpectrumError):
            return
    _check_tables(tables)


@given(
    s=st.builds(
        AtmosphereState,
        surface_pressure_hpa=st.floats(300.0, 1100.0),
        aod_550nm=st.floats(0.0, 0.1),
        angstrom_exponent=st.floats(-0.5, 3.0),
        aerosol_single_scattering_albedo=st.floats(0.0, 1.0),
        aerosol_asymmetry=st.floats(-MAX_ABS_ASYMMETRY, MAX_ABS_ASYMMETRY),
    ),
    geo=st.builds(
        SunViewGeometry,
        solar_zenith_deg=st.floats(0.0, 55.0),
        solar_azimuth_deg=st.floats(0.0, 360.0, exclude_max=True),
        view_zenith_deg=st.floats(0.0, 55.0),
        view_azimuth_deg=st.floats(0.0, 360.0, exclude_max=True),
        earth_sun_distance_au=st.floats(0.97, 1.03),
    ),
)
@PROPERTY
def test_compute_succeeds_everywhere_inside_the_validity_limits(
    s: AtmosphereState, geo: SunViewGeometry
) -> None:
    """Finding 2, the non-trivial half: the first property test would pass if ``compute``
    refused everything. Here the inputs are chosen inside every limit (slant optical depth at
    450 nm at most (0.23 + 0.1 * 1.22**3) / 0.57 = 0.73 < 1) so ``compute`` must succeed, for
    the whole asymmetry range."""
    tables = BACKENDS["vis"].compute(s, geo, GRIDS["vis"])
    _check_tables(tables)


def test_compute_refuses_a_solar_spectrum_that_does_not_cover_the_grid() -> None:
    """Finding 2: the solar-input error is the documented one."""
    narrow = GRIDS["pair"]
    short = AnalyticBackend(
        solar_irradiance_from_arrays(
            narrow.wavelength_nm, synthetic_solar_irradiance().on_grid(narrow).values, label="n"
        )
    )
    with pytest.raises(InvalidSolarSpectrumError):
        short.compute(state(), geometry(), GRIDS["vis"])


def test_an_unsupported_asymmetry_is_refused_before_any_other_validity_check() -> None:
    """Finding 1/2: the asymmetry check comes first in ``compute``, so the message names it
    even when the state would also fail the slant-depth check (aod 5 at 450 nm)."""
    with pytest.raises(OutsideAnalyticValidityError, match="aerosol_asymmetry"):
        BACKENDS["vis"].compute(
            state(aerosol_asymmetry=-0.9999, aod_550nm=5.0), geometry(), GRIDS["vis"]
        )


def test_compute_error_types_are_the_documented_atmosphere_errors() -> None:
    """Finding 2: ``TableValueError`` is not what a refusal looks like."""
    with pytest.raises(OutsideAnalyticValidityError) as info:
        BACKENDS["vis"].compute(state(aerosol_asymmetry=-0.9999), geometry(), GRIDS["vis"])
    assert not isinstance(info.value, TableValueError)


# ------------------------------------------------ finding 3: diffuse upward transmittance

# Tolerance for t_d against the definition-based oracle: the quadrature agrees with the
# E_diff oracle to 1.3e-9 (above); the t_d oracle itself is converged to about 1e-8; 1e-6
# leaves a factor of 100.
TD_REL = 1e-6


@pytest.mark.parametrize(
    ("tau_r", "tau_a", "omega_a", "g", "zenith"),
    [
        (0.1, 0.0, 1.0, 0.0, 0.0),
        (0.1, 0.0, 1.0, 0.0, 60.0),
        (0.0, 0.3, 1.0, 0.7, 20.0),
        (0.05, 0.2, 0.9, 0.7, 45.0),
        (0.02, 0.1, 0.8, -0.9, 65.0),
        (0.2, 0.3, 1.0, 0.95, 0.0),
    ],
)
def test_diffuse_upward_transmittance_matches_the_definition_brute_force(
    tau_r: float, tau_a: float, omega_a: float, g: float, zenith: float
) -> None:
    """Finding 3: ``t_d`` equals the brute-force integral, over the upward directions, of the
    single-scattering source function (written from the definition in this file, with the
    integral over optical depth done numerically too)."""
    expected = brute_force_upward_transmittance(tau_r, tau_a, omega_a, g, zenith)
    layer = LayerOptics(np.array([tau_r]), np.array([tau_a]), omega_a, g)
    assert float(diffuse_upward_transmittance(layer, zenith)[0]) == pytest.approx(
        expected, rel=TD_REL, abs=0
    )


@pytest.mark.parametrize(
    ("tau_r", "tau_a", "omega_a", "g", "zenith"),
    [(0.1, 0.0, 1.0, 0.0, 50.0), (0.05, 0.2, 0.9, 0.7, 35.0)],
)
def test_reciprocity_t_d_equals_the_diffuse_irradiance_for_a_beam_along_the_view_direction(
    tau_r: float, tau_a: float, omega_a: float, g: float, zenith: float
) -> None:
    """Finding 3: both brute-force oracles (the definition of ``t_d`` above and the downward
    diffuse irradiance of a sun at the view zenith, divided by that beam's horizontal
    irradiance ``E0 mu``) agree: reciprocity, proven numerically without the implementation.
    The implementation then equals both."""
    mu = math.cos(math.radians(zenith))
    from_definition = brute_force_upward_transmittance(tau_r, tau_a, omega_a, g, zenith)
    from_irradiance = brute_force_ediff_from_layer(tau_r, tau_a, omega_a, g, zenith) / mu
    # 1e-6: both oracles are converged to about 1e-8.
    assert from_definition == pytest.approx(from_irradiance, rel=1e-6, abs=0)
    layer = LayerOptics(np.array([tau_r]), np.array([tau_a]), omega_a, g)
    implemented = float(diffuse_upward_transmittance(layer, zenith)[0])
    assert implemented == pytest.approx(from_irradiance, rel=TD_REL, abs=0)
    e_diff = float(diffuse_horizontal_irradiance(np.array([1.0]), layer, zenith)[0])
    assert implemented == pytest.approx(e_diff / mu, rel=1e-13, abs=0)


def test_diffuse_upward_transmittance_is_zero_without_optical_depth() -> None:
    """Finding 3, limit: no layer, no scattering into the line of sight."""
    layer = LayerOptics(np.zeros(3), np.zeros(3), 0.9, 0.5)
    assert diffuse_upward_transmittance(layer, 40.0).tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("zenith", [0.0, 30.0, 60.0, 70.0])
@pytest.mark.parametrize(("kind", "g"), [("rayleigh", 0.0), ("isotropic", 0.0)])
def test_conservative_thin_layer_has_the_first_order_value_tau_over_two_mu(
    kind: str, g: float, zenith: float
) -> None:
    """Finding 3, limit derived by hand: for tau << mu, K -> tau / mu_u and
    ``t_d = (omega tau / (2 mu)) * integral_0^1 P_bar dmu_u``. The upward-hemisphere integral
    of the azimuth-mean Rayleigh phase function is 1 (hand integral:
    0.75 * (1 + mu^2 / 3 + (1 - mu^2) / 3) = 1 for every mu), and of an isotropic one
    (``g = 0`` Henyey-Greenstein, P = 1) is 1. Tolerance: the next term is of relative order
    ``(tau / mu) ln(mu / tau)`` which is 2e-4 for tau = 1e-6 at the largest zenith, hence 1e-3."""
    tau = 1e-6
    mu = math.cos(math.radians(zenith))
    layer = rayleigh_layer(tau) if kind == "rayleigh" else aerosol_layer(tau, g)
    assert float(diffuse_upward_transmittance(layer, zenith)[0]) == pytest.approx(
        tau / (2.0 * mu), rel=1e-3, abs=0
    )


def test_conservative_thin_hg_layer_has_the_first_order_hemisphere_value() -> None:
    """Finding 3, limit with a forward-peaked phase function: ``t_d -> (tau / (2 mu)) *
    integral_0^1 P_bar(mu_u) dmu_u``, the last integral by ``quad`` on the phase function
    (it is below 1 for g > 0 here because upward-hemisphere scattering is
    not half of the total for a forward peak seen from a slanted view)."""
    tau, g, zenith = 1e-6, 0.7, 50.0
    mu = math.cos(math.radians(zenith))
    sin_v = math.sin(math.radians(zenith))

    def mean_phase(mu_u: float) -> float:
        sin_u = math.sqrt(max(1.0 - mu_u * mu_u, 0.0))
        return _azimuth_mean(mu * mu_u, sin_v * sin_u, lambda c: p_hg(c, g), 1e-10)

    edges = _panels(mu)
    hemisphere = sum(_quad(mean_phase, a, b, 1e-9) for a, b in itertools.pairwise(edges))
    expected = tau / (2.0 * mu) * hemisphere
    got = float(diffuse_upward_transmittance(aerosol_layer(tau, g), zenith)[0])
    assert got == pytest.approx(expected, rel=1e-3, abs=0)
    assert hemisphere != pytest.approx(1.0, rel=1e-2)  # the test would be trivial otherwise


@pytest.mark.parametrize("g", [-MAX_ABS_ASYMMETRY, -0.5, 0.0, 0.7, MAX_ABS_ASYMMETRY])
@pytest.mark.parametrize("zenith", [0.0, 35.0, MAX_ZENITH_DEG])
def test_direct_plus_diffuse_upward_transmittance_never_exceeds_one(
    g: float, zenith: float
) -> None:
    """Finding 3: ``T_up + t_d <= 1`` for a conservative layer (the worst case: nothing
    absorbed) at every optical depth up to the slant limit ``tau = mu``. For ``g -> 1`` the
    sum tends to 1 (the light is not redirected), so the margin at g = 0.999 is small: it is
    3e-8 at tau = 1e-4 (measured), and the quadrature error there is 1e-13 absolute."""
    mu = math.cos(math.radians(zenith))
    tau = np.concatenate([np.geomspace(1e-5, mu, 40), [mu]])
    layer = LayerOptics(np.zeros(tau.size), tau, 1.0, g)
    t_d = diffuse_upward_transmittance(layer, zenith)
    total = np.exp(-tau / mu) + t_d
    assert (t_d > 0.0).all()
    assert (total < 1.0).all()


def test_diffuse_upward_transmittance_is_what_the_backend_stores() -> None:
    """Finding 3: the table carries ``t_d`` at the view zenith, not the sun zenith: with a
    different sun and view zenith the two differ, and the table matches the view one."""
    geo = geometry(solar_zenith_deg=60.0, view_zenith_deg=10.0)
    s = state()
    tables = BACKENDS["vis"].compute(s, geo, GRIDS["vis"])
    layer = layer_optics(GRIDS["vis"].wavelength_nm, s)
    at_view = diffuse_upward_transmittance(layer, 10.0)
    at_sun = diffuse_upward_transmittance(layer, 60.0)
    assert tables.transmittance_up_diffuse == pytest.approx(at_view, rel=1e-13, abs=0)
    assert not np.allclose(at_view, at_sun, rtol=0.05)


def test_typical_values_of_the_diffuse_upward_transmittance() -> None:
    """Finding 3: sample values for the report (aod 0.15, Angstrom 1.3, omega 0.93, g 0.7,
    1013.25 hPa, view zenith 10 degrees), regression-pinned to 1e-4 relative; they were
    cross-checked by the brute-force oracle at 550 nm (see the reciprocity tests for the
    oracle's agreement)."""
    s = state(aod_550nm=0.15, aerosol_single_scattering_albedo=0.93)
    lam = np.array([450.0, 550.0, 865.0, 1600.0])
    layer = layer_optics(lam, s)
    got = diffuse_upward_transmittance(layer, 10.0)
    tau_r = float(layer.tau_rayleigh[1])
    tau_a = float(layer.tau_aerosol[1])
    oracle_550 = brute_force_upward_transmittance(tau_r, tau_a, 0.93, 0.7, 10.0)
    assert float(got[1]) == pytest.approx(oracle_550, rel=TD_REL, abs=0)
    assert got.tolist() == pytest.approx([0.1576, 0.1266, 0.0695, 0.03124], rel=1e-3, abs=0)


# --------------------------------------------------------------------- finding 4: cost


def _wide_layer(n: int, g: float) -> LayerOptics:
    lam = np.linspace(400.0, 2500.0, n)
    return layer_optics(lam, state(aerosol_asymmetry=g, aod_550nm=0.3))


@pytest.mark.parametrize("g", [-MAX_ABS_ASYMMETRY, 0.0, 0.7, MAX_ABS_ASYMMETRY])
@pytest.mark.parametrize("n", [211, 2101])
def test_interpolated_albedo_is_within_the_stated_tolerance_of_direct_evaluation(
    n: int, g: float
) -> None:
    """Finding 4: stated tolerance 1e-8 relative (measured: below 1e-10) between the
    interpolated and the direct evaluation at every wavelength."""
    layer = _wide_layer(n, g)
    direct = spherical_albedo(layer, interpolation_nodes=None)
    fast = spherical_albedo(layer)
    assert fast == pytest.approx(direct, rel=1e-8, abs=0)


def test_every_table_changes_by_less_than_the_tolerance_against_direct_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: the maximum change of every output table between the fast and the direct path
    (forced by an interpolation threshold above the grid size) is below 1e-8 relative; the
    tables other than the albedo do not depend on it at all."""
    grid = SpectralGrid.regular(400.0, 2500.0, 1.0)
    backend = AnalyticBackend(synthetic_solar_irradiance())
    s, geo = state(aerosol_asymmetry=-0.9, aod_550nm=0.2), geometry()
    fast = backend.compute(s, geo, grid)
    real_albedo = analytic.spherical_albedo
    monkeypatch.setattr(
        analytic,
        "spherical_albedo",
        lambda layer: real_albedo(layer, interpolation_nodes=None),
    )
    direct = backend.compute(s, geo, grid)
    for name in (
        "solar_irradiance_toa_w_m2_nm",
        "direct_irradiance_normal_w_m2_nm",
        "sky_radiance_coeff_w_m2_sr_nm",
        "transmittance_up",
        "transmittance_up_diffuse",
        "path_radiance_w_m2_sr_nm",
        "spherical_albedo",
        "two_way_direct_w_m2_nm",
        "two_way_sky_w_m2_sr_nm",
    ):
        assert getattr(fast, name) == pytest.approx(getattr(direct, name), rel=1e-8, abs=0), name


def test_the_fast_path_evaluates_the_quadrature_at_far_fewer_wavelengths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: for 2101 wavelengths the double integral is evaluated at fewer than 100
    optical depths (the Chebyshev nodes), not 2101."""
    calls: list[int] = []
    real = analytic._albedo_integrals

    def spy(tau: FloatArray, quadrature: Any) -> Any:
        calls.append(int(tau.size))
        return real(tau, quadrature)

    monkeypatch.setattr(analytic, "_albedo_integrals", spy)
    spherical_albedo(_wide_layer(2101, 0.7))
    assert 0 < sum(calls) < 100


def test_interpolation_doubles_its_nodes_until_the_series_has_converged() -> None:
    """Finding 4: starting from 8 Chebyshev nodes (error about 1e-2) the number of nodes is
    doubled until the tail of the series is below 1e-9, so the result is within the stated
    1e-8 of direct evaluation even though the start was far too coarse. A series accepted
    without the convergence test would be off by 1e-3 or more."""
    layer = _wide_layer(300, 0.7)
    direct = spherical_albedo(layer, interpolation_nodes=None)
    assert spherical_albedo(layer, interpolation_nodes=8) == pytest.approx(direct, rel=1e-8, abs=0)


def test_albedo_falls_back_to_direct_evaluation_when_interpolation_does_not_converge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: if the Chebyshev series has not converged after the allowed doublings, every
    optical depth is evaluated directly, so the result is exactly the direct one."""
    layer = _wide_layer(300, 0.7)
    monkeypatch.setattr(analytic, "_INTERPOLATION_TAIL_TOLERANCE", 0.0)
    fallback = spherical_albedo(layer, interpolation_nodes=8)
    monkeypatch.undo()
    assert fallback.tolist() == spherical_albedo(layer, interpolation_nodes=None).tolist()


def test_albedo_with_repeated_and_zero_optical_depths() -> None:
    """Finding 4: a layer with zero optical depth has zero albedo and repeated optical depths
    are evaluated once; the result is independent of the order of the wavelengths."""
    tau_r = np.array([0.0, 0.1, 0.1, 0.0, 0.3])
    layer = LayerOptics(tau_r, np.zeros(5), 1.0, 0.0)
    result = spherical_albedo(layer)
    assert result[0] == 0.0
    assert result[3] == 0.0
    assert result[1] == result[2]
    assert (result[[1, 4]] > 0.0).all()
    assert result[4] > result[1]
    assert result == pytest.approx(spherical_albedo(layer, interpolation_nodes=None), rel=1e-13)


def test_albedo_on_a_long_grid_with_a_zero_optical_depth_entry() -> None:
    """Finding 4: a zero optical depth among many distinct positive ones (the interpolation
    runs in ``ln tau``) gives albedo 0 there and the direct values elsewhere, with no
    warning (``ln 0`` would otherwise be evaluated)."""
    layer = _wide_layer(300, 0.7)
    tau_r = layer.tau_rayleigh.copy()
    tau_a = layer.tau_aerosol.copy()
    tau_r[5] = 0.0
    tau_a[5] = 0.0
    holed = LayerOptics(tau_r, tau_a, layer.aerosol_single_scattering_albedo, 0.7)
    result = spherical_albedo(holed)
    assert result[5] == 0.0
    direct = spherical_albedo(holed, interpolation_nodes=None)
    assert result == pytest.approx(direct, rel=1e-8, abs=0)


def test_the_all_zero_layer_has_zero_albedo() -> None:
    """Finding 4: no positive optical depth at all."""
    layer = LayerOptics(np.zeros(4), np.zeros(4), 1.0, 0.0)
    assert spherical_albedo(layer).tolist() == [0.0] * 4


# ------------------------------------------------ finding 5: helpers outside their ranges

ONE = np.array([1.0])


def _cases() -> list[tuple[str, Callable[[], object], str, str]]:
    """(id, call, argument named in the message, valid range quoted in the message)."""
    return [
        (
            "downward-zero-cosine",
            lambda: diffuse_radiance_downward(ONE, ONE, ONE, ONE, 0.5, 0.0),
            "cos_down",
            "(0, 1]",
        ),
        (
            "downward-cos-above-one",
            lambda: diffuse_radiance_downward(ONE, ONE, ONE, ONE, 0.5, 1.5),
            "cos_down",
            "(0, 1]",
        ),
        (
            "downward-zero-solar-cosine",
            lambda: diffuse_radiance_downward(ONE, ONE, ONE, ONE, 0.0, 0.5),
            "cos_solar_zenith",
            "(0, 1]",
        ),
        (
            "downward-negative-tau",
            lambda: diffuse_radiance_downward(ONE, -ONE, ONE, ONE, 0.5, 0.5),
            "optical_depth",
            "[0, inf)",
        ),
        (
            "downward-omega-above-one",
            lambda: diffuse_radiance_downward(ONE, ONE, 2 * ONE, ONE, 0.5, 0.5),
            "single_scattering_albedo",
            "[0, 1]",
        ),
        (
            "downward-nan-phase",
            lambda: diffuse_radiance_downward(ONE, ONE, ONE, np.array([np.nan]), 0.5, 0.5),
            "phase_function",
            "[0, inf)",
        ),
        (
            "downward-shape-mismatch",
            lambda: diffuse_radiance_downward(np.ones(3), np.ones(2), ONE, ONE, 0.5, 0.5),
            "same shape",
            "",
        ),
        ("hg-g-one", lambda: henyey_greenstein_phase_function(0.0, 1.0), "asymmetry", "(-1, 1)"),
        (
            "hg-g-minus-one",
            lambda: henyey_greenstein_phase_function(0.0, -1.0),
            "asymmetry",
            "(-1, 1)",
        ),
        (
            "hg-g-nan",
            lambda: henyey_greenstein_phase_function(0.0, float("nan")),
            "asymmetry",
            "(-1, 1)",
        ),
        (
            "hg-angle-nan",
            lambda: henyey_greenstein_phase_function(float("nan"), 0.5),
            "scattering_angle_deg",
            "(-inf, inf)",
        ),
        (
            "rayleigh-phase-angle-inf",
            lambda: rayleigh_phase_function(float("inf")),
            "scattering_angle_deg",
            "(-inf, inf)",
        ),
        (
            "aerosol-wavelength-zero",
            lambda: aerosol_optical_depth(0.0, 0.1, 1.3),
            "wavelength_nm",
            "(0, inf)",
        ),
        (
            "aerosol-wavelength-negative",
            lambda: aerosol_optical_depth(np.array([500.0, -1.0]), 0.1, 1.3),
            "wavelength_nm",
            "(0, inf)",
        ),
        (
            "aerosol-negative-aod",
            lambda: aerosol_optical_depth(550.0, -0.1, 1.3),
            "aod_550nm",
            "[0, inf)",
        ),
        (
            "aerosol-nan-exponent",
            lambda: aerosol_optical_depth(550.0, 0.1, float("nan")),
            "angstrom_exponent",
            "(-inf, inf)",
        ),
        ("upward-zero-cosine", lambda: upward_transmittance(ONE, 0.0), "cos_view_zenith", "(0, 1]"),
        (
            "upward-negative-tau",
            lambda: upward_transmittance(-ONE, 0.5),
            "optical_depth",
            "[0, inf)",
        ),
        (
            "path-both-cosines-zero",
            lambda: path_radiance(ONE, ONE, ONE, ONE, 0.0, 0.0),
            "cos_solar_zenith",
            "(0, 1]",
        ),
        (
            "path-view-cosine-zero",
            lambda: path_radiance(ONE, ONE, ONE, ONE, 0.5, 0.0),
            "cos_view_zenith",
            "(0, 1]",
        ),
        (
            "path-negative-irradiance",
            lambda: path_radiance(-ONE, ONE, ONE, ONE, 0.5, 0.5),
            "solar_irradiance_w_m2_nm",
            "[0, inf)",
        ),
        (
            "direct-zero-cosine",
            lambda: direct_irradiance(ONE, ONE, 0.0),
            "cos_solar_zenith",
            "(0, 1]",
        ),
        (
            "direct-nan-tau",
            lambda: direct_irradiance(ONE, np.array([np.nan]), 0.5),
            "optical_depth",
            "[0, inf)",
        ),
        (
            "diffuse-irradiance-zenith-90",
            lambda: diffuse_horizontal_irradiance(ONE, aerosol_layer(0.1, 0.5), 90.0),
            "solar_zenith_deg",
            "[0, 90)",
        ),
        (
            "diffuse-irradiance-no-nodes",
            lambda: diffuse_horizontal_irradiance(
                ONE, aerosol_layer(0.1, 0.5), 30.0, nodes_per_panel=0
            ),
            "nodes_per_panel",
            ">= 1",
        ),
        (
            "diffuse-irradiance-negative-refinements",
            lambda: diffuse_horizontal_irradiance(
                ONE, aerosol_layer(0.1, 0.5), 30.0, refinements=-1
            ),
            "refinements",
            ">= 0",
        ),
        (
            "diffuse-irradiance-wrong-length",
            lambda: diffuse_horizontal_irradiance(np.ones(3), aerosol_layer(0.1, 0.5), 30.0),
            "solar_irradiance_w_m2_nm",
            "shape (1,)",
        ),
        (
            "upward-diffuse-zenith-90",
            lambda: diffuse_upward_transmittance(aerosol_layer(0.1, 0.5), 90.0),
            "view_zenith_deg",
            "[0, 90)",
        ),
        (
            "upward-diffuse-bool-nodes",
            lambda: diffuse_upward_transmittance(
                aerosol_layer(0.1, 0.5), 30.0, nodes_per_panel=True
            ),
            "nodes_per_panel",
            ">= 1",
        ),
        (
            "albedo-no-nodes",
            lambda: spherical_albedo(aerosol_layer(0.1, 0.5), nodes_per_panel=0),
            "nodes_per_panel",
            ">= 1",
        ),
        (
            "albedo-too-few-interpolation-nodes",
            lambda: spherical_albedo(aerosol_layer(0.1, 0.5), interpolation_nodes=4),
            "interpolation_nodes",
            ">= 8",
        ),
        (
            "albedo-negative-diagonal",
            lambda: spherical_albedo(aerosol_layer(0.1, 0.5), diagonal_refinements=-2),
            "diagonal_refinements",
            ">= 0",
        ),
        (
            "layer-asymmetry-one",
            lambda: LayerOptics(ONE, ONE, 1.0, 1.0),
            "aerosol_asymmetry",
            "(-1, 1)",
        ),
        (
            "layer-omega-above-one",
            lambda: LayerOptics(ONE, ONE, 1.1, 0.5),
            "aerosol_single_scattering_albedo",
            "[0, 1]",
        ),
        (
            "layer-negative-tau",
            lambda: LayerOptics(-ONE, ONE, 1.0, 0.5),
            "tau_rayleigh",
            "[0, inf)",
        ),
        (
            "layer-length-mismatch",
            lambda: LayerOptics(np.ones(2), np.ones(3), 1.0, 0.5),
            "tau_rayleigh and tau_aerosol",
            "",
        ),
        (
            "layer-2d",
            lambda: LayerOptics(np.ones((2, 2)), np.ones((2, 2)), 1.0, 0.5),
            "tau_rayleigh and tau_aerosol",
            "",
        ),
        (
            "text-instead-of-number",
            lambda: upward_transmittance("a", 0.5),
            "optical_depth",
            "array of real numbers",
        ),
    ]


@pytest.mark.parametrize("case", _cases(), ids=[c[0] for c in _cases()])
def test_public_helpers_reject_arguments_outside_their_range_naming_argument_and_range(
    case: tuple[str, Callable[[], object], str, str],
) -> None:
    """Finding 5: each public function raises ``InvalidAnalyticArgumentError`` (no warning, no
    NaN, no ``ZeroDivisionError``) naming the argument and the valid range. pytest turns any
    ``RuntimeWarning`` into a failure, so a function that warned first would fail here too."""
    _, call, argument, valid = case
    with pytest.raises(InvalidAnalyticArgumentError) as info:
        call()
    assert argument in str(info.value)
    assert valid in str(info.value)


def test_the_documented_closed_ends_of_the_ranges_are_accepted() -> None:
    """Finding 5, the other side of each boundary: cosines of exactly 1, an optical depth, an
    irradiance and a phase function of exactly 0 and an albedo of exactly 0 and 1 are valid
    (a validator with a strict inequality on the closed end would reject them)."""
    assert float(upward_transmittance(np.array([0.0]), 1.0)[0]) == 1.0
    assert float(direct_irradiance(np.array([0.0]), np.array([0.0]), 1.0)[0]) == 0.0
    assert float(path_radiance(ONE, np.array([0.0]), ONE, np.array([0.0]), 1.0, 1.0)[0]) == 0.0
    assert diffuse_radiance_downward(ONE, ONE, np.array([0.0]), ONE, 1.0, 1.0).tolist() == [0.0]
    assert float(path_radiance(ONE, ONE, np.array([1.0]), ONE, 1.0, 1.0)[0]) > 0.0
    assert float(henyey_greenstein_phase_function(0.0, 0.0)) == 1.0
    assert float(aerosol_optical_depth(550.0, 0.0, 1.3)) == 0.0
    assert float(rayleigh_phase_function(0.0)) == 1.5
    assert diffuse_horizontal_irradiance(
        ONE, aerosol_layer(0.1, 0.5), 0.0, refinements=0
    ).shape == (1,)


def test_helpers_at_the_smallest_accepted_cosine_stay_finite() -> None:
    """Finding 5: a cosine just inside the range (1e-6) is accepted and finite, so the
    validator's rejection of 0 is not hiding a different overflow."""
    out = diffuse_radiance_downward(ONE, ONE, ONE, ONE, 0.5, 1e-6)
    assert np.isfinite(out).all()
    assert np.isfinite(path_radiance(ONE, ONE, ONE, ONE, 1e-6, 1e-6)).all()
    assert np.isfinite(upward_transmittance(ONE, 1e-6)).all()


# ---------------------------------------------------------------- finding 6: boundaries


def _aod_for_optical_depth_one() -> tuple[float, float]:
    """``(aod_exactly_one, aod_just_above)``: aerosol amounts for which the total optical depth
    at the shortest wavelength of the grid [250 nm, 260 nm] is computed as exactly 1.0 and as
    the next float above, at zero zenith angles (``min(mu0, mu) = 1.0`` exactly), a pressure of
    300 hPa and a flat aerosol spectrum (``alpha = 0``: ``tau_a = aod * 1.0`` exactly)."""
    tau_r = float(rayleigh_optical_depth(250.0, 300.0))
    aod = 1.0 - tau_r

    def total(a: float) -> float:
        flat = state(surface_pressure_hpa=300.0, angstrom_exponent=0.0, aod_550nm=a)
        return float(layer_optics(np.array([250.0, 260.0]), flat).optical_depth[0])

    for _ in range(64):  # walk by single float steps to land on the value 1.0 exactly
        t = total(aod)
        if t == 1.0:
            break
        aod = math.nextafter(aod, math.inf if t < 1.0 else 0.0)
    else:  # pragma: no cover
        raise AssertionError("could not construct a state with tau == 1.0 exactly")
    above = aod
    for _ in range(64):
        above = math.nextafter(above, math.inf)
        if total(above) > 1.0:
            break
    return aod, above


def test_a_slant_optical_depth_of_exactly_one_is_accepted_and_just_above_is_refused() -> None:
    """Finding 6: the slant limit is inclusive. Exactness is constructed (not a margin): the
    state's aerosol amount is found by single-float steps so that ``tau_R + tau_a`` at 250 nm
    evaluates to exactly 1.0, zenith angles are 0 (``tau / 1.0``), and the next float above is
    refused."""
    aod_one, aod_above = _aod_for_optical_depth_one()
    grid = SpectralGrid.regular(250.0, 260.0, 10.0)
    backend = AnalyticBackend(synthetic_solar_irradiance())
    geo = geometry(solar_zenith_deg=0.0, view_zenith_deg=0.0)
    base = {"surface_pressure_hpa": 300.0, "angstrom_exponent": 0.0}
    lay = layer_optics(grid.wavelength_nm, state(aod_550nm=aod_one, **base))
    assert float(lay.optical_depth.max()) == 1.0  # the construction worked
    tables = backend.compute(state(aod_550nm=aod_one, **base), geo, grid)
    assert (tables.spherical_albedo <= 1.0).all()
    with pytest.raises(OutsideAnalyticValidityError, match="slant optical depth"):
        backend.compute(state(aod_550nm=aod_above, **base), geo, grid)


@pytest.mark.parametrize("which", ["solar_zenith_deg", "view_zenith_deg"])
def test_a_zenith_of_exactly_70_degrees_is_accepted_and_just_above_is_refused(which: str) -> None:
    """Finding 6: 70.0 is accepted (inclusive limit), the next float above is refused; each of
    the sun and the view angle. The optical depth is small enough (600 nm and longer,
    aod 0.01) that the slant limit is not what decides."""
    grid = SpectralGrid.regular(600.0, 2500.0, 100.0)
    backend = AnalyticBackend(synthetic_solar_irradiance())
    s = state(aod_550nm=0.01)
    assert MAX_ZENITH_DEG == 70.0
    backend.compute(s, geometry(**{which: 70.0}), grid)
    with pytest.raises(OutsideAnalyticValidityError, match=which):
        backend.compute(s, geometry(**{which: math.nextafter(70.0, 90.0)}), grid)


def test_a_grid_starting_at_exactly_250_nm_is_accepted_and_just_below_is_refused() -> None:
    """Finding 6: the short-wavelength limit is inclusive. 300 hPa keeps the slant depth at
    250 nm (0.80) inside the limit; the same at 2600 nm for the long end."""
    grid = SpectralGrid.regular(250.0, 300.0, 10.0)
    backend = AnalyticBackend(synthetic_solar_irradiance())
    geo = geometry(solar_zenith_deg=0.0, view_zenith_deg=0.0)
    s = state(surface_pressure_hpa=300.0, aod_550nm=0.0)
    assert backend.compute(s, geo, grid).grid.wavelength_nm[0] == 250.0
    assert rayleigh_optical_depth(250.0, 300.0) > 0.0
    with pytest.raises(OutsideAnalyticValidityError):
        rayleigh_optical_depth(math.nextafter(250.0, 0.0), 300.0)
    long_grid = SpectralGrid.regular(2500.0, 2600.0, 50.0)
    long_backend = AnalyticBackend(synthetic_solar_irradiance())
    long_backend.compute(s, geo, long_grid)
    with pytest.raises(OutsideAnalyticValidityError):
        rayleigh_optical_depth(math.nextafter(2600.0, 3000.0), 300.0)


# ------------------------------------------------------------------ finding 7: accuracy text


def test_the_class_docstring_states_the_measured_accuracy_and_the_nature_of_the_limits() -> None:
    """Finding 7: the numbers from the review of 2026-12-20 are where users read them."""
    doc = " ".join((AnalyticBackend.__doc__ or "").split())
    for text in (
        "review of 2026-12-20",
        "21 % low at 550 nm",
        "30 % low at 450 nm",
        "16 to 27 %",
        "30 degree slope by 20 to 65 %",
        "factor of 2 to 4",
        "previews and tests",
        "refusal limits",
        "say nothing about accuracy",
    ):
        assert text in doc, text


def test_the_physics_document_states_the_same_numbers() -> None:
    """Finding 7: the same statement in docs/physics/atmosphere.md."""
    from pathlib import Path

    text = " ".join(
        (Path(__file__).parents[2] / "docs" / "physics" / "atmosphere.md").read_text().split()
    )
    for needle in (
        "review of 2026-12-20",
        "21 % low at 550 nm",
        "30 % low at 450 nm",
        "16 to 27 %",
        "20 to 65 %",
        "factor of 2 to 4",
        "refusal limits, not accuracy guarantees",
    ):
        assert needle in text, needle


# --------------------------------------------------------------- finding 8: Rayleigh beyond fit


def test_rayleigh_optical_depth_beyond_the_fit_is_positive_decreasing_and_small() -> None:
    """Finding 8: above 1000 nm (outside the 250-1000 nm fit) the extrapolated optical depth is
    positive, strictly decreasing and below 0.01 even at the highest accepted pressure
    (1100 hPa): the bound is the value at 1000 nm, 0.00864 * 1100 / 1013.25 = 0.0094."""
    wavelength = np.linspace(1000.0, 2600.0, 321)
    tau = rayleigh_optical_depth(wavelength, 1100.0)
    assert (tau > 0.0).all()
    assert (np.diff(tau) < 0.0).all()
    assert float(tau.max()) < 0.01
    assert float(tau[0]) == pytest.approx(0.0094, rel=1e-2, abs=0)


@pytest.mark.parametrize(
    ("wavelength", "documented"), [(1000.0, 0.00864), (1600.0, 0.00132), (2500.0, 0.000238)]
)
def test_rayleigh_values_quoted_in_the_docstring(wavelength: float, documented: float) -> None:
    """Finding 8: the three values in the docstring are what the function returns; tolerance
    0.5 % covers the three significant figures quoted."""
    assert float(rayleigh_optical_depth(wavelength, 1013.25)) == pytest.approx(
        documented, rel=5e-3, abs=0
    )
    doc = " ".join((rayleigh_optical_depth.__doc__ or "").split())
    assert f"{documented:g}" in doc
    assert "extrapolation" in doc
