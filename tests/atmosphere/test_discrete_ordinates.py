"""WP-1.4j: the multiple-scattering (discrete-ordinates) atmosphere backend.

Oracles, none of them the backend's own output:

* Chandrasekhar's H-function for isotropic scattering, in the fifteen-digit tables of
  arXiv:1611.10197, Tables 2 and 3 (read online through ar5iv);
* DISORT test problems 1a, 1b, 2a, 2b (isotropic after van de Hulst, Rayleigh after Sweigart):
  **numbers recalled from memory, citation unverified**;
* reference numbers from an independent adding-doubling solver written for the project's
  atmosphere review (not part of the repository); SASKTRAN2 2026.11.0 (MIT), run once by hand,
  agreed to 0.003 % with the same cases before depolarisation was added;
* closed forms: the single-scattering analytic backend in the thin limit, energy conservation
  and reciprocity.
"""

import importlib.metadata
import itertools
import math
import pickle
import subprocess
import sys

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from PythonicDISORT.pydisort import pydisort
from scipy.integrate import dblquad

from orss.atmosphere import (
    AnalyticBackend,
    AtmosphereState,
    DiscreteOrdinatesBackend,
    IsotropicSky,
    SunSkyShape,
    SunViewGeometry,
    TableCache,
    default_backend,
    sky_basis_from_spec,
    synthetic_solar_irradiance,
)
from orss.atmosphere import discrete_ordinates as do
from orss.atmosphere.analytic import (
    diffuse_radiance_downward,
    layer_optics,
    rayleigh_phase_function,
)
from orss.core import SpectralGrid
from orss.errors import (
    InvalidAnalyticArgumentError,
    InvalidAtmosphereStateError,
    InvalidGeometryError,
    InvalidSkyBasisSpecError,
    OutsideAnalyticValidityError,
)

SUN = synthetic_solar_irradiance()
BACKEND = DiscreteOrdinatesBackend(SUN)


def state(**changes: float) -> AtmosphereState:
    values = {
        "surface_pressure_hpa": 1013.25,
        "aod_550nm": 0.1,
        "angstrom_exponent": 1.3,
        "aerosol_single_scattering_albedo": 0.95,
        "aerosol_asymmetry": 0.7,
    }
    return AtmosphereState(**(values | changes))


def geometry(
    sza: float = 30.0,
    vza: float = 0.0,
    view_azimuth: float = 0.0,
    altitude: float | None = None,
    solar_azimuth: float = 0.0,
) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sza,
        solar_azimuth_deg=solar_azimuth,
        view_zenith_deg=vza,
        view_azimuth_deg=view_azimuth,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=altitude,
    )


def grid(*wavelength_nm: float) -> SpectralGrid:
    return SpectralGrid(np.array(wavelength_nm))


def around(wavelength_nm: float) -> SpectralGrid:
    return grid(wavelength_nm - 1.0, wavelength_nm, wavelength_nm + 1.0)


def solver(
    atmosphere: AtmosphereState,
    view: SunViewGeometry,
    altitude: float | None = None,
    backend: DiscreteOrdinatesBackend = BACKEND,
) -> do._Solver:
    profile = do.LayeredAtmosphere(backend.aerosol_scale_height_m)
    bases = backend._sky_bases(atmosphere, view)
    return do._Solver(backend, atmosphere, view, profile, altitude, bases)


# ----------------------------------------------------------------------- published values


def test_thick_isotropic_layer_matches_chandrasekhar_h_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Semi-infinite isotropic layer: ``L / E0 = omega / (4 pi) mu0 / (mu0 + mu) H(mu) H(mu0)``.

    An aerosol of optical depth 10.7 with g = 0 at 2500 nm is that layer (Rayleigh is 2e-5 of
    it, hence the tolerance of 1e-4; mixed like the aerosol, or it would sit on top)."""
    monkeypatch.setattr(
        do.LayeredAtmosphere, "aerosol_fraction_below", do.LayeredAtmosphere.rayleigh_fraction_below
    )
    omega_a, h_1, h_05 = 0.5, 1.251259563383223, 1.187735132670431
    atmosphere = state(
        aod_550nm=5.0,
        angstrom_exponent=-0.5,
        aerosol_single_scattering_albedo=omega_a,
        aerosol_asymmetry=0.0,
    )
    tables = BACKEND.compute(atmosphere, geometry(sza=60.0), around(2500.0))
    mu0, mu = 0.5, 1.0
    expected = omega_a / (4 * math.pi) * mu0 / (mu0 + mu) * h_1 * h_05
    found = tables.path_radiance_w_m2_sr_nm[1] / tables.solar_irradiance_toa_w_m2_nm[1]
    assert found == pytest.approx(expected, rel=1e-4, abs=0)


def test_near_conservative_h_function_checks_the_solver_conventions() -> None:
    """The same law at omega = 0.999 (H(1) = 2.756072507268736, H(0.5) = 1.958687474359325),
    on the solver directly: tau = 300 is semi-infinite to exp(-2 * 0.055 * 300)."""
    moments = np.zeros((1, 33))
    moments[0, 0] = 1.0
    out = pydisort(
        np.array([300.0]), np.array([0.999]), moments, 0.5, 1.0, 0.0, 32, interpolate_mu=True
    )
    found = float(np.squeeze(out[4](1.0, 0.0, 0.0)))
    expected = 0.999 / (4 * math.pi) / 3.0 * 2.756072507268736 * 1.958687474359325
    assert found == pytest.approx(expected, rel=1e-5, abs=0)


@pytest.mark.parametrize(
    ("tau", "omega", "chi_2", "mu0", "beam", "up_top", "down_bottom"),
    [
        (0.03125, 0.2, 0.0, 0.1, math.pi / 0.1, 7.99451e-2, 7.94108e-2),
        (0.03125, 1.0 - 1e-6, 0.0, 0.1, math.pi / 0.1, 4.22922e-1, 4.20233e-1),
        (0.2, 0.5, 0.1, 0.080442, math.pi, 5.35063e-2, 4.41791e-2),
        (0.2, 1.0 - 1e-6, 0.1, 0.080442, math.pi, 1.25561e-1, 1.06123e-1),
    ],
    ids=["disort-1a", "disort-1b", "disort-2a", "disort-2b"],
)
def test_disort_test_problems_recalled_values(
    tau: float,
    omega: float,
    chi_2: float,
    mu0: float,
    beam: float,
    up_top: float,
    down_bottom: float,
) -> None:
    """Fluxes of DISORT's test problems 1 and 2 with 16 streams, as that suite uses (values
    **recalled from memory, unverified**; six printed digits, hence 2e-5)."""
    moments = np.zeros((1, 17))
    moments[0, 0], moments[0, 2] = 1.0, chi_2
    out = pydisort(np.array([tau]), np.array([omega]), moments, mu0, beam, 0.0, 16)
    assert float(out[1](0.0)) == pytest.approx(up_top, rel=2e-5, abs=0)
    assert float(out[2](tau)[0]) == pytest.approx(down_bottom, rel=2e-5, abs=0)


# --------------------------------------------------------------- independent solvers


@pytest.mark.parametrize(
    ("wavelength", "aod", "sza", "vza", "view_azimuth", "path", "e_diff", "t_d", "albedo"),
    [
        (450, 0.0, 30, 0, 0, 0.02270239, 0.09668820, 0.09843745, 0.16340132),
        (550, 0.1, 30, 0, 0, 0.01128598, 0.11595287, 0.11942610, 0.10447991),
        (450, 0.5, 30, 40, 90, 0.03880195, 0.36118256, 0.43277650, 0.24357051),
        (450, 0.1, 60, 60, 180, 0.04284382, 0.14080692, 0.28161385, 0.18353676),
    ],
    ids=["rayleigh", "clear", "hazy-side-view", "towards-the-sun"],
)
def test_homogeneous_layer_matches_adding_doubling(
    monkeypatch: pytest.MonkeyPatch,
    wavelength: int,
    aod: float,
    sza: float,
    vza: float,
    view_azimuth: float,
    path: float,
    e_diff: float,
    t_d: float,
    albedo: float,
) -> None:
    """Aerosol mixed like the molecules makes the layers one homogeneous layer, which the
    independent solver computed. Tolerance 1e-4: the two agree to 2e-4 percent."""
    monkeypatch.setattr(
        do.LayeredAtmosphere, "aerosol_fraction_below", do.LayeredAtmosphere.rayleigh_fraction_below
    )
    tables = BACKEND.compute(
        state(aod_550nm=aod), geometry(sza, vza, view_azimuth), around(wavelength)
    )
    toa = tables.solar_irradiance_toa_w_m2_nm[1]
    found = (
        tables.path_radiance_w_m2_sr_nm[1] / toa,
        tables.diffuse_horizontal_irradiance_w_m2_nm()[1] / toa,
        tables.transmittance_up_diffuse[1],
        tables.spherical_albedo[1],
    )
    assert found == pytest.approx((path, e_diff, t_d, albedo), rel=1e-4, abs=0)


def test_gas_absorption_seam_matches_adding_doubling() -> None:
    """Rayleigh with a gas of optical depth 0.1 mixed like the molecules, at 550 nm."""
    core = solver(state(aod_550nm=0.0), geometry())
    node = core.solve(550.0, 0.1 * core.share_r)
    assert node.path == pytest.approx(0.00894402, rel=1e-4, abs=0)
    assert node.diffuse_irradiance == pytest.approx(0.03705576, rel=1e-4, abs=0)
    assert node.upward_diffuse == pytest.approx(0.03795086, rel=1e-4, abs=0)
    assert node.spherical_albedo == pytest.approx(0.06268315, rel=1e-4, abs=0)
    assert core.factors @ node.sky_coeff == pytest.approx(node.diffuse_irradiance, rel=1e-12, abs=0)


def test_very_strong_absorption_is_dark_and_finite() -> None:
    core = solver(state(), geometry(), altitude=3000.0)
    node = core.solve(940.0, 60.0 * core.share_r)
    assert 0.0 <= node.path < 1e-3
    assert 0.0 <= node.diffuse_irradiance < 1e-3
    assert np.isfinite(node.sky_coeff).all()


# ------------------------------------------------------------------------------ limits


@pytest.mark.parametrize("view_azimuth", [0.0, 70.0, 180.0])
def test_thin_limit_is_single_scattering(view_azimuth: float) -> None:
    """At 2200 nm with a trace of aerosol the slant optical depth is below 2e-3, and multiple
    scattering is of that relative order (tolerance 4e-3)."""
    atmosphere = state(aod_550nm=0.002, surface_pressure_hpa=400.0)
    view = geometry(sza=40.0, vza=35.0, view_azimuth=view_azimuth, solar_azimuth=20.0)
    wavelengths = grid(2150.0, 2200.0)
    many = BACKEND.compute(atmosphere, view, wavelengths)
    single = AnalyticBackend(SUN).compute(atmosphere, view, wavelengths)
    for name in ("path_radiance_w_m2_sr_nm", "transmittance_up_diffuse", "spherical_albedo"):
        assert getattr(many, name) == pytest.approx(getattr(single, name), rel=4e-3, abs=0), name
    assert many.diffuse_horizontal_irradiance_w_m2_nm() == pytest.approx(
        single.diffuse_horizontal_irradiance_w_m2_nm(), rel=4e-3, abs=0
    )
    np.testing.assert_allclose(many.transmittance_up, single.transmittance_up, rtol=1e-12)
    np.testing.assert_allclose(
        many.direct_irradiance_normal_w_m2_nm, single.direct_irradiance_normal_w_m2_nm, rtol=1e-12
    )


def test_thin_sky_radiance_matches_single_scattering_in_each_direction() -> None:
    """Checks the azimuth and zenith convention of the sky the basis is fitted to."""
    atmosphere = state(aod_550nm=0.002, surface_pressure_hpa=400.0)
    core = solver(atmosphere, geometry(sza=50.0, solar_azimuth=100.0))
    boundaries, omega, moments, forward, *_ = core.layers(2200.0)
    out = pydisort(
        boundaries, omega, moments, core.mu0, 1.0, 0.0, 32,
        f_arr=forward, NT_cor=True, interpolate_mu=True,
    )  # fmt: skip
    optics = layer_optics(np.array([2200.0]), atmosphere)
    for mu, azimuth_from_sun in ((0.9, 0.0), (0.4, 0.0), (0.4, 90.0), (0.4, 180.0)):
        cos_psi = mu * core.mu0 + math.sqrt((1 - mu**2) * (1 - core.mu0**2)) * math.cos(
            math.radians(azimuth_from_sun)
        )
        phase = optics.phase_function(math.degrees(math.acos(cos_psi)))
        expected = diffuse_radiance_downward(
            [1.0], optics.optical_depth, optics.single_scattering_albedo, phase, core.mu0, mu
        )[0]
        found = float(np.squeeze(out[4](-mu, boundaries[-1], math.radians(azimuth_from_sun))))
        assert found == pytest.approx(expected, rel=4e-3, abs=0)


@pytest.mark.parametrize("aod", [0.0, 0.5])
def test_energy_is_conserved_without_absorption(aod: float) -> None:
    """For light from below, what is not returned leaves through the top, and by reciprocity
    that fraction is ``2 int_0^1 mu T(mu) dmu`` with ``T`` the flux transmittance for a beam.
    12 Gauss nodes leave a quadrature error below 1e-3."""
    atmosphere = state(aod_550nm=aod, aerosol_single_scattering_albedo=1.0)
    nodes, weights = leggauss(12)
    transmitted = 0.0
    for mu, weight in zip(0.5 * (nodes + 1.0), 0.5 * weights, strict=True):
        core = solver(atmosphere, geometry(sza=math.degrees(math.acos(mu))))
        node = core.solve(450.0)
        tau = float(core.layers(450.0)[0][-1])
        flux_transmittance = math.exp(-tau / mu) + node.diffuse_irradiance / mu
        transmitted += 2.0 * weight * mu * flux_transmittance
    albedo = solver(atmosphere, geometry()).solve(450.0).spherical_albedo
    assert albedo + transmitted == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("zenith", [0.0, 35.0, 65.0])
def test_upward_transmittance_obeys_reciprocity(zenith: float) -> None:
    """The backend computes ``T_dir + t_d`` directly, from a source below. For a sensor in
    space it equals the flux transmittance downward for a sun at the view zenith."""
    wavelengths = grid(450.0, 650.0)
    up = BACKEND.compute(state(aod_550nm=0.4), geometry(sza=20.0, vza=zenith), wavelengths)
    down = BACKEND.compute(state(aod_550nm=0.4), geometry(sza=zenith), wavelengths)
    mu = math.cos(math.radians(zenith))
    expected = down.global_horizontal_irradiance_w_m2_nm() / (
        mu * down.solar_irradiance_toa_w_m2_nm
    )
    assert up.transmittance_up + up.transmittance_up_diffuse == pytest.approx(
        expected, rel=1e-4, abs=0
    )


# --------------------------------------------------------------------------- airborne


@pytest.mark.parametrize("altitude", [500.0, 3000.0, 12000.0, None])
def test_tables_reproduce_a_solve_with_a_reflecting_surface(altitude: float | None) -> None:
    """``L = L_path + (T_dir + t_d) rho E_g / (pi (1 - rho s))`` at the sensor's level against
    the same layers solved with a Lambertian surface of albedo 0.4 at the bottom."""
    atmosphere = state(aod_550nm=0.3)
    view = geometry(sza=40.0, vza=25.0, view_azimuth=60.0, altitude=altitude)
    tables = BACKEND.compute(atmosphere, view, grid(450.0, 650.0))
    rho = 0.4
    e_ground = tables.global_horizontal_irradiance_w_m2_nm()
    assembled = tables.path_radiance_w_m2_sr_nm + (
        tables.transmittance_up + tables.transmittance_up_diffuse
    ) * rho * e_ground / (math.pi * (1.0 - rho * tables.spherical_albedo))
    core = solver(atmosphere, view, altitude)
    for index, wavelength in enumerate((450.0, 650.0)):
        boundaries, omega, moments, forward, tau_r, tau_a, _ = core.layers(wavelength)
        out = pydisort(
            boundaries, omega, moments, core.mu0, 1.0, 0.0, 32,
            f_arr=forward, NT_cor=True, interpolate_mu=True, BDRF=[rho],
        )  # fmt: skip
        above = 0.0
        if altitude is not None:
            above = boundaries[-1] - tau_r * core.below_r - tau_a * core.below_a
        direct = float(np.squeeze(out[4](core.mu, above, core.view_phi)))
        assert assembled[index] / tables.solar_irradiance_toa_w_m2_nm[index] == pytest.approx(
            direct, rel=2e-3, abs=0
        )


def test_sensor_altitude_limits_and_order() -> None:
    wavelengths = grid(450.0, 550.0, 865.0)

    def at(altitude: float | None) -> "do.AtmosphereTables":
        return BACKEND.compute(state(), geometry(altitude=altitude), wavelengths)

    ground, space = at(0.0), at(None)
    assert np.all(ground.path_radiance_w_m2_sr_nm == 0.0)
    assert np.all(ground.transmittance_up == 1.0)
    assert np.all(ground.transmittance_up_diffuse == 0.0)
    low = at(0.5)
    assert np.all(low.path_radiance_w_m2_sr_nm < 1e-3 * space.path_radiance_w_m2_sr_nm)
    assert np.all(low.transmittance_up + low.transmittance_up_diffuse > 0.999)
    for altitude in (do.TOP_OF_ATMOSPHERE_M, 4e5):
        above = at(altitude)
        for name in ("path_radiance_w_m2_sr_nm", "transmittance_up", "transmittance_up_diffuse"):
            np.testing.assert_array_equal(getattr(above, name), getattr(space, name))
    three, ten = at(3000.0), at(10000.0)
    for name, sign in (("path_radiance_w_m2_sr_nm", 1), ("transmittance_up", -1)):
        values = [getattr(t, name) for t in (low, three, ten, space)]
        for lower, higher in itertools.pairwise(values):
            assert np.all(sign * (higher - lower) > 0.001 * np.abs(lower))


def test_airborne_path_radiance_matches_the_review_estimate() -> None:
    """The review's two-layer adding-doubling estimate (AOD 0.1, sun 30 degrees, nadir):
    at 3 km and 10 km, at 450, 550 and 865 nm. It used homogeneous layers either side of the
    sensor, hence 1 %. Space tables are 2 to 3 times too high at 3 km and about 30 % at 10 km."""
    wavelengths = grid(450.0, 550.0, 865.0)
    estimates = {
        3000.0: (0.008155, 0.003984, 0.000922),
        10000.0: (0.018482, 0.008672, 0.001747),
    }
    space = BACKEND.compute(state(), geometry(), wavelengths)
    for altitude, expected in estimates.items():
        tables = BACKEND.compute(state(), geometry(altitude=altitude), wavelengths)
        per_e0 = tables.path_radiance_w_m2_sr_nm / tables.solar_irradiance_toa_w_m2_nm
        assert per_e0 == pytest.approx(expected, rel=1e-2, abs=0)
        ratio = space.path_radiance_w_m2_sr_nm / tables.path_radiance_w_m2_sr_nm
        low, high = (2.0, 3.2) if altitude == 3000.0 else (1.2, 1.4)
        assert np.all((ratio > low) & (ratio < high))


@pytest.mark.parametrize(
    ("altitude_m", "pressure_hpa"),
    [(0.0, 1013.25), (11000.0, 226.32), (20000.0, 54.749), (32000.0, 8.6802), (47000.0, 1.1091)],
)
def test_standard_pressure_profile(altitude_m: float, pressure_hpa: float) -> None:
    """US Standard Atmosphere 1976 layer-base pressures (recalled; five digits)."""
    assert do.standard_pressure_hpa(altitude_m) == pytest.approx(pressure_hpa, rel=1e-4, abs=0)


def test_layer_levels_include_the_sensor_and_fractions_run_from_zero_to_one() -> None:
    profile = do.LayeredAtmosphere(2000.0)
    levels = profile.levels_m(1234.0)
    assert 1234.0 in levels
    assert levels == sorted(levels, reverse=True)
    assert (levels[0], levels[-1]) == (do.TOP_OF_ATMOSPHERE_M, 0.0)
    assert len(profile.levels_m(2000.3)) == len(profile.levels_m(None))
    for fraction in (profile.rayleigh_fraction_below, profile.aerosol_fraction_below):
        assert fraction(0.0) == 0.0
        assert fraction(do.TOP_OF_ATMOSPHERE_M) == pytest.approx(1.0, abs=1e-12)
    assert profile.aerosol_fraction_below(2000.0) == pytest.approx(1 - math.exp(-1), rel=1e-6)


def test_airborne_sensor_over_a_site_at_3000_m() -> None:
    """Rayleigh only, surface pressure 701.08 hPa (3000 m), sensor 3000 m above, 450 nm, sun 30
    degrees, nadir. The air between holds (701.08 - 471.81) / 701.08 of the column (tabulated
    US Standard Atmosphere pressures at 3000 and 6000 m); the path radiance is from the
    independent adding-doubling solver with two layers. Taking the share from sea level would
    give a value several percent low."""
    view = geometry(altitude=3000.0)
    atmosphere = state(aod_550nm=0.0, surface_pressure_hpa=701.08)
    tables = BACKEND.compute(atmosphere, view, around(450.0))
    found = tables.path_radiance_w_m2_sr_nm[1] / tables.solar_irradiance_toa_w_m2_nm[1]
    assert found == pytest.approx(0.0051469649511253985, rel=2e-4, abs=0)


def test_site_altitude_follows_the_surface_pressure() -> None:
    assert do.LayeredAtmosphere(2000.0, 1013.25).site_altitude_m == 0.0
    assert do.LayeredAtmosphere(2000.0, 1050.0).site_altitude_m == 0.0
    assert do.LayeredAtmosphere(2000.0, 701.08).site_altitude_m == pytest.approx(3000.0, abs=1.0)


def test_low_sensor_tables_say_what_was_assumed() -> None:
    wavelengths = grid(500.0, 600.0)
    space = BACKEND.compute(state(), geometry(), wavelengths).approximation
    low = BACKEND.compute(state(), geometry(altitude=1000.0), wavelengths).approximation
    for words in ("polarisation ignored", "2 to 4.5 percent", "no gas absorption", "sky radiance"):
        assert words in space
    assert "scale height 2000 m" in low
    assert "scale height" not in space


def test_version_names_the_solver_release() -> None:
    assert f"PythonicDISORT{importlib.metadata.version('PythonicDISORT')}" in BACKEND.version


def test_molecular_phase_function_includes_depolarisation() -> None:
    """``chi_2 = 0.096``: ``P = 0.76 + 0.72 cos^2``, mean 1 over the sphere."""
    assert rayleigh_phase_function([0.0, 90.0]) == pytest.approx([1.48, 0.76], rel=1e-12, abs=0)
    assert solver(state(), geometry()).chi_r[2] == 0.096


def test_default_backend_is_multiple_scattering() -> None:
    backend = default_backend(SUN, aerosol_scale_height_m=1500.0)
    assert isinstance(backend, DiscreteOrdinatesBackend)
    assert backend.aerosol_scale_height_m == 1500.0


def test_aerosol_scale_height_moves_path_radiance_below_an_aircraft() -> None:
    view = geometry(altitude=1000.0)
    wavelengths = grid(550.0, 650.0)
    low = DiscreteOrdinatesBackend(SUN, aerosol_scale_height_m=500.0)
    high = DiscreteOrdinatesBackend(SUN, aerosol_scale_height_m=4000.0)
    a = low.compute(state(aod_550nm=0.5), view, wavelengths)
    b = high.compute(state(aod_550nm=0.5), view, wavelengths)
    assert np.all(a.path_radiance_w_m2_sr_nm > 1.5 * b.path_radiance_w_m2_sr_nm)
    assert low.version != high.version


# ------------------------------------------------------------------------------- sky


@pytest.mark.parametrize(
    ("atmosphere", "sza", "bound"),
    [
        (state(), 30.0, 0.07),
        (state(), 70.0, 0.07),
        (state(aod_550nm=0.6, aerosol_single_scattering_albedo=0.9), 45.0, 0.05),
    ],
    ids=["clear", "clear-low-sun", "hazy"],
)
def test_sky_basis_total_is_exact_and_tilted_planes_are_represented(
    atmosphere: AtmosphereState, sza: float, bound: float
) -> None:
    """Irradiance of planes tilted 30, 60 and 90 degrees from the basis and from the solver's
    own radiance field, as a fraction of the horizontal diffuse irradiance, at 550 nm."""
    view = geometry(sza=sza, solar_azimuth=130.0)
    tables = BACKEND.compute(atmosphere, view, around(550.0))
    core = solver(atmosphere, view)
    node = core.solve(550.0)
    toa = tables.solar_irradiance_toa_w_m2_nm[1]
    e_diff = tables.diffuse_horizontal_irradiance_w_m2_nm()[1]
    assert e_diff / toa == pytest.approx(node.diffuse_irradiance, rel=1e-12, abs=0)

    boundaries, omega, moments, forward, *_ = core.layers(550.0)
    out = pydisort(
        boundaries, omega, moments, core.mu0, 1.0, 0.0, 32,
        f_arr=forward, NT_cor=True, interpolate_mu=True,
    )  # fmt: skip
    x, w = leggauss(40)
    mu, w_mu = 0.5 * (x + 1.0), 0.5 * w
    x, w = leggauss(72)
    from_sun, w_phi = math.pi * (x + 1.0), math.pi * w
    truth = np.asarray(out[4](-mu, boundaries[-1], from_sun)).reshape(mu.size, from_sun.size)
    zenith = np.degrees(np.arccos(mu))[:, None]
    fitted = tables.sky_radiance_w_m2_sr_nm(zenith, 130.0 + np.degrees(from_sun)[None, :])
    fitted = fitted[..., 1] / toa
    assert np.all(fitted >= 0.0)
    solid = np.outer(w_mu, w_phi)
    sine = np.sqrt(1.0 - mu**2)[:, None]
    for slope in np.radians([30.0, 60.0, 90.0]):
        for facing in np.radians([0.0, 90.0, 180.0]):
            cosine = sine * np.sin(slope) * np.cos(from_sun - facing) + mu[:, None] * np.cos(slope)
            difference = np.sum(solid * np.clip(cosine, 0.0, None) * (fitted - truth))
            assert abs(difference) / node.diffuse_irradiance < bound


def test_sky_bases_are_isotropic_first_with_exact_irradiance_factors() -> None:
    view = geometry(sza=55.0, solar_azimuth=200.0)
    bases = BACKEND._sky_bases(state(aerosol_asymmetry=0.6), view)
    assert bases[0] == IsotropicSky()
    assert len(bases) == 6
    for basis in bases[1:]:

        def integrand(azimuth: float, mu: float, shape: SunSkyShape = basis) -> float:
            zenith = math.degrees(math.acos(mu))
            return float(shape.evaluate(zenith, math.degrees(azimuth))) * mu

        expected, _ = dblquad(integrand, 0.0, 1.0, 0.0, 2 * math.pi, epsrel=1e-9, epsabs=0)
        assert basis.horizontal_irradiance_factor == pytest.approx(expected, rel=1e-7, abs=0)
        assert sky_basis_from_spec(basis.name, basis.to_spec()) == basis
        assert np.all(basis.evaluate([0.0, 45.0, 90.0], [[0.0], [200.0], [20.0]]) >= 0.0)


def test_sky_basis_is_known_to_a_process_that_has_not_imported_it() -> None:
    code = (
        "from orss.atmosphere.model import sky_basis_from_spec;"
        "sky_basis_from_spec('sun-sky', dict(radial='flat', angular='dipole',"
        " solar_zenith_deg=1.0, solar_azimuth_deg=2.0))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "changes",
    [
        {"radial": "steep"},
        {"angular": "cube"},
        {"solar_zenith_deg": 90.0},
        {"asymmetry": 1.0},
    ],
)
def test_sky_shape_refuses_invalid_values(changes: dict[str, object]) -> None:
    values: dict[str, object] = {
        "radial": "flat",
        "angular": "dipole",
        "solar_zenith_deg": 30.0,
        "solar_azimuth_deg": 0.0,
    }
    with pytest.raises(InvalidSkyBasisSpecError):
        SunSkyShape(**(values | changes))  # type: ignore[arg-type]


@pytest.mark.parametrize(("zenith", "azimuth"), [(91.0, 0.0), (-1.0, 0.0), (10.0, math.nan)])
def test_sky_shape_refuses_invalid_directions(zenith: float, azimuth: float) -> None:
    with pytest.raises(InvalidGeometryError):
        SunSkyShape("low", "none", 30.0, 0.0).evaluate(zenith, azimuth)


# ------------------------------------------------------- interpolation, cache, interface


def test_interpolation_between_wavelength_nodes() -> None:
    """32 solved wavelengths against every wavelength solved (a 25 nm grid, 85 points)."""
    wavelengths = SpectralGrid.regular(400.0, 2500.0, 25.0)
    view = geometry(sza=45.0, vza=20.0, view_azimuth=110.0, altitude=4000.0)
    coarse = BACKEND.compute(state(), view, wavelengths)
    every = DiscreteOrdinatesBackend(SUN, wavelength_nodes=wavelengths.size).compute(
        state(), view, wavelengths
    )
    for name in (
        "path_radiance_w_m2_sr_nm",
        "transmittance_up_diffuse",
        "spherical_albedo",
    ):
        assert getattr(coarse, name) == pytest.approx(getattr(every, name), rel=1e-4, abs=0), name
    assert coarse.diffuse_horizontal_irradiance_w_m2_nm() == pytest.approx(
        every.diffuse_horizontal_irradiance_w_m2_nm(), rel=1e-4, abs=0
    )
    np.testing.assert_allclose(
        coarse.sky_radiance_w_m2_sr_nm(60.0, 40.0),
        every.sky_radiance_w_m2_sr_nm(60.0, 40.0),
        rtol=1e-2,
    )


def test_streams_converge_for_a_sharply_peaked_aerosol() -> None:
    """g = 0.95 needs delta-M and the Nakajima-Tanaka correction: 32 against 64 streams."""
    atmosphere = state(aod_550nm=0.3, aerosol_asymmetry=0.95)
    view = geometry(sza=40.0, vza=30.0, view_azimuth=180.0)
    coarse = BACKEND.compute(atmosphere, view, around(550.0))
    fine = DiscreteOrdinatesBackend(SUN, streams=64).compute(atmosphere, view, around(550.0))
    assert coarse.path_radiance_w_m2_sr_nm == pytest.approx(
        fine.path_radiance_w_m2_sr_nm, rel=1e-2, abs=0
    )


def test_tables_state_their_method_and_survive_cache_and_pickle(tmp_path: "object") -> None:
    cache = TableCache(tmp_path)  # type: ignore[arg-type]
    view = geometry(vza=10.0)
    wavelengths = grid(500.0, 600.0)
    tables = cache.get_or_compute(BACKEND, state(), view, wavelengths)
    assert cache.get(BACKEND, state(), view, wavelengths) == tables
    assert pickle.loads(pickle.dumps(tables)) == tables  # noqa: S301
    assert "no gas absorption" in tables.approximation
    assert tables.backend_name == "discrete-ordinates"
    assert not tables.two_way_resolved


@pytest.mark.parametrize(
    "settings",
    [
        {"aerosol_scale_height_m": 50.0},
        {"streams": 6},
        {"streams": 17},
        {"streams": 66},
        {"wavelength_nodes": 3},
        {"wavelength_nodes": 8.0},
    ],
)
def test_backend_refuses_invalid_settings(settings: dict[str, float]) -> None:
    with pytest.raises(InvalidAnalyticArgumentError):
        DiscreteOrdinatesBackend(SUN, **settings)  # type: ignore[arg-type]


def test_every_setting_changes_the_version() -> None:
    versions = {
        DiscreteOrdinatesBackend(SUN, **settings).version  # type: ignore[arg-type]
        for settings in ({}, {"streams": 16}, {"wavelength_nodes": 16})
    }
    assert len(versions) == 3


@pytest.mark.parametrize(
    ("atmosphere", "view", "wavelength", "error"),
    [
        (state(), geometry(sza=71.0), 550.0, OutsideAnalyticValidityError),
        (state(), geometry(vza=71.0), 550.0, OutsideAnalyticValidityError),
        (state(aerosol_asymmetry=-0.96), geometry(), 550.0, OutsideAnalyticValidityError),
        (state(), geometry(), 3000.0, OutsideAnalyticValidityError),
        (None, geometry(), 550.0, InvalidAtmosphereStateError),
        (state(), None, 550.0, InvalidGeometryError),
    ],
)
def test_backend_refuses_what_it_cannot_compute(
    atmosphere: AtmosphereState, view: SunViewGeometry, wavelength: float, error: type[Exception]
) -> None:
    with pytest.raises(error):
        BACKEND.compute(atmosphere, view, around(wavelength))


def test_pressure_refuses_a_negative_altitude() -> None:
    with pytest.raises(InvalidAnalyticArgumentError):
        do.standard_pressure_hpa(-1.0)


def test_extreme_but_valid_inputs_give_valid_tables() -> None:
    """Warnings are errors in this test run, so none may escape."""
    for atmosphere, view in (
        (state(aod_550nm=5.0, angstrom_exponent=3.0), geometry(70.0, 70.0, altitude=3000.0)),
        (state(aerosol_single_scattering_albedo=0.0, aod_550nm=5.0), geometry(0.0, 0.0)),
        (state(aod_550nm=0.0, surface_pressure_hpa=300.0), geometry(altitude=1e-6)),
        (state(aerosol_asymmetry=-0.95), geometry(70.0, 70.0)),
    ):
        BACKEND.compute(atmosphere, view, grid(400.0, 410.0))


@pytest.mark.slow
def test_full_range_takes_less_than_ten_seconds() -> None:
    import time

    start = time.perf_counter()
    BACKEND.compute(state(), geometry(), SpectralGrid.regular(400.0, 2500.0, 1.0))
    assert time.perf_counter() - start < 10.0
