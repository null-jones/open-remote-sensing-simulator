"""WP-1.4n: aerosol optics measured at several wavelengths, against independent evaluations."""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from PythonicDISORT.pydisort import pydisort
from tests.services.test_profiles import water_table

from orss.atmosphere.aerosol import angstrom_fit, measured_optical_depth, spectral_value
from orss.atmosphere.analytic import RAYLEIGH_SECOND_MOMENT, rayleigh_optical_depth
from orss.atmosphere.cache import TableCache
from orss.atmosphere.discrete_ordinates import DiscreteOrdinatesBackend, _Solver
from orss.atmosphere.model import AtmosphereState, SunViewGeometry
from orss.atmosphere.solar_irradiance import solar_irradiance_from_arrays
from orss.atmosphere.views import ViewNode
from orss.core import SpectralGrid
from orss.errors import InvalidAtmosphereStateError, OutsideAnalyticValidityError

FLAT = solar_irradiance_from_arrays([300.0, 2600.0], [1.5, 1.5], label="flat (test)")
# Invented, curved as real spectra are.
MEASURED = ((440.0, 0.30), (675.0, 0.17), (870.0, 0.13), (1020.0, 0.115))
# Sentinel-2 band centres, nm.
BANDS_NM = (442.7, 492.7, 559.9, 664.6, 704.1, 740.5, 782.8, 832.8, 864.7, 945.1, 1373.5,
            1613.7, 2202.4)  # fmt: skip


def expected_optical_depth(wavelength_nm: float) -> float:
    """The stated rule, written out: straight lines in the logarithms between measurements,
    and beyond them the least-squares exponent of them all from the nearest end."""
    x = [math.log(w) for w, _ in MEASURED]
    y = [math.log(t) for _, t in MEASURED]
    slope = float(np.polyfit(x, y, 1)[0])
    at = math.log(wavelength_nm)
    if at <= x[0]:
        return math.exp(y[0] + slope * (at - x[0]))
    if at >= x[-1]:
        return math.exp(y[-1] + slope * (at - x[-1]))
    i = next(i for i in range(len(x) - 1) if at <= x[i + 1])
    return math.exp(y[i] + (y[i + 1] - y[i]) * (at - x[i]) / (x[i + 1] - x[i]))


def state(**changes: object) -> AtmosphereState:
    values: dict[str, object] = {
        "surface_pressure_hpa": 1013.25,
        "aod_550nm": float(measured_optical_depth(550.0, MEASURED)),
        "angstrom_exponent": angstrom_fit(MEASURED),
        "aerosol_single_scattering_albedo": 0.9,
        "aerosol_asymmetry": 0.68,
        "aod_measured": MEASURED,
    }
    return AtmosphereState(**{**values, **changes})  # type: ignore[arg-type]


def view(sun_deg: float = 40.0, view_deg: float = 0.0) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sun_deg,
        solar_azimuth_deg=150.0,
        view_zenith_deg=view_deg,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
    )


def test_wp14n_optical_depth_in_each_band_follows_the_stated_interpolation() -> None:
    wavelength = np.array([340.0, *BANDS_NM])
    expected = [expected_optical_depth(w) for w in wavelength]
    assert measured_optical_depth(wavelength, MEASURED) == pytest.approx(expected, rel=1e-12, abs=0)
    for w, depth in MEASURED:
        assert measured_optical_depth(w, MEASURED) == pytest.approx(depth, rel=1e-12, abs=0)
    # and it is this depth that the tables' beam is attenuated by
    tables = DiscreteOrdinatesBackend(FLAT).compute(
        state(), view(view_deg=20.0), SpectralGrid(np.array(BANDS_NM))
    )
    mu = math.cos(math.radians(20.0))
    total = rayleigh_optical_depth(np.array(BANDS_NM), 1013.25) + expected[1:]
    assert tables.transmittance_up == pytest.approx(np.exp(-total / mu), rel=1e-12, abs=0)


def _phases(cos_angle: np.ndarray | float, g: float) -> tuple[np.ndarray, np.ndarray]:
    legendre_2 = 0.5 * (3.0 * np.square(cos_angle) - 1.0)
    rayleigh = 1.0 + 5.0 * RAYLEIGH_SECOND_MOMENT * legendre_2
    aerosol = (1.0 - g * g) / (1.0 + g * g - 2.0 * g * np.asarray(cos_angle)) ** 1.5
    return rayleigh, aerosol


def _same_hemisphere(mu: float, g: float) -> tuple[float, float]:
    """The fraction of light from a beam of zenith cosine ``mu`` scattered into the hemisphere
    it is travelling to, for molecules and aerosol, by quadrature over directions."""
    nodes, weights = leggauss(200)
    out_mu = 0.5 * (nodes + 1.0)
    phi = math.pi * (nodes + 1.0)
    cos_angle = mu * out_mu[:, None] + math.sqrt(1 - mu * mu) * np.sqrt(
        1 - out_mu[:, None] ** 2
    ) * np.cos(phi)
    result = []
    for phase in _phases(cos_angle, g):
        result.append(float(0.5 * weights @ phase @ (math.pi * weights)) / (4.0 * math.pi))
    return result[0], result[1]


def test_wp14n_thin_air_gives_single_scattering_and_its_transmittance() -> None:
    omega, g = 0.8, 0.68
    thin = ((440.0, 0.04), (870.0, 0.012), (1020.0, 0.009))
    air = state(
        surface_pressure_hpa=300.0,
        aod_550nm=float(measured_optical_depth(550.0, thin)),
        angstrom_exponent=angstrom_fit(thin),
        aerosol_single_scattering_albedo=omega,
        aerosol_asymmetry=g,
        aod_measured=thin,
    )
    wavelength = np.array([2200.0, 2201.0])
    tables = DiscreteOrdinatesBackend(FLAT).compute(air, view(), SpectralGrid(wavelength))
    mu_sun, mu_view = math.cos(math.radians(40.0)), 1.0
    tau_r = float(rayleigh_optical_depth(2200.0, 300.0))
    tau_a = float(measured_optical_depth(2200.0, thin))
    assert tau_r + tau_a < 0.005  # thin: what is left out is of this order, relative
    rayleigh, aerosol = _phases(-mu_sun * mu_view, g)  # looking straight down
    total = tau_r + tau_a
    # single scattering of a homogeneous layer (Chandrasekhar 1960)
    path = (
        1.5 / (4.0 * math.pi) * (tau_r * rayleigh + omega * tau_a * aerosol) / total
        * mu_sun / (mu_sun + mu_view)
        * -math.expm1(-total * (1 / mu_sun + 1 / mu_view))
    )  # fmt: skip
    # 2 %: light scattered twice is the order of the optical depth over the cosines
    assert tables.path_radiance_w_m2_sr_nm[0] == pytest.approx(float(path), rel=0.02, abs=0)
    molecules, particles = _same_hemisphere(mu_view, g)
    assert molecules == pytest.approx(0.5, rel=1e-6, abs=0)
    diffuse = (tau_r * molecules + omega * tau_a * particles) / mu_view
    assert tables.transmittance_up_diffuse[0] == pytest.approx(diffuse, rel=0.02, abs=0)
    assert tables.transmittance_up[0] == pytest.approx(math.exp(-total / mu_view), rel=1e-12, abs=0)


@pytest.mark.parametrize("wavelength_nm", [442.7, 1613.7])
def test_wp14n_albedo_one_conserves_energy(wavelength_nm: float) -> None:
    """Fluxes of the solver, given the optics of a measured aerosol that absorbs nothing: what
    comes in goes out at the top or arrives at the (black) ground, lit from either side."""
    air = state(aerosol_single_scattering_albedo=1.0, aod_measured=MEASURED)
    backend = DiscreteOrdinatesBackend(FLAT)
    geometry = view()
    profile, altitude = backend._case(air, geometry)
    solver = _Solver(backend, air, geometry, profile, altitude)
    boundaries, omega, moments, forward, *_ = solver.layers(wavelength_nm)
    bottom = float(boundaries[-1])
    for beam, from_below, incoming in ((1.0, 0.0, solver.mu0), (0.0, 1.0, math.pi)):
        solved = pydisort(
            boundaries, omega, moments, solver.mu0, beam, 0.0, backend.streams,
            b_pos=from_below, f_arr=forward, NFourier=1,
        )  # fmt: skip
        out_at_top = float(np.ravel(solved[1](0.0))[0])
        down = solved[2](bottom)
        at_ground = float(np.ravel(down[0])[0]) + float(np.ravel(down[1])[0])
        # 2e-4: the solver refuses an albedo of 1 and is given 1 - 1e-6, times the path light
        # takes, and 32 streams of a Henyey-Greenstein phase function
        assert out_at_top + at_ground == pytest.approx(incoming, rel=2e-4, abs=0)


@pytest.mark.parametrize(
    "changes",
    [
        {"aod_measured": ((500.0, 0.1),)},
        {"aod_measured": ((870.0, 0.1), (500.0, 0.2))},
        {"aod_measured": ((500.0, 0.1), (870.0, 0.0))},
        {"aod_550nm": 0.5},
        {"angstrom_exponent": 0.5},
    ],
)
def test_wp14n_a_state_that_contradicts_its_measurements_is_refused(
    changes: dict[str, object],
) -> None:
    with pytest.raises(InvalidAtmosphereStateError):
        state(**changes)


def test_wp14n_measurements_are_part_of_the_state_s_identity() -> None:
    other = (*MEASURED[:-1], (1020.0, 0.116))
    changed = state(
        aod_measured=other,
        aod_550nm=float(measured_optical_depth(550.0, other)),
        angstrom_exponent=angstrom_fit(other),
    )
    assert changed.canonical_bytes() != state().canonical_bytes()
    plain = state(aod_measured=None)
    assert len(plain.canonical_bytes()) == 5 * 8  # as before there were measurements


def test_wp14n_measured_tables_come_back_from_the_cache(tmp_path: Path) -> None:
    cache = TableCache(tmp_path)
    backend = DiscreteOrdinatesBackend(FLAT)
    grid = SpectralGrid(np.array([500.0, 900.0]))
    made = cache.get_or_compute(backend, state(), view(), grid)
    again = cache.get(backend, state(), view(), grid)
    assert again == made
    assert again is not None
    assert again.state.aod_measured == MEASURED
    assert cache.get(backend, state(aod_measured=None), view(), grid) is None


ALBEDO = ((440.0, 0.85), (870.0, 0.97))
ASYMMETRY = ((440.0, 0.75), (870.0, 0.65))
VIEW_FIELDS = (
    "path_radiance_w_m2_sr_nm",
    "direct_irradiance_normal_w_m2_nm",
    "transmittance_up",
    "transmittance_up_diffuse",
    "spherical_albedo",
)


def spectral(albedo: tuple[tuple[float, float], ...], g: tuple[tuple[float, float], ...]):
    return state(
        aerosol_single_scattering_albedo=float(spectral_value(550.0, albedo)),
        aerosol_asymmetry=float(spectral_value(550.0, g)),
        ssa_spectrum=albedo,
        asymmetry_spectrum=g,
    )


def test_wp14n_a_spectrum_is_linear_between_its_points_and_held_outside() -> None:
    at = spectral_value([300.0, 440.0, 655.0, 870.0, 2200.0], ALBEDO)
    assert at == pytest.approx([0.85, 0.85, 0.91, 0.97, 0.97], rel=1e-12, abs=0)


@pytest.mark.parametrize(("wavelength_nm", "albedo", "g"), [(440.0, 0.85, 0.75),
                                                            (655.0, 0.91, 0.70),
                                                            (2200.0, 0.97, 0.65)])  # fmt: skip
def test_wp14n_each_wavelength_is_solved_with_its_own_albedo_and_asymmetry(
    wavelength_nm: float, albedo: float, g: float
) -> None:
    grid = SpectralGrid(np.array([wavelength_nm, wavelength_nm + 1.0]))
    i = 0
    backend = DiscreteOrdinatesBackend(FLAT)
    geometry = view(view_deg=20.0)
    varying = backend.compute(spectral(ALBEDO, ASYMMETRY), geometry, grid)
    single = backend.compute(
        state(aerosol_single_scattering_albedo=albedo, aerosol_asymmetry=g), geometry, grid
    )
    for field in VIEW_FIELDS:
        # the solves at one wavelength share nothing with the others
        assert getattr(varying, field)[i] == pytest.approx(
            getattr(single, field)[i], rel=1e-12, abs=0
        )
    # and it matters: the single number of another wavelength gives something else
    other = backend.compute(
        state(aerosol_single_scattering_albedo=albedo - 0.1, aerosol_asymmetry=g), geometry, grid
    )
    assert abs(other.path_radiance_w_m2_sr_nm[i] / single.path_radiance_w_m2_sr_nm[i] - 1) > 0.005


def test_wp14n_a_list_of_equal_values_is_the_single_number() -> None:
    grid = SpectralGrid(np.array(BANDS_NM))
    backend = DiscreteOrdinatesBackend(FLAT)
    flat = backend.compute(
        spectral(((440.0, 0.9), (1020.0, 0.9)), ((440.0, 0.68), (1020.0, 0.68))), view(), grid
    )
    single = backend.compute(state(), view(), grid)
    for field in (*VIEW_FIELDS, "sky_radiance_coeff_w_m2_sr_nm"):
        assert getattr(flat, field) == pytest.approx(getattr(single, field), rel=1e-12, abs=0)


@pytest.mark.parametrize("wavelength_nm", [440.0, 870.0])
def test_wp14n_thin_air_follows_single_scattering_at_each_wavelength(wavelength_nm: float) -> None:
    thin = ((440.0, 0.008), (870.0, 0.004))
    albedo, g = dict(ALBEDO), dict(ASYMMETRY)
    air = state(
        surface_pressure_hpa=300.0,
        aod_550nm=float(measured_optical_depth(550.0, thin)),
        angstrom_exponent=angstrom_fit(thin),
        aerosol_single_scattering_albedo=float(spectral_value(550.0, ALBEDO)),
        aerosol_asymmetry=float(spectral_value(550.0, ASYMMETRY)),
        aod_measured=thin,
        ssa_spectrum=ALBEDO,
        asymmetry_spectrum=ASYMMETRY,
    )
    grid = SpectralGrid(np.array([wavelength_nm, wavelength_nm + 1.0]))
    tables = DiscreteOrdinatesBackend(FLAT).compute(air, view(), grid)
    i = 0
    mu_sun = math.cos(math.radians(40.0))
    tau_r = float(rayleigh_optical_depth(wavelength_nm, 300.0))
    tau_a = float(measured_optical_depth(wavelength_nm, thin))
    total = tau_r + tau_a
    rayleigh, aerosol = _phases(-mu_sun, g[wavelength_nm])
    scattered = tau_r * rayleigh + albedo[wavelength_nm] * tau_a * aerosol
    path = (
        1.5 / (4.0 * math.pi) * scattered / total * mu_sun / (mu_sun + 1.0)
        * -math.expm1(-total * (1 / mu_sun + 1.0))
    )  # fmt: skip
    # light scattered twice is of the order of the optical depth over the cosines: 0.08 of the
    # whole at 440 nm (molecules alone are 0.07 thick there at 300 hPa), 0.02 at 870 nm
    tolerance = max(2 * total, 0.03)
    assert tables.path_radiance_w_m2_sr_nm[i] == pytest.approx(float(path), rel=tolerance, abs=0)
    molecules, particles = _same_hemisphere(1.0, g[wavelength_nm])
    diffuse = tau_r * molecules + albedo[wavelength_nm] * tau_a * particles
    assert tables.transmittance_up_diffuse[i] == pytest.approx(diffuse, rel=tolerance, abs=0)


@pytest.mark.parametrize(
    "points",
    [((440.0, 0.9),), ((870.0, 0.9), (440.0, 0.9)), ((440.0, 0.9), (870.0, 1.1))],
)
def test_wp14n_a_bad_spectrum_is_refused_by_the_state(
    points: tuple[tuple[float, float], ...],
) -> None:
    with pytest.raises(InvalidAtmosphereStateError, match="ssa_spectrum"):
        state(ssa_spectrum=points, aerosol_single_scattering_albedo=0.9)


def test_wp14n_spectra_are_part_of_the_cache_key(tmp_path: Path) -> None:
    cache = TableCache(tmp_path)
    backend = DiscreteOrdinatesBackend(FLAT)
    grid = SpectralGrid(np.array([500.0, 900.0]))
    air = spectral(ALBEDO, ASYMMETRY)
    made = cache.get_or_compute(backend, air, view(), grid)
    assert cache.get(backend, air, view(), grid) == made
    other = spectral(((440.0, 0.86), (870.0, 0.97)), ASYMMETRY)
    assert cache.get(backend, other, view(), grid) is None
    swapped = state(
        aerosol_single_scattering_albedo=air.aerosol_single_scattering_albedo,
        aerosol_asymmetry=air.aerosol_asymmetry,
        asymmetry_spectrum=ASYMMETRY,
    )
    assert swapped.canonical_bytes() != air.canonical_bytes()
    assert cache.get(backend, swapped, view(), grid) is None


def test_wp14n_measured_depth_reaches_the_solves_of_a_gas_table() -> None:
    # a spectrum far from any power law: 550 nm's law would give about half again at 880 nm
    measured = ((440.0, 0.30), (675.0, 0.30), (870.0, 0.10), (1020.0, 0.08))
    air = state(
        aod_550nm=float(measured_optical_depth(550.0, measured)),
        angstrom_exponent=angstrom_fit(measured),
        aod_measured=measured,
    )
    backend = DiscreteOrdinatesBackend(FLAT, gas_table=water_table())
    # both bins are outside the table's water band (930-950 nm)
    grid = SpectralGrid([880.0, 881.0])
    tables = backend.compute(air, view(view_deg=20.0), grid)
    slope = float(
        np.polyfit(np.log([w for w, _ in measured]), np.log([t for _, t in measured]), 1)[0]
    )
    wrong = measured[1][1] * (880.0 / 550.0) ** slope
    expected = []
    for w in (880.0, 881.0):
        tau = float(np.exp(np.interp(np.log(w), np.log([870.0, 1020.0]), np.log([0.10, 0.08]))))
        assert abs(tau - wrong) > 0.02  # the law from 550 nm would fail below
        total = float(rayleigh_optical_depth(w, 1013.25)) + tau
        expected.append(math.exp(-total / math.cos(math.radians(20.0))))
    # 0.2 %: each bin's cell is solved at one wavelength, up to 1 nm from the bin's centre
    assert tables.transmittance_up == pytest.approx(expected, rel=2e-3, abs=0)


def test_wp14n_the_asymmetry_limits_hold_at_every_listed_wavelength() -> None:
    def air(at_440: float) -> AtmosphereState:
        spectrum = ((440.0, at_440), (550.0, 0.70), (870.0, 0.65))
        return state(aerosol_asymmetry=0.70, asymmetry_spectrum=spectrum)

    backend = DiscreteOrdinatesBackend(FLAT)
    grid = SpectralGrid([865.0, 866.0])  # far from the wavelength that exceeds the limit
    with pytest.raises(OutsideAnalyticValidityError, match=r"0\.97"):
        backend.compute(air(0.97), view(), grid)
    with pytest.raises(OutsideAnalyticValidityError, match=r"0\.9\b"):
        backend.compute_views(air(0.90), view(), grid, [ViewNode(0, 0)])
    backend.compute(air(0.90), view(), grid)  # under the 0.95 of one view
