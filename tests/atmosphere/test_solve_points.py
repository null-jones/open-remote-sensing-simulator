"""WP-1.4j part 3: many monochromatic points of an absorbing gas (``solve_points``).

The oracle is the same solver with every stream at every point, which the other tests of the
backend compare with independent evidence. ``solve_points`` uses 8 streams corrected by ratios
taken at a few anchors, so what is tested is that correction.
"""

import numpy as np
import pytest

from orss.atmosphere import (
    AtmosphereState,
    DiscreteOrdinatesBackend,
    PointSolution,
    SunViewGeometry,
    _sky_fit,
    synthetic_solar_irradiance,
)
from orss.atmosphere import discrete_ordinates as do
from orss.atmosphere.gas import layer_columns, points_in_intervals, standard_profile
from orss.atmosphere.sky import TabulatedSky
from orss.core import SpectralGrid
from orss.errors import (
    InvalidAnalyticArgumentError,
    InvalidGasArgumentError,
    OutsideAnalyticValidityError,
)

BACKEND = DiscreteOrdinatesBackend(synthetic_solar_irradiance())
STATE = AtmosphereState(
    surface_pressure_hpa=1013.25,
    aod_550nm=0.3,
    angstrom_exponent=1.3,
    aerosol_single_scattering_albedo=0.92,
    aerosol_asymmetry=0.7,
)


def geometry(altitude: float | None = None) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=45.0,
        solar_azimuth_deg=130.0,
        view_zenith_deg=10.0,
        view_azimuth_deg=20.0,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=altitude,
    )


def gas_like_points(view: SunViewGeometry, seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Points whose vertical distributions are those of water vapour and of carbon dioxide in
    the standard profile, mixed at random, with column depths from 1e-3 to 30."""
    levels = BACKEND.layer_boundaries_m(STATE, view)
    profile = standard_profile().with_levels(levels[::-1])
    columns = layer_columns(profile)
    middle = 0.5 * (profile.altitude_m[:-1] + profile.altitude_m[1:])
    owner = np.searchsorted(levels[::-1], middle) - 1
    shapes = []
    for gas in ("H2O", "CO2"):
        layers = np.zeros(levels.size - 1)
        inside = (owner >= 0) & (owner < layers.size)
        np.add.at(layers, owner[inside], columns.gas_per_cm2[gas][inside])
        shapes.append(layers[::-1] / layers.sum())
    rng = np.random.default_rng(seed)
    mix = rng.uniform(size=(count, 1))
    depth = 10.0 ** rng.uniform(-3.0, 1.5, size=(count, 1))
    absorption = depth * (mix * shapes[0] + (1.0 - mix) * shapes[1])
    absorption[::17] = 0.0
    return rng.uniform(400.0, 2500.0, size=count), absorption


@pytest.fixture(scope="module")
def solved() -> tuple[np.ndarray, np.ndarray, PointSolution]:
    wavelength, absorption = gas_like_points(geometry(), seed=11, count=80)
    return wavelength, absorption, BACKEND.solve_points(STATE, geometry(), wavelength, absorption)


def test_points_match_every_stream_at_every_point(
    solved: tuple[np.ndarray, np.ndarray, PointSolution],
) -> None:
    """On water-like and CO2-like distributions: 1 % (0.3 % on the real table) of each
    quantity where it is not negligible, or a small absolute error where it is."""
    wavelength, absorption, result = solved
    fine = do._Solver(BACKEND, STATE, geometry(), do.LayeredAtmosphere(2000.0), None)
    nodes = [
        fine.solve(float(w), a, sky=False) for w, a in zip(wavelength, absorption, strict=True)
    ]
    for found, name, floor in (
        (result.path_radiance, "path", 2e-5),
        (result.diffuse_irradiance, "diffuse_irradiance", 2e-4),
        (result.transmittance_up_diffuse, "upward_diffuse", 2e-4),
        (result.spherical_albedo, "spherical_albedo", 1e-3),
    ):
        expected = np.array([getattr(n, name) for n in nodes])
        error = np.abs(found - expected)
        assert np.all(error <= np.maximum(0.01 * expected, floor)), name


def test_direct_transmittances_and_sky_total_are_exact(
    solved: tuple[np.ndarray, np.ndarray, PointSolution],
) -> None:
    wavelength, absorption, result = solved
    np.testing.assert_array_equal(result.wavelength_nm, wavelength)
    tables = BACKEND.compute(STATE, geometry(), SpectralGrid(np.array([600.0, 700.0])))
    clear = BACKEND.solve_points(
        STATE, geometry(), [600.0, 700.0], np.zeros((2, absorption.shape[1]))
    )
    gas = absorption.sum(axis=1)
    free = BACKEND.solve_points(STATE, geometry(), wavelength, np.zeros_like(absorption))
    np.testing.assert_allclose(
        result.transmittance_down,
        free.transmittance_down * np.exp(-gas / np.cos(np.radians(45.0))),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result.transmittance_up,
        free.transmittance_up * np.exp(-gas / np.cos(np.radians(10.0))),
        rtol=1e-12,
    )
    toa = tables.solar_irradiance_toa_w_m2_nm
    np.testing.assert_allclose(
        clear.path_radiance * toa, tables.path_radiance_w_m2_sr_nm, rtol=1e-3
    )
    np.testing.assert_allclose(clear.transmittance_up, tables.transmittance_up, rtol=1e-12)
    total = sum(
        basis.horizontal_irradiance_factor * coeff
        for basis, coeff in zip(result.sky_bases, result.sky_coeff, strict=True)
    )
    np.testing.assert_allclose(total, result.diffuse_irradiance, rtol=1e-12)
    assert np.all(result.sky_coeff >= 0.0)


def test_sky_of_a_point_matches_the_solver(
    solved: tuple[np.ndarray, np.ndarray, PointSolution],
) -> None:
    """Irradiance of a vertical wall facing away from the sun, as a share of the diffuse
    horizontal irradiance, against the point's own sky: within 5 % for depths below 3."""
    wavelength, absorption, result = solved
    fine = do._Solver(BACKEND, STATE, geometry(), do.LayeredAtmosphere(2000.0), None)
    zenith = np.linspace(0.5, 89.5, 90)
    azimuth = 130.0 + np.arange(0.0, 360.0, 5.0)
    weight = (
        np.clip(-np.sin(np.radians(zenith))[:, None] * np.cos(np.radians(azimuth - 130.0)), 0, None)
        * np.sin(np.radians(zenith))[:, None]
        * np.radians(1.0)
        * np.radians(5.0)
    )
    fitted = sum(
        coeff[None, None, :] * basis.evaluate(zenith[:, None], azimuth[None, :])[..., None]
        for basis, coeff in zip(result.sky_bases, result.sky_coeff, strict=True)
    )
    checked = 0
    for i in range(0, 80, 9):
        if absorption[i].sum() > 3.0:
            continue
        node = fine.solve(float(wavelength[i]), absorption[i])
        truth = TabulatedSky(130.0, _sky_fit.mirrored(node.sky_bins).tolist()).evaluate(
            zenith[:, None], azimuth[None, :]
        )
        difference = np.sum(weight * (fitted[..., i] - truth))
        assert abs(difference) < 0.05 * node.diffuse_irradiance
        checked += 1
    assert checked >= 4


def test_workers_give_the_same_result() -> None:
    wavelength, absorption = gas_like_points(geometry(3000.0), seed=3, count=150)
    one = BACKEND.solve_points(STATE, geometry(3000.0), wavelength, absorption)
    two = BACKEND.solve_points(STATE, geometry(3000.0), wavelength, absorption, workers=2)
    for name in ("path_radiance", "diffuse_irradiance", "spherical_albedo", "sky_coeff"):
        np.testing.assert_allclose(getattr(two, name), getattr(one, name), rtol=1e-9)


def test_layer_boundaries_include_the_sensor() -> None:
    levels = BACKEND.layer_boundaries_m(STATE, geometry(3000.0))
    assert levels[0] == 100_000.0
    assert levels[-1] == 0.0
    assert 3000.0 in levels
    assert np.all(np.diff(levels) < 0.0)


def test_one_point_and_points_without_gas() -> None:
    layers = BACKEND.layer_boundaries_m(STATE, geometry()).size - 1
    result = BACKEND.solve_points(STATE, geometry(), [940.0], np.zeros((1, layers)))
    assert result.path_radiance.shape == (1,)
    dark = BACKEND.solve_points(STATE, geometry(), [940.0], np.full((1, layers), 100.0))
    assert dark.path_radiance[0] < 1e-6
    assert dark.diffuse_irradiance[0] < 1e-6


@pytest.mark.parametrize(
    ("wavelength", "absorption", "workers", "error"),
    [
        ([], np.zeros((0, 11)), 1, InvalidAnalyticArgumentError),
        ([[500.0]], np.zeros((1, 11)), 1, InvalidAnalyticArgumentError),
        ([np.nan], np.zeros((1, 11)), 1, InvalidAnalyticArgumentError),
        ([500.0], np.zeros((1, 3)), 1, InvalidAnalyticArgumentError),
        ([500.0], np.full((1, 11), -1.0), 1, InvalidAnalyticArgumentError),
        ([500.0], "x", 1, InvalidAnalyticArgumentError),
        ([500.0], np.zeros((1, 11)), 0, InvalidAnalyticArgumentError),
        ([500.0], np.zeros((1, 11)), 9, InvalidAnalyticArgumentError),
        ([3000.0], np.zeros((1, 11)), 1, OutsideAnalyticValidityError),
    ],
)
def test_solve_points_refuses_bad_input(
    wavelength: object, absorption: object, workers: int, error: type[Exception]
) -> None:
    layers = BACKEND.layer_boundaries_m(STATE, geometry()).size - 1
    if isinstance(absorption, np.ndarray) and absorption.shape[1:] == (11,):
        absorption = np.resize(absorption, (len(np.atleast_1d(wavelength)), layers))
    with pytest.raises(error):
        BACKEND.solve_points(STATE, geometry(), wavelength, absorption, workers=workers)


class _Table:
    cell_edges_nm = np.array([500.0, 501.0, 502.0, 503.0])
    n_cells = 3
    point_cell = np.array([0, 0, 1, 2, 2])


def test_points_in_intervals_keeps_overlapping_cells_only() -> None:
    mask = points_in_intervals(_Table(), [(500.2, 500.4), (502.0, 502.5)])  # type: ignore[arg-type]
    assert mask.tolist() == [True, True, False, True, True]
    # Touching a cell's edge is not overlapping it.
    mask = points_in_intervals(_Table(), [(501.0, 502.0)])  # type: ignore[arg-type]
    assert mask.tolist() == [False, False, True, False, False]


@pytest.mark.parametrize("bad", [[500.0, 501.0], [(501.0, 500.0)], [(np.nan, 501.0)]])
def test_points_in_intervals_refuses_bad_intervals(bad: object) -> None:
    with pytest.raises(InvalidGasArgumentError):
        points_in_intervals(_Table(), bad)  # type: ignore[arg-type]


def test_path_radiance_with_gas_obeys_reciprocity() -> None:
    """Exchanging sun and sensor leaves ``path_radiance / cos(sun zenith)`` unchanged (the
    azimuth difference is the same either way), whatever the vertical profile of absorption.
    Independent of the solver; the tolerance covers the 8-stream correction."""
    zeniths = (45.0, 20.0)
    views = [
        SunViewGeometry(
            solar_zenith_deg=sun,
            solar_azimuth_deg=130.0,
            view_zenith_deg=view,
            view_azimuth_deg=20.0,
            earth_sun_distance_au=1.0,
        )
        for sun, view in (zeniths, zeniths[::-1])
    ]
    wavelength, absorption = gas_like_points(views[0], seed=23, count=40)
    one, other = (
        BACKEND.solve_points(STATE, v, wavelength, absorption).path_radiance
        / np.cos(np.radians(v.solar_zenith_deg))
        for v in views
    )
    bright = one > 1e-4 * one.max()
    assert other[bright] == pytest.approx(one[bright], rel=1e-2, abs=0)


def absorber(view: SunViewGeometry, scale_height_m: float, depth: float) -> np.ndarray:
    levels = BACKEND.layer_boundaries_m(STATE, view)
    share = np.diff(np.exp(-levels / scale_height_m))
    return depth * share / share.sum()


def test_a_result_does_not_depend_on_the_other_points_asked_for() -> None:
    """Review of WP-1.4k, finding 2: anchors once took the vertical profile of the nearest
    requested point, so a band changed with the other bands of the run."""
    one = absorber(geometry(), 8000.0, 0.7)
    alone = BACKEND.solve_points(STATE, geometry(), [761.0], one[np.newaxis])
    crowd_wl = [400.0, 686.0, 755.0, 761.0, 763.0, 935.0, 2000.0]
    crowd = np.stack([absorber(geometry(), 2000.0, d) for d in (0.0, 0.1, 0.7, 0.7, 2.0, 1.0, 9.0)])
    crowd[3] = one
    among = BACKEND.solve_points(STATE, geometry(), crowd_wl, crowd)
    for name in ("path_radiance", "diffuse_irradiance", "spherical_albedo"):
        assert getattr(among, name)[3] == pytest.approx(getattr(alone, name)[0], rel=1e-9, abs=0)

    def sky(result: PointSolution, i: int) -> np.ndarray:
        return sum(
            c[i] * basis.evaluate(np.array([20.0, 60.0, 85.0]), np.array([0.0, 90.0, 200.0]))
            for c, basis in zip(result.sky_coeff, result.sky_bases, strict=True)
        )

    assert sky(among, 3) == pytest.approx(sky(alone, 0), rel=1e-6, abs=0)


@pytest.mark.parametrize("scale_height_m", [1400.0, 4200.0, 8000.0])
def test_walls_match_every_stream_at_every_point(scale_height_m: float) -> None:
    """Diffuse irradiance on vertical walls, which the sky's shape decides, for a low-lying and
    for well-mixed absorbers at depths and wavelengths between the anchors: against the full
    solve of the same point."""
    wavelength = np.array([688.0, 761.0, 764.0, 935.0])
    depths = (0.5, 1.5, 4.0, 1.5)
    points = np.stack([absorber(geometry(), scale_height_m, d) for d in depths])
    result = BACKEND.solve_points(STATE, geometry(), wavelength, points)
    fine = do._Solver(BACKEND, STATE, geometry(), do.LayeredAtmosphere(2000.0), None)
    receivers = _sky_fit._receivers()[[0, 4, 8]]
    worst = 0.0
    for i, (w, a) in enumerate(zip(wavelength, points, strict=True)):
        node = fine.solve(float(w), a)
        half = sum(
            c[i] * (1.0 if j == 0 else np.asarray(basis.radiance)[:, : _sky_fit.N_HALF])
            for j, (c, basis) in enumerate(zip(result.sky_coeff, result.sky_bases, strict=True))
        )
        ratio = (receivers @ (half * np.ones((_sky_fit.N_ZENITH, _sky_fit.N_HALF))).ravel()) / (
            receivers @ node.sky_bins.ravel()
        )
        ratio /= result.diffuse_irradiance[i] / node.diffuse_irradiance
        worst = max(worst, float(np.abs(ratio - 1).max()))
    # 8.4 % at worst, facing away from the sun where the sky is darkest; 3 % elsewhere.
    assert worst < 0.1
