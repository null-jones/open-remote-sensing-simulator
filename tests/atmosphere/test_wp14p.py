"""WP-1.4p: the sky lit by the ground has its own shape.

The oracle is a solve of the whole atmosphere over a Lambertian ground of the reflectance in
question (PythonicDISORT's own surface boundary condition), which shares only the layers' optics
with the code under test: the tables are made from solves over black ground and one lit from
below.
"""

from __future__ import annotations

import functools
import math
import pickle
from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from PythonicDISORT import pydisort
from tests.atmosphere.test_wp14o import made_up_table

from orss.atmosphere import discrete_ordinates as do
from orss.atmosphere.cache import TableCache
from orss.atmosphere.gas_tables import gas_optical_depth
from orss.atmosphere.model import AtmosphereState, AtmosphereTables, SunViewGeometry
from orss.atmosphere.points import anchor_shapes
from orss.atmosphere.sky import TabulatedSky, sky_bin_irradiance_factors
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.errors import TableValueError
from orss.render import assembly
from orss.render.sampling import SkyImportance
from orss.render.transfer import TransferBlock

SUN = synthetic_solar_irradiance()
BACKEND = do.default_backend(SUN)
GRID = SpectralGrid(np.array([440.0, 550.0, 865.0, 2200.0]))
#: directions the sky is compared in: zenith angles to 85 degrees, azimuths from the sun
ZENITH = np.array([0.5, 20.0, 40.0, 60.0, 70.0, 76.0, 81.0, 83.0, 85.0])
FROM_SUN = np.array([0.0, 20.0, 75.0, 135.0, 180.0])
SUN_AZIMUTH = 180.0
#: azimuths of upright walls' normals, from the sun
WALLS = np.radians([0.0, 90.0, 180.0])
_MU, _MU_W = leggauss(48)
MU, MU_W = 0.5 * (_MU + 1.0), 0.5 * _MU_W
PHI = np.radians(np.arange(2.5, 180.0, 5.0))


def state(aod: float) -> AtmosphereState:
    return AtmosphereState(
        surface_pressure_hpa=1013.25,
        aod_550nm=aod,
        angstrom_exponent=1.3,
        aerosol_single_scattering_albedo=0.92,
        aerosol_asymmetry=0.7,
    )


def view(sza: float) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sza,
        solar_azimuth_deg=SUN_AZIMUTH,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
    )


Full = tuple[NDArray[np.float64], float, NDArray[np.float64]]


def full_solve(aod: float, sza: float, wavelength_nm: float, gas: tuple, rho: float) -> Full:
    """Per unit solar irradiance over ground of reflectance ``rho``: the downward radiance at
    ``ZENITH`` by ``FROM_SUN``, the downward irradiance (sky and sun) and the sky's irradiance
    on the walls."""
    atmosphere, geometry = state(aod), view(sza)
    solver_backend = replace(BACKEND, streams=32)
    profile, altitude = solver_backend._case(atmosphere, geometry)
    solver = do._Solver(solver_backend, atmosphere, geometry, profile, altitude)
    boundaries, omega, moments, forward, *_ = solver.layers(wavelength_nm, np.array(gas))
    surface = {"BDRF": [rho]} if rho else {}
    solved = pydisort(
        boundaries, omega, moments, solver.mu0, 1.0, 0.0, 32,
        f_arr=forward, NT_cor=True, interpolate_mu=True, **surface,
    )  # fmt: skip
    bottom = float(boundaries[-1])
    radiance = solved[4](-np.cos(np.radians(ZENITH)), bottom, np.radians(FROM_SUN))
    diffuse, direct = (float(np.ravel(part)[0]) for part in solved[2](bottom))
    on_walls = np.asarray(solved[4](-MU, bottom, PHI))
    walls = []
    for azimuth in WALLS:
        sine = np.sqrt(1.0 - MU**2)[:, None]
        # the sky is symmetric about the sun's plane: both halves of the azimuths
        cosine = np.clip(sine * np.cos(PHI - azimuth), 0, None) + np.clip(
            sine * np.cos(-PHI - azimuth), 0, None
        )
        walls.append(np.sum(on_walls * cosine * MU_W[:, None]) * math.radians(5.0))
    return (
        np.asarray(radiance).reshape(ZENITH.size, FROM_SUN.size),
        diffuse + direct,
        np.array(walls),
    )


def wall_of_bins() -> NDArray[np.float64]:
    """Irradiance on each wall of unit radiance in each bin of the sky table, ``(w, 13, 36)``."""
    x, w = leggauss(6)
    edges = np.radians([0, 10, 20, 30, 40, 50, 60, 68, 74, 79, 83, 86, 88, 90])
    width = math.radians(10.0)
    out = np.zeros((WALLS.size, 13, 36))
    for i in range(13):
        high, low = math.cos(edges[i]), math.cos(edges[i + 1])
        mu = 0.5 * (high + low) + 0.5 * (high - low) * x
        for k in range(36):
            phi = k * width + 0.5 * width * x
            cosine = np.clip(
                np.sqrt(1 - mu**2)[:, None] * np.cos(phi - WALLS[:, None, None]), 0, None
            )
            out[:, i, k] = np.sum(
                cosine * (0.5 * (high - low) * w)[:, None] * (0.5 * width * w), axis=(1, 2)
            )
    return out


WALL_OF_BINS = wall_of_bins()


def gas_depths(aod: float, sza: float, depth: float) -> NDArray[np.float64]:
    """A made-up absorber of column ``depth`` with a share below 2 km between the anchors'."""
    levels = BACKEND.layer_boundaries_m(state(aod), view(sza))
    shapes = anchor_shapes(list(levels))
    return depth * (0.5 * shapes[1] + 0.5 * shapes[2])


@functools.cache
def points(aod: float, sza: float, wavelength_nm: float, depth: float):
    levels = BACKEND.layer_boundaries_m(state(aod), view(sza))
    gas = gas_depths(aod, sza, depth) if depth else np.zeros(levels.size - 1)
    solution = BACKEND.solve_points(state(aod), view(sza), [wavelength_nm], gas[None])
    return solution, tuple(float(v) for v in gas)


@pytest.mark.parametrize("rho", [0.05, 0.6])
@pytest.mark.parametrize(
    ("aod", "sza", "wavelength_nm", "depth"),
    [
        (0.05, 0.0, 440.0, 0.0),
        (0.05, 30.0, 2200.0, 0.0),
        (0.4, 70.0, 865.0, 0.0),
        (0.4, 45.0, 550.0, 0.0),
        (0.05, 45.0, 720.0, 0.32),
        (0.2, 30.0, 940.0, 1.3),
    ],
)
def test_wp14p_1_the_ground_lit_sky_against_a_solve_over_that_ground(
    aod: float, sza: float, wavelength_nm: float, depth: float, rho: float
) -> None:
    """Criterion 1. The light the ground adds, direction by direction to 85 degrees, is within
    3 % (stated limit of the four shapes and of the interpolation between anchors), and the
    black-ground sky under it is no worse than it was. The irradiance on level ground is within
    0.1 % and that on walls within 1 % of all the light a wall receives."""
    solution, gas = points(aod, sza, wavelength_nm, depth)
    black, _, black_walls = full_solve(aod, sza, wavelength_nm, gas, 0.0)
    over, down, walls = full_solve(aod, sza, wavelength_nm, gas, rho)
    mu0 = math.cos(math.radians(sza))
    on_ground = solution.transmittance_down[0] * mu0 + solution.diffuse_irradiance[0]
    s = solution.spherical_albedo[0]
    extra = s * rho * on_ground / (math.pi * (1.0 - rho * s))  # radiance, level sky
    weights = solution.sky_bounce_weights[:, 0]
    z, a = np.meshgrid(ZENITH, (SUN_AZIMUTH + FROM_SUN) % 360.0, indexing="ij")
    mirrored = np.stack(
        [
            basis.evaluate_mirror(z, a) if isinstance(basis, TabulatedSky) else np.ones_like(z)
            for basis in solution.sky_bases
        ]
    )
    shape = np.einsum("j,jza->za", weights, mirrored)
    assert shape.min() > 0.0
    assert np.abs(extra * shape / (over - black) - 1.0).max() <= 0.03
    before = np.einsum("j,jza->za", solution.sky_coeff[:, 0], mirrored)
    black_error = np.abs(before / black - 1.0).max()
    # the black-ground fit this stands on: today's errors are at most 1.8 % without gas and
    # 42 % at single points inside bands, the limits of its shapes
    assert black_error <= (0.45 if depth else 0.02)

    level = solution.diffuse_irradiance[0] + extra * math.pi
    direct = down - level
    assert level + solution.transmittance_down[0] * mu0 == pytest.approx(down, rel=1e-3, abs=0)
    assert direct == pytest.approx(solution.transmittance_down[0] * mu0, rel=1e-2, abs=1e-6)

    bins = np.stack(
        [
            basis.table if isinstance(basis, TabulatedSky) else np.ones((13, 36))
            for basis in solution.sky_bases
        ]
    )
    added = extra * np.einsum("j,jik,wik->w", weights, bins, WALL_OF_BINS)
    sine = math.sin(math.radians(sza))
    all_light = walls + np.clip(np.cos(WALLS), 0, None) * sine * solution.transmittance_down[0]
    assert np.abs(added - (walls - black_walls)).max() <= 0.01 * all_light.min()


@pytest.fixture(scope="module")
def tables() -> AtmosphereTables:
    return BACKEND.compute(state(0.1), view(35.0), GRID)


def level_tables(tables: AtmosphereTables) -> AtmosphereTables:
    """The same tables with the level sky the renderer added before."""
    return replace(tables, sky_bounce_weights=None)


def test_wp14p_1_the_tables_shape_between_the_solved_wavelengths() -> None:
    """Criterion 1 for ``compute``, which splines between 32 solved wavelengths."""
    fine = SpectralGrid(np.arange(440.0, 2201.0, 10.0))
    made = BACKEND.compute(state(0.1), view(35.0), fine)
    for wavelength_nm in (610.0, 1730.0):
        at = int(np.flatnonzero(made.grid.wavelength_nm == wavelength_nm)[0])
        _, gas = points(0.1, 35.0, wavelength_nm, 0.0)
        black, _, _ = full_solve(0.1, 35.0, wavelength_nm, gas, 0.0)
        over, _, _ = full_solve(0.1, 35.0, wavelength_nm, gas, 0.6)
        z, a = np.meshgrid(ZENITH, (SUN_AZIMUTH + FROM_SUN) % 360.0, indexing="ij")
        shape = sum(
            made.sky_bounce_weights[j, at]
            * (basis.evaluate_mirror(z, a) if isinstance(basis, TabulatedSky) else 1.0)
            for j, basis in enumerate(made.sky_bases)
        )
        on_ground = (
            made.direct_irradiance_normal_w_m2_nm[at] * math.cos(math.radians(35.0))
            + made.diffuse_horizontal_irradiance_w_m2_nm()[at]
        ) / made.solar_irradiance_toa_w_m2_nm[at]
        s = made.spherical_albedo[at]
        extra = s * 0.6 * on_ground / (math.pi * (1.0 - 0.6 * s))
        assert np.abs(extra * shape / (over - black) - 1.0).max() <= 0.03


def test_wp14p_2_the_shapes_carry_the_irradiance_of_the_level_sky(
    tables: AtmosphereTables,
) -> None:
    """Criterion 2: each shape's irradiance on level ground is pi and the weights add up to 1,
    so the bounce's irradiance is that of the level sky it replaces, to rounding."""
    ground = [b for b in tables.sky_bases if getattr(b, "ground_lit", False)]
    assert len(ground) == 4
    for basis in ground:
        assert basis.horizontal_irradiance_factor == pytest.approx(math.pi, rel=1e-12, abs=0)
        assert float(np.sum(basis.table * sky_bin_irradiance_factors())) == pytest.approx(
            math.pi, rel=1e-12, abs=0
        )
    np.testing.assert_allclose(tables.sky_bounce_weights.sum(axis=0), 1.0, rtol=0, atol=1e-12)
    factors = np.array([b.horizontal_irradiance_factor for b in tables.sky_bases])
    np.testing.assert_allclose(factors @ tables.sky_bounce_weights, math.pi, rtol=1e-12, atol=0)

    surroundings = assembly.ReflectanceBackground(
        name="grass", wavelength_nm=GRID.wavelength_nm, reflectance=np.full(GRID.size, 0.4)
    )
    new = assembly.environment_from(tables, surroundings, image_shape=(1, 1))
    old = assembly.environment_from(level_tables(tables), surroundings, image_shape=(1, 1))
    np.testing.assert_allclose(
        new.sky_increment_w_m2_sr_nm, old.sky_increment_w_m2_sr_nm, rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(new.coupling_gain, old.coupling_gain, rtol=1e-6, atol=0)


def scene_transfer(tables: AtmosphereTables) -> TransferBlock:
    rng = np.random.default_rng(14)
    shape = (3, 4, GRID.size)
    return TransferBlock(
        wavelength_nm=GRID.wavelength_nm,
        k_dir=rng.uniform(0.0, 0.3, shape),
        k_sky=rng.uniform(0.0, 1.0, (len(tables.sky_bases), *shape)),
    )


def test_wp14p_2_black_surroundings_change_nothing_to_the_bit(tables: AtmosphereTables) -> None:
    """Criterion 2: with surroundings of reflectance 0 the radiance is bit for bit what it was."""
    black = assembly.ReflectanceBackground(
        name="black", wavelength_nm=GRID.wavelength_nm, reflectance=np.zeros(GRID.size)
    )
    block = scene_transfer(tables)
    new = assembly.assemble_radiance(block, tables, environment=black)
    old = assembly.assemble_radiance(block, level_tables(tables), environment=black)
    assert new.radiance_w_m2_sr_nm.tobytes() == old.radiance_w_m2_sr_nm.tobytes()


def test_wp14p_2_the_bounce_is_seen_through_the_shape(tables: AtmosphereTables) -> None:
    """The radiance differs from the level sky's by ``T_up dL (K_bounce - K_iso)`` and the
    surroundings' share of it, checked against the equation written out."""
    block = scene_transfer(tables)
    grey = assembly.ReflectanceBackground(
        name="grey", wavelength_nm=GRID.wavelength_nm, reflectance=np.full(GRID.size, 0.3)
    )
    env = assembly.environment_from(tables, grey, image_shape=(3, 4))
    new = assembly.assemble_block(block, tables, env).radiance_w_m2_sr_nm
    plain = level_tables(tables)
    env_old = assembly.environment_from(plain, grey, image_shape=(3, 4))
    old = assembly.assemble_block(block, plain, env_old).radiance_w_m2_sr_nm
    bounce = np.einsum("jn,jrcn->rcn", tables.sky_bounce_weights, block.k_sky)
    expected = tables.transmittance_up * env.sky_increment_w_m2_sr_nm * (bounce - block.k_sky[0])
    np.testing.assert_allclose(new - old, expected, rtol=1e-9, atol=1e-12)
    assert assembly.largest_bounced(block, tables) == pytest.approx(bounce.max(), rel=1e-12)


def test_wp14p_the_weights_are_part_of_the_tables(tables: AtmosphereTables) -> None:
    again = AtmosphereTables.from_arrays_and_metadata(
        tables.to_arrays(), tables.to_metadata(), tables.grid
    )
    assert again == tables
    assert again.content_hash() == tables.content_hash()
    assert pickle.loads(pickle.dumps(tables)) == tables  # noqa: S301 - our own bytes
    assert level_tables(tables) != tables
    assert level_tables(tables).content_hash() != tables.content_hash()
    with pytest.raises(TableValueError, match="add up to 1"):
        replace(tables, sky_bounce_weights=tables.sky_bounce_weights * 1.01)


def test_wp14p_the_cache_keeps_the_weights(tables: AtmosphereTables, tmp_path) -> None:
    cache = TableCache(tmp_path)
    cache.put(tables, BACKEND)
    found = cache.get(BACKEND, state(0.1), view(35.0), GRID)
    assert found == tables


def test_wp14p_3_sky_sampling_does_not_look_at_the_shapes(tables: AtmosphereTables) -> None:
    """The ground-lit shapes take no part in choosing directions, so the paths, and with them
    every other transfer, are those of a render without them."""
    without = [b for b in tables.sky_bases if not getattr(b, "ground_lit", False)]
    assert len(without) == len(tables.sky_bases) - 4
    a, b = SkyImportance(tables.sky_bases), SkyImportance(without)
    assert a.probability.tobytes() == b.probability.tobytes()


@pytest.mark.parametrize(("aod", "pressure_hpa"), [(0.0, 1013.0), (0.05, 600.0), (2.0, 1013.0)])
def test_wp14p_the_bounce_is_negative_in_no_direction(aod: float, pressure_hpa: float) -> None:
    """The weights have either sign; their sum of shapes, which a mirror reads directly, must
    not: a negative radiance would be refused by the sensor. Up to the horizon."""
    tables = do.DiscreteOrdinatesBackend(SUN).compute(
        replace(state(aod), surface_pressure_hpa=pressure_hpa),
        view(35.0),
        SpectralGrid.regular(350.0, 2500.0, 25.0),
    )
    zenith = np.linspace(0.0, 90.0, 721)
    azimuth = np.zeros_like(zenith)
    assert tables.sky_bounce_weights is not None
    for read in ("evaluate", "evaluate_mirror"):
        shapes = np.array(
            [
                np.broadcast_to(getattr(b, read, b.evaluate)(zenith, azimuth), zenith.shape)
                for b in tables.sky_bases
            ]
        )
        # 0.2 is about the least of these states; b is of order 1
        assert (tables.sky_bounce_weights.T @ shapes).min() > 0.1


@pytest.mark.parametrize("wavelength_nm", [760.0, 940.0])
def test_wp14p_a_bins_shape_is_weighted_by_the_light_thrown_back(wavelength_nm: float) -> None:
    """With a gas table a bin's shape is the mean over its monochromatic points, each weighted
    by the light it returns, ``s (mu0 T_down + E_diff)``: at a strongly absorbed point little
    comes back, so its shape counts for little."""
    backend = replace(BACKEND, gas_table=made_up_table(wavelength_nm, 30.0))
    atmosphere, geometry = state(0.2), view(30.0)
    grid = SpectralGrid(np.array([wavelength_nm - 0.5, wavelength_nm + 0.5]))
    optical = gas_optical_depth(backend, atmosphere, geometry, grid)
    middle = optical.point_cell == optical.point_cell[0]
    assert middle.all()  # both bins lie in one 2 nm cell of the table
    assert middle.sum() >= 3
    solved = BACKEND.solve_points(
        atmosphere,
        geometry,
        [wavelength_nm] * int(middle.sum()),
        optical.optical_depth.T[middle],
    )
    weight = optical.weight[middle]
    mu0 = math.cos(math.radians(30.0))
    returned = solved.spherical_albedo * (
        mu0 * solved.transmittance_down + solved.diffuse_irradiance
    )
    expected = solved.sky_bounce_weights @ (weight * returned) / np.sum(weight * returned)
    plain = solved.sky_bounce_weights @ weight / weight.sum()
    found = backend.compute(atmosphere, geometry, grid).sky_bounce_weights
    assert found is not None
    # the two bins are the two halves of that cell; the shapes' weights, not the level
    # sky's, which is what is left of 1
    for column in found.T:
        np.testing.assert_allclose(column[1:], expected[1:], rtol=0, atol=1e-9)
    assert np.abs(plain[1:] - expected[1:]).max() > 1e-3


def test_wp14p_mirrors_see_the_shapes_level_beyond_89_degrees(tables: AtmosphereTables) -> None:
    """Past the last angle of the fit nothing constrains the sum of the shapes, which would
    turn negative for some air at the horizon, and is less accurate from 89 degrees on: mirrors
    read each shape as at 89."""
    lit = [b for b in tables.sky_bases if isinstance(b, TabulatedSky) and b.ground_lit]
    assert len(lit) == 4
    zenith = np.array([89.0, 89.5, 89.77, 90.0])
    azimuth = np.zeros_like(zenith)
    for basis in lit:
        seen = basis.evaluate_mirror(zenith, azimuth)
        # read between samples, so 89 itself is only near the level value
        np.testing.assert_allclose(seen[1:], seen[1], rtol=1e-12, atol=0)
        assert seen[0] == pytest.approx(seen[1], rel=1e-3, abs=0)
        # and they are not level before it
        assert basis.evaluate_mirror(np.array([87.0]), azimuth[:1])[0] < 0.99 * seen[0]
