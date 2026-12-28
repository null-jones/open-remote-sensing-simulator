"""WP-1.4p: the renderer under the shapes of the sky the ground lights.

The expected transfers are written out: a level plate under a sky of horizontal irradiance pi
has ``K = rho``; an upright wall has ``rho / pi`` times the integral of the sky's bins against
its cosine, taken here by quadrature; a level mirror shows ``N_a / (cos(zenith) + a)`` in its
own direction.
"""

from __future__ import annotations

import math
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from tests.render.render_helpers import WL, curve, parts_scene, plane, renders, small_camera

from orss import rust_core
from orss.atmosphere._ground_lit import GROUND_SHAPE_OFFSETS, ground_lit_skies
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    IsotropicSky,
    LineProducts,
    SunViewGeometry,
)
from orss.atmosphere.views import ViewNode
from orss.core import SpectralGrid
from orss.render import assembly
from orss.render.camera import Camera
from orss.render.materials import ANGLE_NODES, Lambertian, Specular
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import RenderScene
from orss.render.transfer import TransferBlock
from orss.render.view_assembly import ViewAssembler

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

SUN_AZIMUTH = 180.0
REFLECTANCE = 0.6
BASES = (IsotropicSky(), *ground_lit_skies(SUN_AZIMUTH))
RENDERS = 24


def plate() -> RenderScene:
    return parts_scene([(*plane(20.0, 0.01), [0])], [Lambertian(curve("grey", *[REFLECTANCE] * 3))])


def wall() -> RenderScene:
    """An upright wall facing south, standing on black ground."""
    return parts_scene(
        [(*plane(40.0, 20.0, rotation=(90.0, 0.0, 0.0)), [0])],
        [Lambertian(curve("grey", *[REFLECTANCE] * 3))],
    )


def mirror() -> RenderScene:
    nodes = np.full((ANGLE_NODES, len(WL)), 0.9)
    return parts_scene([(*plane(20.0, 0.01), [0])], [Specular("level", WL, nodes, 0.0)])


def maker(scene: RenderScene, camera: Camera, sampling: bool | None = None):
    def make(seed: int) -> Renderer:
        options = RenderSettings(
            samples_per_pixel=64, max_depth=8, sky_sampling=sampling, seed=seed
        )
        return Renderer(scene, camera, 40.0, SUN_AZIMUTH, BASES, options)

    return make


def on_wall(basis: object) -> float:
    """``1 / pi`` times the integral over the half sky in front of an upright wall of the
    basis's bins times the cosine to the wall."""
    x, w = leggauss(8)
    edges = np.radians([0, 10, 20, 30, 40, 50, 60, 68, 74, 79, 83, 86, 88, 90])
    rows = basis.table[:, 0]  # the same at every azimuth
    total = 0.0
    for value, low, high in zip(rows, edges[:-1], edges[1:], strict=True):
        z = 0.5 * (low + high) + 0.5 * (high - low) * x
        # integral of cos over the front half of the azimuths is 2
        total += value * float(np.sum(0.5 * (high - low) * w * 2.0 * np.sin(z) ** 2))
    return total / math.pi


def assert_unbiased(values: np.ndarray, expected: np.ndarray) -> None:
    """``values`` ``(renders, bases)``: the mean within 5 standard errors and within 1 %."""
    error = values.std(0, ddof=1) / math.sqrt(len(values))
    z = (values.mean(0) - expected) / np.maximum(error, 1e-12)
    exact = np.abs(values.mean(0) - expected) <= 1e-6 * expected
    assert np.all(exact | (np.abs(z) < 5.0)), z
    np.testing.assert_allclose(values.mean(0), expected, rtol=0.01, atol=0)


@pytest.mark.parametrize("sampling", [True, False])
def test_wp14p_3_a_level_plate(sampling: bool) -> None:
    """Criterion 3: a level plate gets the level sky's irradiance from each shape."""
    _, sky = renders(maker(plate(), small_camera(), sampling), RENDERS, 1401)
    assert_unbiased(sky[:, :, :, :, 0].mean(axis=(2, 3)), np.full(len(BASES), REFLECTANCE))


@pytest.mark.parametrize("sampling", [True, False])
def test_wp14p_3_an_upright_wall(sampling: bool) -> None:
    """Criterion 3: an upright wall gets the integral of each shape against its cosine."""
    camera = small_camera(view_zenith_deg=60.0, view_azimuth_deg=180.0, target_m=(0.0, 0.0, 20.0))
    _, sky = renders(maker(wall(), camera, sampling), RENDERS, 1402)
    expected = REFLECTANCE * np.array([0.5, *(on_wall(b) for b in BASES[1:])])
    assert expected[1] > 1.5 * expected[0]  # the wall tells the shapes from a level sky
    assert_unbiased(sky[:, :, :, :, 0].mean(axis=(2, 3)), expected)


@pytest.mark.parametrize("sampling", [True, False])
def test_wp14p_3_a_mirror_shows_the_shape_in_its_direction(sampling: bool) -> None:
    """Criterion 3: a level mirror shows the shape's radiance at the reflected zenith angle."""
    camera = small_camera(view_zenith_deg=70.0, projection="orthographic")
    _, sky = renders(maker(mirror(), camera, sampling), RENDERS, 1403)
    mu = math.cos(math.radians(70.0))
    radiance = [0.5 / (1.0 - a * math.log1p(1.0 / a)) / (mu + a) for a in GROUND_SHAPE_OFFSETS]
    expected = 0.9 * np.array([1.0, *radiance])
    values = sky[:, :, :, :, 0].mean(axis=(2, 3))
    # the samples are linear between zenith angles a few degrees apart: 0.4 % at 70 degrees
    np.testing.assert_allclose(values.mean(0), expected, rtol=5e-3, atol=0)


@pytest.mark.parametrize("scene", [plate, wall])
def test_wp14p_4_the_rust_loop_gives_the_same_bytes(scene, monkeypatch: pytest.MonkeyPatch) -> None:
    """Criterion 4: the core's loop takes the shapes as tables and gives Python's bytes."""
    if rust_core.module() is None:
        pytest.skip("the Rust core is not installed")
    camera = small_camera(view_zenith_deg=50.0, view_azimuth_deg=180.0, target_m=(0, 0, 10.0))
    results = {}
    for choice in ("python", "rust"):
        monkeypatch.setenv(rust_core.CHOICE_VARIABLE, choice)
        renderer = maker(scene(), camera)(7)
        assert renderer.tracer_name == choice
        blocks = list(renderer.transfer_blocks(WL))
        results[choice] = [(b.k_dir.tobytes(), b.k_sky.tobytes()) for b in blocks]
    assert results["rust"] == results["python"]


def _weighted(n_grid: int, side: int = 32) -> tuple[AtmosphereTables, TransferBlock]:
    """Tables whose bounce is made of five of fifteen bases, weights of either sign, and a
    block of random transfer for them."""
    grid = SpectralGrid.regular(400.0, 2400.0, 2000.0 / (n_grid - 1))
    rng = np.random.default_rng(1411)
    weights = np.zeros((15, grid.size))
    used = [0, 11, 12, 13, 14]
    weights[used[1:]] = rng.uniform(-0.3, 0.6, (4, grid.size))
    weights[0] = 1.0 - weights[1:].sum(axis=0)
    zero = np.zeros(grid.size)

    def some(low: float, high: float, *shape: int) -> np.ndarray:
        return np.asarray(rng.uniform(low, high, (*shape, grid.size)))

    tables = AtmosphereTables.from_simple_products(
        grid=grid,
        solar_irradiance_toa_w_m2_nm=zero + 1.5,
        direct_irradiance_normal_w_m2_nm=some(0.5, 1.2),
        sky_radiance_coeff_w_m2_sr_nm=some(0.01, 0.1, 15),
        sky_bases=(IsotropicSky(),) * 15,
        path_radiance_w_m2_sr_nm=some(0.01, 0.05),
        transmittance_up=some(0.5, 0.75),
        transmittance_up_diffuse=some(0.05, 0.2),
        spherical_albedo=some(0.05, 0.3),
        sky_bounce_weights=weights,
        state=AtmosphereState(
            surface_pressure_hpa=1013.25,
            aod_550nm=0.1,
            angstrom_exponent=1.4,
            aerosol_single_scattering_albedo=0.925,
            aerosol_asymmetry=0.7,
        ),
        geometry=SunViewGeometry(
            solar_zenith_deg=35.0,
            solar_azimuth_deg=0.0,
            view_zenith_deg=0.0,
            view_azimuth_deg=0.0,
            earth_sun_distance_au=1.0,
        ),
        backend_name="test",
        backend_version="1",
        solar_label="flat",
        solar_is_synthetic=True,
        approximation="made up",
    )
    nodes = np.linspace(400.0, 2400.0, 40)
    k_sky = rng.uniform(0.0, 1.0, (15, side, side, nodes.size))
    k_sky[12, 3, min(5, side - 1), 7] = np.nan
    block = TransferBlock(
        wavelength_nm=nodes, k_dir=rng.uniform(0.0, 0.3, (side, side, nodes.size)), k_sky=k_sky
    )
    return tables, block


def test_wp14p_largest_bounced_holds_a_few_rows_at_a_time() -> None:
    """The bound of a tile is that of the whole tile on the tables' grid, without ever holding
    it: 32 x 32 pixels, 15 bases and 1001 wavelengths are 123 MB in float64."""
    tables, block = _weighted(1001)
    k_sky = np.array(
        [
            [np.interp(tables.grid.wavelength_nm, block.wavelength_nm, pixel) for pixel in basis]
            for basis in block.k_sky.reshape(15, -1, block.wavelength_nm.size)
        ]
    )
    wanted = np.nanmax(np.einsum("jpn,jn->pn", k_sky, tables.sky_bounce_weights))
    tracemalloc.start()
    try:
        found = assembly.largest_bounced(block, tables)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found == pytest.approx(wanted, rel=1e-12, abs=0)
    # 32 MB at a time and the interpolation's own working arrays
    assert peak < 48 * 2**20


@pytest.mark.parametrize("lines", [False, True], ids=["band-values", "line-products"])
def test_wp14p_the_bounce_over_uneven_surroundings_is_the_written_equation(lines: bool) -> None:
    """Both assemblers, where the surroundings' K of the bounce is not their level sky's K:
    ``K_bounce = sum_j w_j K_sky_j`` in the gain of further bounces, the gas-line series, the
    pixel's light and the neighbours'."""
    tables, block = _weighted(21, side=4)
    rng = np.random.default_rng(1412)
    nm = tables.grid.wavelength_nm
    n = nm.size
    if lines:
        products = LineProducts(
            gas_absorption="made up",
            reference_reflectance=0.2,
            adjacent_direct_w_m2_nm=rng.uniform(0.05, 0.2, n),
            adjacent_sky_w_m2_sr_nm=rng.uniform(0.001, 0.02, (15, n)),
            coupling_direct=rng.uniform(0.001, 0.02, (3, 16, n)),
            coupling_diffuse=rng.uniform(0.001, 0.02, (3, 16, n)),
        )
        tables = replace(tables, line_products=products, two_way_resolved=True)
    mean_dir = rng.uniform(0.0, 0.3, n)
    mean_sky = rng.uniform(0.0, 1.0, (15, n))
    env = assembly.environment_from(
        tables,
        assembly.MeanTransfer(wavelength_nm=nm, k_dir=mean_dir, k_sky=mean_sky, label="made up"),
        image_shape=(4, 4),
    )

    # the block on the tables' grid
    def on_grid(k: np.ndarray) -> np.ndarray:
        return np.apply_along_axis(lambda v: np.interp(nm, block.wavelength_nm, v), -1, k)

    k_dir, k_sky = on_grid(block.k_dir), on_grid(block.k_sky)
    k_sky = np.nan_to_num(k_sky, nan=0.5)  # the one missing value is made a number again
    block = TransferBlock(wavelength_nm=nm, k_dir=k_dir, k_sky=k_sky.astype(np.float64))
    w = tables.sky_bounce_weights
    assert w is not None
    k_bounce = np.einsum("jn,jrcn->rcn", w, k_sky)
    mean_bounce = np.einsum("jn,jn->n", w, mean_sky)
    assert np.max(np.abs(mean_bounce - mean_sky[0])) > 0.05  # uneven: not the level sky's

    e_dir = tables.direct_irradiance_normal_w_m2_nm
    e_sky = tables.sky_radiance_coeff_w_m2_sr_nm
    s = tables.spherical_albedo
    surface = e_dir * mean_dir + (e_sky * mean_sky).sum(axis=0)
    increment = s * surface / (1.0 - s * mean_bounce)
    np.testing.assert_allclose(env.sky_increment_w_m2_sr_nm, increment, rtol=1e-12, atol=0)
    if lines:
        means = np.vstack([mean_dir, mean_sky])
        powers = (mean_bounce - 0.2) ** np.arange(3)[:, None]
        direct = np.einsum("mkn,mn,kn->n", products.coupling_direct, powers, means)
        diffuse = np.einsum("mkn,mn,kn->n", products.coupling_diffuse, powers, means)
        near_dir = products.adjacent_direct_w_m2_nm
        near_sky = products.adjacent_sky_w_m2_sr_nm
    else:
        direct = tables.transmittance_up * increment
        diffuse = tables.transmittance_up_diffuse * increment
        near_dir = tables.transmittance_up_diffuse * e_dir
        near_sky = tables.transmittance_up_diffuse * e_sky
    expected = (
        tables.path_radiance_w_m2_sr_nm
        + tables.two_way_direct_w_m2_nm * k_dir
        + np.einsum("jn,jrcn->rcn", tables.two_way_sky_w_m2_sr_nm, k_sky)
        + direct * k_bounce
        + near_dir * mean_dir
        + (near_sky * mean_sky).sum(axis=0)
        + diffuse * mean_bounce
    )
    found = assembly.assemble_block(block, tables, env).radiance_w_m2_sr_nm
    np.testing.assert_allclose(found, expected, rtol=1e-12, atol=0)
    # the assembler of a changing view, at one view: straight down, that of the tables
    ends = np.array([0.0, 4.0])
    straight_down = np.zeros((2, 2))
    viewed = ViewAssembler(
        {ViewNode(0, 0): tables}, tables, env, ends, ends, straight_down, straight_down
    )
    np.testing.assert_allclose(viewed.assemble(block), expected, rtol=1e-12, atol=0)
