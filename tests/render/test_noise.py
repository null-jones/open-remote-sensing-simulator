"""The sampler's noise: nets independent of each other, falling with samples, and estimated."""

import math
from dataclasses import fields

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, settings, small_camera

from orss.atmosphere.discrete_ordinates import default_backend
from orss.atmosphere.model import AtmosphereState, IsotropicSky, SunViewGeometry
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.render import tracer
from orss.render.geometry import box_mesh, transform_matrix
from orss.render.materials import Lambertian
from orss.render.renderer import Renderer, relative_standard_error
from orss.render.sampling import ScrambledNet, SkyImportance

#: these tests are about the Python tracer
pytestmark = pytest.mark.usefixtures("python_tracer")

pytest.importorskip("embreex", reason="the 'render' extra is not installed")


class Independent:
    """What the nets should pair like: each stratified by itself, in an unrelated random order."""

    def __init__(self, key, pixels, samples, net):
        self.net = ScrambledNet(key, pixels, samples, net)
        size = self.net.size
        rng = np.random.default_rng([key, net])
        self.order = rng.permuted(np.tile(np.arange(size), (len(pixels), 1)), axis=1)

    def points(self, pixel, sample):
        return self.net.points(pixel, self.order[pixel, sample])


def occupied(make, nets: int, cells: int, pixels: int = 400, samples: int = 64) -> np.ndarray:
    """For each pixel: how many cells of the joint grid of ``nets`` nets hold a sample."""
    built = [make(11, np.arange(pixels), samples, net) for net in range(nets)]
    out = np.empty(pixels)
    for p in range(pixels):
        pixel, sample = np.full(samples, p), np.arange(samples)
        joint = np.concatenate([net.points(pixel, sample) for net in built], axis=1)
        out[p] = len(np.unique((joint * cells).astype(int), axis=0))
    return out


@pytest.mark.parametrize(("nets", "cells"), [(2, 4), (3, 2)])
def test_the_nets_of_a_pixel_pair_their_points_as_independent_ones_would(nets, cells):
    mine = occupied(ScrambledNet, nets, cells)
    reference = occupied(Independent, nets, cells)
    error = math.sqrt(mine.var(ddof=1) / len(mine) + reference.var(ddof=1) / len(reference))
    assert abs(mine.mean() - reference.mean()) < 5 * error
    # nets that are functions of each other fill at most one cell of one per cell of another
    assert mine.mean() > 1.5 * cells**2


def test_sky_samples_are_stratified_in_zenith_and_azimuth():
    class Uniform:
        def evaluate(self, zenith_deg, azimuth_deg):
            return np.ones_like(zenith_deg)

    sky = SkyImportance([Uniform()])
    for seed in range(5):
        net = ScrambledNet(seed, np.arange(1), 64, 2)
        direction, _ = sky.sample(net.points(np.zeros(64, int), np.arange(64)))
        azimuth = np.degrees(np.arctan2(direction[:, 0], direction[:, 1])) % 360
        # 64 strata of 5.6 degrees: none of 16 sectors can be empty
        assert len(np.unique((azimuth // 22.5).astype(int))) == 16
        # where each direction's zenith falls in the density's own distribution: 8 in each eighth
        height = direction[:, 2].astype(np.float64) * sky.n_mu
        row = np.minimum(height.astype(int), sky.n_mu - 1)
        below = sky.row_cumulative[row] + (height - row) * sky.row_probability[row]
        rows = np.bincount((below * 8).astype(int), minlength=8)
        assert np.array_equal(rows, np.full(8, 8))


@pytest.fixture(scope="module")
def sky():
    """(sun per wavelength, sky coefficients, bases) of a real clear sky at 550 nm."""
    state = AtmosphereState(
        surface_pressure_hpa=1013.25,
        aod_550nm=0.1,
        angstrom_exponent=1.4,
        aerosol_single_scattering_albedo=0.925,
        aerosol_asymmetry=0.7,
    )
    view = SunViewGeometry(
        solar_zenith_deg=40.0,
        solar_azimuth_deg=150.0,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
    )
    grid = SpectralGrid(np.array([500.0, 550.0, 600.0]))
    tables = default_backend(synthetic_solar_irradiance()).compute(state, view, grid)
    return (
        tables.direct_irradiance_normal_w_m2_nm[1:2],
        tables.sky_radiance_coeff_w_m2_sr_nm[:, 1:2],
        tables.sky_bases,
    )


def canyon(sky, seed: int, **kw) -> Renderer:
    """Two walls 4 m apart and 6 m high, seen into from above."""
    wall = box_mesh()
    placed = []
    for y in (-2.25, 2.25):
        matrix = transform_matrix((0.0, y, 3.0))
        matrix[:, :3] *= (40.0, 0.5, 6.0)
        placed.append((wall, matrix, [0]))
    grey = Lambertian(curve("wall", 0.3, 0.3, 0.3))
    built = parts_scene(placed, [grey], ground=Lambertian(curve("road", 0.2, 0.2, 0.2)))
    return Renderer(
        built,
        small_camera(2, 2, 1.5, projection="orthographic"),
        40.0,
        150.0,
        sky_bases=sky[2],
        settings=settings(seed=seed, max_depth=12, samples_per_batch=1024, **kw),
    )


def radiance(sky, block, offset: float = 0.0) -> np.ndarray:
    """Radiance at 550 nm (the second wavelength of the block) under the sky."""
    sun, coefficients, _ = sky
    sky_light = np.einsum("brc,b->rc", block.k_sky[..., 1], coefficients[:, 0])
    return block.k_dir[..., 1] * sun + sky_light + offset


def radiances(sky, spp: int, renders: int) -> np.ndarray:
    """``(renders, pixels)`` radiance at 550 nm from independent seeds."""
    out = []
    for seed in np.random.SeedSequence([5, spp]).generate_state(renders):
        renderer = canyon(sky, int(seed), samples_per_pixel=spp)
        (tile,) = renderer.tiles()
        out.append(radiance(sky, tile.transfer(WL[:2])).ravel())
    return np.stack(out)


def relative_noise(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values.var(0, ddof=1) / values.mean(0) ** 2)))


@pytest.mark.slow
def test_noise_falls_with_the_samples_and_the_mean_stays(sky, monkeypatch):
    few, many = radiances(sky, 64, 40), radiances(sky, 4096, 24)
    # independent samples would fall as sqrt(64); a floor from linked nets does not
    ratio = relative_noise(few) / relative_noise(many)
    assert ratio > 7.0, ratio

    class Random:
        def __init__(self, key, pixels, samples, net):
            self.rng = np.random.default_rng([key, net])

        def points(self, pixel, sample):
            return self.rng.random((len(pixel), 2), dtype=np.float32)

    monkeypatch.setattr(tracer, "ScrambledNet", Random)
    # independent points have no order: no blocks to link, and a split draws afresh
    monkeypatch.setattr(tracer, "link_blocks", lambda *_: None)
    monkeypatch.setattr(
        tracer, "nested_points", lambda net, pixel, sample, *_: net.points(pixel, sample)
    )
    plain = radiances(sky, 4096, 24)
    for mine in (few, many):
        error = np.sqrt(mine.var(0, ddof=1) / len(mine) + plain.var(0, ddof=1) / len(plain))
        assert np.all(np.abs(mine.mean(0) - plain.mean(0)) < 5 * error)


def estimated_and_observed(sky, spp: int, renders: int, **kw) -> tuple:
    """Per pixel: the estimate (root mean square over renders) and the renders' own scatter."""
    sun, coefficients, _ = sky
    offset = 0.01  # path radiance: it lowers the relative noise
    images, estimates = [], []
    for seed in np.random.SeedSequence(8).generate_state(renders):
        renderer = canyon(sky, int(seed), samples_per_pixel=spp, noise_wavelength_nm=(550.0,), **kw)
        (tile,) = renderer.tiles()
        images.append(radiance(sky, tile.transfer(WL[:2]), offset))
        error = relative_standard_error(tile.noise, sun=sun, sky=coefficients, offset=offset)
        estimates.append(error[..., 0])
    images, estimates = np.stack(images), np.stack(estimates)
    return np.sqrt((estimates**2).mean(0)), images.std(0, ddof=1) / images.mean(0)


def test_sub_nets_calibrate_the_estimate(sky):
    estimated, observed = estimated_and_observed(sky, 64, 200, noise_sub_nets=True)
    # 200 renders: the observed scatter is good to 5 %, the root mean square estimate better
    assert np.all(np.abs(estimated / observed - 1) < 0.2), estimated / observed


def test_the_default_estimate_reads_close_over_a_sunlit_region() -> None:
    """Sunlit ground between two walls, whose noise is from the sky's and the next direction:
    the root mean square of the estimate over 144 pixels and 48 renders reads 1.35 times the
    scatter of those renders with the noise groups linked, and 2.1 times without, so this
    fails if the linking is lost."""
    walls = [
        (box_mesh(), transform_matrix((0.0, y, 1.0), (0, 0, 0), (40.0, 0.4, 2.0)), [0])
        for y in (-3.0, 3.0)
    ]
    built = parts_scene(
        walls,
        [Lambertian(curve("w", 0.5, 0.5, 0.5))],
        Lambertian(curve("g", 0.3, 0.3, 0.3)),
    )
    images, estimates = [], []
    for seed in np.random.SeedSequence(8).generate_state(48):
        renderer = Renderer(
            built,
            small_camera(12, 12, 0.25),
            30.0,
            90.0,
            sky_bases=[IsotropicSky()],
            settings=settings(seed=int(seed), samples_per_pixel=64, noise_wavelength_nm=(550.0,)),
        )
        (tile,) = renderer.tiles()
        assert np.all(tile.truth.shadow_fraction == 0)
        k = tile.transfer(WL[:2])
        images.append(0.3 * k.k_dir[..., 0] + 0.1 * k.k_sky[0][..., 0] + 0.01)
        error = relative_standard_error(tile.noise, sun=[0.3], sky=[[0.1]], offset=0.01)
        estimates.append(error[..., 0])
    images, estimates = np.stack(images), np.stack(estimates)
    observed = images.std(0, ddof=1) / images.mean(0)
    ratio = np.median(np.sqrt((estimates**2).mean(0))) / np.median(observed)
    assert 0.8 < ratio < 1.7, ratio


@pytest.mark.parametrize("spp", [1, 7, 64])
def test_the_image_is_the_same_bytes_with_and_without_the_estimate(sky, spp):
    def one(**kw):
        (tile,) = canyon(sky, 3, samples_per_pixel=spp, **kw).tiles()
        block = tile.transfer(WL)
        layers = [getattr(tile.truth, f.name) for f in fields(tile.truth)]
        return tile, [np.asarray(a).tobytes() for a in (block.k_dir, block.k_sky, *layers)]

    with_noise, a = one(noise_wavelength_nm=(450.0, 850.0))
    without, b = one()
    assert a == b
    assert without.noise is None
    assert (with_noise.noise is None) == (spp < 4)


def test_the_groups_add_up_to_the_image(sky):
    for spp, weights in ((16, [1, 1, 1, 1]), (7, [2, 2, 2, 1])):  # 7: unequal groups
        renderer = canyon(sky, 3, samples_per_pixel=spp, noise_wavelength_nm=(450.0, 850.0))
        (tile,) = renderer.tiles()
        block, noise = tile.transfer(WL), tile.noise
        for groups, image in ((noise.k_dir, block.k_dir), (noise.k_sky, block.k_sky)):
            pooled = np.average(groups, axis=0, weights=weights)
            np.testing.assert_allclose(pooled, image[..., [0, 2]], rtol=1e-5, atol=1e-7)


def test_missed_pixels_have_no_noise_value(sky):
    renderer = canyon(sky, 1, samples_per_pixel=4, noise_wavelength_nm=(550.0,))
    (tile,) = renderer.tiles()
    assert not tile.missed.any()
    error = relative_standard_error(tile.noise, sun=[0.0], sky=np.zeros((len(sky[2]), 1)))
    assert np.isnan(error).all()  # no light at all: no relative figure


def is_a_net(points: np.ndarray) -> bool:
    """One point in every dyadic box of area 1 over their number: a (0, m, 2)-net."""
    count = len(points)
    for log_x in range(count.bit_length()):
        x = 1 << log_x
        cell = (points * (x, count // x)).astype(int)
        if len(np.unique(cell, axis=0)) != count:
            return False
    return True


@pytest.mark.parametrize("spp", [4, 16, 64, 256])
def test_each_noise_group_is_a_net_over_the_pixel(spp):
    net = ScrambledNet(2, np.arange(20), spp, 0)
    for p in range(20):
        pixel, sample = np.full(spp, p), np.arange(spp)
        group = tracer.noise_groups(net, pixel, sample, 4, spp)
        assert np.array_equal(np.bincount(group), np.full(4, spp // 4))
        points = net.points(pixel, sample)
        assert is_a_net(points)
        assert all(is_a_net(points[group == g]) for g in range(4))


def test_other_sample_counts_group_by_sample_number():
    net = ScrambledNet(2, np.arange(1), 7, 0)
    sample = np.arange(7)
    group = tracer.noise_groups(net, np.zeros(7, int), sample, 4, 7)
    assert np.array_equal(group, sample % 4)


def test_the_estimate_is_close_in_pixels_cut_by_a_shadow_edge():
    """A wall's shadow across the pixels, its edge tilted to the pixel grid. The noise there
    is from where in the pixel the samples land, which the groups can show. Grouped by sample
    number the estimate read 2.9 times the true error here."""
    wall = box_mesh()
    matrix = transform_matrix((0.0, 3.0, 3.0), (0.0, 0.0, 30.0))
    matrix[:, :3] *= (40.0, 0.5, 6.0)
    grey = Lambertian(curve("wall", 0.3, 0.3, 0.3))
    built = parts_scene(
        [(wall, matrix, [0])], [grey], ground=Lambertian(curve("road", 0.2, 0.2, 0.2))
    )
    images, estimates = [], []
    for seed in np.random.SeedSequence(9).generate_state(60):
        (tile,) = Renderer(
            built,
            small_camera(12, 12, 1.0, projection="orthographic"),
            40.0,
            30.0,
            settings=settings(
                seed=int(seed), max_depth=1, samples_per_pixel=64, noise_wavelength_nm=(550.0,)
            ),
        ).tiles()
        images.append(tile.transfer(WL[:2]).k_dir[..., 1] + 0.01)  # sun only, path radiance
        error = relative_standard_error(tile.noise, sun=[1.0], sky=np.zeros((1, 1)), offset=0.01)
        estimates.append(error[..., 0])
    images, estimates = np.stack(images), np.stack(estimates)
    cut = (tile.truth.shadow_fraction > 0.1) & (tile.truth.shadow_fraction < 0.9)
    assert cut.sum() >= 10
    observed = images.std(0, ddof=1) / images.mean(0)
    ratio = np.median(np.sqrt((estimates**2).mean(0))[cut] / observed[cut])
    # 60 renders: the observed scatter of one pixel is good to 9 %
    assert 0.8 < ratio < 2.2, ratio
