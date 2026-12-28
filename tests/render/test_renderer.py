import math

import numpy as np
import pytest
from tests.render.render_helpers import (
    WL,
    curve,
    parts_scene,
    plane,
    renders,
    settings,
    small_camera,
    z_of_means,
)
from validation.l1 import cases
from validation.l1.path_histories import PathHistoryRenderer
from validation.l1.radiometry import gradient_sky

from orss.errors import RenderError
from orss.render.materials import Lambertian, constant_curve
from orss.render.renderer import Renderer, RenderSettings, transfer_grid

#: these tests are about the Python tracer
pytestmark = pytest.mark.usefixtures("python_tracer")

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

RHO = curve("rho", 0.2, 0.5, 0.8)


def _plate(rho=RHO, sun=30.0, camera=None, **kw):
    scene = parts_scene([(*plane(100, 0.0), [0])], [Lambertian(rho)])
    return Renderer(scene, camera or small_camera(), sun, 140.0, settings=settings(**kw))


def test_a_plate_is_exact_and_labelled():
    renderer = _plate()
    (tile,) = renderer.tiles()
    block = tile.transfer(WL)
    rho = RHO.evaluate(WL)
    np.testing.assert_allclose(
        block.k_dir, rho * math.cos(math.radians(30)) / math.pi + 0 * block.k_dir, rtol=1e-6
    )
    np.testing.assert_allclose(block.k_sky[0], rho + 0 * block.k_dir, rtol=1e-6)
    truth = tile.truth
    labels = renderer.labels
    assert labels.instances == {0: "ground"}
    assert len(labels.materials) == 2
    assert np.all(truth.instance_id == 1)
    assert np.all(truth.class_id == 0)
    assert np.all(truth.material_id == labels.materials.index("material_0"))
    np.testing.assert_allclose(truth.material_abundance.sum(-1), 1.0)
    np.testing.assert_allclose(truth.shadow_fraction, 0.0)
    np.testing.assert_allclose(truth.height_m, 0.0, atol=1e-6)


def test_exact_zero_reflectance_and_new_spectra_without_tracing():
    renderer = _plate(curve("zero", 0.0, 0.0, 0.0))
    (tile,) = renderer.tiles()
    block = tile.transfer(WL)
    assert not block.k_dir.any()
    assert not block.k_sky.any()
    table = np.full((len(renderer.labels.spectra), 2), 0.25)
    again = tile.transfer([500.0, 600.0], table)
    np.testing.assert_allclose(again.k_sky[0], 0.25, rtol=1e-6)
    with pytest.raises(RenderError, match="wavelengths"):
        tile.transfer([500.0, 600.0], np.ones((2, 3)))


def test_wavelengths_outside_a_material_are_never_silently_missing():
    (tile,) = _plate().tiles()
    with pytest.raises(RenderError, match="no value from 400 to 2500"):
        tile.transfer([400.0, 450.0, 2500.0])
    tile.renderer.required_nm = (450.0, 850.0)
    block = tile.transfer([400.0, 450.0, 2500.0])
    assert np.isnan(block.k_dir[..., [0, 2]]).all()
    assert np.isfinite(block.k_dir[..., 1]).all()
    assert "outside what the sensor" in tile.renderer.provenance()["issues"][0]


def test_tiles_are_independent_of_order_and_workers():
    camera = small_camera(10, 13, 0.5)
    one = renders(lambda s: _plate(camera=camera, tile_size=4, seed=s), 1, 11)
    two = renders(lambda s: _plate(camera=camera, tile_size=4, seed=s, workers=3), 1, 11)
    np.testing.assert_array_equal(one[0], two[0])
    np.testing.assert_array_equal(one[1], two[1])
    renderer = _plate(camera=camera, tile_size=4)
    assert len(renderer.blocks()) == 12
    assert renderer.blocks()[-1] == (8, 12, 2, 1)
    assert [b.shape for b in renderer.transfer_blocks(WL)][-1] == (2, 1)


def test_provenance_records_what_changes_the_noise():
    record = _plate(tile_size=7).provenance()
    assert record["settings"]["tile_size"] == 7
    assert record["intersector"] == "embree"
    assert record["sky"][0]["name"] == "isotropic"
    assert record["spectra"]


def test_pixels_that_see_the_sky_are_missing():
    # a very wide perspective camera: the top rows look above the horizon
    camera = small_camera(8, 8, 200.0, altitude_m=100.0, view_zenith_deg=60.0)
    scene = parts_scene([(*plane(1, 0.5), [0])], [Lambertian(RHO)], Lambertian(RHO))
    (tile,) = Renderer(scene, camera, 30.0, 0.0, settings=settings()).tiles()
    block = tile.transfer(WL)
    assert tile.missed.any()
    assert not tile.missed.all()
    assert np.isnan(block.k_dir[tile.missed]).all()
    assert np.isfinite(block.k_dir[~tile.missed]).all()


def test_orbital_altitude_and_kilometre_coordinates_keep_their_precision():
    """A 2 cm object 3 km and 7 km from the origin, seen from 800 km, shades exactly."""
    east, north = 3000.0, -7000.0
    scene = parts_scene(
        [(*plane(3.0, 0.02, at=(east, north)), [0])], [Lambertian(RHO)], Lambertian(RHO)
    )
    camera = small_camera(8, 8, 0.5, altitude_m=8.0e5, target_m=(east, north, 0.0))
    # one reflection, so that light bouncing between the plate and the ground is left out
    (tile,) = Renderer(scene, camera, 80.0, 90.0, settings=settings(max_depth=1)).tiles()
    block = tile.transfer(WL)
    flat = RHO.evaluate(WL) * math.cos(math.radians(80)) / math.pi
    lit = tile.truth.shadow_fraction == 0
    # no self-shadowing anywhere the plate does not actually shade the ground
    assert lit.sum() >= 56
    np.testing.assert_allclose(block.k_dir[lit], flat + 0 * block.k_dir[lit], rtol=1e-5)
    assert tile.truth.height_m.max() == pytest.approx(0.02, abs=1e-4)


def test_grazing_sun_has_no_shadow_acne():
    scene = parts_scene([(*plane(1000, 0.0), [0])], [Lambertian(RHO)], Lambertian(RHO))
    (tile,) = Renderer(scene, small_camera(16, 16, 30.0), 89.9, 10.0, settings=settings()).tiles()
    assert not tile.truth.shadow_fraction.any()


def test_long_thin_triangles_leave_no_leaks():
    """A roof of slivers 1000 times longer than wide shades the ground without gaps."""
    from orss.render.geometry import TriangleMesh, transform_matrix

    x = np.linspace(-1.0, 1.0, 2001)
    low = np.stack([x, np.full_like(x, -500.0), np.zeros_like(x)], 1)
    high = low + np.array([0.0, 1000.0, 0.0])
    vertices = np.concatenate([low, high])
    i = np.arange(2000)
    faces = np.concatenate(
        [np.stack([i, i + 1, i + 2002], 1), np.stack([i, i + 2002, i + 2001], 1)]
    )
    roof = TriangleMesh(vertices, faces)
    black = Lambertian(constant_curve(0.0))
    scene = parts_scene([(roof, transform_matrix((0, 0, 1.0)), [0])], [black], Lambertian(RHO))
    camera = small_camera(32, 32, 0.05, projection="orthographic", view_zenith_deg=60.0,
                          view_azimuth_deg=90.0, target_m=(0.5, 0.0, 0.0))  # fmt: skip
    # sun overhead: the ground seen beneath the roof's edge is all shaded, the ground beyond
    # the edge all lit. Ground x at each pixel centre, from the camera's own rays:
    (tile,) = Renderer(scene, camera, 0.0, 0.0, settings=settings(samples_per_pixel=64)).tiles()
    rows, cols = np.mgrid[0:32, 0:32] + 0.5
    origin, direction = camera.rays(cols, rows)
    east = origin[..., 0] - origin[..., 2] / direction[..., 2] * direction[..., 0]
    ground = tile.truth.height_m == 0
    under, beyond = ground & (east < 0.9), ground & (east > 1.1)
    assert under.sum() > 100
    assert beyond.sum() > 100
    np.testing.assert_array_equal(tile.truth.shadow_fraction[under], 1.0)
    np.testing.assert_array_equal(tile.truth.shadow_fraction[beyond], 0.0)
    assert tile.truth.shadow_fraction[tile.truth.height_m > 0.999].max() == 0.0


@pytest.mark.parametrize(
    "arguments", [{"sun": 90.0}, {"max_depth": 0}, {"roulette_survival": 0.0}, {"seed": -1}]
)
def test_refusals(arguments):
    with pytest.raises(RenderError):
        _plate(**arguments)
    with pytest.raises(RenderError):
        transfer_grid(500, 400)


def test_sky_bases_must_start_isotropic():
    with pytest.raises(RenderError, match="isotropic"):
        Renderer(parts_scene([], []), small_camera(), 30, 0, [gradient_sky(90)])


def test_transfer_grid_ends_exactly_on_both_ends():
    grid = transfer_grid(380.0, 2501.0, 5.0)
    assert grid[0] == 380
    assert grid[-1] == 2501
    assert np.diff(grid).max() <= 5 + 1e-9


def test_roulette_off_and_truncation_reported():
    white = curve("white", 1.0, 1.0, 1.0)
    scene = parts_scene(
        [(*plane(20, 0.0), [0]), (*plane(20, 1.0), [0])], [Lambertian(white)], Lambertian(white)
    )
    camera = small_camera(4, 4, 0.5, altitude_m=0.5)
    on = RenderSettings(samples_per_pixel=16, max_depth=8, roulette_from=1)
    off = RenderSettings(samples_per_pixel=16, max_depth=8, roulette_survival=1.0)
    (a,) = Renderer(scene, camera, 10, 0, settings=on).tiles()
    (b,) = Renderer(scene, camera, 10, 0, settings=off).tiles()
    assert b.truncated_fraction > 0.5 > a.truncated_fraction
    assert b.vertices_per_path > a.vertices_per_path


@pytest.mark.parametrize("case_name", ["shadow_edge", "panel_mosaic", "sloped_receiver"])
def test_stratified_pixels_agree_with_independent_ones_in_the_mean(case_name):
    """Production stratifies the pixel positions; validation does not. Same expectation."""
    case = getattr(cases, case_name)()
    out = []
    for stratify, entropy in ((True, 71), (False, 72)):
        renderer = PathHistoryRenderer(samples=16, stratify_pixels=stratify)
        got = [renderer(case, s) for s in np.random.SeedSequence(entropy).spawn(48)]
        out.append((np.stack([t.k_dir_per_sr for t in got]), np.stack([t.k_sky for t in got])))
    for a, b in zip(*out, strict=True):
        image_axes = tuple(range(a.ndim - 3, a.ndim - 1))
        assert np.abs(z_of_means(a.mean(image_axes), b.mean(image_axes))).max() < 5
        # pixels: leave out slivers that 16 x 48 paths cannot be expected to sample
        z = z_of_means(a, b)
        steady = (a.std(0) > 0) & (b.std(0) > 0)
        assert np.abs(z[steady]).max(initial=0) < 5.5
