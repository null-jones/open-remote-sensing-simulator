"""Images of many tiles: everything in its place, repeatable, and independent between tiles."""

import math
from dataclasses import replace

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, plane, settings, small_camera
from tests.render.test_scene import box, scene

from orss.atmosphere.model import IsotropicSky
from orss.atmosphere.sky import TabulatedSky
from orss.render.assembly import EnvironmentAccumulator
from orss.render.camera import Camera
from orss.render.materials import Lambertian
from orss.render.renderer import Renderer, RenderSettings, estimate_render, tile_bytes
from orss.render.scene import compile_scene

#: these tests are about the Python tracer

pytest.importorskip("embreex", reason="the 'render' extra is not installed")


def whole(renderer):
    """(K_dir, K_sky, truth layers) of the image, each tile put where it says it belongs."""
    rows, cols = renderer.image_shape
    k_dir = np.full((rows, cols, len(WL)), np.nan)
    k_sky = np.full((len(renderer.sky_bases), rows, cols, len(WL)), np.nan)
    ids = {n: np.full((rows, cols), -9) for n in ("material_id", "class_id", "instance_id")}
    ids |= {n: np.full((rows, cols), np.nan) for n in ("shadow_fraction", "height_m")}
    ids |= {
        "material_abundance": np.full((rows, cols, len(renderer.labels.materials)), np.nan),
        "class_abundance": np.full((rows, cols, len(renderer.labels.classes)), np.nan),
    }
    if renderer.settings.noise_wavelength_nm:
        ids["noise_k_dir"] = np.full((rows, cols, len(WL)), np.nan)
    for tile in renderer.tiles():
        block = tile.transfer(WL)
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        k_dir[r : r + h, c : c + w] = block.k_dir
        k_sky[:, r : r + h, c : c + w] = block.k_sky
        for name, layer in ids.items():
            if name == "noise_k_dir":
                layer[r : r + h, c : c + w] = tile.noise.k_dir.mean(axis=0)
            else:
                layer[r : r + h, c : c + w] = getattr(tile.truth, name)
    return k_dir, k_sky, ids


def test_an_asymmetric_scene_is_in_its_place_across_tiles_with_the_right_names():
    materials = {"zinc": {"reflectance": 0.9}, "asphalt": {"reflectance": 0.1}}
    materials["black"] = {"reflectance": 0.0}
    # names whose sorted order is not the order of the objects
    placed = {  # object: (x, y, material, class, instance)
        "a": (-3.0, 3.0, "zinc", "zebra", 7),
        "b": (0.0, 0.0, "asphalt", "apple", 3),
        "c": (2.5, -2.0, "zinc", "mango", 5),
    }
    objects = {}
    for name, (x, y, material, kind, instance) in placed.items():
        obj = box(x, material, instance)
        obj["transform"] = {"translation_m": [x, y, 0.5]}
        objects[name] = {**obj, "semantic_class": kind}
    compiled = compile_scene(scene(objects, materials, ground="black"))
    renderer = Renderer(
        compiled,
        Camera(16, 16, 0.5, projection="orthographic"),
        45.0,  # the sun in the east: shadows of the 1 m boxes fall 1 m to the west
        90.0,
        settings=RenderSettings(
            samples_per_pixel=4, tile_size=4, workers=4, noise_wavelength_nm=tuple(WL)
        ),
    )
    k_dir, k_sky, ids = whole(renderer)

    labels = renderer.labels
    rows, cols = np.mgrid[:16, :16]
    east, north = (cols + 0.5 - 8) * 0.5, (8 - rows - 0.5) * 0.5  # row 0 is north
    rho = np.zeros((16, 16))
    material_name = np.full((16, 16), "black", dtype=object)
    class_name = np.full((16, 16), "soil", dtype=object)
    instance = np.zeros((16, 16), int)
    height, shadow = np.zeros((16, 16)), np.zeros((16, 16))
    for x, y, material, kind, number in placed.values():
        here = (abs(east - x) < 0.5) & (abs(north - y) < 0.5)
        assert here.sum() == 4
        rho[here] = materials[material]["reflectance"]
        height[here] = 1.0
        shadow[(east > x - 1.5) & (east < x - 0.5) & (abs(north - y) < 0.5)] = 1.0
        material_name[here], class_name[here], instance[here] = material, kind, number
    np.testing.assert_allclose(k_sky[0], rho[..., None] * np.ones(3), rtol=1e-6, atol=1e-12)
    direct = rho[..., None] * math.cos(math.radians(45)) / math.pi * np.ones(3)
    np.testing.assert_allclose(k_dir, direct, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(ids["noise_k_dir"], direct, rtol=1e-6, atol=1e-12)
    assert shadow.sum() == 10  # one box's shadow leaves the image by half
    np.testing.assert_allclose(ids["shadow_fraction"], shadow, atol=1e-6)
    np.testing.assert_allclose(ids["height_m"], height, atol=1e-5)
    for names, expected, layer in (
        (labels.materials, material_name, ids["material_abundance"]),
        (labels.classes, class_name, ids["class_abundance"]),
    ):
        one_hot = np.stack([expected == name for name in names], axis=-1)
        np.testing.assert_allclose(layer, one_hot, atol=1e-6)
    assert np.array_equal(ids["instance_id"], instance)
    assert np.array_equal(np.array(labels.materials, object)[ids["material_id"]], material_name)
    assert np.array_equal(np.array(labels.classes, object)[ids["class_id"]], class_name)


#: brighter towards one side, so its integral is noisy
GRADED = TabulatedSky(0.0, [[1 + math.cos(math.radians(10 * k + 5)) for k in range(36)]] * 13)


def noisy_plate(**kw):
    """A uniform flat plate under a second, graded sky: its K_sky_1 is Monte Carlo noise only."""
    built = parts_scene([(*plane(100, 0.0), [0])], [Lambertian(curve("rho", 0.5, 0.5, 0.5))])
    return Renderer(
        built,
        small_camera(32, 32, 0.25),
        30.0,
        140.0,
        sky_bases=[IsotropicSky(), GRADED],
        settings=settings(**{"tile_size": 16, "seed": 3, **kw}),
    )


@pytest.mark.parametrize("change", [{"workers": 8}, {"memory_budget_bytes": 1}])
def test_workers_and_memory_budget_do_not_change_the_image(change):
    one = whole(noisy_plate(workers=1))
    other = whole(noisy_plate(**change))
    assert np.array_equal(one[0], other[0])
    assert np.array_equal(one[1], other[1])


def test_noise_of_different_tiles_is_uncorrelated():
    noise = whole(noisy_plate())[1][1, :, :, 0]
    tiles = [noise[r : r + 16, c : c + 16].ravel() for r in (0, 16) for c in (0, 16)]
    assert min(t.std() for t in tiles) > 0
    matrix = np.corrcoef(tiles) - np.eye(4)
    assert np.abs(matrix).max() < 5 / math.sqrt(256)  # |z| < 5 for independent pixels


def test_the_budget_sets_the_tiles_in_flight_and_the_estimate_grows_with_wavelengths():
    renderer = noisy_plate(workers=8, memory_budget_bytes=1)
    assert renderer.tiles_in_flight(400) == 1
    names = len(renderer.scene.labels.materials) + len(renderer.scene.labels.classes)
    each = tile_bytes(renderer.settings, 32, 32, 2, 400, truth_names=names)
    # a scene with glass or metal carries a fourth sampling net, two bytes a sample
    pixels = min(renderer.settings.tile_size, 32) ** 2
    with_glass = tile_bytes(renderer.settings, 32, 32, 2, 400, specular=True, truth_names=names)
    assert with_glass - each == 2 * renderer.settings.samples_per_pixel * pixels
    roomy = noisy_plate(workers=8, memory_budget_bytes=3 * each)
    assert roomy.tiles_in_flight(400) == 3
    assert roomy.tiles_in_flight(40_000) == 1
    ample = noisy_plate(workers=8, memory_budget_bytes=5 * each).settings
    few = estimate_render(renderer.scene, renderer.camera, ample, 2, 20)
    many = estimate_render(renderer.scene, renderer.camera, ample, 2, 4000)
    assert few.tiles_in_flight == 4  # the image has four tiles
    alone = estimate_render(renderer.scene, renderer.camera, replace(ample, workers=1), 2, 20)
    assert many.tiles_in_flight == 1
    assert many.peak_bytes > alone.peak_bytes > 0
    assert many.seconds > 0


def test_the_environment_mean_does_not_depend_on_the_chunks(monkeypatch):
    renderer = noisy_plate()
    blocks = list(renderer.transfer_blocks(WL))

    def mean():
        total = EnvironmentAccumulator(renderer.image_shape)
        for block in blocks:
            total.add(block)
        return total.mean_transfer()

    all_at_once = mean()
    monkeypatch.setattr("orss.render.assembly._CHUNK_VALUES", 1)  # one row at a time
    by_rows = mean()
    assert np.array_equal(all_at_once.k_dir, by_rows.k_dir)
    assert np.array_equal(all_at_once.k_sky, by_rows.k_sky)


def test_paths_cut_at_max_depth_are_reported():
    facing = [(*plane(50, 0.0), [0]), (*plane(50, 1.0, rotation=(180, 0, 0)), [0])]
    built = parts_scene(facing, [Lambertian(curve("white", 1.0, 1.0, 1.0))])
    camera = small_camera(4, 4, 0.1, altitude_m=0.5)
    renderer = Renderer(built, camera, 0.0, 0.0, settings=settings(max_depth=6))
    assert not renderer.issues
    list(renderer.tiles())
    (note,) = renderer.issues
    assert "max_depth=6" in note
    assert renderer.provenance()["issues"] == [note]
    open_sky = noisy_plate()
    list(open_sky.tiles())
    assert not open_sky.issues


@pytest.mark.parametrize("radius_m", [0.5])
def test_the_coarsest_spheres_lose_less_than_0_3_per_cent_in_a_white_furnace(radius_m):
    """A white sphere over white ground under a uniform sky is as bright as the sky."""
    white = {"white": {"reflectance": 1.0}}
    obj = {**box(0, "white"), "geometry": {"type": "sphere", "radius_m": radius_m}}
    obj["transform"] = {"translation_m": [0, 0, 2.0]}
    compiled = compile_scene(scene({"ball": obj}, white, ground="white"), gsd_m=100.0)
    ball = compiled.meshes[compiled.instances[0].mesh]
    assert len(ball.faces) == 320  # the coarsest the renderer makes
    losses = []
    # several renders: one spreads by 0.07 % about a loss of 0.2 %, too near the bound
    for seed in np.random.SeedSequence(4).generate_state(8):
        renderer = Renderer(
            compiled,
            Camera(8, 8, radius_m / 4, projection="orthographic"),
            0.0,
            0.0,
            settings=RenderSettings(samples_per_pixel=64, max_depth=60, seed=int(seed)),
        )
        (tile,) = renderer.tiles()
        on_ball = tile.truth.instance_id == 1
        assert on_ball.sum() >= 40
        losses.append(1 - tile.transfer(WL).k_sky[0][on_ball][:, 0].mean())
    loss = np.mean(losses)
    assert -0.001 < loss < 0.003, loss
