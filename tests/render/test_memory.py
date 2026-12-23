"""WP-1.16g: the memory a run needs. The estimate against the measured peak, and tiles that
would not fit traced as smaller ones, to the same picture."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, settings
from tests.render.test_layer_average import compiled, with_lobes

from orss import rust_core
from orss.atmosphere.model import IsotropicSky
from orss.atmosphere.sky import TabulatedSky
from orss.render import renderer as renderer_module
from orss.render import rust_loop
from orss.render.camera import Camera
from orss.render.geometry import box_mesh, plane_mesh, transform_matrix
from orss.render.load import HistoryLoad, Patch, history_load, patches
from orss.render.materials import BiLambertian, Lambertian
from orss.render.renderer import Renderer, estimate_render, pilot_load, tile_bytes
from orss.render.scene import RenderScene

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import tile_memory

GRADED = TabulatedSky(0.0, [[1 + np.cos(np.radians(10 * k + 5)) for k in range(36)]] * 13)


def _leaves() -> RenderScene:
    from tests.render.render_helpers import parts_scene

    rng = np.random.default_rng(4)
    placed = [
        (
            plane_mesh(),
            transform_matrix(
                tuple(rng.uniform([-4, -4, 0.2], [4, 4, 2])),
                tuple(rng.uniform(0, 180, 3)),
                (1.2, 1.2, 1),
            ),
            [i % 3],
        )
        for i in range(120)
    ]
    placed.append((box_mesh(), transform_matrix((0, 1, 0.5), (0, 0, 0), (1, 1, 1)), [3]))
    leaves = [
        BiLambertian(curve(f"r{i}", 0.4, 0.3, 0.2 + 0.1 * i), curve(f"t{i}", 0.3, 0.4, 0.3))
        for i in range(3)
    ]
    materials = [*leaves, Lambertian(curve("b", 0.5, 0.5, 0.5))]
    return parts_scene(placed, materials, Lambertian(curve("g", 0.2, 0.3, 0.4)))


def _traced(scene: RenderScene) -> tuple[Renderer, dict[str, np.ndarray]]:
    renderer = Renderer(
        scene,
        Camera(48, 56, 0.15, view_zenith_deg=15.0, view_azimuth_deg=180.0),
        40.0,
        150.0,
        sky_bases=[IsotropicSky(), GRADED],
        settings=settings(
            seed=9,
            samples_per_pixel=16,
            shadow_splits=4,
            tile_size=48,
            workers=1,
            noise_wavelength_nm=(550.0,),
            surface_reflectance=True,
        ),
    )
    shape = (48, 56)
    out = {
        "dir": np.zeros((*shape, 3), np.float32),
        "sky": np.zeros((2, *shape, 3), np.float32),
        "surface": np.zeros((*shape, 3), np.float32),
        "noise_dir": np.zeros((4, *shape, 1), np.float32),
        "noise_sky": np.zeros((4, 2, *shape, 1), np.float32),
        "shadow": np.zeros(shape, np.float32),
    }
    for tile in renderer.tiles():
        block, truth = tile.transfer(WL), tile.truth
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        at = (slice(r, r + h), slice(c, c + w))
        out["dir"][at] = block.k_dir
        out["sky"][(slice(None), *at)] = block.k_sky
        out["surface"][at] = tile.surface_reflectance(WL)
        assert tile.noise is not None
        out["noise_dir"][(slice(None), *at)] = tile.noise.k_dir
        out["noise_sky"][(slice(None), slice(None), *at)] = tile.noise.k_sky
        out["shadow"][at] = truth.shadow_fraction
    return renderer, out


@pytest.mark.parametrize("loop", ["python", "rust"])
@pytest.mark.parametrize("scene", [_leaves, lambda: with_lobes(compiled(wall=True))])
def test_tiles_split_to_fit_give_the_same_picture(
    scene: Any, loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leaves, and a layered ground with a gloss, a leaf and a mixture: a tile above the limit
    is traced as tiles of 16 px. Surface reflectance, noise estimate and truth are the same to
    the last bit; the transfer to a few units in the last place of float32, because a history's
    spectra are multiplied in the order of the first path that met them, which depends on the
    tile. With ``ORSS_CORE=rust`` the leaves are traced by the core, in small tiles too."""
    if loop == "rust" and rust_core.module() is None:
        pytest.skip("the Rust core is not built")
    monkeypatch.setenv("ORSS_CORE", loop)
    built = scene()
    whole, one = _traced(built)
    assert whole.provenance()["tile_size_px"] == 48
    monkeypatch.setattr(renderer_module, "TILE_LIMIT_BYTES", 1)
    # the core keeps its budget here, so that it is the core that traces the small tiles
    monkeypatch.setattr(Renderer, "_loop_budget", lambda self: 2**31)
    split, other = _traced(built)
    assert split.provenance()["tile_size_px"] == 16
    assert len(split.blocks()) == 12
    # the leaves are within what the core does; the layered ground is the Python tracer's
    assert split.tracer_name == ("python" if split.unsupported else loop)
    assert "tiles_left_to_python_for_memory" not in split.provenance()["tracer"]
    for name, values in one.items():
        if name in ("dir", "sky"):  # 6e-8 is half a unit in the last place; 1.2e-7 was seen
            np.testing.assert_allclose(other[name], values, rtol=5e-7, atol=0, err_msg=name)
        else:
            assert np.array_equal(values, other[name], equal_nan=True), name


def _heavy(renderer: Renderer) -> None:
    """Give ``renderer`` the load of leaves at many samples, without piloting it."""
    load = HistoryLoad(2000.0, 800.0, 200_000, 256, 0.9, 40)
    renderer.history_load = lambda: load  # type: ignore[method-assign]


def _pretend(monkeypatch: pytest.MonkeyPatch, gib: int) -> None:
    pages = gib * 2**30 // 4096
    monkeypatch.setattr(
        renderer_module.os, "sysconf", lambda name: {"SC_PHYS_PAGES": pages}.get(name, 4096)
    )


def test_every_machine_traces_the_same_tiles_and_fewer_at_once_on_a_small_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """6, 8, 16 and 64 GiB pretended: the heavy load's tiles have one size, no more are in
    flight than fit a quarter of the memory (one at least), and a split render has the same
    bytes."""
    renderer = Renderer(
        _leaves(),
        Camera(512, 512, 0.02),
        40.0,
        150.0,
        settings=settings(samples_per_pixel=64, tile_size=128, workers=8),
    )
    _heavy(renderer)
    sides, in_flight = set(), []
    for gib in (6, 8, 16, 64):
        _pretend(monkeypatch, gib)
        side = renderer.tile_size(200)
        sides.add(side)
        count = renderer.tiles_in_flight(200)
        in_flight.append(count)
        budget = renderer_module.memory_budget(renderer.settings)
        assert count == 1 or count * renderer.tile_memory((0, 0, side, side), 200) <= budget
    assert len(sides) == 1
    assert sides.pop() < 128
    assert in_flight == sorted(in_flight)

    monkeypatch.setattr(renderer_module, "TILE_LIMIT_BYTES", 1)
    traced = []
    for gib in (6, 8, 16, 64):
        _pretend(monkeypatch, gib)
        made, out = _traced(_leaves())
        traced.append((made.provenance()["tile_size_px"], {k: v.tobytes() for k, v in out.items()}))
    assert all(t == traced[0] for t in traced)


def test_the_estimate_of_the_tiles_follows_the_renderer() -> None:
    renderer = Renderer(
        _leaves(),
        Camera(256, 256, 0.04),
        40.0,
        150.0,
        settings=settings(samples_per_pixel=64, tile_size=128, workers=8),
    )
    _heavy(renderer)
    load = renderer.history_load()
    estimate = estimate_render(
        renderer.scene, renderer.camera, renderer.settings, 1, 200, histories=load
    )
    side = renderer.tile_size(200)
    in_flight = renderer.tiles_in_flight(200)
    assert estimate.tiles_in_flight == in_flight
    assert estimate.peak_bytes >= in_flight * renderer.tile_memory((0, 0, side, side), 200)


def test_a_small_tile_is_not_piloted() -> None:
    renderer = Renderer(_leaves(), Camera(32, 32, 0.2), 40.0, 150.0, settings=settings())
    assert renderer.history_load() is None
    assert renderer.tile_memory((0, 0, 32, 32), 3) == tile_bytes(renderer.settings, 32, 32, 1, 3)


def test_the_pilot_takes_the_densest_patches_and_extrapolates_histories() -> None:
    """16 patches of 16 pixels, eight of them dense: per-pixel figures are the dense ones, and
    histories that double with the pixels grow as their power one."""
    found = [
        Patch(
            16,
            1600 if i < 8 else 160,
            800 if i < 8 else 80,
            np.arange(10 * i, 10 * i + 10, dtype=np.uint64),
            5,
        )
        for i in range(16)
    ]
    load = history_load(found)
    assert load.pairs_per_pixel == 50.0
    assert load.records_per_pixel == 100.0
    assert (load.histories, load.pilot_pixels, load.width) == (160, 256, 5)
    assert load.growth == pytest.approx(1.0, abs=1e-12)
    assert len(patches(512, 512, 64)) == 16
    assert patches(512, 512, 1024)[0][2:] == (2, 2)
    assert patches(3, 3, 64) == [(0, 0, 3, 3)]


def _check(name: str) -> None:
    """``name``'s estimate is at least 0.9 of its measured peak. The upper bound is loose: the
    allocators of macOS, where the model was fitted, and Linux differ, and these tiles are
    small."""
    found = tile_memory.measured(name)
    assert found["estimate"] >= 0.9 * found["peak"], found
    assert found["estimate"] <= 3.5 * found["peak"], found


@pytest.mark.parametrize("name", ["small_colours", "small_leaves", "small_splits"])
def test_the_estimate_holds_against_the_measured_peak(name: str) -> None:
    _check(name)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["colours400", "bases9_noise3", "leaves64", "splits16"])
def test_the_estimate_holds_for_large_tiles(name: str) -> None:
    _check(name)


def test_a_pilot_is_the_same_wherever_it_is_made() -> None:
    """Planning pilots without the sky's bases and with a seed of zero, a render with both: what
    is kept with the scene must be what the render would have found by itself."""
    camera = Camera(64, 64, 0.2)
    planned = pilot_load(_leaves(), camera, 40.0, 150.0, settings(tile_size=64), 2)
    rendered = Renderer(
        _leaves(),
        camera,
        40.0,
        150.0,
        sky_bases=(IsotropicSky(), GRADED),
        settings=settings(tile_size=64, seed=11, surface_reflectance=True),
        sun_angular_radius_deg=0.27,
    )
    assert planned is not None
    assert rendered.history_load() == planned


@pytest.mark.parametrize("loop", ["python", "rust"])
def test_the_estimate_counts_the_cores_copy_of_the_scene(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the Rust loop chosen the estimate is larger by :func:`rust_loop.scene_copy_bytes`."""
    if rust_core.module() is None:
        pytest.skip("the Rust core is not built")
    scene, camera = _leaves(), Camera(32, 32, 0.2)
    monkeypatch.setenv("ORSS_CORE", "python")
    without = estimate_render(scene, camera, settings(), 1, 3).peak_bytes
    monkeypatch.setenv("ORSS_CORE", loop)
    found = estimate_render(scene, camera, settings(), 1, 3).peak_bytes
    copy = rust_loop.scene_copy_bytes(scene.geometry(np.zeros(3)), scene.materials.textures)
    assert copy > 0
    assert found - without == (copy if loop == "rust" else 0)
