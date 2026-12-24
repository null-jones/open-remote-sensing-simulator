"""WP-1.10h: a camera hit that gets no direct sun is followed several ways.

Oracles: a closed form for a point in full shadow beside a long wall, the same renderer without
the split (the same expectation), and the split's own promise that nothing else moves.
"""

from __future__ import annotations

import tracemalloc
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, plane, settings, small_camera
from tests.render.test_specular import metal, white

from orss.atmosphere.model import IsotropicSky
from orss.atmosphere.sky import TabulatedSky
from orss.render import tracer
from orss.render.geometry import box_mesh, transform_matrix
from orss.render.materials import BiLambertian, Lambertian
from orss.render.renderer import (
    HISTORY_LIMIT_BYTES,
    Renderer,
    RenderSettings,
    _buffer_bytes,
    tile_bytes,
)

H_M, RHO, WALL_RHO, SUN_ZENITH = 4.0, 0.4, 0.8, 60.0
#: brighter towards one side: a second sky basis
GRADED = TabulatedSky(0.0, [[1 + np.cos(np.radians(10 * k + 5)) for k in range(36)]] * 13)


def _render(renderer: Renderer) -> dict[str, np.ndarray]:
    out: dict[str, Any] = {}
    out["dir"] = np.zeros((*renderer.image_shape, len(WL)))
    out["sky"] = np.zeros((len(renderer.sky_bases), *renderer.image_shape, len(WL)))
    truth: dict[str, list[tuple[Any, np.ndarray]]] = {}
    for tile in renderer.tiles():
        block = tile.transfer(WL)
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        out["dir"][r : r + h, c : c + w] = block.k_dir
        out["sky"][:, r : r + h, c : c + w] = block.k_sky
        for name in (
            "shadow_fraction",
            "height_m",
            "instance_id",
            "material_abundance",
            "class_abundance",
        ):
            truth.setdefault(name, []).append(((r, h, c, w), np.asarray(getattr(tile.truth, name))))
    for name, pieces in truth.items():
        rows, cols = renderer.image_shape
        whole = np.zeros((rows, cols, *pieces[0][1].shape[2:]), pieces[0][1].dtype)
        for (r, h, c, w), values in pieces:
            whole[r : r + h, c : c + w] = values
        out[name] = whole
    return out


def _wall(splits: int, seed: int) -> Renderer:
    """Ground north of a long wall that stands between it and the sun (in the south)."""
    built = parts_scene(
        [(box_mesh(), transform_matrix((0.0, -1.0, H_M / 2), (0, 0, 0), (2000.0, 2.0, H_M)), [0])],
        [Lambertian(curve("w", WALL_RHO, WALL_RHO, WALL_RHO))],
        Lambertian(curve("g", RHO, RHO, RHO)),
    )
    camera = small_camera(8, 8, 0.02, target_m=(0.0, 1.0, 0.0))
    return Renderer(
        built,
        camera,
        SUN_ZENITH,
        180.0,
        settings=settings(seed=seed, samples_per_pixel=16, max_depth=2, shadow_splits=splits),
    )


@pytest.mark.parametrize("splits", [1, 4, 16])
def test_full_shadow_beside_a_long_wall_has_its_closed_form(splits: int) -> None:
    """With two vertices to a path a point ``y`` north of the wall gets no sun at all, and from
    the uniform sky ``rho ((1 - F) + rho_w F / 2)``: the wall fills
    ``F = (1 - y / sqrt(y^2 + H^2)) / 2`` of the cosine-weighted hemisphere, and its unlit face
    sees half the sky. |z| < 5 of the image mean over 24 renders, and within 0.5 %."""
    found = [_render(_wall(splits, int(s))) for s in np.random.SeedSequence(11).generate_state(24)]
    assert all(np.all(f["shadow_fraction"] == 1) for f in found)
    assert all(np.all(f["dir"] == 0) for f in found)
    y = 1.0 + (np.arange(8) - 3.5) * 0.02
    view = (1 - y / np.hypot(y, H_M)).mean() / 2
    exact = RHO * ((1 - view) + WALL_RHO * view / 2)
    means = np.array([f["sky"][0].mean(axis=(0, 1)) for f in found])
    error = means.std(0, ddof=1) / np.sqrt(len(means))
    assert np.abs((means.mean(0) - exact) / error).max() < 5
    assert means.mean(0) == pytest.approx(np.full(len(WL), exact), rel=5e-3, abs=0)


def _yard(splits: int, seed: int) -> Renderer:
    """A wall's shadow over ground, a canopy of leaves half over each, a panel."""
    built = parts_scene(
        [
            (box_mesh(), transform_matrix((0.0, -2.0, 1.0), (0, 0, 0), (12.0, 0.4, 2.0)), [0]),
            (*plane(1.6, 0.8, at=(-1.5, -0.6)), [1]),
            (*plane(1.2, 0.3, rotation=(25.0, 0.0, 30.0), at=(1.5, 0.3)), [0]),
        ],
        [
            Lambertian(curve("w", 0.7, 0.6, 0.5)),
            BiLambertian(curve("lr", 0.05, 0.12, 0.5), curve("lt", 0.03, 0.1, 0.45)),
        ],
        Lambertian(curve("g", 0.2, 0.3, 0.4)),
    )
    camera = small_camera(16, 16, 0.3)
    return Renderer(
        built,
        camera,
        50.0,
        180.0,
        sky_bases=[IsotropicSky(), GRADED],
        settings=settings(seed=seed, samples_per_pixel=16, shadow_splits=splits),
    )


def _regions(one: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    shadow = one["shadow_fraction"]
    leaves = one["instance_id"] == 2
    return {
        "sunlit": (shadow == 0) & ~leaves,
        "penumbra": (shadow > 0) & (shadow < 1) & ~leaves,
        "shadow": (shadow == 1) & ~leaves,
        "vegetation": leaves,
    }


@pytest.mark.parametrize("splits", [4, 16])
def test_the_mean_is_that_without_the_split(splits: int) -> None:
    """|z| < 5 of the mean of each region, band and light over 24 renders each, seeds from
    two entropies; and the shadow is less noisy."""
    regions = _regions(_render(_yard(1, 1)))
    assert all(mask.sum() >= 4 for mask in regions.values())
    mine = [_render(_yard(splits, int(s))) for s in np.random.SeedSequence(21).generate_state(24)]
    plain = [_render(_yard(1, int(s))) for s in np.random.SeedSequence(22).generate_state(24)]
    for name, mask in regions.items():
        for values in ("dir", "sky"):
            a = np.array([np.moveaxis(f[values], (-3, -2), (0, 1))[mask].mean(0) for f in mine])
            b = np.array([np.moveaxis(f[values], (-3, -2), (0, 1))[mask].mean(0) for f in plain])
            error = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / len(a))
            z = (a.mean(0) - b.mean(0)) / np.maximum(error, 1e-9)
            assert np.abs(z).max() < 5, (name, values, z)
    shadow = regions["shadow"]
    spread = [
        np.median(np.std([f["sky"][0][shadow] for f in found], axis=0)) for found in (mine, plain)
    ]
    assert spread[0] < 0.7 * spread[1]


def test_linked_noise_groups_leave_the_mean_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    """Which samples' points are stratified together does not change what they average to:
    |z| < 5 of the mean of each region, band and light, linked against unlinked, over 24
    renders each with seeds from two entropies."""
    regions = _regions(_render(_yard(1, 1)))
    mine = [_render(_yard(4, int(s))) for s in np.random.SeedSequence(31).generate_state(24)]
    monkeypatch.setattr(tracer, "link_blocks", lambda *args: None)
    plain = [_render(_yard(4, int(s))) for s in np.random.SeedSequence(32).generate_state(24)]
    for name, mask in regions.items():
        for values in ("dir", "sky"):
            a = np.array([np.moveaxis(f[values], (-3, -2), (0, 1))[mask].mean(0) for f in mine])
            b = np.array([np.moveaxis(f[values], (-3, -2), (0, 1))[mask].mean(0) for f in plain])
            error = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / len(a))
            z = (a.mean(0) - b.mean(0)) / np.maximum(error, 1e-9)
            assert np.abs(z).max() < 5, (name, values, z)


@pytest.mark.parametrize("splits", [2, 16])
def test_sunlit_pixels_and_truth_do_not_change(splits: int) -> None:
    """A sample that sees the sun draws the same numbers with and without the split, and the
    truth is counted once for each camera sample, whatever it is followed by."""
    one, more = _render(_yard(1, 5)), _render(_yard(splits, 5))
    for name in one:
        if name not in ("dir", "sky"):
            assert np.array_equal(one[name], more[name]), name
    lit = one["shadow_fraction"] == 0
    assert lit.any()
    assert more["dir"][lit] == pytest.approx(one["dir"][lit], rel=1e-6, abs=1e-7)
    assert more["sky"][:, lit] == pytest.approx(one["sky"][:, lit], rel=1e-6, abs=1e-7)
    assert not np.allclose(more["sky"][:, ~lit], one["sky"][:, ~lit])


def test_the_setting_is_checked_and_counted() -> None:
    with pytest.raises(Exception, match="shadow_splits"):
        RenderSettings(shadow_splits=3)
    few, many = RenderSettings(shadow_splits=4), RenderSettings(shadow_splits=16)
    assert tile_bytes(many, 64, 64, 8, 100) > tile_bytes(few, 64, 64, 8, 100)
    assert RenderSettings().shadow_splits == 4


def _metalled(splits: int, seed: int, **kw: Any) -> Renderer:
    """The wall with rough metal in its shadow and in the sun, and a mirror-smooth sheet."""
    built = parts_scene(
        [
            (box_mesh(), transform_matrix((0.0, -2.0, 1.0), (0, 0, 0), (12.0, 0.4, 2.0)), [0]),
            (*plane(1.6, 0.8, at=(-1.2, -0.4)), [1]),
            (*plane(1.6, 0.2, at=(1.2, 1.2)), [2]),
        ],
        [Lambertian(curve("w", 0.7, 0.6, 0.5)), metal("steel-like", 0.3), white(0.0)],
        Lambertian(curve("g", 0.2, 0.3, 0.4)),
    )
    return Renderer(
        built,
        small_camera(12, 12, 0.35),
        50.0,
        180.0,
        settings=settings(seed=seed, samples_per_pixel=16, shadow_splits=splits, **kw),
    )


def test_glass_and_metal_keep_their_mean_and_do_not_depend_on_tiles() -> None:
    """With Fresnel surfaces (whose sun is a disc with its own numbers) in shadow and in the
    sun: |z| < 5 of each region's mean against no split, over 24 renders each, and the same
    image from small tiles (the last bits may differ)."""
    whole = _render(_metalled(4, 3))
    tiled = _render(_metalled(4, 3, tile_size=5, samples_per_batch=3))
    for name in ("dir", "sky"):
        assert tiled[name] == pytest.approx(whole[name], rel=1e-5, abs=1e-6), name
    shadow = whole["shadow_fraction"]
    mine = [_render(_metalled(4, int(s))) for s in np.random.SeedSequence(41).generate_state(24)]
    plain = [_render(_metalled(1, int(s))) for s in np.random.SeedSequence(42).generate_state(24)]
    for mask in (shadow == 0, shadow == 1, (whole["instance_id"] == 2)):
        assert mask.sum() >= 4
        for values in ("dir", "sky"):
            a = np.array([np.moveaxis(f[values], (-3, -2), (0, 1))[mask].mean(0) for f in mine])
            b = np.array([np.moveaxis(f[values], (-3, -2), (0, 1))[mask].mean(0) for f in plain])
            error = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / len(a))
            z = (a.mean(0) - b.mean(0)) / np.maximum(error, 1e-9 + 1e-4 * np.abs(b.mean(0)))
            assert np.abs(z).max() < 5, (values, z)


@pytest.mark.parametrize(("side", "samples", "splits"), [(48, 16, 1), (48, 16, 16), (8, 4096, 4)])
def test_the_memory_estimate_holds_when_every_hit_is_split(
    side: int, samples: int, splits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tile wholly in shadow (under a roof wider than the view), and one with many samples:
    Python's peak allocation while tracing it (tracemalloc; NumPy's arrays are counted) is
    within ``tile_bytes``, and the estimate is no more than four times it."""
    # tracemalloc sees only the Python tracer's arrays, not what the core allocates
    monkeypatch.setenv("ORSS_CORE", "python")
    built = parts_scene(
        [(box_mesh(), transform_matrix((0.0, -30.0, 40.0), (0, 0, 0), (400.0, 2.0, 80.0)), [0])],
        [Lambertian(curve("w", 0.5, 0.5, 0.5))],
        Lambertian(curve("g", 0.3, 0.3, 0.3)),
    )
    renderer = Renderer(
        built,
        small_camera(side, side, 0.3),
        50.0,
        180.0,
        settings=settings(
            seed=1, samples_per_pixel=samples, tile_size=side, shadow_splits=splits, workers=1
        ),
    )
    # these tiles' histories are small, so the parts set aside for them are left out
    aside = HISTORY_LIMIT_BYTES + _buffer_bytes(renderer.settings, side * side)
    estimate = tile_bytes(renderer.settings, side, side, 1, 0) - aside
    tracemalloc.start()
    try:
        tile = renderer.trace_tile((0, 0, side, side))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert np.all(tile.truth.shadow_fraction == 1)
    assert estimate / 4 < peak < estimate
