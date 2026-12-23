"""WP-1.10h: the random numbers belong to the camera sample, not to how the image is cut up."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, plane, settings, small_camera

from orss.atmosphere.model import IsotropicSky
from orss.errors import RenderError
from orss.render import streams
from orss.render.materials import Gloss, Lambertian, Mixture
from orss.render.renderer import Renderer, RenderSettings
from orss.render.sampling import ScrambledNet, link_blocks
from orss.render.streams import BSDF, mix, replicate_streams, sample_streams, uniform


def test_the_numbers_are_those_of_the_specification() -> None:
    """:func:`mix` is SplitMix64's output function: the first two outputs for seed 0 are the
    published 0xE220A8397B1DCDAF and 0x6E789E6AA1B965F4 (Vigna, splitmix64.c)."""
    golden = 0x9E3779B97F4A7C15
    states = np.array([golden, 2 * golden % 2**64], np.uint64)
    assert [int(v) for v in mix(states)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4]
    stream = sample_streams(7, np.array([3, 3, 4]), np.array([0, 1, 0]))
    assert len(set(stream.tolist())) == 3
    drawn = uniform(stream, 2, BSDF, 3)
    offset = (golden * (1 + BSDF + 64 * 2 + 1)) % 2**64  # the second number of the draw
    expected = mix(stream + np.uint64(offset)) >> np.uint64(40)
    assert np.array_equal(drawn[:, 1], expected.astype(np.float32) * np.float32(2.0**-24))
    replicate = uniform(replicate_streams(stream, np.array([0, 1, 0])), 2, BSDF, 3)
    assert np.array_equal(replicate[[0, 2]], drawn[[0, 2]])
    assert not np.any(replicate[1] == drawn[1])


def _renderer(**kw: Any) -> Renderer:
    """Three kinds of surface, a wall of them for later bounces, a graded pick at none."""
    ground = Lambertian(curve("g", 0.3, 0.4, 0.5))
    built = parts_scene(
        [
            (*plane(3.0, 0.5, at=(-1.0, 0.0)), [0]),
            (*plane(2.0, 1.5, rotation=(70.0, 0.0, 0.0), at=(1.0, 0.5)), [1]),
        ],
        [
            Gloss(curve("d", 0.2, 0.3, 0.4), curve("f", 0.1, 0.1, 0.1), 0.3),
            Mixture(curve("m1", 0.6, 0.5, 0.4), curve("m2", 0.1, 0.2, 0.9), 0.4),
        ],
        ground,
    )
    return Renderer(
        built,
        small_camera(20, 20, 0.3),
        40.0,
        150.0,
        sky_bases=[IsotropicSky()],
        settings=settings(**{"samples_per_pixel": 8, "max_depth": 8, **kw}),
    )


def _whole(renderer: Renderer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_dir = np.zeros((*renderer.image_shape, len(WL)))
    k_sky = np.zeros_like(k_dir)
    shadow = np.zeros(renderer.image_shape)
    for tile in renderer.tiles():
        block = tile.transfer(WL)
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        k_dir[r : r + h, c : c + w] = block.k_dir
        k_sky[r : r + h, c : c + w] = block.k_sky[0]
        shadow[r : r + h, c : c + w] = tile.truth.shadow_fraction
    return k_dir, k_sky, shadow


@pytest.mark.parametrize(
    "change",
    [{"tile_size": 7}, {"samples_per_batch": 3}, {"workers": 4, "tile_size": 8}],
)
def test_the_image_does_not_depend_on_tiles_batches_or_workers(change: dict[str, Any]) -> None:
    """The same numbers are drawn for each sample; records may be added up in another order,
    which can move the last bit (1e-6 of the value)."""
    for a, b in zip(_whole(_renderer(tile_size=64)), _whole(_renderer(**change)), strict=True):
        assert b == pytest.approx(a, rel=1e-6, abs=1e-7)


@pytest.mark.parametrize("samples", [4, 16, 64, 256])
def test_linked_nets_put_a_block_of_positions_on_a_block_of_every_net(samples: int) -> None:
    """WP-1.10h: after linking, the samples of one group of the noise estimate (a quarter of the
    position net) are a quarter of each other net, each still with every point once."""
    pixels = np.arange(30)
    position, other = (ScrambledNet(9, pixels, samples, net) for net in (0, 2))
    before = other.order.copy()
    link_blocks(9, pixels, position, [(2, other)], 4)
    assert not np.array_equal(before, other.order)
    quarter = samples // 4
    assert np.array_equal(np.sort(other.order, axis=1), np.tile(np.arange(samples), (30, 1)))
    for block in range(4):
        theirs = other.order[position.order // quarter == block].reshape(30, quarter)
        of_block = theirs // quarter
        assert np.all(of_block == of_block[:, :1])
    # which block goes with which is drawn for each pixel
    first = np.take_along_axis(other.order, np.argsort(position.order, axis=1), axis=1)
    assert len(np.unique(first[:, 0] // quarter)) == 4


def test_the_dimensions_are_those_of_the_specification() -> None:
    """The first dimension and the count of each purpose, as written in "Random numbers and
    nets" of docs/science/physics/rendering.md, which another implementation builds from: no two
    overlap, and all lie in the 64 dimensions of a bounce."""
    specified = {
        "JITTER": (0, 2),
        "PICK": (2, 1),
        "SKY": (3, 2),
        "MIXTURE": (5, 1),
        "BSDF": (6, 3),
        "GLOSS": (9, 1),
        "SPECULAR": (10, 3),
        "ROULETTE": (13, 1),
        "SUN": (14, 2),
    }
    assert {name: getattr(streams, name) for name in specified} == {
        name: first for name, (first, _) in specified.items()
    }
    assert sorted([*specified, "MAX_BOUNCES"]) == sorted(n for n in streams.__all__ if n.isupper())
    used = [first + i for first, count in specified.values() for i in range(count)]
    assert len(used) == len(set(used))
    assert max(used) < 64


def test_max_depth_leaves_room_in_the_counter() -> None:
    """A replicate's numbers begin 1024 bounces after its sample's: deeper paths are refused."""
    assert RenderSettings(max_depth=1023).max_depth == 1023
    with pytest.raises(RenderError, match="max_depth must be below 1024"):
        RenderSettings(max_depth=1024)
