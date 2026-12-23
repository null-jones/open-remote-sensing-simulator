"""Where two classes share a pixel equally, ``class_id`` follows ``instance_id``."""

import numpy as np
import pytest
from tests.render.render_helpers import curve, settings, small_camera

from orss.render.geometry import Instance, plane_mesh, transform_matrix
from orss.render.materials import Lambertian
from orss.render.renderer import Renderer, TruthBlock, _largest_class
from orss.render.scene import build_scene

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

# the ground's class comes first, so that a tie by lowest index alone would give the ground
CLASSES = ("ground", "vehicle", "infrastructure", "building")
PIXEL_M = 0.5


def _truth(class_index: int, edge_m: float, **kw: object) -> TruthBlock:
    """An 8 x 8 nadir view of a plate that covers the ground east of ``edge_m``."""
    matrix = transform_matrix((edge_m + 4.0, 0.0, 1e-3), (0.0, 0.0, 0.0))
    matrix[:, :3] *= (8.0, 8.0, 1.0)
    paint = Lambertian(curve("paint", 0.2, 0.3, 0.4))
    scene = build_scene(
        [plane_mesh()],
        [Instance(0, matrix, (0,), 7, class_index)],
        [paint, paint],
        ground_material=1,
        classes=CLASSES,
    )
    renderer = Renderer(scene, small_camera(8, 8, PIXEL_M), 30.0, 140.0, settings=settings(**kw))
    tiles = list(renderer.tiles())
    if len(tiles) == 1:
        return tiles[0].truth
    ids = np.zeros((8, 8), np.int32)
    instances = np.zeros((8, 8), np.int32)
    shares = np.zeros((8, 8, len(CLASSES)), np.float32)
    for tile in reversed(tiles):
        t = tile.truth
        rows, cols = t.class_id.shape
        where = np.s_[t.row_offset : t.row_offset + rows, t.col_offset : t.col_offset + cols]
        ids[where], instances[where] = t.class_id, t.instance_id
        shares[where] = t.class_abundance
    return TruthBlock(0, 0, t.material_abundance, shares, t.material_id, ids, instances,
                      t.shadow_fraction, t.height_m)  # fmt: skip


@pytest.mark.parametrize("name", ["vehicle", "infrastructure", "building"])
def test_a_half_covered_pixel_takes_the_class_of_its_instance(name: str) -> None:
    own = CLASSES.index(name)
    truth = _truth(own, edge_m=PIXEL_M / 2)  # through the middle of column 4
    edge = truth.class_abundance[:, 4]
    np.testing.assert_array_equal(edge[:, own], 0.5)
    np.testing.assert_array_equal(edge[:, 0], 0.5)
    np.testing.assert_array_equal(truth.instance_id[:, 4], 7)
    np.testing.assert_array_equal(truth.class_id[:, 4], own)
    np.testing.assert_array_equal(truth.class_id[:, :4], 0)
    np.testing.assert_array_equal(truth.class_id[:, 5:], own)
    small = _truth(own, edge_m=PIXEL_M / 2, tile_size=3)
    np.testing.assert_array_equal(small.class_id, truth.class_id)


@pytest.mark.parametrize(("edge", "winner"), [(0.125, "vehicle"), (0.375, "ground")])
def test_a_pixel_without_a_tie_keeps_the_most_abundant_class(edge: float, winner: str) -> None:
    truth = _truth(1, edge_m=edge, samples_per_pixel=64)
    np.testing.assert_array_equal(truth.class_id[:, 4], CLASSES.index(winner))


def test_the_tie_rule_leaves_every_clear_majority_alone() -> None:
    rng = np.random.default_rng(1)
    shares = rng.integers(0, 65, (5000, 4)) / 64
    own = rng.integers(-1, 4, 5000)
    found = _largest_class(shares, own)
    top = shares.max(axis=1, keepdims=True)
    clear = ((shares == top).sum(axis=1) == 1) & (shares.sum(axis=1) > 0)
    assert clear.sum() > 4000
    np.testing.assert_array_equal(found[clear], shares.argmax(axis=1)[clear])


def test_a_tie_goes_to_the_instance_s_class_only_when_it_is_one_of_the_tied() -> None:
    shares = np.array(
        [
            [0.5, 0.5, 0.0],  # the instance's class is tied
            [0.4, 0.4, 0.2],  # it is not: lowest index
            [0.5, 0.5, 0.0],  # no instance: lowest index
            [0.5 - 1e-7, 0.5 + 1e-7, 0.0],  # equal within rounding: the instance's
            [0.5 - 1e-4, 0.5 + 1e-4, 0.0],  # not equal: the larger
            [0.0, 0.0, 0.0],  # nothing seen
        ]
    )
    found = _largest_class(shares, np.array([1, 2, -1, 0, 0, 0]))
    np.testing.assert_array_equal(found, [1, 0, 0, 0, 1, -1])
