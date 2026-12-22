"""WP-1.13f: the faster ways of evaluating give the same values as the plain ones."""

import copy
import pickle

import numpy as np
import pytest

from orss.scene.surface import Cracks, Patches, Spots, _scatter, noise
from orss.scene.surface._index import GridIndex, segment_boxes

FIELDS = {
    "patches": Patches(seed=3, coverage=0.2, shape="irregular"),
    "rectangles": Patches(seed=4, coverage=0.2, seam_m=0.2),
    "spots": Spots(seed=5, density_per_m2=0.3, droplets=3),
    "placed": Spots(seed=6, centres=((0.0, 0.0), (3.0, 2.0))),
    "cracks": Cracks(seed=7, spacing_m=3.0, width_m=0.1),
}


@pytest.mark.parametrize("name", FIELDS)
def test_kept_tiles_give_the_same_values_as_building_for_the_points(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(1)
    points = np.concatenate(
        [rng.uniform(-30, 30, (20_000, 2)), rng.uniform(-900, 900, (40, 2)), [[16.0, -32.0]]]
    )
    kept = copy.deepcopy(FIELDS[name]).evaluate(points)
    monkeypatch.setattr(_scatter, "_THIN_TILES", -1)
    monkeypatch.setattr(_scatter, "_TILE_POINTS", 10**9)
    direct = copy.deepcopy(FIELDS[name]).evaluate(points)
    assert np.array_equal(kept, direct)
    assert kept.max() > 0


def test_kept_shapes_are_not_pickled_and_a_full_cache_starts_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_scatter, "_TILES", 2)
    field = Spots(seed=5, density_per_m2=0.3)
    points = np.stack([np.arange(0.0, 160.0, 4.0), np.zeros(40)], axis=1)
    first = field.evaluate(points)
    assert np.array_equal(field.evaluate(points), first)
    assert "_tiles" not in pickle.loads(pickle.dumps(field)).__dict__  # noqa: S301


def test_looking_cells_up_in_a_table_matches_searching(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    a = rng.uniform(-20, 20, (500, 2))
    boxes = segment_boxes(a, a + rng.uniform(-1, 1, (500, 2)), 0.1)
    table = GridIndex(boxes)
    monkeypatch.setattr("orss.scene.surface._index._MAX_DENSE_CELLS", 0)
    search = GridIndex(boxes)
    points = rng.uniform(-30, 30, (5000, 2))
    for one, two in zip(table.pairs(points), search.pairs(points), strict=True):
        assert np.array_equal(one, two)
    assert np.array_equal(table.occupied(points), search.occupied(points))


def test_the_evenly_spaced_distribution_table_matches_the_quantiles() -> None:
    scales = (4.0, 1.0)
    points = np.random.default_rng(3).uniform(-1e3, 1e3, (100_000, 2))
    values = noise.fractal_noise(points, 9, scales)
    ratios = (1.0, 0.25)
    amplitudes = tuple(round(float(x), 6) for x in noise._amplitudes(scales, None))
    exact = np.interp(
        values, noise._quantile_table(ratios, amplitudes), np.linspace(0, 1, noise._QUANTILES)
    )
    # the tails of the quantile table are its steepest part
    assert np.abs(noise.uniform_noise(points, 9, scales) - exact).max() < 1e-3
