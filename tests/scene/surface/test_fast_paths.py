"""WP-1.13f: the faster ways of evaluating give the same values as the plain ones."""

import copy
import pickle
import tracemalloc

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


def test_thinly_spread_tiles_are_built_on_the_second_visit_with_the_same_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """About 100 points in each of 484 tiles: once, they are done in groups and nothing is
    kept; again, their tiles are built and kept."""
    monkeypatch.setattr(_scatter, "STORE", _scatter._Store())  # empty, and this test's own
    points = np.random.default_rng(4).uniform(0.0, 352.0, (48_000, 2))
    field = Patches(seed=8, coverage=0.3)
    first = field.evaluate(points)
    grouped = _scatter.STORE.bytes
    second = field.evaluate(points)
    assert grouped < 0.2 * _scatter.STORE.bytes  # only the fullest tiles at once
    assert np.array_equal(first, second)
    assert np.array_equal(first, field.evaluate(points))
    assert first.max() > 0


def test_kept_shapes_are_not_pickled_and_the_cache_stays_within_its_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = np.stack([np.arange(0.0, 4096.0, 0.25) % 160.0, np.zeros(16_384)], axis=1)
    monkeypatch.setattr(_scatter, "STORE", _scatter._Store())  # empty, and this test's own
    field = Spots(seed=5, density_per_m2=3.0)
    first = field.evaluate(points)
    assert 0 < _scatter.STORE.bytes <= _scatter.CACHE_BYTES
    assert "_tiles" not in pickle.loads(pickle.dumps(field)).__dict__  # noqa: S301
    # room for one or two tiles: others are dropped, and built again the same
    monkeypatch.setattr(_scatter, "CACHE_BYTES", 60_000)
    monkeypatch.setattr(_scatter, "STORE", _scatter._Store())
    again = copy.deepcopy(FIELDS["spots"])
    once = again.evaluate(points)
    assert _scatter.STORE.bytes <= 60_000
    assert np.array_equal(again.evaluate(points), once)
    assert np.array_equal(Spots(seed=5, density_per_m2=3.0).evaluate(points), first)


@pytest.mark.parametrize(
    "field",
    [
        Cracks(seed=1, spacing_m=4.0, width_m=0.01),
        Cracks(seed=1, spacing_m=0.5, width_m=0.01),
        Spots(seed=1, density_per_m2=1.0, droplets=3),
        Spots(seed=1, density_per_m2=100.0, diameter_m=(0.05, 0.3)),
    ],
    ids=["cracks", "dense cracks", "dripping spots", "many spots"],
)
def test_points_far_apart_cost_bounded_memory(field: Cracks | Spots) -> None:
    """8192 points at about 30 m spacing, as the pixels of a high-altitude tile: the shapes
    near them are built a group of neighbours at a time. Before, the default cracks took
    2.5 GB; the bound of 500 MB leaves the groups and a full cache ample room."""
    points = np.random.default_rng(1).uniform(0.0, 2700.0, (8192, 2))
    tracemalloc.start()
    try:
        together = field.evaluate(points)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 500e6
    some = slice(0, 300)
    assert np.array_equal(copy.deepcopy(field).evaluate(points[some]), together[some])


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
