"""WP-2.11h: area, box and mask of every instance from one pass over the mask, the names of
scattered copies and the outlines. The oracle is a plain loop over one instance at a time."""

import json
import time
import tracemalloc
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from orss.scene.scatter import expand_scatter
from orss.scene.spec.models import SceneSpec
from orss.truth.instances import instance_statistics
from orss.truth.names import compact_instance_labels, instance_id_of, instance_name
from orss.truth.outlines import outlines


def plain_loop(mask: NDArray[Any], instance: int) -> tuple[list[int], int, dict[str, Any]]:
    """Box, area and run lengths of one instance, as the labels were made before."""
    chosen = mask == instance
    rows, columns = np.flatnonzero(chosen.any(axis=1)), np.flatnonzero(chosen.any(axis=0))
    box = [
        int(columns[0]),
        int(rows[0]),
        int(columns[-1] - columns[0] + 1),
        int(rows[-1] - rows[0] + 1),
    ]
    counts, run, value = [], 0, False
    for column in range(mask.shape[1]):
        for row in range(mask.shape[0]):
            if bool(chosen[row, column]) != value:
                counts.append(run)
                run, value = 0, not value
            run += 1
    counts.append(run)
    return box, int(chosen.sum()), {"size": list(mask.shape), "counts": counts}


def check_against_loop(mask: NDArray[Any]) -> None:
    found = instance_statistics(mask)
    present = sorted(set(mask.ravel().tolist()) - {0, -1})
    assert found.ids.tolist() == present
    for place, instance in enumerate(present):
        box, area, rle = plain_loop(mask, instance)
        assert found.boxes[place].tolist() == box
        assert int(found.counts[place]) == area
        assert found.rle(place) == rle


def _awkward() -> dict[str, NDArray[np.int32]]:
    holes = np.full((9, 11), 3, np.int32)
    holes[2:4, 2:4] = 0
    holes[5:8, 5:9] = 7  # an instance in a hole of another
    holes[6, 6] = -1
    edges = np.zeros((8, 8), np.int32)
    edges[0, 0], edges[7, 7], edges[0, 7], edges[7, 0] = 1, 2, 3, 4
    edges[:, 3] = 5  # cut by both edges, runs that wrap from one column into the next
    edges[:, 4] = 5
    edges[2, 1] = 70000
    return {
        "empty": np.zeros((5, 6), np.int32),
        "nothing": np.full((5, 6), -1, np.int32),
        "one fills all": np.full((5, 6), 4, np.int32),
        "touching": np.repeat(
            np.repeat(np.arange(1, 13, dtype=np.int32).reshape(3, 4), 3, 0), 2, 1
        ),
        "single pixels": np.arange(1, 31, dtype=np.int32).reshape(5, 6),
        "holes": holes,
        "edges": edges,
        "one row": np.array([[1, 1, 0, 2, 1]], np.int32),
        "one column": np.array([[1], [1], [0], [2], [1]], np.int32),
    }


@pytest.mark.parametrize("name", list(_awkward()))
def test_wp211h_c1_one_pass_equals_a_loop_on_awkward_masks(name: str) -> None:
    check_against_loop(_awkward()[name])


@pytest.mark.parametrize("seed", range(40))
def test_wp211h_c1_one_pass_equals_a_loop_on_random_masks(seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows, columns = rng.integers(1, 24, 2)
    kinds = int(rng.integers(1, 30))
    scale = int(rng.integers(1, 4))  # blocks give instances that touch in long runs
    block = rng.integers(-1, kinds, (rows, columns)).astype(np.int32)
    check_against_loop(np.kron(block, np.ones((scale, scale), np.int32)))


def _many(count: int, side: int) -> NDArray[np.int32]:
    """``count`` squares on a grid over ``side`` x ``side`` pixels."""
    across = int(np.ceil(np.sqrt(count)))
    step = side // across
    row, column = np.mgrid[0:side, 0:side]
    number = (row // step) * across + column // step + 1
    inside = (row % step < step * 3 // 4) & (column % step < step * 3 // 4)
    inside &= (row < across * step) & (column < across * step) & (number <= count)
    return np.where(inside, number, 0).astype(np.int32)


def test_wp211h_c6_time_and_memory_of_20000_instances() -> None:
    mask = _many(20_000, 2000)
    started = time.perf_counter()
    found = instance_statistics(mask)
    encoded = [found.rle(place) for place in range(len(found.ids))]
    new_s = time.perf_counter() - started
    assert len(encoded) == 20_000

    # before: the whole mask for each instance. 20 of them, scaled to 20,000
    sample = found.ids[::1000].tolist()
    started = time.perf_counter()
    for instance in sample:
        chosen = mask == instance
        np.flatnonzero(chosen.any(axis=1)), np.flatnonzero(chosen.any(axis=0)), int(chosen.sum())
        flat = np.concatenate([[False], chosen.ravel(order="F")])
        np.diff(np.flatnonzero(np.diff(flat))).tolist()
    old_s = (time.perf_counter() - started) / len(sample) * len(found.ids)

    tracemalloc.start()
    instance_statistics(mask)
    new_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert new_s < old_s / 20  # measured: hundreds of times
    # at most 40 bytes a pixel of the image
    assert new_peak < 40 * mask.size


# -- names (criterion 4) ---------------------------------------------------------------


def _scattered(count: int) -> SceneSpec:
    box = {"type": "box", "size_m": [0.5, 0.5, 0.5]}
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "materials": {"m": {"reflectance": {"type": "constant", "value": 0.2}}},
            "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
            "ground": {"material": "m", "semantic_class": "ground"},
            "objects": {
                "hut": {
                    "semantic_class": "building",
                    "instance_id": 5,
                    "material": "m",
                    "geometry": box,
                    "transform": {"translation_m": [0.0, 0.0, 0.25]},
                }
            },
            "scatter": {
                "crates": {
                    "count": count,
                    "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [600, 600]},
                    "choices": [{"geometry": box, "material": "m", "semantic_class": "other"}],
                }
            },
        }
    )


def test_wp211h_c4_20000_copies_take_under_200_bytes_of_names() -> None:
    scene = _scattered(19_999)
    expanded = expand_scatter(scene)
    names = {0: "ground", **{o.instance_id: k for k, o in expanded.objects.items()}}
    before = len(json.dumps({"instance_mask": {str(i): n for i, n in names.items()}}))
    labels = compact_instance_labels(names, {0, 5}, {"crates"}, set(), set(names))
    size = len(json.dumps(labels))
    assert before > 400_000
    assert size < 200
    for instance, name in names.items():
        assert instance_name(labels, instance) == name
        assert instance_id_of(labels, name) == instance
    assert instance_name(labels, max(names) + 1) is None
    assert instance_id_of(labels, "crates-20000") is None
    assert instance_id_of(labels, "crates-01") is None


def test_wp211h_c4_table_copies_are_named_where_seen_and_gaps_split_ranges() -> None:
    names = {0: "ground", 1: "t-9", 2: "t-a1", 3: "t-b-7", 4: "r-0001", 5: "r-0002", 6: "r-0004"}
    labels = compact_instance_labels(names, {0, 1}, {"r"}, {"t"}, {3, 4})
    assert labels == {
        "instance_mask": {"0": "ground", "1": "t-9", "3": "t-b-7"},
        "instance_ranges": [["r", 4, 1, 2], ["r", 6, 4, 1]],
    }
    assert [instance_name(labels, i) for i in (2, 5, 6)] == [None, "r-0002", "r-0004"]
    assert instance_id_of(labels, "r-0004") == 6
    assert instance_id_of(labels, "r-0003") is None


def test_wp211h_c4_a_product_of_before_is_still_read_and_damaged_rows_are_left_out() -> None:
    old = {"instance_mask": {"0": "ground", "7": "crates-0007"}}
    assert instance_name(old, 7) == "crates-0007"
    assert instance_id_of(old, "crates-0007") == 7
    bad = {"instance_ranges": [["r", "1", 1, 2], ["r"], 3, ["r", 1, 1, True]]}
    assert instance_name(bad, 1) is None


# -- outlines --------------------------------------------------------------------------


def _filled(polygons: list[Any], shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Pixels whose centre an odd number of rings goes round."""
    rows, columns = np.indices(shape) + 0.5
    inside = np.zeros(shape, bool)
    for polygon in polygons:
        for ring in (polygon.outer, *polygon.holes):
            for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1], strict=True):
                if y0 != y1:
                    crosses = (y0 > rows) != (y1 > rows)
                    inside ^= crosses & (columns < x0 + (x1 - x0) * (rows - y0) / (y1 - y0))
    return inside


@pytest.mark.parametrize("seed", range(30))
def test_wp211h_c5_outlines_go_round_exactly_the_pixels(seed: int) -> None:
    rng = np.random.default_rng(seed)
    mask = rng.integers(0, 4, tuple(rng.integers(1, 14, 2))).astype(np.int32)
    found = outlines(mask)
    assert list(found) == sorted(set(mask.ravel().tolist()) - {0})
    for instance, polygons in found.items():
        assert np.array_equal(_filled(polygons, mask.shape), mask == instance)


def test_wp211h_c5_a_square_has_four_corners_and_a_hole_is_a_hole() -> None:
    mask = np.zeros((8, 8), np.int32)
    mask[1:7, 2:6] = 1
    mask[3:5, 3:5] = 0
    (polygon,) = outlines(mask)[1]
    assert sorted(polygon.outer) == [(2, 1), (2, 7), (6, 1), (6, 7)]
    assert [sorted(hole) for hole in polygon.holes] == [[(3, 3), (3, 5), (5, 3), (5, 5)]]
