"""WP-2.7: how much car park layouts share, and what the default splits share today."""

import importlib
import math
from itertools import product

import numpy as np
import pytest

from orss.factory.layouts import bay_overlap
from orss.factory.spec import bay_sites, interleaved
from orss.scene.recipes import CarParkParams
from orss.scene.recipes.parking.build import make_site

CAR_PARK = importlib.import_module("orss.scene.recipes.car_park")


def _grid(columns: int, rows: int, width: float = 2.4, depth: float = 4.8) -> list[np.ndarray]:
    out = []
    for i, j in product(range(columns), range(rows)):
        x, y = i * width, j * depth * 2
        out.append(np.array([[x, y], [x + width, y], [x + width, y + depth], [x, y + depth]]))
    return out


def _moved(bays: list[np.ndarray], turn_deg: float, shift: tuple[float, float]) -> list[np.ndarray]:
    t = math.radians(turn_deg)
    rotation = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return [p @ rotation.T + shift for p in bays]


@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 180.0, 33.7, 271.3])
def test_wp27_overlap_does_not_depend_on_turn_and_shift(turn_deg: float) -> None:
    bays = _grid(6, 3)
    assert bay_overlap(bays, _moved(bays, turn_deg, (41.3, -7.9))) == 1.0


def test_wp27_overlap_is_the_share_of_the_first_layout() -> None:
    small, large = _grid(3, 2), _moved(_grid(6, 2), 57.0, (3.0, 4.0))
    assert bay_overlap(small, large) == 1.0
    assert bay_overlap(large, small) == 0.5


def test_wp27_overlap_is_none_between_bay_sizes() -> None:
    # 2.4 m against 2.74 m wide: more than the 0.1 m tolerance
    assert bay_overlap(_grid(4, 2), _grid(4, 2, 2.74, 5.49)) == 0.0


def test_wp27_overlap_compares_angled_bays() -> None:
    def slanted(columns: int, lean: float) -> list[np.ndarray]:
        base = np.array([[0.0, 0.0], [2.4, 0.0], [2.4 + lean, 4.8], [lean, 4.8]])
        return [np.add(base, (2.4 * i, 0.0)) for i in range(columns)]

    assert bay_overlap(slanted(5, 2.0), _moved(slanted(5, 2.0), 45.0, (9.0, 9.0))) == 1.0
    # another lean, or its mirror image: only single bays could match, and none does
    assert bay_overlap(slanted(5, 2.0), slanted(5, 1.0)) == 0.0
    assert bay_overlap(slanted(5, 2.0), slanted(5, -2.0)) == 0.0


@pytest.mark.parametrize("bays", [[], [[[0, 0], [1, 1]]]])
def test_wp27_overlap_refuses_what_is_no_layout(bays: list[object]) -> None:
    with pytest.raises(ValueError, match="bay"):
        bay_overlap(bays, _grid(2, 1))  # type: ignore[arg-type]


def _car_park(bays: int, standard: str) -> list[np.ndarray]:
    plan = CAR_PARK.layout(CarParkParams.model_validate({"bays": bays, "standard": standard}))
    return [
        np.array([[b.x0, b.y_open], [b.x1, b.y_open], [b.x1, b.y_back], [b.x0, b.y_back]])
        for b in plan.bays
    ]


@pytest.mark.parametrize("standard", ["uk", "us"])
def test_wp27_overlap_the_default_splits_do_not_separate_layouts(standard: str) -> None:
    """docs/guides/datasets.md: every val and test car park has all its bays on a training one.
    WP-1.13k (layout variety) is meant to bring this to half or less."""
    pattern = interleaved((14, 2, 2, 2))
    of: dict[str, list[int]] = {}
    for i, site in enumerate(bay_sites(16, 48)):
        of.setdefault(pattern[i % len(pattern)], []).extend(site)
    training = {n: _car_park(n, standard) for n in of["train"]}
    for split, floor in (("val", 1.0), ("test", 1.0), ("test_assets", 0.97)):
        for bays in of[split]:
            # the largest training car parks hold the most
            candidates = sorted(training, reverse=True)
            ours = _car_park(bays, standard)
            best = 0.0
            for n in candidates:
                best = max(best, bay_overlap(ours, training[n]))
                if best >= floor:
                    break
            assert best >= floor, (split, bays)


@pytest.mark.slow
@pytest.mark.parametrize("standard", ["uk", "us"])
def test_wp113k_drawn_layouts_keep_the_splits_apart(standard: str) -> None:
    """The assertion the dataset is meant to meet once it draws ``layout="any"`` (here with the
    bay count as the seed): no val or test car park has more than half its bays on the bays of
    one training car park. It then replaces the test above."""
    pattern = interleaved((14, 2, 2, 2))
    of: dict[str, list[int]] = {}
    for i, group in enumerate(bay_sites(16, 48)):
        of.setdefault(pattern[i % len(pattern)], []).extend(group)

    def drawn(bays: int) -> list[np.ndarray]:
        return [np.array(b.polygon) for b in make_site("any", bays, standard, bays).bays]

    training = [drawn(n) for n in of["train"]]
    for split in ("val", "test", "test_assets"):
        for bays in of[split]:
            ours = drawn(bays)
            for other in training:
                assert bay_overlap(ours, other) <= 0.5, (split, bays)


def _drawn(bays: int, standard: str) -> list[np.ndarray]:
    return [np.array(b.polygon) for b in make_site("any", bays, standard, bays).bays]


def test_wp113k_a_few_drawn_layouts_keep_apart() -> None:
    """The default run's small form of the test below: three lots against six others."""
    training = [_drawn(n, "uk") for n in (20, 28, 36, 44, 56, 72)]
    for bays in (24, 40, 64):
        ours = _drawn(bays, "uk")
        for other in training:
            assert bay_overlap(ours, other) <= 0.5, bays
