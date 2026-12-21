"""Plausibility tests (WP-2.0b) against spectra built to have known indices."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from orss.errors import InvalidSelectionError
from orss.materials import PLAUSIBILITY_TESTS, band_depth, check_plausibility

W = np.arange(400.0, 2501.0, 5.0)


def spectrum(points: Mapping[float, float]) -> np.ndarray:
    xs = sorted(points)
    return np.interp(W, xs, [points[x] for x in xs])


LEAF = spectrum({400: 0.05, 670: 0.05, 750: 0.5, 1300: 0.45, 1650: 0.3, 2500: 0.1})
BARE_SOIL = spectrum({400: 0.05, 650: 0.2, 860: 0.3, 1650: 0.45, 2500: 0.35})
DRY_GRASS = spectrum({400: 0.1, 860: 0.3, 2000: 0.4, 2100: 0.25, 2200: 0.4, 2500: 0.3})
PE = spectrum({400: 0.5, 2250: 0.5, 2310: 0.2, 2380: 0.5, 2500: 0.5})


@pytest.mark.parametrize(
    ("test", "good", "bad"),
    [
        ("green_leaf", LEAF, BARE_SOIL),
        ("green_leaf", LEAF, DRY_GRASS),
        ("dry_soil", BARE_SOIL, LEAF),
        ("dry_litter", DRY_GRASS, LEAF),
        ("polyethylene", PE, BARE_SOIL),
        ("flat_grey", np.full(W.size, 0.2), LEAF),
        ("bare_metal", np.full(W.size, 0.3), LEAF),
    ],
)
def test_passes_the_material_and_refuses_the_wrong_one(
    test: str, good: np.ndarray, bad: np.ndarray
) -> None:
    assert check_plausibility(test, W, good)
    assert not check_plausibility(test, W, bad)


def test_every_test_states_its_condition_and_runs() -> None:
    for name, test in PLAUSIBILITY_TESTS.items():
        assert test.statement
        assert check_plausibility(name, W, LEAF) in (True, False)


def test_band_depth_of_a_known_triangle() -> None:
    # continuum 0.5, centre 0.2: depth 1 - 0.2 / 0.5 = 0.6 exactly
    assert band_depth(W, PE, 2310, 2250, 2380) == pytest.approx(0.6, rel=1e-9, abs=0)
    assert band_depth(W, np.zeros(W.size), 2310, 2250, 2380) == 0.0


def test_unknown_test_name_lists_the_valid_ones() -> None:
    with pytest.raises(InvalidSelectionError, match="green_leaf"):
        check_plausibility("nope", W, LEAF)
