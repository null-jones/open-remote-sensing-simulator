"""Plausibility tests (WP-2.0b) against spectra built to have known indices."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from orss.errors import InvalidSelectionError
from orss.materials import (
    PLAUSIBILITY_TESTS,
    band_depth,
    check_leaf_pair,
    check_plausibility,
)

W = np.arange(400.0, 2501.0, 5.0)


def spectrum(points: Mapping[float, float]) -> np.ndarray:
    xs = sorted(points)
    return np.interp(W, xs, [points[x] for x in xs])


LEAF = spectrum({400: 0.05, 670: 0.05, 750: 0.5, 1300: 0.45, 1650: 0.3, 2500: 0.1})
BARE_SOIL = spectrum({400: 0.05, 650: 0.2, 860: 0.3, 1650: 0.45, 2500: 0.35})
DRY_GRASS = spectrum({400: 0.1, 860: 0.3, 2000: 0.4, 2100: 0.25, 2200: 0.4, 2500: 0.3})
PE = spectrum({400: 0.5, 2250: 0.5, 2310: 0.2, 2380: 0.5, 2500: 0.5})


STACK = spectrum({400: 0.05, 670: 0.05, 750: 0.7, 1300: 0.65, 1650: 0.4, 2500: 0.15})
LIMESTONE = spectrum({400: 0.4, 2250: 0.5, 2340: 0.35, 2395: 0.5, 2500: 0.45})
ALUMINIUM = spectrum({400: 0.3, 750: 0.3, 830: 0.2, 1000: 0.3, 2500: 0.3})
ZINC = spectrum({400: 0.3, 900: 0.28, 1025: 0.18, 1200: 0.3, 2500: 0.3})
BLACK_BLUE = spectrum({400: 0.002, 450: 0.01, 650: 0.2, 860: 0.3, 2500: 0.35})
WOOD = spectrum({400: 0.15, 860: 0.6, 2000: 0.4, 2100: 0.3, 2215: 0.4, 2500: 0.2})
GRP = spectrum(
    {400: 0.8, 1590: 0.65, 1680: 0.3, 1785: 0.55, 2050: 0.45, 2140: 0.28, 2210: 0.35, 2500: 0.25}
)
BLACK_PLASTIC = spectrum({400: 0.04, 2500: 0.03})
BLACK_IRON = spectrum({400: 0.045, 2500: 0.068})
DRY_SAND = spectrum(
    {400: 0.13, 860: 0.3, 1650: 0.39, 1850: 0.4, 1925: 0.32, 2000: 0.39, 2200: 0.37, 2500: 0.3}
)
WET_SAND = spectrum(
    {400: 0.08, 860: 0.14, 1650: 0.17, 1850: 0.16, 1930: 0.06, 2000: 0.1, 2200: 0.12, 2500: 0.06}
)
SNOW = spectrum({400: 0.8, 930: 0.65, 1030: 0.45, 1090: 0.6, 1500: 0.01, 2500: 0.01})


@pytest.mark.parametrize(
    ("test", "good", "bad"),
    [
        ("green_leaf", LEAF, BARE_SOIL),
        ("green_leaf", LEAF, DRY_GRASS),
        ("dry_soil", BARE_SOIL, LEAF),
        ("dry_litter", DRY_GRASS, LEAF),
        ("polyethylene", PE, BARE_SOIL),
        ("flat_grey", np.full(W.size, 0.2), LEAF),
        ("green_leaf", LEAF, STACK),
        ("limestone", LIMESTONE, BARE_SOIL),
        ("aluminium", ALUMINIUM, ZINC),
        ("dry_soil", BARE_SOIL, BLACK_BLUE),
        ("brick", BARE_SOIL, LEAF),
        ("painted", np.full(W.size, 0.3), LEAF),
        ("dry_grass", DRY_GRASS, LEAF),
        ("green_grass", LEAF, DRY_GRASS),
        ("timber", WOOD, BARE_SOIL),  # no 2100 nm band
        ("timber", WOOD, LEAF),
        ("grp", GRP, PE),
        ("black_plastic", BLACK_PLASTIC, BLACK_IRON),  # rises into the infrared
        ("black_iron", BLACK_IRON, BLACK_PLASTIC),
        ("black_iron", BLACK_IRON, BARE_SOIL),
        ("sand_dry", DRY_SAND, WET_SAND),
        ("sand_wet", WET_SAND, DRY_SAND),
        ("snow", SNOW, np.full(W.size, 0.6)),  # bright but with no ice absorption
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


def test_a_leaf_pair_must_conserve_energy_and_read_like_one_leaf() -> None:
    r = LEAF
    assert check_leaf_pair(W, r, 0.9 - r)  # R + T = 0.9
    assert not check_leaf_pair(W, r, np.full(W.size, 0.6))  # R + T > 1 in the near infrared
    assert not check_leaf_pair(W, STACK, np.zeros(W.size))  # R860 > 0.55
    gap = np.where(W > 2400, np.nan, 0.9 - r)
    assert check_leaf_pair(W, r, gap)  # unmeasured wavelengths are not judged
