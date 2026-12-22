"""WP-1.13k: every layout type over many seeds, numbers of bays and standards."""

import itertools
import math

import numpy as np
import pytest
from tests.scene.recipes.parking.checks import check

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes.parking.build import choose, make_site
from orss.scene.recipes.parking.geometry import bounds, rectangle
from orss.scene.recipes.parking.site import DIMS, fill, propose_aisles
from orss.scene.recipes.parking.types import TYPES

STANDARDS = ("uk", "nl", "us")


def _cases(layout: str, seeds: range) -> list[str]:
    """Numbers of bays drawn evenly in their logarithm over what the type takes."""
    kind = TYPES[layout]
    problems = []
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([113, seed]))
        bays = round(math.exp(rng.uniform(math.log(kind.least), math.log(kind.most))))
        site = make_site(layout, bays, STANDARDS[seed % 3], seed)
        problems += [f"seed {seed}, {bays} bays: {p}" for p in check(site, bays)]
    return problems


@pytest.mark.parametrize("layout", list(TYPES))
def test_wp113k_sites_hold_together(layout: str) -> None:
    assert _cases(layout, range(12)) == []
    for bays in (TYPES[layout].least, TYPES[layout].most):
        assert check(make_site(layout, bays, "uk", 5), bays) == []


@pytest.mark.exhaustive
@pytest.mark.parametrize("layout", list(TYPES))
def test_wp113k_sites_hold_together_over_a_thousand_seeds(layout: str) -> None:
    assert _cases(layout, range(1000)) == []


def test_wp113k_a_site_is_the_same_for_the_same_seed() -> None:
    assert make_site("any", 70, "nl", 9) == make_site("any", 70, "nl", 9)
    assert make_site("blocks", 70, "nl", 9) != make_site("blocks", 70, "nl", 10)


def test_wp113k_any_draws_each_type_by_its_weight() -> None:
    drawn = [choose(50, seed) for seed in range(2000)]
    for name, kind in TYPES.items():
        # binomial, n 2000: 5 standard errors of the largest share, 0.35, is 0.054
        assert drawn.count(name) / 2000 == pytest.approx(kind.weight, abs=0.054), name
    assert {choose(350, seed) for seed in range(100)} == {"blocks", "angled", "l_shape", "ring"}


def test_wp113k_a_type_refuses_a_number_of_bays_it_cannot_lay_out() -> None:
    with pytest.raises(InvalidRecipeParameterError, match="30 to 400"):
        make_site("ring", 20, "uk", 0)


def test_wp113k_an_outline_without_mapped_aisles_is_filled() -> None:
    """What the OpenStreetMap builder does with a car park that has an outline only."""
    outline = rectangle(0.0, 0.0, 60.0, 34.0)
    aisles, runs = propose_aisles(outline, DIMS["nl"])
    found = fill(outline, aisles, runs, DIMS["nl"], (0.0, 0.0), accessible=2)
    # two aisles' worth do not fit in 34 m (2 x (2 x 5.13 + 6) = 32.5 m): two aisles of 24 bays
    assert len(aisles) == 2
    assert sum(b.kind == "accessible" for b in found.bays) == 2
    assert len(found.bays) >= 80


def test_wp113k_a_bay_at_a_cut_corner_stays_on_the_lot_after_rounding() -> None:
    assert not check(make_site("ring", 129, "nl", 727), 129)


def test_wp113k_no_two_islands_stand_side_by_side_closer_than_a_bay() -> None:
    narrow = []
    for seed in range(40):
        site = make_site("blocks", 90, "uk", seed)
        boxes = [
            bounds(i.polygon)
            for i in site.islands
            if i.planting in ("tree", "shrubs", "grass") and len(i.polygon) == 4
        ]
        for a, b in itertools.permutations(boxes, 2):
            level = abs(a[1] - b[1]) < 0.15 and abs(a[3] - b[3]) < 0.15
            if level and 0.0 < b[0] - a[2] < 2.2:
                narrow.append((seed, a, b))
    assert not narrow
