"""The ramp's shares add to 1 at every condition (they are rounded to four decimals)."""

from typing import Any

import pytest
from tests.scene.recipes.helpers import spec_of

from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.lawn import lawn

RECIPES = {"car_park": car_park, "lawn": lawn}
STEP = 0.0007
FINE = [round(i * STEP, 4) for i in range(int(1.0 / STEP) + 1)] + [1.0]
# Each of these gave shares adding to 1.0001 in the car park's blend before its fix.
ONCE_REFUSED = [0.6549]


def _shares(node: Any) -> list[list[float]]:
    """The shares of every ramp in a scene document, in document order."""
    if isinstance(node, dict):
        own = [[stop["share"] for stop in node["stops"]]] if "stops" in node else []
        return own + [b for value in node.values() for b in _shares(value)]
    if isinstance(node, list):
        return [b for value in node for b in _shares(value)]
    return []


def _assert_add_to_one(recipe: str, conditions: list[float]) -> None:
    for condition in conditions:
        ramps = _shares(RECIPES[recipe](condition=condition))
        assert ramps
        for shares in ramps:
            # The shares are four-decimal numbers, so only float addition separates them from 1.
            assert sum(shares) == pytest.approx(1.0, rel=1e-12, abs=0), (condition, shares)
            assert min(shares) > 0


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_turf_shares_add_to_one_at_a_sample_of_conditions(recipe: str) -> None:
    _assert_add_to_one(recipe, FINE[::50] + ONCE_REFUSED)
    spec_of(RECIPES[recipe](condition=ONCE_REFUSED[0]))


@pytest.mark.slow
@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_turf_shares_add_to_one_at_every_step_of_0_0007(recipe: str) -> None:
    _assert_add_to_one(recipe, FINE)
    for condition in FINE:
        spec_of(RECIPES[recipe](condition=condition))
