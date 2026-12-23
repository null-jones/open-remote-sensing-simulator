"""The turf blend's shares add to 1 at every condition (they are rounded to four decimals)."""

import hashlib
import json
from typing import Any

import pytest
from tests.scene.recipes.helpers import spec_of

from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.lawn import lawn

RECIPES = {"car_park": car_park, "lawn": lawn}
STEP = 0.0007
FINE = [round(i * STEP, 4) for i in range(int(1.0 / STEP) + 1)] + [1.0]
# Each of these gave shares adding to 1.0001 in the car park before the fix.
ONCE_REFUSED = [0.6549]
# SHA-256 of every turf share at conditions 0.00 to 1.00, taken from the code before the fix:
# scenes whose shares already added to 1 are unchanged. The lawn's was taken again when its dry
# grass was split between the blend and areas of its own, and the car park's when the ground
# outside the lot took its own quieter turf (both WP-1.13j).
HUNDREDTHS = {
    "car_park": "0119da6dcda149740937256ea3cd88831761a3e50397e9a0ec81a297e0dda19b",
    "lawn": "0a5eeb1fe58e3b002ed5fbcfc36f03eb5dbad1141cd6241c1f97bfbc116baf31",
}


def _blends(node: Any) -> list[list[float]]:
    """The shares of every blend in a scene document, in document order."""
    if isinstance(node, dict):
        own = [[part["share"] for part in node["blend"]]] if "blend" in node else []
        return own + [b for value in node.values() for b in _blends(value)]
    if isinstance(node, list):
        return [b for value in node for b in _blends(value)]
    return []


def _assert_add_to_one(recipe: str, conditions: list[float]) -> None:
    for condition in conditions:
        blends = _blends(RECIPES[recipe](condition=condition))
        assert blends
        for shares in blends:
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


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_turf_shares_at_whole_hundredths_are_unchanged(recipe: str) -> None:
    shares = [_blends(RECIPES[recipe](condition=i / 100)) for i in range(101)]
    assert hashlib.sha256(json.dumps(shares).encode()).hexdigest() == HUNDREDTHS[recipe]
