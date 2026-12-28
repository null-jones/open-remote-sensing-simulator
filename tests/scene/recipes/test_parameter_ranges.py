"""WP-1.13j, review finding B2: every allowed value of every lawn and car park parameter
gives a scene the checker accepts."""

import math
from typing import Any

import pytest
from tests.scene.recipes.helpers import spec_of

from orss.scene.recipes import car_park, lawn
from orss.scene.recipes._parking import CarParkParams
from orss.scene.recipes.lawn import LawnParams

CONDITIONS = (0.0, 0.6, 1.0)
_NOT_A_RANGE = ("condition", "seed", "pixel_m", "map_max_side", "heading_deg")


def _ranges(model: type) -> dict[str, list[Any]]:
    """The least, two inner and the largest value of every bounded parameter."""
    out: dict[str, list[Any]] = {}
    for name, field in model.model_fields.items():  # type: ignore[attr-defined]
        bounds = {
            kind: value
            for item in field.metadata
            for kind in ("ge", "le", "lt")
            if (value := getattr(item, kind, None)) is not None
        }
        if name in _NOT_A_RANGE or "ge" not in bounds or "le" not in bounds:
            continue
        low, high = bounds["ge"], bounds["le"]
        values = [low, low + (high - low) / 3, low + 2 * (high - low) / 3, high]
        if isinstance(low, int) and isinstance(high, int):
            values = [math.floor(v) for v in values]
        out[name] = values
    return out


LAWN = [(name, value) for name, values in _ranges(LawnParams).items() for value in values]
# a lot of the most bays or rows is slow to make; MAX_BAYS has its own tests
CAR_PARK = [
    (name, value)
    for name, values in _ranges(CarParkParams).items()
    for value in (values if name != "bays" else [4, 60])
    if name != "rows"
] + [("rows", 1), ("rows", 2)]


@pytest.mark.parametrize(("name", "value"), LAWN)
def test_wp113j_b2_every_lawn_parameter_value_is_valid(name: str, value: float) -> None:
    for condition in CONDITIONS:
        spec_of(lawn(**{"condition": condition, name: value}))


@pytest.mark.parametrize("condition", CONDITIONS)
def test_wp113j_b2_a_lawn_with_every_wear_at_its_most_is_valid(condition: float) -> None:
    most = {
        name: values[-1]
        for name, values in _ranges(LawnParams).items()
        if LawnParams.model_fields[name].default is None
    }
    spec_of(lawn(condition=condition, **most))


@pytest.mark.parametrize(("name", "value"), CAR_PARK)
def test_wp113j_b2_every_car_park_parameter_value_is_valid(name: str, value: float) -> None:
    for condition in CONDITIONS:
        if name.startswith("lot_"):  # only the large layout takes them, and it takes both
            sides = {"lot_width_m": 40.0, "lot_depth_m": 40.0, name: value}
            spec_of(car_park(layout="large", condition=condition, **sides))
            continue
        spec_of(car_park(**{"bays": 24, "condition": condition, name: value}))
        if name != "rows" and (name != "bays" or value >= 24):
            spec_of(car_park(**{"bays": 40, "layout": "blocks", "condition": condition,
                                name: value}))  # fmt: skip
