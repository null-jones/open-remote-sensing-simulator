"""WP-1.13j, review findings S1 to S3: what a layout gives up to stay quick to draw."""

from typing import Any

import pytest
from tests.scene.recipes.helpers import spec_of

from orss.scene.recipes import car_park
from orss.scene.recipes.parking import document
from orss.scene.spec.surface_checks import MAX_SECONDS_PER_MILLION, estimate_seconds_per_million
from orss.scene.spec.surfaces import LayeredMaterial

STRIPS = [[[0.0, float(n)], [9.0, float(n)]] for n in range(10)]


def _pavement(paths: int) -> dict[str, Any]:
    """A pavement with ``paths`` path layers (1 s each) beside those that can be given up."""
    line = {"type": "paths", "material": "m", "polylines_m": STRIPS, "width_m": 1.0}
    noise = {"type": "noise", "material": "m", "coverage": 0.1, "scales_m": [1.0, 0.3, 0.1]}
    names = ("paving_strips", "bands_dark")
    layers = [{**line, "name": name} for name in names]
    layers += [{**noise, "name": n} for n in ("verge_edge", "footway_weeds", "footway_grime")]
    layers += [{**line, "name": f"other_{n}"} for n in range(paths)]
    return {"type": "layered", "base": {"material": "m"}, "layers": layers}


def _estimate(pavement: dict[str, Any]) -> float:
    return estimate_seconds_per_million(LayeredMaterial.model_validate(pavement))


def test_wp113j_s1_nothing_is_left_out_of_a_quick_pavement() -> None:
    pavement = _pavement(3)
    before = _pavement(3)
    assert document._within_time(pavement) == []
    assert pavement == before


def test_wp113j_s1_the_strips_are_thinned_first_and_the_bands_go_last() -> None:
    order = list(document._LEAST_MISSED)
    assert order[0] == "paving_strips"
    assert order[-1] == "bands_dark"
    pavement = _pavement(59)  # far too slow: everything is given up
    assert document._within_time(pavement) == list(document._LEAST_MISSED.values())
    names = [layer["name"] for layer in pavement["layers"]]
    assert not set(names) & set(order[1:])
    (strips,) = (layer for layer in pavement["layers"] if layer["name"] == "paving_strips")
    assert strips["polylines_m"] == STRIPS[::2]


def test_wp113j_s1_it_stops_once_quick_enough() -> None:
    limit = MAX_SECONDS_PER_MILLION - document._TIME_MARGIN_S
    paths = next(n for n in range(60) if _estimate(_pavement(n)) > limit)
    pavement = _pavement(paths)
    left = document._within_time(pavement)
    assert _estimate(pavement) <= limit
    assert left[0] == "every second paving strip"
    assert "the dark bands in the asphalt" not in left


@pytest.mark.parametrize("layout", ["blocks", "angled", "l_shape", "ring", "strip", "roadside"])
@pytest.mark.parametrize("condition", [0.5, 1.0])
def test_wp113j_s3_a_lot_of_the_default_size_gives_nothing_up(
    layout: str, condition: float
) -> None:
    for seed in (1, 2):
        made = car_park(layout=layout, bays=60, condition=condition, seed=seed)
        assert "Left out" not in made["metadata"]["description"]
        names = [layer["name"] for layer in made["materials"]["pavement"]["layers"]]
        assert "bands_dark" in names


def test_wp113j_s2_the_notes_say_what_was_left_out() -> None:
    made = car_park(layout="angled", bays=400, condition=1.0, seed=1, standard="us")
    spec_of(made)
    assert "Left out to keep the pavement quick to draw" in made["metadata"]["description"]
