"""WP-1.13j: the asphalt texture follows aisles that run in any direction."""

import math
from functools import partial

import numpy as np

from orss.scene.recipes._common import Materials, stream
from orss.scene.recipes.aisle import Line, aisle_layers
from orss.scene.recipes.car_park import CarParkParams

ANGLE_DEG = 30.0
UX, UY = math.cos(math.radians(ANGLE_DEG)), math.sin(math.radians(ANGLE_DEG))
CENTRE: Line = ((2.0, -1.0), (2.0 + 40.0 * UX, -1.0 + 40.0 * UY))
WIDTH_M = 12.0


def _layers() -> dict[str, dict[str, object]]:
    built = aisle_layers(
        [CENTRE],
        WIDTH_M,
        0.9,
        partial(stream, 5),
        Materials(CarParkParams(spectra="illustrative")),
        ageing=0.6,
    )
    return {layer["name"]: layer for layer in built}


def _along_across(polylines: object) -> tuple[np.ndarray, np.ndarray]:
    """Each point of the lines, along the centre line from its start and across it."""
    points = np.asarray(polylines) - np.asarray(CENTRE[0])
    return points @ (UX, UY), points @ (-UY, UX)


def test_strips_and_bands_of_an_aisle_at_30_degrees_follow_its_line() -> None:
    layers = _layers()
    for name in ("paving_strips", "bands_dark"):
        lines = layers[name]["polylines_m"]
        assert len(lines) > 3
        for line in lines:
            along, across = _along_across(line)
            assert np.all(np.diff(along) > 0)  # runs forward along the aisle
            assert np.ptp(across) < 0.1 * (along[-1] - along[0]) + 0.6  # and hardly across it
            assert abs(across.mean()) < WIDTH_M / 2 + 0.8
    along, _ = _along_across([p for line in layers["paving_strips"]["polylines_m"] for p in line])
    assert along.min() <= -0.9  # the passes run past both ends
    assert along.max() >= 40.9


def test_tracks_and_cracks_of_a_turned_aisle_follow_it_too() -> None:
    layers = _layers()
    _, across = _along_across(layers["tyre_tracks"]["polylines_m"])
    assert np.allclose(across, [[-3.0, -3.0], [3.0, 3.0]], atol=0.003)
    for name in ("cracks", "cracks_sealed", "fatigue"):
        assert layers[name]["masks"]
    assert layers["cracks"]["rotation_deg"] == ANGLE_DEG
