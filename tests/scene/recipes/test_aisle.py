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
    along, across = _along_across(layers["paving_strips"]["polylines_m"])
    assert np.allclose(across[:, 0], across[:, 1], atol=0.003)  # parallel, millimetre rounding
    assert np.allclose(across[:, 0], [-4.5, 1.5], atol=0.003)  # every second 3 m pass from one edge
    assert np.allclose(along, [-1.0, 41.0], atol=0.003)
    for name in ("bands_pale", "bands_dark"):
        along, across = _along_across(layers[name]["polylines_m"])
        length = along[:, 1] - along[:, 0]
        assert len(length) > 5
        assert length.min() > 5.9  # drawn out along the line ...
        assert np.median(np.abs(across[:, 1] - across[:, 0]) / length) < math.tan(math.radians(3))
        middles = across.mean(axis=1)  # ... and inside its width
        assert np.abs(middles).max() < WIDTH_M / 2 + 0.003


def test_tracks_and_cracks_of_a_turned_aisle_follow_it_too() -> None:
    layers = _layers()
    _, across = _along_across(layers["tyre_tracks"]["polylines_m"])
    assert np.allclose(across, [[-3.0, -3.0], [3.0, 3.0]], atol=0.003)
    for name in ("cracks", "cracks_sealed", "fatigue"):
        assert layers[name]["masks"]
    assert layers["cracks"]["rotation_deg"] == ANGLE_DEG
