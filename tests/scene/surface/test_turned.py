"""WP-1.13p-2b: blotches with a direction, moved patterns, and ramps whose direction drifts."""

from typing import Any

import numpy as np
import pytest

from orss.scene.spec.surface_cost import LAYER_WORK
from orss.scene.spec.surfaces import NoiseLayer, RampLayer
from orss.scene.surface import NoiseCover, Ramp
from orss.scene.surface.noise import Warp, turned_points
from orss.specs.hashing import LAYER_IDENTITY, hashed_form


def _points(count: int = 20_000, side_m: float = 200.0) -> np.ndarray[Any, np.dtype[np.float64]]:
    return np.asarray(np.random.default_rng(4).uniform(0.0, side_m, (count, 2)))


def test_turned_points_are_the_stated_rotation_and_stretch() -> None:
    at = turned_points([[3.0, 4.0]], 90.0, 2.0, (1.0, 1.0))
    # moved to (2, 3), turned by -90 degrees to (3, -2), the first axis halved
    assert at == pytest.approx(np.asarray([[1.5, -2.0]]), abs=1e-12)
    points = _points(10)
    assert np.array_equal(turned_points(points, 0.0, 1.0), points)


def test_stretched_blotches_are_longer_along_the_direction_and_keep_the_coverage() -> None:
    cover = NoiseCover(0.3, 9, (3.0, 1.0), softness=0.0, stretch=6.0, direction_deg=30.0)
    assert cover.evaluate(_points()).mean() == pytest.approx(0.3, abs=0.02)
    start = _points()
    along = np.asarray([np.cos(np.radians(30.0)), np.sin(np.radians(30.0))])
    across = np.asarray([-along[1], along[0]])
    at = cover.evaluate(start)
    same_along = np.mean(at == cover.evaluate(start + 3.0 * along))
    same_across = np.mean(at == cover.evaluate(start + 3.0 * across))
    # across, 3 m away is as good as unrelated (0.58 agree at coverage 0.3); along, 0.72 agree
    assert same_along > same_across + 0.1


def test_an_offset_moves_the_pattern() -> None:
    points = _points(2000)
    moved = NoiseCover(0.2, 5, (1.5, 0.5), offset_m=(-0.2, 0.3)).evaluate(points)
    plain = NoiseCover(0.2, 5, (1.5, 0.5)).evaluate(points - (-0.2, 0.3))
    assert moved == pytest.approx(plain, abs=1e-12)


def test_a_warped_ramp_keeps_its_shares_and_is_another_pattern() -> None:
    shares = (0.6, 0.3, 0.1)
    plain = Ramp(11, shares, (8.0, 2.0), 0.4, stretch=4.0)
    bent = Ramp(11, shares, (8.0, 2.0), 0.4, stretch=4.0, warps=(Warp(6.0, 60.0),))
    points = _points(60_000, 1000.0)
    assert bent.weights(points).mean(axis=0) == pytest.approx(shares, abs=0.02)
    assert np.abs(bent.weights(points) - plain.weights(points)).mean() > 0.05


def test_the_new_fields_leave_old_layers_as_they_were_and_count_when_used() -> None:
    old = {"type": "noise", "coverage": 0.3, "material": "a"}
    plain = NoiseLayer.model_validate(old)
    form = hashed_form(plain, LAYER_IDENTITY)
    assert not {"stretch", "direction_deg", "offset_m", "factor"} & set(form)
    used = NoiseLayer.model_validate({**old, "stretch": 3.0, "factor": 0.7})
    assert hashed_form(used, LAYER_IDENTITY)["stretch"] == 3.0
    stops = [{"material": "a", "share": 0.5}, {"material": "b", "share": 0.5}]
    ramp = {"type": "ramp", "stops": stops}
    assert "warp" not in hashed_form(RampLayer.model_validate(ramp), LAYER_IDENTITY)


def test_a_warp_is_charged() -> None:
    stops = [{"material": "a", "share": 0.5}, {"material": "b", "share": 0.5}]
    ramp = {"type": "ramp", "stops": stops}
    warp = {"amplitude_m": 1.0, "scale_m": 20.0}
    bent = RampLayer.model_validate({**ramp, "warp": warp})
    assert LAYER_WORK[RampLayer](bent) > LAYER_WORK[RampLayer](RampLayer.model_validate(ramp))
