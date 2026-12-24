"""WP-8.9a: the reference Monte Carlo of water beside a wall (``validation/reference_wall.py``),
checked against closed forms and against the tracer of water without a wall."""

from __future__ import annotations

import math

import numpy as np
import pytest
from validation.reference_wall import WallScene, estimate

from validation import reference_water as rw

N = 1.34


def through(view_deg: float) -> float:
    return 1.0 - float(rw.fresnel(math.cos(math.radians(view_deg)), N))


def cone_share() -> float:
    """What a wall gets of the light on a level surface from a uniform sky, by quadrature."""
    t = np.linspace(0.0, math.asin(1.0 / N), 200_001)[:-1]
    air = np.arcsin(N * np.sin(t))
    light = 1.0 - rw.fresnel(np.cos(air), N)
    return float(np.sum(light * np.sin(t) ** 2) / (math.pi * np.sum(light * np.sin(t) * np.cos(t))))


def test_wp89a_reference_wall_furnace() -> None:
    """No absorption, everything reflecting 1: the sky is seen as it is, less the mirrored."""
    scene = WallScene((0.0,), 1.5, 1.0, 1.0, b_per_m=0.3)
    mean, error = estimate(scene, 40.0, 0.0, 0.6, 30.0, seed=891, walks=4000, batches=6)
    assert abs(mean[1, 0] - through(30.0)) < 5 * error[1, 0] + 1e-3


def test_wp89a_reference_wall_first_order_sky_on_a_wall() -> None:
    """Little reflectance, clear water: a wall beside a black bed shows about 0.19 of what a
    level bed shows of the same sky, far from the wall, and not half."""
    wall, wall_error = estimate(
        WallScene((0.0,), 5.0, 1e-3, 0.0), 40.0, 0.0, 0.6, 30.0, seed=892, walks=100_000
    )
    bed, bed_error = estimate(
        WallScene((0.0,), 5.0, 0.0, 1e-3), 40.0, 0.0, 0.0, 30.0,
        seed=895, walks=100_000, far_x_m=200.0,
    )  # fmt: skip
    w = cone_share()
    assert w == pytest.approx(0.1916, abs=5e-4)
    ratio = wall[1, 0] / bed[1, 0]
    error = ratio * math.hypot(wall_error[1, 0] / wall[1, 0], bed_error[1, 0] / bed[1, 0])
    assert abs(ratio - w) < 5 * error + 1e-3


def test_wp89a_reference_wall_far_from_the_wall_is_level_water() -> None:
    """200 m from the wall the radiances are those of the tracer of water without one."""
    scene = WallScene((0.2,), 1.5, 0.4, 0.4, b_per_m=0.3, phase=rw.FournierForand())
    mean, error = estimate(scene, 40.0, 0.0, 0.0, 30.0, seed=893, walks=30_000, far_x_m=200.0)

    water = rw.Water(0.2, ((0.3, rw.FournierForand()),), 1.5, N)
    direction = np.tile(
        [-math.sin(math.radians(30.0)) / N, 0.0, math.sqrt(1 - (0.5 / N) ** 2)], (30_000, 1)
    )
    runs = np.array(
        [
            rw.trace(
                water,
                [40.0],
                np.zeros((30_000, 3)),
                direction,
                np.random.default_rng(child),
                rw.uniform_bottom(0.4),
            ).mean(axis=0)
            for child in np.random.SeedSequence(894).spawn(8)
        ]
    )[..., 0] * (through(30.0) / N**2)
    other, other_error = runs.mean(axis=0), runs.std(axis=0, ddof=1) / math.sqrt(8)
    spread = np.hypot(error[:, 0], other_error)
    assert np.all(np.abs(mean[:, 0] - other) < 5 * spread)


def test_wp89a_reference_wall_between_two_walls() -> None:
    """The furnace holds with a second wall, and a second wall far off changes nothing."""
    white = WallScene((0.0,), 1.5, 1.0, 1.0, b_per_m=0.3, far_wall_m=1.0)
    mean, error = estimate(white, 40.0, 0.0, 0.6, 30.0, seed=896, walks=4000, batches=6)
    assert abs(mean[1, 0] - through(30.0)) < 5 * error[1, 0] + 1e-3
    one = WallScene((0.2,), 1.5, 0.4, 0.4)
    two = WallScene((0.2,), 1.5, 0.4, 0.4, far_wall_m=1e6)
    alone = estimate(one, 40.0, 0.0, 0.6, 30.0, seed=897, walks=2000, batches=2)[0]
    with_far = estimate(two, 40.0, 0.0, 0.6, 30.0, seed=897, walks=2000, batches=2)[0]
    assert with_far == pytest.approx(alone, rel=1e-3, abs=0)
