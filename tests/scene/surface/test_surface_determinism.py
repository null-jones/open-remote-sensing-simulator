"""WP-1.13a (c) and (d): a value depends only on its point, the parameters and the seed."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from orss.scene.surface import (
    Arc,
    Arrow,
    BlockCracks,
    CoverageField,
    Cracks,
    Footprint,
    Markings,
    NearFootprints,
    NearPolyline,
    NoiseCover,
    Patches,
    Paths,
    RectangleOutline,
    Segment,
    Spots,
    Stripes,
    Warp,
    blend_weights,
    cellular_noise,
    fractal_noise,
    seed_from,
    uniform_noise,
)

LINE = (((-8.0, -5.0), (0.0, 1.0), (9.0, 6.0)),)
FAR_LINE = (*LINE, ((500.0, 500.0), (540.0, 500.0)))
STROKES = (
    Segment((-9.0, -2.0), (9.0, -2.0), 0.3),
    Arc((0.0, 3.0), 3.0, 0.0, 270.0, 0.3),
    Arrow((-5.0, 4.0)),
    RectangleOutline((4.0, -5.0), 3.0, 2.0, 15.0, 0.2),
)
FAR_STROKES = (*STROKES, *(Segment((300.0 + i, 0.0), (300.0 + i, 40.0), 0.2) for i in range(50)))
CENTRES = ((0.0, 0.0), (3.0, 3.0), (-4.0, 1.0))
FAR_CENTRES = (*((800.0 + i, 2.0) for i in range(30)), *CENTRES)
CARS = (Footprint((0.0, 0.0), 4.5, 1.8, 30.0),)


def _fields() -> dict[str, CoverageField]:
    return {
        "noise": NoiseCover(0.3, 1, warps=(Warp(0.5, 2.0),)),
        "noise_masked": NoiseCover(0.5, 1, amount=NearPolyline(LINE, 3.0)),
        "patches": Patches(2, coverage=0.3),
        "irregular": Patches(2, coverage=0.3, shape="irregular"),
        "cracks": Cracks(3, spacing_m=2.0, width_m=0.06),
        "block_cracks": BlockCracks(4, width_m=0.05, area=0.5),
        "spots_random": Spots(5, density_per_m2=0.4, droplets=6),
        "spots_placed": Spots(5, centres=CENTRES, droplets=6, scatter_m=0.3),
        "paths": Paths(6, LINE, width_m=1.0),
        "stripes": Stripes(7),
        "markings": Markings(STROKES),
        "worn": Markings(STROKES, wear=0.5, seed=8),
        "footprints": NearFootprints(CARS, 1.0),
    }


def _points(number: int) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence([1133, number])).uniform(
        -10.0, 10.0, (30_000, 2)
    )


@pytest.mark.parametrize("name", list(_fields()))
def test_c_value_does_not_depend_on_other_points_or_their_order(name: str) -> None:
    field = _fields()[name]
    points = _points(1)
    values = field.evaluate(points)
    covered = np.flatnonzero(values > 0)
    assert len(covered) > 30  # the comparison below is about something
    order = np.random.default_rng(1).permutation(len(points))[:5000]
    np.testing.assert_allclose(field.evaluate(points[order]), values[order], rtol=0, atol=1e-12)
    for index in (*covered[:25], *range(5)):
        alone = field.evaluate(points[index : index + 1])
        np.testing.assert_allclose(alone, values[index : index + 1], rtol=0, atol=1e-12)
    # Far-away points in the same call change nothing either.
    mixed = np.concatenate([points[:500] + 5000.0, points, points[:500] - 7000.0])
    np.testing.assert_allclose(field.evaluate(mixed)[500:-500], values, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("small", "large"),
    [
        (Markings(STROKES), Markings(FAR_STROKES)),
        (Markings(STROKES, wear=0.6, seed=2), Markings(FAR_STROKES, wear=0.6, seed=2)),
        (Paths(6, LINE), Paths(6, FAR_LINE)),
        (NearPolyline(LINE, 2.0), NearPolyline(FAR_LINE, 2.0)),
        (Spots(1, centres=CENTRES, droplets=5), Spots(1, centres=FAR_CENTRES, droplets=5)),
        (
            NearFootprints(CARS, 1.0),
            NearFootprints((Footprint((90.0, 0.0), 30.0, 20.0), *CARS), 1.0),
        ),
    ],
    ids=["paint", "worn_paint", "paths", "near_line", "spots", "footprints"],
)
def test_c_adding_things_elsewhere_changes_nothing(
    small: CoverageField, large: CoverageField
) -> None:
    points = _points(2)
    values = small.evaluate(points)
    assert np.count_nonzero(values) > 30
    np.testing.assert_allclose(large.evaluate(points), values, rtol=0, atol=1e-12)


_SCRIPT = """
import sys, numpy as np
from orss.scene.surface import *
points = np.load(sys.argv[1])
fields = [NoiseCover(0.3, 2**63 + 5), Patches(2, coverage=0.3), Cracks(3, width_m=0.05),
          Spots(5, density_per_m2=0.4)]
out = [f.evaluate(points) for f in fields]
out.append(blend_weights(points, 3, 9)[:, 1])
np.save(sys.argv[2], np.stack(out))
"""


def test_d_same_seed_gives_the_same_result_in_another_process(
    tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    points = _points(3)[:4000]
    np.save(tmp_path / "points.npy", points)
    subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(tmp_path / "points.npy"), str(tmp_path / "out.npy")],
        check=True,
        env=clean_subprocess_env,
    )
    fields = [
        NoiseCover(0.3, 2**63 + 5),
        Patches(2, coverage=0.3),
        Cracks(3, width_m=0.05),
        Spots(5, density_per_m2=0.4),
    ]
    here = [f.evaluate(points) for f in fields]
    here.append(blend_weights(points, 3, 9)[:, 1])
    np.testing.assert_allclose(np.load(tmp_path / "out.npy"), np.stack(here), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "noise",
    [
        lambda p, s: fractal_noise(p, s, (1.0,)),
        lambda p, s: uniform_noise(p, s, (2.0, 0.5)),
        lambda p, s: cellular_noise(p, s, 1.0).f1_m,
        lambda p, s: Warp(1.0, 1.0).apply(p, s)[:, 0] - p[:, 0],
    ],
    ids=["fractal", "uniform", "cellular", "warp"],
)
def test_d_different_seeds_are_uncorrelated(
    noise: Callable[[np.ndarray, int], np.ndarray],
) -> None:
    """Points far apart compared with the noise scale are nearly independent, so a
    correlation coefficient of independent fields has standard error ``1 / sqrt(n)``."""
    points = np.random.default_rng(4).uniform(0.0, 2000.0, (40_000, 2))
    seeds = [int(s) for s in np.random.SeedSequence(1134).generate_state(4, np.uint64)]
    values = [noise(points, seed) for seed in (*seeds, seeds[0] + 1, 0, 1)]
    correlation = np.corrcoef(np.stack(values))
    off_diagonal = correlation[~np.eye(len(values), dtype=bool)]
    assert np.max(np.abs(off_diagonal)) < 5.0 / np.sqrt(len(points))


def test_d_seed_from_a_generator_is_reproducible() -> None:
    assert seed_from(np.random.default_rng(7)) == seed_from(np.random.default_rng(7))
    assert 0 <= seed_from(np.random.default_rng(8)) < 2**64
