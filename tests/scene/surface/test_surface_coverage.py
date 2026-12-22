"""WP-1.13a (a): the mean coverage over random seeds equals the request.

Each seed gives one independent estimate of the covered fraction, from random points spread
over an area much larger than the features. The standard error comes from the spread of those
estimates. The extra absolute tolerance of 0.005 allows for the accuracy of the measured noise
distribution (about 0.002, sampling of 2**18 calibration points) with a margin.
"""

from collections.abc import Callable

import numpy as np
import pytest

from orss.scene.surface import (
    CoverageField,
    NoiseCover,
    Patches,
    Scale,
    Uniform,
    Warp,
    blend_weights,
    uniform_noise,
)

SEEDS = 24
POINTS = 40_000
ABSOLUTE = 0.005


def _seeds(label: int) -> list[int]:
    return [int(s) for s in np.random.SeedSequence([1131, label]).generate_state(SEEDS, np.uint64)]


def _points(label: int, number: int, side_m: float) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([1132, label, number]))
    return rng.uniform(-side_m / 2, side_m / 2, (POINTS, 2))


def _check(
    make: Callable[[int], CoverageField], expected: float, label: int, side_m: float
) -> None:
    means = np.array(
        [
            make(seed).evaluate(_points(label, n, side_m)).mean()
            for n, seed in enumerate(_seeds(label))
        ]
    )
    error = means.std(ddof=1) / np.sqrt(SEEDS)
    difference = means.mean() - expected
    assert abs(difference) < 5.0 * error
    assert abs(difference) < ABSOLUTE


@pytest.mark.parametrize(
    ("label", "coverage", "softness", "warped"),
    [(1, 0.08, 0.0, False), (2, 0.3, 0.6, False), (3, 0.75, 0.25, True), (4, 0.5, 1.0, True)],
)
def test_a_noise_cover_mean_equals_requested_coverage(
    label: int, coverage: float, softness: float, warped: bool
) -> None:
    warps = (Warp(1.0, 4.0),) if warped else ()

    def make(seed: int) -> NoiseCover:
        return NoiseCover(coverage, seed, (4.0, 1.5, 0.5), softness=softness, warps=warps)

    _check(make, coverage, label, side_m=500.0)


@pytest.mark.parametrize(
    ("label", "shape", "coverage", "ragged_m"),
    [(5, "rectangle", 0.15, 0.0), (6, "irregular", 0.3, 0.0), (7, "rectangle", 0.4, 0.05)],
)
def test_a_patches_mean_equals_requested_coverage(
    label: int, shape: str, coverage: float, ragged_m: float
) -> None:
    def make(seed: int) -> Patches:
        return Patches(
            seed,
            coverage=coverage,
            shape=shape,  # type: ignore[arg-type]
            size_m=(0.5, 3.0),
            angle_deg=30.0,
            angle_jitter_deg=20.0,
            ragged_m=ragged_m,
        )

    _check(make, coverage, label, side_m=400.0)


def test_a_patches_by_density_follows_the_boolean_model() -> None:
    density = 0.05
    patches = Patches(1, density_per_m2=density, size_m=(1.0, 1.0), aspect_min=1.0)
    assert patches.mean_area_m2 == pytest.approx(1.0, rel=1e-12, abs=0)

    def make(seed: int) -> Patches:
        return Patches(seed, density_per_m2=density, size_m=(1.0, 1.0), aspect_min=1.0)

    _check(make, 1.0 - np.exp(-density), 8, side_m=600.0)


def test_a_coverage_scaled_locally_by_an_amount_field() -> None:
    def make(seed: int) -> NoiseCover:
        return NoiseCover(0.6, seed, (2.0, 0.6), amount=Uniform(0.5))

    _check(make, 0.3, 9, side_m=300.0)
    scaled = Scale(Uniform(0.5), 0.5, offset=0.1)
    assert scaled.evaluate([(0.0, 0.0)]) == pytest.approx([0.35], rel=1e-12, abs=0)


@pytest.mark.parametrize("coverage", [0.0, 1.0])
def test_a_extreme_coverages_are_exact(coverage: float) -> None:
    values = NoiseCover(coverage, 3).evaluate(_points(10, 0, 50.0))
    assert values.min() == coverage
    assert values.max() == coverage
    if coverage == 0.0:
        assert Patches(3, coverage=0.0).evaluate(_points(10, 1, 50.0)).max() == 0.0


def test_a_uniform_noise_is_uniform() -> None:
    """Deciles of ``u`` over independent seeds hold a tenth each."""
    fractions = np.array(
        [
            np.histogram(
                uniform_noise(_points(11, n, 500.0), seed, (3.0, 1.0, 0.3)), 10, (0.0, 1.0)
            )[0]
            / POINTS
            for n, seed in enumerate(_seeds(11))
        ]
    )
    error = fractions.std(axis=0, ddof=1) / np.sqrt(SEEDS)
    assert np.all(np.abs(fractions.mean(axis=0) - 0.1) < 5.0 * error)
    assert np.all(np.abs(fractions.mean(axis=0) - 0.1) < ABSOLUTE)


@pytest.mark.parametrize(("label", "shares"), [(12, (0.5, 0.3, 0.2)), (13, (0.9, 0.1))])
def test_a_blend_shares_are_met(label: int, shares: tuple[float, ...]) -> None:
    means = np.array(
        [
            blend_weights(
                _points(label, n, 500.0), len(shares), seed, (4.0, 1.5), shares, sharpness=2.5
            ).mean(axis=0)
            for n, seed in enumerate(_seeds(label))
        ]
    )
    error = means.std(axis=0, ddof=1) / np.sqrt(SEEDS)
    difference = means.mean(axis=0) - np.array(shares)
    assert np.all(np.abs(difference) < 5.0 * error)
    assert np.all(np.abs(difference) < ABSOLUTE)
