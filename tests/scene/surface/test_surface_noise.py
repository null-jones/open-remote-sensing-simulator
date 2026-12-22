"""WP-1.13a (f): no visible lattice alignment, no repeats, sound far from the origin."""

import numpy as np
import pytest

from orss.scene.surface import cellular_noise, fractal_noise, uniform_noise

PAIRS = 200_000


@pytest.mark.parametrize("scales", [(1.0,), (4.0, 1.3, 0.4)], ids=["one_octave", "fractal"])
@pytest.mark.parametrize("lag", [0.15, 0.5, 1.1])
def test_f_semivariogram_is_the_same_in_every_direction(
    scales: tuple[float, ...], lag: float
) -> None:
    """``gamma(h) = E[(n(x + h) - n(x))**2] / 2`` over 12 directions of ``h``.

    With 200 000 random pairs the standard error of each ``gamma`` is below 0.5%; 3% is
    allowed, the stated tolerance of isotropy.
    """
    rng = np.random.default_rng(np.random.SeedSequence([1135, int(100 * lag)]))
    start = rng.uniform(-500.0, 500.0, (PAIRS, 2))
    base = fractal_noise(start, 17, scales)
    gamma = []
    for angle in np.arange(12) * np.pi / 12:
        step = lag * scales[0] * np.array([np.cos(angle), np.sin(angle)])
        gamma.append(np.mean((fractal_noise(start + step, 17, scales) - base) ** 2) / 2)
    gamma = np.array(gamma)
    assert np.max(np.abs(gamma / gamma.mean() - 1.0)) < 0.03


@pytest.mark.parametrize(
    "shift",
    [(256.0, 0.0), (0.0, 289.0), (1024.0, 1024.0), (4096.0, 0.0), (10_000.0, 0.0), (0, -10_000.0)],
)
def test_f_no_repeats_over_ten_kilometres(shift: tuple[float, float]) -> None:
    """The field and its copy shifted by a period of common table-based noise, or by up to
    10 km, are uncorrelated (standard error ``1 / sqrt(n)`` for points far apart)."""
    points = np.random.default_rng(3).uniform(0.0, 3000.0, (40_000, 2))
    a = fractal_noise(points, 23, (1.0,))
    b = fractal_noise(points + shift, 23, (1.0,))
    assert abs(np.corrcoef(a, b)[0, 1]) < 5.0 / np.sqrt(len(points))


@pytest.mark.parametrize("centre", [(0.0, 0.0), (1e6, -1e6), (-3e6, -2e6)])
def test_f_noise_is_continuous_and_alike_far_from_the_origin(
    centre: tuple[float, float],
) -> None:
    points = np.random.default_rng(4).uniform(-100.0, 100.0, (100_000, 2)) + centre
    values = fractal_noise(points, 5, (2.0, 0.5))
    assert abs(values.mean()) < 0.02
    assert 0.3 < values.std() < 0.6
    # Lipschitz: the noise changes by less than about 10 per scale length.
    step = fractal_noise(points + np.array([1e-4, 0.0]), 5, (2.0, 0.5)) - values
    assert np.abs(step).max() < 1e-3
    assert abs(uniform_noise(points, 5, (2.0, 0.5)).mean() - 0.5) < 0.02


def test_f_lattice_boundaries_are_continuous_for_negative_coordinates() -> None:
    x = np.linspace(-3.0, 3.0, 60_001)
    line = np.stack([x, np.full_like(x, -0.37)], axis=1)
    assert np.abs(np.diff(fractal_noise(line, 1, (1.0,)))).max() < 2e-3


def test_f_cellular_noise_distances() -> None:
    points = np.random.default_rng(5).uniform(-50.0, 50.0, (50_000, 2))
    cells = cellular_noise(points, 3, 2.0)
    assert np.all(cells.f1_m <= cells.f2_m)
    assert cells.f1_m.max() < 2.0 * np.sqrt(2.0)
    assert 0.0 <= cells.value.min() <= cells.value.max() < 1.0
    assert abs(cells.value.mean() - 0.5) < 0.05
