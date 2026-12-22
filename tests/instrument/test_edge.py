"""The slanted-edge measurement, on edges whose MTF is known in closed form.

Oracle: a step averaged over square pixels (exact), or blurred by a Gaussian and averaged by
quadrature; its MTF along the normal is the pixel's sinc times the Gaussian.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr

from orss.errors import InstrumentShapeError, InvalidSignalError
from orss.instrument import measure_edge_mtf

SIGMA = 0.43


def edge(angle_deg: float, sigma: float, rows: int = 96, cols: int = 64) -> np.ndarray:
    """A unit step tilted ``angle_deg`` from the columns, pixel-averaged (32 x 32 points)."""
    a = np.radians(angle_deg)
    x = np.arange(cols) + 0.5 - cols / 2 - 0.21
    y = np.arange(rows) + 0.5 - rows / 2
    u = x[None, :] * np.cos(a) + y[:, None] * np.sin(a)
    t = (np.arange(32) + 0.5) / 32 - 0.5
    out = np.zeros_like(u)
    for dy in t:
        v = u[..., None] + np.cos(a) * t + np.sin(a) * dy
        out += (ndtr(v / sigma) if sigma else (v > 0)).mean(axis=-1)
    return np.asarray(out / t.size)


def true_mtf(f: np.ndarray, angle_deg: float, sigma: float) -> np.ndarray:
    a = np.radians(angle_deg)
    pixel = np.sinc(f * np.cos(a)) * np.sinc(f * np.sin(a))
    return np.asarray(np.abs(pixel) * np.exp(-2 * (np.pi * sigma * f) ** 2))


FREQUENCIES = np.array([0.0, 0.125, 0.25, 0.375, 0.5])


@pytest.mark.parametrize("angle", [-20.0, -5.0, 3.0, 5.0, 10.0, 25.0])
@pytest.mark.parametrize("sigma", [0.0, SIGMA])
def test_the_mtf_of_an_edge_at_several_angles(angle: float, sigma: float) -> None:
    """Within 0.012 absolute: binning, the window and the fitted position."""
    found = measure_edge_mtf(edge(angle, sigma))
    assert found.near_vertical
    assert found.angle_deg == pytest.approx(abs(angle), abs=0.05)
    np.testing.assert_allclose(
        found.mtf(FREQUENCIES), true_mtf(FREQUENCIES, angle, sigma), atol=0.012
    )


def test_a_horizontal_edge_and_the_other_polarity_and_any_unit() -> None:
    image = 7.0 - 3.0 * edge(8.0, SIGMA).T
    found = measure_edge_mtf(image)
    assert not found.near_vertical
    np.testing.assert_allclose(
        found.mtf(FREQUENCIES), true_mtf(FREQUENCIES, 8.0, SIGMA), atol=0.012
    )


def test_noise_of_one_percent_of_the_contrast() -> None:
    """20 draws (seeds spawned from 1213): the mean is within 0.01 of the truth at Nyquist and
    the scatter below 0.03, so the noise neither biases the result much nor swamps it."""
    clean = edge(5.0, SIGMA, rows=120)
    found = []
    for seed in np.random.SeedSequence(1213).spawn(20):
        noisy = clean + 0.01 * np.random.default_rng(seed).standard_normal(clean.shape)
        found.append(float(measure_edge_mtf(noisy).mtf(0.5)))
    truth = float(true_mtf(np.array(0.5), 5.0, SIGMA))
    assert np.mean(found) == pytest.approx(truth, abs=0.01)
    assert np.std(found) < 0.03


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.ones((32, 32)), "no edge"),
        (edge(0.0, SIGMA), "too close"),
        (np.full((32, 32), np.nan), "finite"),
        (np.pad(np.ones((32, 2)), ((0, 0), (30, 0))), "6 pixels"),
    ],
)
def test_what_cannot_be_measured_is_refused(image: np.ndarray, message: str) -> None:
    with pytest.raises(InvalidSignalError, match=message):
        measure_edge_mtf(image)


def test_a_wrong_shape_or_oversampling_is_refused() -> None:
    with pytest.raises(InstrumentShapeError):
        measure_edge_mtf(np.ones(16))
    with pytest.raises(InvalidSignalError, match="oversample"):
        measure_edge_mtf(edge(5.0, 0.0), oversample=40)


def test_the_line_fit_is_refined_and_its_residual_says_when_not_to_trust_it() -> None:
    """A wide edge at 25 degrees: one fit leaves the line's edges 0.06 px off a straight line,
    the refits under 0.01. An edge bent by 2 pixels has a residual of about 1 px."""
    assert measure_edge_mtf(edge(25.0, 2.0, rows=64, cols=96)).fit_rms_px < 0.01
    bent = np.stack(
        [np.roll(row, round(3 * ((i - 48) / 48) ** 2)) for i, row in enumerate(edge(5.0, SIGMA))]
    )
    assert measure_edge_mtf(bent).fit_rms_px > 0.1


def test_an_edge_close_to_the_side_of_the_image_is_refused() -> None:
    """Five pixels on one side gave an MTF 0.03 too high without a word."""
    image = edge(5.0, SIGMA, rows=32, cols=64)[:, 27:]
    with pytest.raises(InvalidSignalError, match="at least 6 pixels"):
        measure_edge_mtf(image)
