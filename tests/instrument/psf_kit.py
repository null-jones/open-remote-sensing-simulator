"""Oracles for the blur tests, written independently of ``orss.instrument.psf``."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

EDGE_ANGLE_DEG = 5.0


def normal_coordinate(rows: int, cols: int, angle_deg: float = EDGE_ANGLE_DEG) -> np.ndarray:
    """Signed distance of each pixel centre from a near-vertical edge through the middle, px."""
    a = np.radians(angle_deg)
    x = np.arange(cols) + 0.5 - cols / 2 - 0.137  # off the pixel grid
    y = np.arange(rows) + 0.5 - rows / 2
    out: np.ndarray = x[None, :] * np.cos(a) + y[:, None] * np.sin(a)
    return out


def square_pixel_edge(u: np.ndarray, angle_deg: float = EDGE_ANGLE_DEG) -> np.ndarray:
    """A unit step averaged over a square pixel, exactly: the pixel's projection on the edge's
    normal is the convolution of two boxes, whose second integral is a sum of squared ramps."""
    a, b = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))

    def ramp2(t: np.ndarray) -> np.ndarray:
        return np.asarray(np.maximum(t, 0.0) ** 2 / 2.0)

    out: np.ndarray = (
        ramp2(u + (a + b) / 2)
        - ramp2(u + (a - b) / 2)
        - ramp2(u - (a - b) / 2)
        + ramp2(u - (a + b) / 2)
    ) / (a * b)
    return out


def gaussian_blurred_edge(u: np.ndarray, sigma: float, nodes: int = 64) -> np.ndarray:
    """A Gaussian-blurred step averaged over a square pixel, by midpoint quadrature."""
    a, b = np.cos(np.radians(EDGE_ANGLE_DEG)), np.sin(np.radians(EDGE_ANGLE_DEG))
    t = (np.arange(nodes) + 0.5) / nodes - 0.5
    out = np.zeros_like(u)
    for y in t:
        out += ndtr((u[..., None] + a * t + b * y) / sigma).mean(axis=-1)
    return np.asarray(out / nodes)


def slanted_edge_mtf(
    image: np.ndarray, frequency: float, angle_deg: float = EDGE_ANGLE_DEG, oversample: int = 8
) -> float:
    """MTF across a slanted edge at ``frequency`` (cycles per pixel, along the normal), after
    ISO 12233 with the edge's position known: bin the pixels by distance, differentiate, Fourier
    transform, and divide out the bin's and the difference's own responses."""
    u = normal_coordinate(*image.shape, angle_deg)
    keep = np.abs(u) < 12.0
    bins = np.floor((u[keep] + 12.0) * oversample).astype(int)
    total = np.bincount(bins, weights=image[keep], minlength=24 * oversample)
    count = np.bincount(bins, minlength=24 * oversample)
    assert count.min() > 0
    esf = total / count
    lsf = np.diff(esf)
    at = np.arange(lsf.size) / oversample
    spectrum = abs(np.sum(lsf * np.exp(-2j * np.pi * frequency * at)))
    step = np.sinc(frequency / oversample)
    return float(spectrum / abs(lsf.sum()) / step**2)
