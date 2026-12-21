"""Script helpers: outputs, seeds, z-scores."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

import geometry

OUTPUTS = Path(__file__).resolve().parent / "outputs"
# S1c's oracles and scene helpers are reused, not copied
sys.path.append(str(Path(__file__).resolve().parent.parent / "s1c_common_random_numbers"))


def setup() -> None:
    geometry.set_variant()


def seeds(base: int, n: int) -> list[int]:
    """n independent 32-bit seeds hashed from ``base``."""
    return [int(s) for s in np.random.SeedSequence(base).generate_state(n)]


def generator(seed: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed))


def save(name: str, data: dict) -> None:
    """Write ``outputs/<name>.json`` with the machine's load, which the timings depend on."""
    OUTPUTS.mkdir(exist_ok=True)
    data = data | {"load_average_1_5_15_min_when_saved": os.getloadavg()}
    text = json.dumps(data, indent=2, default=lambda x: np.asarray(x).tolist())
    (OUTPUTS / f"{name}.json").write_text(text + "\n")
    print(name, text)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """z-scores of the difference of two sets of independent renders.

    a, b: (n_seeds, rows, cols, n_wavelengths). Pixel values with a standard error below 1e-6 of
    the image mean (deterministic pixels: float32 rounding, not noise) are left out of the pixel
    statistics. Wavelengths share paths, so their z-scores are not independent tests.
    """
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    diff = a.mean(0) - b.mean(0)
    noisy = se > 1e-6 * abs(b.mean())
    z = diff[noisy] / se[noisy]
    ia, ib = a.mean((1, 2)), b.mean((1, 2))  # (n_seeds, n_wavelengths)
    se_image = np.sqrt(ia.var(0, ddof=1) / len(a) + ib.var(0, ddof=1) / len(b))
    rel = ia.mean(0) / ib.mean(0) - 1
    z_image = (ia.mean(0) - ib.mean(0)) / np.maximum(se_image, 1e-30)
    noise_a = np.sqrt(a.var(0, ddof=1).mean()) / a.mean()
    noise_b = np.sqrt(b.var(0, ddof=1).mean()) / b.mean()
    return {
        "n_seeds": [len(a), len(b)],
        "pixel_z_rms": float(np.sqrt(np.mean(z**2))) if z.size else None,
        "pixel_z_max": float(np.abs(z).max()) if z.size else None,
        "n_pixel_values": int(z.size),
        "image_mean_rel_diff": rel,
        "image_mean_rel_se": se_image / ib.mean(0),
        "image_mean_z": z_image,
        "one_render_noise": [float(noise_a), float(noise_b)],
    }
