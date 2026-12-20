"""The one comparison used by every spike test, positive and negative.

A band estimate passes only if all of these hold:
  * seeds: at least MIN_SEEDS, all distinct;
  * accuracy: |relative error| < rel_tol (the WP-0.2 acceptance criterion, 1 %);
  * statistics: |z| < z_limit, with z = (mean - expected) / SE and SE estimated from the seeds;
  * noise sanity: SE / expected within se_ratio_bounds x the value predicted by the noise model
    (from the committed run), so a collapsed or inflated SE cannot make the z test meaningless.

Negative controls call the same function and assert that it rejects known-wrong inputs, so a
change that weakens the check (for example ``all`` -> ``any``) makes a control fail.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

import s1lib

MIN_SEEDS = 8


@dataclass(frozen=True)
class BandCheck:
    rel_err: np.ndarray
    z: np.ndarray
    rel_se: np.ndarray
    se_ratio_to_model: np.ndarray | None
    seeds_ok: bool
    rel_ok: np.ndarray
    z_ok: np.ndarray
    se_ok: np.ndarray

    @property
    def passed(self) -> bool:
        return bool(self.seeds_ok and np.all(self.rel_ok) and np.all(self.z_ok) and np.all(self.se_ok))

    def describe(self) -> str:
        worst = int(np.nanargmax(np.abs(self.z))) if np.any(np.isfinite(self.z)) else 0
        return (
            f"seeds_ok={self.seeds_ok}; max|rel_err|={np.nanmax(np.abs(self.rel_err)):.3e}; "
            f"max|z|={np.nanmax(np.abs(self.z)):.2f} (band {worst}); "
            f"failing bands: rel={np.flatnonzero(~self.rel_ok).tolist()} z={np.flatnonzero(~self.z_ok).tolist()} "
            f"se={np.flatnonzero(~self.se_ok).tolist()}"
        )


def evaluate(
    per_seed_band_means: np.ndarray,
    seeds: Sequence[int],
    expected: np.ndarray,
    model_rel_sigma_of_mean: np.ndarray | None,
    rel_tol: float = 0.01,
    z_limit: float = 5.0,
    se_ratio_bounds: tuple[float, float] = (0.3, 2.5),
) -> BandCheck:
    seeds_ok = len(seeds) >= MIN_SEEDS and len(set(seeds)) == len(seeds) and len(seeds) == per_seed_band_means.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):  # SE = 0 gives |z| = inf, which fails
        cmp = s1lib.compare_bands(per_seed_band_means, expected)
    z = cmp["z"]
    rel_ok = np.abs(cmp["rel_err"]) < rel_tol
    z_ok = np.isfinite(z) & (np.abs(z) < z_limit)
    if model_rel_sigma_of_mean is None:
        ratio = None
        se_ok = np.ones_like(rel_ok)
    else:
        ratio = cmp["rel_se"] / model_rel_sigma_of_mean
        se_ok = (ratio >= se_ratio_bounds[0]) & (ratio <= se_ratio_bounds[1])
    return BandCheck(cmp["rel_err"], z, cmp["rel_se"], ratio, seeds_ok, rel_ok, z_ok, se_ok)


def model_rel_sigma_of_mean(case_prefix: str, n_seeds: int, spp: int, size_px: int) -> np.ndarray:
    """Per-band relative standard deviation of an n_seeds-seed mean predicted from the committed run.

    The committed run's relative SE scales with 1 / sqrt(total samples per band), i.e. with
    sqrt(committed samples / test samples) for the same scene, bands and sampler.
    """
    rows = (s1lib.OUTPUT_DIR / f"{case_prefix}_scalar_spectral.csv").read_text().splitlines()
    header = rows[0].split(",")
    col = header.index("relative_standard_error")
    committed_rel_se = np.array([float(r.split(",")[col]) for r in rows[1:]])
    meta = json.loads((s1lib.OUTPUT_DIR / f"{case_prefix}_scalar_spectral.json").read_text())["config"]
    committed_samples = meta["n_seeds"] * meta["spp"] * meta["size_px"] ** 2
    test_samples = n_seeds * spp * size_px**2
    return committed_rel_se * math.sqrt(committed_samples / test_samples)
