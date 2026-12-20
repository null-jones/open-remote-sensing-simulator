"""Pitfall P13: Russian roulette in highly reflective closed scenes (review item A5c).

Mitsuba 3.9.1 'path' (src/integrators/path.cpp, lines ~321-328):
    rr_prob = min(max(throughput) * eta^2, 0.95);  continue with probability rr_prob;
    throughput /= rr_prob.
In a closed scene of wall reflectance rho the surviving throughput is multiplied by
rho / 0.95 per bounce once the cap is reached, so for rho > 0.95 the weights grow
geometrically, and the second moment of the estimator, sum_k (rho^2 / 0.95)^k, diverges for
rho > sqrt(0.95) ~ 0.975. The estimator is still unbiased in expectation, but its variance is
infinite: finite runs are typically low with rare huge outliers, and seed-based standard
errors are meaningless.

Scene: the cube furnace with spectrally flat walls (reflectance rho, emitted radiance 1),
a single 900-1100 nm box band, 16x16 px, 16 spp per seed, 512 hashed seeds.
  unbounded   max_depth = -1, rr_depth = 5: expected 1 / (1 - rho)
  capped      max_depth = D, rr_depth = D (no roulette): expected sum_{k<D} rho^k
For rho = 0.9 (finite variance) and 0.99 (infinite variance). Reported: mean, SE, relative
error, z, and the excess kurtosis of the per-seed means (0 for a Gaussian).

Output: outputs/09_roulette.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s09_roulette.py
"""

from __future__ import annotations

import sys

import mitsuba as mi
import numpy as np

import s1lib

SIZE_PX = 16
SPP = 16
N_SEEDS = 512
BASE_SEED = 901
CAPPED_DEPTH = 100


def per_seed_values(rho: float, max_depth: int, rr_depth: int, seeds: list[int]) -> np.ndarray:
    band = s1lib.TabulatedSpectrum(np.array([900.0, 1100.0]), np.ones(2))
    bands = s1lib.BandSet(("band_000",), np.array([1000.0]), np.array([200.0]), (band,))
    d = s1lib.furnace_scene_dict(
        bands, s1lib.flat_spectrum(rho), s1lib.flat_spectrum(1.0), SIZE_PX, SIZE_PX, max_depth=max_depth, rr_depth=rr_depth
    )
    sc = mi.load_dict(d)
    return np.array([s1lib.render_band_images(sc, SPP, s).mean() / 200.0 for s in seeds])


def summarise(values: np.ndarray, expected: float) -> dict:
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    centred = values - values.mean()
    kurt = float(np.mean(centred**4) / np.mean(centred**2) ** 2 - 3.0)
    return {
        "expected": expected,
        "mean": mean,
        "standard_error": se,
        "relative_error": mean / expected - 1.0,
        "z": (mean - expected) / se,
        "excess_kurtosis_of_per_seed_means": kurt,
        "median_per_seed": float(np.median(values)),
        "max_per_seed": float(values.max()),
    }


def main(argv: list[str]) -> int:
    mi.set_variant(argv[1] if len(argv) > 1 else "scalar_spectral")
    seeds = s1lib.derive_seeds(BASE_SEED, N_SEEDS)
    results = {}
    for rho in (0.9, 0.99):
        unbounded = summarise(per_seed_values(rho, -1, 5, seeds), 1.0 / (1.0 - rho))
        capped = summarise(per_seed_values(rho, CAPPED_DEPTH, CAPPED_DEPTH, seeds), (1.0 - rho**CAPPED_DEPTH) / (1.0 - rho))
        results[f"rho_{rho}"] = {"unbounded_rr5": unbounded, f"capped_depth_{CAPPED_DEPTH}_no_rr": capped}
        print(rho, "unbounded", unbounded)
        print(rho, "capped", capped)
    s1lib.write_json(
        "09_roulette.json",
        {
            "environment": s1lib.environment_info(),
            "config": {"size_px": SIZE_PX, "spp": SPP, "n_seeds": N_SEEDS, "base_seed": BASE_SEED, "band_nm": [900, 1100]},
            "results": results,
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
