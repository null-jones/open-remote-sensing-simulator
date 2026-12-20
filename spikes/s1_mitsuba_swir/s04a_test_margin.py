"""Evidence for the slow plate test's tolerances: run its exact configuration over many disjoint seed sets.

tests/test_lambertian_slow.py renders 32 hashed seeds x 512 spp x 32x32 px and applies
tests/bandcheck.evaluate (|rel err| < 1 %, |z| < 5, SE within 0.3-2.5x the noise model).
This script repeats that for N_SETS seed sets derived from base seeds 10000, 10001, ...
(disjoint from the test's own base seed 7001) and records, per set, the worst relative
error, the worst |z|, the SE-to-model ratio range and whether the check passed.

Output: outputs/04a_test_margin.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s04a_test_margin.py [n_sets]
"""

from __future__ import annotations

import sys

import mitsuba as mi
import numpy as np

import s04a_lambertian_plate as case4a
import s1lib

sys.path.insert(0, str(s1lib.SPIKE_DIR / "tests"))
import bandcheck  # noqa: E402

N_SEEDS = 32
SPP = 512
SIZE_PX = 32
FIRST_BASE_SEED = 10000


def main(argv: list[str]) -> int:
    n_sets = int(argv[1]) if len(argv) > 1 else 50
    mi.set_variant("scalar_spectral")
    bands = case4a.plate_bandset()
    scene = case4a.build_scene(bands, SIZE_PX)
    expected = case4a.expected_film(bands, case4a.INCIDENCE_DEG)
    model = bandcheck.model_rel_sigma_of_mean("04a_lambertian", N_SEEDS, SPP, SIZE_PX)
    sets = []
    for k in range(n_sets):
        seeds = s1lib.derive_seeds(FIRST_BASE_SEED + k, N_SEEDS)
        per_seed = np.array([s1lib.render_band_images(scene, SPP, s).mean(axis=(0, 1)) for s in seeds])
        check = bandcheck.evaluate(per_seed, seeds, expected, model)
        sets.append(
            {
                "base_seed": FIRST_BASE_SEED + k,
                "max_abs_rel_err": float(np.max(np.abs(check.rel_err))),
                "max_abs_z": float(np.max(np.abs(check.z))),
                "max_rel_se": float(np.max(check.rel_se)),
                "se_ratio_min": float(np.min(check.se_ratio_to_model)),
                "se_ratio_max": float(np.max(check.se_ratio_to_model)),
                "passed": check.passed,
            }
        )
        print(sets[-1])
    summary = {
        "config": {"n_seeds": N_SEEDS, "spp": SPP, "size_px": SIZE_PX, "n_sets": n_sets, "first_base_seed": FIRST_BASE_SEED},
        "model_rel_sigma_of_mean": model,
        "worst_abs_rel_err": max(s["max_abs_rel_err"] for s in sets),
        "worst_abs_z": max(s["max_abs_z"] for s in sets),
        "largest_rel_se": max(s["max_rel_se"] for s in sets),
        "se_ratio_range": [min(s["se_ratio_min"] for s in sets), max(s["se_ratio_max"] for s in sets)],
        "n_passed": sum(s["passed"] for s in sets),
        "sets": sets,
    }
    s1lib.write_json("04a_test_margin.json", {"environment": s1lib.environment_info(), **summary})
    print({k: v for k, v in summary.items() if k not in ("sets", "model_rel_sigma_of_mean")})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
