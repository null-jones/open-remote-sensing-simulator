"""Follow-up to s05 experiment D: is the stratified sampler unbiased per band at N = 300?

Experiment D (16 seeds) found one correlated group of 4 bands (j = 45, 120, 195, 270; the
4 shifted wavelengths of a sample always land 75 bands apart) at z ~ -4.8 for the stratified
sampler at N = 300. This reruns that configuration (plate, 64x64 px, 256 spp) with 64 fresh
hashed seeds and reports the per-band relative error, relative SE and z.

Output: outputs/05b_stratified_bias_check.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s05b_stratified_bias_check.py
"""

from __future__ import annotations

import math
import sys

import mitsuba as mi
import numpy as np

import s1lib

N_BANDS = 300
N_SEEDS = 64
SPP = 256
SIZE_PX = 64
INCIDENCE_DEG = 35.0
BASE_SEED = 503


def main(argv: list[str]) -> int:
    mi.set_variant(argv[1] if len(argv) > 1 else "scalar_spectral")
    bands = s1lib.tiling_bandset(N_BANDS)
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    expected = np.array([s1lib.integrate_product(s, [rho, e]) for s in bands.srfs]) * math.cos(math.radians(INCIDENCE_DEG)) / math.pi
    sc = mi.load_dict(s1lib.plate_scene_dict(bands, rho, e, INCIDENCE_DEG, SIZE_PX, SIZE_PX, sampler_type="stratified"))
    seeds = s1lib.derive_seeds(BASE_SEED, N_SEEDS)
    per_seed = np.array([s1lib.render_band_images(sc, SPP, s).mean(axis=(0, 1)) for s in seeds])
    cmp = s1lib.compare_bands(per_seed, expected)
    worst = int(np.argmax(np.abs(cmp["z"])))
    out = {
        "config": {"n_bands": N_BANDS, "n_seeds": N_SEEDS, "spp": SPP, "size_px": SIZE_PX, "sampler": "stratified", "base_seed": BASE_SEED},
        "max_abs_rel_err": float(np.max(np.abs(cmp["rel_err"]))),
        "max_abs_z": float(np.max(np.abs(cmp["z"]))),
        "worst_band": worst,
        "fraction_abs_z_below_3": float(np.mean(np.abs(cmp["z"]) < 3.0)),
        "bands_45_120_195_270": {
            "rel_err": cmp["rel_err"][[45, 120, 195, 270]].tolist(),
            "z": cmp["z"][[45, 120, 195, 270]].tolist(),
        },
        "per_band_z": cmp["z"].tolist(),
    }
    print({k: v for k, v in out.items() if k != "per_band_z"})
    s1lib.write_json("05b_stratified_bias_check.json", {"environment": s1lib.environment_info(), **out})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
