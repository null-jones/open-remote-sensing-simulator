"""Q6: is the same seed bit-identical across runs?

For each variant (scalar_spectral, and metal_ad_spectral if available) and each scene
(case-4a plate, case-4b furnace), render the same seed several times and compare
SHA-256 hashes of the raw float32 film tensors:

  same process, repeated            -> same hash?
  separate processes                -> same hash?
  different thread count (scalar)   -> same hash?  (with the default automatic block size,
                                       and with the integrator's block_size fixed)
  reconstruction filter with a border (gaussian, so neighbouring blocks overlap) -> same hash?
  a higher sample count (1024 spp)  -> same hash? (GPU atomics accumulate in arbitrary order)
  a different seed                  -> different hash (sanity check)

Output: outputs/06_determinism.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s06_determinism.py
"""

from __future__ import annotations

import json
import subprocess
import sys

import s1lib

SEED_A, SEED_B = s1lib.derive_seeds(601, 2)

CHILD = r"""
import hashlib, json, sys
import drjit as dr
import mitsuba as mi
import numpy as np
sys.path.insert(0, sys.argv[1])
import s1lib
variant, kind, rfilter, seed, threads, repeats, block = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
spp = int(sys.argv[9])
mi.set_variant(variant)
if threads > 0:
    dr.set_thread_count(threads)
if kind == "plate":
    bands = s1lib.even_bandset(24, 420.0, 2480.0, fwhm_nm=20.0)
    d = s1lib.plate_scene_dict(bands, s1lib.plate_reflectance_spectrum(), s1lib.solar_like_irradiance_spectrum(), 35.0, 64, 64)
else:
    bands = s1lib.even_bandset(21, 450.0, 2450.0, fwhm_nm=60.0)
    d = s1lib.furnace_scene_dict(bands, s1lib.furnace_reflectance_spectrum(), s1lib.furnace_emission_spectrum(), 64, 64)
d["sensor"]["film"]["rfilter"] = {"type": rfilter}
# block = 0 means Mitsuba's automatic block size (chosen from the thread count)
if block > 0:
    d["integrator"]["block_size"] = block
else:
    del d["integrator"]["block_size"]
scene = mi.load_dict(d)
hashes = []
images = []
for _ in range(repeats):
    img = np.array(mi.render(scene, spp=spp, seed=seed), dtype=np.float32)
    hashes.append(hashlib.sha256(img.tobytes()).hexdigest()[:16])
    images.append(img.astype(np.float64))
# largest absolute pixel difference between repeats, relative to the band's mean value
band_mean = images[0].mean(axis=(0, 1))
diff = max((float(np.max(np.abs(im - images[0]) / band_mean)) for im in images[1:]), default=0.0)
print("RESULT_JSON " + json.dumps({"hashes": hashes, "threads": dr.thread_count(), "max_rel_diff": diff}))
"""


def run(variant: str, kind: str, rfilter: str, seed: int, threads: int = 0, repeats: int = 1, block: int = 0, spp: int = 64) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            CHILD,
            str(s1lib.SPIKE_DIR),
            variant,
            kind,
            rfilter,
            str(seed),
            str(threads),
            str(repeats),
            str(block),
            str(spp),
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON ")), None)
    if line is None:
        raise RuntimeError(f"child failed: {proc.stderr[-1000:]}")
    return json.loads(line.removeprefix("RESULT_JSON "))


def main() -> None:
    results = []
    for variant in ["scalar_spectral", "metal_ad_spectral"]:
        for kind in ["plate", "furnace"]:
            for rfilter in ["box", "gaussian"]:
                in_process = run(variant, kind, rfilter, seed=SEED_A, repeats=3)
                other_process = run(variant, kind, rfilter, seed=SEED_A, repeats=1)
                other_seed = run(variant, kind, rfilter, seed=SEED_B, repeats=1)
                entry = {
                    "variant": variant,
                    "scene": kind,
                    "rfilter": rfilter,
                    "seed_a_same_process_x3": in_process["hashes"],
                    "seed_a_same_process_max_pixel_diff_rel_to_band_mean": in_process["max_rel_diff"],
                    "seed_a_new_process": other_process["hashes"][0],
                    "seed_b": other_seed["hashes"][0],
                    "threads_default": in_process["threads"],
                }
                if variant.startswith("scalar"):
                    entry["seed_a_threads_1"] = run(variant, kind, rfilter, seed=SEED_A, threads=1)["hashes"][0]
                    entry["seed_a_threads_3"] = run(variant, kind, rfilter, seed=SEED_A, threads=3)["hashes"][0]
                    fixed = [run(variant, kind, rfilter, seed=SEED_A, threads=t, block=16)["hashes"][0] for t in (0, 1, 3, 7)]
                    entry["block16_seed_a_threads_default_1_3_7"] = fixed
                    entry["block16_identical_across_thread_counts"] = len(set(fixed)) == 1
                high_run = run(variant, kind, rfilter, seed=SEED_A, repeats=3, block=16, spp=1024)
                high = high_run["hashes"]
                entry["block16_spp1024_seed_a_same_process_x3"] = high
                entry["block16_spp1024_max_pixel_diff_rel_to_band_mean"] = high_run["max_rel_diff"]
                entry["spp1024_identical"] = len(set(high)) == 1
                ref = in_process["hashes"][0]
                same = [*in_process["hashes"], other_process["hashes"][0]] + [
                    entry[k] for k in ("seed_a_threads_1", "seed_a_threads_3") if k in entry
                ]
                entry["all_seed_a_identical"] = all(h == ref for h in same)
                entry["seed_b_differs"] = other_seed["hashes"][0] != ref
                results.append(entry)
                print(json.dumps(entry))
    s1lib.write_json("06_determinism.json", {"spp_default": 64, "size_px": 64, "seed_a": SEED_A, "seed_b": SEED_B, "results": results})


if __name__ == "__main__":
    main()
