"""Q1c: an exactly-zero reflectance decorrelates a render on ``scalar_rgb`` (review finding 1); the keep-alive channel fixes it.

Usage: python q1c_zero.py VARIANT       (scalar_rgb | metal_ad_mono)

Mechanism (path.cpp): a path stops when ``throughput_max == 0``. In scalar mode the sampler is seeded once per pixel and its stream runs on through that
pixel's samples, so an early stop shifts every later sample. In the wavefront (JIT) variants every sample has its own stream: harmless.

Scene: V-groove (opening 60 deg) under a ``constant`` sky (noisy: BSDF and emitter sampling), rho_right 0.6, rho_left 0 or tiny, roulette off
(``rr_depth`` 100 > ``max_depth`` 9). Hashed seeds. The reference is the render with rho_left = 1e-6, which shares its paths with every positive
reflectance. Compared on the right face (columns >= 8) where the value is a noisy interreflection sum.
"""

from __future__ import annotations

import sys

import numpy as np

import crn
import s1lib

BASE_SEED = 20270502
N_SEEDS = 4
SPP = 32
RIGHT_FACE = np.s_[:, crn.IMAGE_PX // 2 :]


def _rms_rel(a: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a / ref - 1.0) ** 2)))


def _max_rel(a: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(a / ref - 1.0)))


def _rgb_groove(left: list[float], right: list[float]):
    scene, params = crn.groove_scene("constant", 100, 9, "independent", bsdf_left=crn.rgb_bsdf(0.41), bsdf_right=crn.rgb_bsdf(0.62))
    crn.set_reflectances_by_key(params, {"face_l": left, "face_r": right})
    return scene, params


def measure(variant: str) -> dict:
    crn.set_variant(variant)
    rows = []
    for seed in s1lib.derive_seeds(BASE_SEED, N_SEEDS):
        scene, params = crn.groove_scene("constant", 100, 9, "independent")
        crn.set_groove(params, 1e-6, 0.6)
        ref = crn.render(scene, SPP, seed)
        crn.set_groove(params, 0.0, 0.6)
        zero = crn.render(scene, SPP, seed)
        crn.set_groove(params, 1e-5, 0.6)
        other = crn.render(scene, SPP, seed)  # a second positive reflectance: shares the paths of the reference
        row = {
            "seed": seed,
            "zero_vs_ref_rms_rel": _rms_rel(zero[RIGHT_FACE], ref[RIGHT_FACE]),
            "positive_vs_ref_max_rel": _max_rel(other[RIGHT_FACE], ref[RIGHT_FACE]),
            "noise_rms_rel_of_ref": float(np.std(ref[RIGHT_FACE]) / np.mean(ref[RIGHT_FACE])),
        }
        if variant == "scalar_rgb":
            # keep-alive: channel 0 true values (left exactly 0), channel 1 the same as channel 0's right value, channel 2 constant 0.5
            sc3, p3 = _rgb_groove([0.0, 0.0, 0.5], [0.6, 0.6, 0.5])
            packed = crn.render(sc3, SPP, seed, channels=True)
            row["keepalive_ch0_vs_ref_max_rel"] = _max_rel(packed[..., 0][RIGHT_FACE], ref[RIGHT_FACE])
            # packing with a zero in the left material in every channel (no keep-alive): fails like the plain zero render
            sc0, p0 = _rgb_groove([0.0, 0.0, 0.0], [0.6, 0.6, 0.6])
            packed0 = crn.render(sc0, SPP, seed, channels=True)
            row["packed_all_zero_left_vs_ref_rms_rel"] = _rms_rel(packed0[..., 0][RIGHT_FACE], ref[RIGHT_FACE])
            # one zero channel among positive ones: throughput_max stays > 0, so nothing breaks
            sc1, p1 = _rgb_groove([0.0, 1e-3, 1e-6], [0.6, 0.6, 0.6])
            packed1 = crn.render(sc1, SPP, seed, channels=True)
            row["packed_one_zero_channel_ch0_vs_ref_rms_rel"] = _rms_rel(packed1[..., 0][RIGHT_FACE], ref[RIGHT_FACE])
        rows.append(row)
    return {"variant": variant, "spp": SPP, "base_seed": BASE_SEED, "rows": rows}


def main() -> None:
    res = measure(sys.argv[1])
    for r in res["rows"]:
        print({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()})
    s1lib.write_json(f"q1c_zero_{res['variant']}.json", res)


if __name__ == "__main__":
    main()
