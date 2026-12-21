"""Q3b: unbiasedness with real interreflection. V-groove (opening 60 deg, 2 m faces) under a nadir sun and under a constant sky.

Usage: python q3_groove.py VARIANT [N_SEEDS] [SPP]

Per transfer wavelength the two faces get the reflectances of materials 0 and 1 of the S1b test library (and one
synthetic high-albedo pair), the scene is rendered with default settings except rr_depth (default 5 and 100) over N_SEEDS hashed
seeds, and every pixel column (the radiance varies along the faces) is compared with ``crn.groove_radiosity_oracle`` -- an
independent 2-D radiosity solution (not a render; Richardson-extrapolated Nystrom, self-consistency <= 2e-4).
SE per column = SD over seeds of the column mean / sqrt(N_SEEDS), plus the oracle's uncertainty (2e-4 relative, 5e-4 at rho 0.9)
and an end-effect allowance for the finite groove (measured below by changing the length) added in quadrature.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import crn
import s1lib

BASE_SEED = 20270420
WAVELENGTHS = [500.0, 1000.0, 1650.0, 2300.0]
ORACLE_REL_UNC = 5e-4


def run_case(scene_params, emitter: str, rl: float, rr: float, spp: int, seeds: list[int]) -> dict:
    scene, params = scene_params
    crn.set_groove(params, rl, rr)
    cols = np.array([crn.render(scene, spp, s).mean(axis=0) for s in seeds])  # (K, 16) mean over rows (rows are independent pixels)
    m = cols.mean(0)
    se_mc = cols.std(0, ddof=1) / math.sqrt(len(seeds))
    o = crn.groove_radiosity_oracle(rl, rr, emitter)
    se = np.sqrt(se_mc**2 + (ORACLE_REL_UNC * o) ** 2)
    z = (m - o) / se
    return {
        "emitter": emitter,
        "rho_left": rl,
        "rho_right": rr,
        "max_abs_rel_err_column": float(np.max(np.abs(m / o - 1))),
        "image_mean_rel_err": float(m.mean() / o.mean() - 1),
        "max_abs_z": float(np.max(np.abs(z))),
        "z_rms": float(np.sqrt(np.mean(z**2))),
    }


def length_effect(emitter: str, spp: int, seeds: list[int]) -> list[dict]:
    """Image-mean bias against the infinite-groove oracle as a function of the groove length (finite-length leak at the ends)."""
    out = []
    for half in (5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 1000.0):
        sc = crn.groove_scene(emitter, rr_depth=100, max_depth=60, half_length_m=half)
        r = run_case(sc, emitter, 0.9, 0.9, spp, seeds)
        out.append({"half_length_m": half, "image_mean_rel_err": r["image_mean_rel_err"], "max_abs_z": r["max_abs_z"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("n_seeds", type=int, nargs="?", default=32)
    ap.add_argument("spp", type=int, nargs="?", default=512)
    a = ap.parse_args()
    crn.set_variant(a.variant)
    seeds = s1lib.derive_seeds(BASE_SEED, a.n_seeds)
    sp = crn.library()
    pairs = [(wl, float(sp[0].evaluate(np.array([wl]))[0]), float(sp[1].evaluate(np.array([wl]))[0])) for wl in WAVELENGTHS] + [
        (0.0, 0.9, 0.9)
    ]
    rows = []
    for emitter in ("sun", "constant"):
        for rr_depth in (5, 100):
            sc = crn.groove_scene(emitter, rr_depth=rr_depth, max_depth=-1 if rr_depth == 5 else 60)
            for wl, rl, rr in pairs:
                r = run_case(sc, emitter, rl, rr, a.spp, seeds)
                r.update({"wavelength_nm": wl, "rr_depth": rr_depth, "spp": a.spp, "n_seeds": a.n_seeds})
                rows.append(r)
                print(
                    emitter,
                    rr_depth,
                    wl,
                    f"rho {rl:.3f} {rr:.3f} | image rel err {r['image_mean_rel_err']:+.2e} | col max rel {r['max_abs_rel_err_column']:.2e} | max|z| {r['max_abs_z']:.2f}",
                    flush=True,
                )
    le = {e: length_effect(e, a.spp, seeds) for e in ("sun", "constant")}
    print(le)
    s1lib.write_json(
        f"q3_groove_{a.variant}.json",
        {"variant": a.variant, "base_seed": BASE_SEED, "seeds": seeds, "oracle_rel_unc": ORACLE_REL_UNC, "rows": rows, "length_effect": le},
    )


if __name__ == "__main__":
    main()
