"""Q1: are the light paths identical across wavelengths (same seed, scalar reflectances, monochrome variant)?

Usage: python q1_paths.py VARIANT      (VARIANT: scalar_rgb | metal_ad_mono)

(a) Single bounce, S1b's mixed-pixel scenes B2 and B3: with identical paths every pixel is the same
    linear combination of the material reflectances at every wavelength, pixel(lambda) = sum_k w_pk rho_k(lambda).
    Solve w_p from 8 wavelengths (least squares, float64) and predict 4 others. Control: a different seed per wavelength.
(b) Interreflection: V-groove (opening 60 deg), nadir sun or constant sky. For a fixed seed and no roulette the pixel value is a
    polynomial in the reflectances of degree <= number of bounces (every path contributes a product of reflectances), so a
    Chebyshev fit on some reflectances must predict held-out ones. Default roulette (rr_depth 5) breaks this.
"""

from __future__ import annotations

import argparse

import numpy as np
from numpy.polynomial import chebyshev as C

import crn
import s1lib

BASE_SEED = 20270401
FIT_WL = [400.0, 650.0, 900.0, 1150.0, 1450.0, 1750.0, 2050.0, 2450.0]
PRED_WL = [500.0, 1000.0, 1600.0, 2250.0]


def q1a(case_name: str, sampler: str, spp: int, seed: int) -> dict:
    scene, params, case, present = crn.mixed_pixel_scene(case_name, sampler)
    sp = crn.library()
    wls = FIT_WL + PRED_WL
    same = crn.render_wavelengths(scene, params, present, sp, wls, spp, seed)
    seeds = s1lib.derive_seeds(seed, len(wls))
    diff = np.array([crn.render_wavelengths(scene, params, present, sp, [w], spp, s)[0] for w, s in zip(wls, seeds, strict=True)])
    out = {"case": case_name, "sampler": sampler, "spp": spp, "seed": seed, "n_fit": len(FIT_WL), "n_pred": len(PRED_WL)}
    design = np.array([crn.rho_at(sp, w) for w in wls]) * crn.COS_SUN_OVER_PI  # (n_wl, 6)
    frac = crn.B.material_fractions(case)
    for label, imgs in (("same_seed", same), ("different_seeds", diff)):
        flat = imgs.reshape(len(wls), -1)
        w, *_ = np.linalg.lstsq(design[: len(FIT_WL)], flat[: len(FIT_WL)], rcond=None)
        fit_res = np.abs(design[: len(FIT_WL)] @ w - flat[: len(FIT_WL)]) / np.maximum(flat[: len(FIT_WL)], 1e-30)
        pred = design[len(FIT_WL) :] @ w
        pred_res = np.abs(pred - flat[len(FIT_WL) :]) / flat[len(FIT_WL) :]
        out[label] = {
            "fit_max_rel_residual": float(fit_res.max()),
            "predict_max_rel_residual": float(pred_res.max()),
            "predict_median_rel_residual": float(np.median(pred_res)),
            "weights_vs_area_fractions_max_abs_diff": float(np.abs(w.T.reshape(crn.IMAGE_PX, crn.IMAGE_PX, -1) - frac).max())
            if case.brightness is None
            else None,
            "weights_sum_range": [float(w.sum(0).min()), float(w.sum(0).max())],
        }
    return out


def _line_values(kind: str, r: np.ndarray) -> list[tuple[float, float]]:
    if kind == "scale":  # both faces scale together
        return [(float(x), 0.6 * float(x)) for x in r]
    if kind == "left":  # left face varies, right fixed
        return [(float(x), 0.6) for x in r]
    raise ValueError(kind)


def _fit_predict(r_fit, y_fit, r_test, deg):
    """Chebyshev fit of every pixel (columns of y) on r in [0, 1] -> predictions at r_test."""
    v = C.chebvander(2 * r_fit - 1, deg)
    coef, *_ = np.linalg.lstsq(v, y_fit, rcond=None)
    return C.chebvander(2 * r_test - 1, deg) @ coef


def groove_line(
    emitter: str,
    rr_depth: int,
    max_depth: int,
    sampler: str,
    kind: str,
    spp: int,
    seed: int,
    extra_test: tuple[float, ...] = (),
    blend: float | None = None,
) -> dict:
    """1-D polynomial identity test along a reflectance line. Returns residuals of held-out predictions."""
    scene, params = _groove(emitter, rr_depth, max_depth, sampler, blend)
    deg = max_depth - 1
    r_all = np.linspace(0.05, 0.95, 22)
    test_idx = np.arange(2, 22, 4)  # 5 held out, interior
    fit_idx = np.setdiff1d(np.arange(22), test_idx)

    def img(rl, rr):
        crn.set_groove(params, rl, rr)
        return crn.render(scene, spp, seed).ravel()

    vals = _line_values(kind, r_all)
    y = np.array([img(*v) for v in vals])
    pred = _fit_predict(r_all[fit_idx], y[fit_idx], r_all[test_idx], deg)
    res = np.abs(pred - y[test_idx]) / y[test_idx]
    out = {
        "emitter": emitter,
        "rr_depth": rr_depth,
        "max_depth": max_depth,
        "sampler": sampler,
        "line": kind,
        "spp": spp,
        "poly_degree": deg,
        "heldout_max_rel_residual": float(res.max()),
        "heldout_median_rel_residual": float(np.median(res)),
    }
    for t in extra_test:  # extra held-out points on the 'left' line (t = left reflectance), e.g. exactly 0
        yt = img(*_line_values("left", np.array([t]))[0])
        p = _fit_predict(r_all[fit_idx], y[fit_idx], np.array([t]), deg)[0]
        out[f"extra_t_{t:g}_max_abs_residual_over_image_max"] = float(np.abs(p - yt).max() / np.abs(yt).max())
        right = np.tile(np.arange(crn.IMAGE_PX) >= 8, crn.IMAGE_PX)
        out[f"extra_t_{t:g}_right_face_max_rel_residual"] = float((np.abs(p - yt)[right] / np.abs(yt)[right]).max())
    return out


def _groove(emitter, rr_depth, max_depth, sampler, blend):
    if blend is None:
        return (
            crn.groove_scene("sun" if emitter == "sun+sky" else emitter, rr_depth, max_depth, sampler)
            if emitter != "sun+sky"
            else _groove_two_emitters(rr_depth, max_depth, sampler)
        )
    bl = {
        "type": "blendbsdf",
        "weight": {"type": "uniform", "value": blend},
        "bsdf_0": crn.BLACK(),
        "bsdf_1": crn.uniform_bsdf(0.4),
    }
    br = {"type": "blendbsdf", "weight": {"type": "uniform", "value": blend}, "bsdf_0": crn.BLACK(), "bsdf_1": crn.uniform_bsdf(0.6)}
    return crn.groove_scene(emitter, rr_depth, max_depth, sampler, bsdf_left=bl, bsdf_right=br)


def _groove_two_emitters(rr_depth, max_depth, sampler):
    import mitsuba as mi

    scene, _params = crn.groove_scene("sun", rr_depth, max_depth, sampler, extra={"sky": {"type": "constant", "radiance": 0.5}})
    return scene, mi.traverse(scene)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    args = ap.parse_args()
    crn.set_variant(args.variant)
    s = s1lib.derive_seeds(BASE_SEED, 64)
    rows: dict = {"variant": args.variant, "base_seed": BASE_SEED, "a": [], "b": []}
    for case in ("B2", "B3"):
        for sampler in ("independent", "stratified"):
            r = q1a(case, sampler, 64, s[0])
            rows["a"].append(r)
            print(
                case,
                sampler,
                "same-seed predict max rel",
                f"{r['same_seed']['predict_max_rel_residual']:.2e}",
                "diff-seed",
                f"{r['different_seeds']['predict_max_rel_residual']:.2e}",
                flush=True,
            )
    i = 1
    for emitter in ("sun", "constant", "sun+sky"):
        for sampler in ("independent", "stratified"):
            for rr in (5, 100):
                r = groove_line(emitter, rr, 9, sampler, "scale", 64, s[i])
                rows["b"].append(r)
                print(emitter, sampler, "rr", rr, f"heldout max rel {r['heldout_max_rel_residual']:.2e}", flush=True)
            i += 1
    r = groove_line("sun", 100, 9, "independent", "scale", 64, s[i], blend=0.7)
    rows["b"].append({**r, "note": "blendbsdf(weight 0.7 const, black, rho)"})
    print("blend", f"{r['heldout_max_rel_residual']:.2e}")
    r = groove_line("sun", 100, 9, "independent", "left", 64, s[i + 1], extra_test=(1e-6, 0.0))
    rows["b"].append({**r, "note": "left reflectance line with extra held-out points 1e-6 and exactly 0"})
    print(r)
    s1lib.write_json(f"q1_paths_{args.variant}.json", rows)


if __name__ == "__main__":
    main()
