"""Q7: where the method breaks. BSDF plugin inventory and a numerical test of path sharing for safe and unsafe BSDFs.

Usage: python q7_limits.py VARIANT

A horizontal plate with the BSDF under test is lit by a ``constant`` emitter (radiance 1, MIS between BSDF and emitter sampling) and
seen by a nadir orthographic camera, 16 x 16 px, SPP samples per pixel, K independent seeds. For two parameter settings A and B
(standing for two wavelengths) the same seeds are rendered. With identical paths x_B(p, s) = c x_A(p, s) with c a constant
(single material, one bounce, the only difference is the weight), so the correlation of the per-pixel relative noise
e = x / <x> - 1 between A and B is 1. Reported per case: correlation of e_A and e_B over (pixel, seed), the SD of
ln(x_B / x_A) over (pixel, seed) (= the single-render jitter of the *ratio* K_B / K_A, i.e. of the spectrum's shape; 0 if paths are shared)
and the SD of e_A itself (the noise level) for scale.
"""

from __future__ import annotations

import argparse

import numpy as np

import crn
import s1lib

BASE_SEED = 20270430
SPP = 16
N_SEEDS = 32


BSDF_CANDIDATES = [
    "blendbsdf",
    "bumpmap",
    "conductor",
    "dielectric",
    "diffuse",
    "hair",
    "mask",
    "measured",
    "measured_polarized",
    "normalmap",
    "null",
    "plastic",
    "pplastic",
    "principled",
    "principledthin",
    "roughconductor",
    "roughdielectric",
    "roughplastic",
    "thindielectric",
    "twosided",
    "rpv",
    "hapke",
    "ward",
    "phong",
    "roughdiffuse",
    "difftrans",
    "diffuse_transmitter",
]
"""Every BSDF name of the Mitsuba 3 documentation plus names a user might expect (rpv, hapke, ward, roughdiffuse, difftrans...).
Loading arbitrary plugins with default properties can crash the process (``bitmap`` does), so presence is decided from the
plugin file list of the installed wheel, not by loading."""


def plugin_inventory() -> dict:
    from pathlib import Path

    import mitsuba as mi

    names = sorted(p.stem for p in (Path(mi.__file__).parent / "plugins").glob("*.dylib"))
    return {
        "all_plugins": names,
        "bsdf_present": [n for n in BSDF_CANDIDATES if n in names],
        "bsdf_absent": [n for n in BSDF_CANDIDATES if n not in names],
    }


def _scene(bsdf: dict):
    import mitsuba as mi

    d = {
        "type": "scene",
        "integrator": crn.integrator_dict(rr_depth=100, max_depth=-1),
        "sensor": crn.top_camera("independent", 16),
        "plate": {"type": "rectangle", "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]), "bsdf": bsdf},
        "sky": {"type": "constant", "radiance": 1.0},
    }
    sc = mi.load_dict(d)
    return sc, mi.traverse(sc)


def _set(params, suffix: str, value: float) -> None:
    import drjit as dr
    import mitsuba as mi

    keys = [k for k in params.keys() if k.startswith("plate.bsdf") and k.endswith(suffix)]  # noqa: SIM118
    if len(keys) != 1:
        raise KeyError((suffix, keys))
    params[keys[0]] = mi.Float(float(value)) if dr.is_jit_v(mi.Float) else float(value)


CASES = {
    # name: (bsdf dict, {param suffix: (value_A, value_B)}, expected verdict)
    "diffuse (reflectance A=0.2, B=0.7)": (
        {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.3}},
        {"reflectance.value": (0.2, 0.7)},
        "safe",
    ),
    "roughconductor (eta, k, specular_reflectance vary; alpha fixed)": (
        {
            "type": "roughconductor",
            "alpha": 0.3,
            "eta": {"type": "uniform", "value": 0.2},
            "k": {"type": "uniform", "value": 3.0},
            "specular_reflectance": {"type": "uniform", "value": 1.0},
        },
        {"eta.value": (0.2, 1.1), "k.value": (3.0, 6.5), "specular_reflectance.value": (1.0, 0.6)},
        "safe",
    ),
    "blendbsdf (weight constant 0.5, children diffuse A=0.2/B=0.7)": (
        {
            "type": "blendbsdf",
            "weight": {"type": "uniform", "value": 0.5},
            "bsdf_0": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}},
            "bsdf_1": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.3}},
        },
        {"bsdf_1.reflectance.value": (0.2, 0.7)},
        "safe",
    ),
    "blendbsdf (weight varies 0.2 -> 0.8; roughconductor + diffuse)": (
        {
            "type": "blendbsdf",
            "weight": {"type": "uniform", "value": 0.5},
            "bsdf_0": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.5}},
            "bsdf_1": {"type": "roughconductor", "alpha": 0.3},
        },
        {"weight.value": (0.2, 0.8)},
        "unsafe",
    ),
    "plastic (diffuse_reflectance A=0.1, B=0.8; eta fixed)": (
        {"type": "plastic", "diffuse_reflectance": {"type": "uniform", "value": 0.3}, "nonlinear": False},
        {"diffuse_reflectance.value": (0.1, 0.8)},
        "unsafe",
    ),
    "roughplastic (diffuse_reflectance A=0.1, B=0.8; alpha 0.3)": (
        {"type": "roughplastic", "alpha": 0.3, "diffuse_reflectance": {"type": "uniform", "value": 0.3}, "nonlinear": False},
        {"diffuse_reflectance.value": (0.1, 0.8)},
        "unsafe",
    ),
    "roughplastic (specular only changes: int_ior would be needed; diffuse fixed 0.5)": (
        {"type": "roughplastic", "alpha": 0.3, "diffuse_reflectance": {"type": "uniform", "value": 0.5}},
        {},  # no float parameter: int_ior is a scalar, so this case is rebuilt below for two IORs
        "unsafe",
    ),
}


def measure(bsdf_a_b: tuple[dict, dict] | None, bsdf: dict, params_ab: dict, seeds: list[int]) -> dict:
    scene, params = _scene(bsdf)
    imgs = {}
    for label, idx in (("A", 0), ("B", 1)):
        for suffix, vals in params_ab.items():
            _set(params, suffix, vals[idx])
        params.update()
        imgs[label] = np.array([crn.render(scene, SPP, s) for s in seeds])  # (K, H, W)
    return _stats(imgs["A"], imgs["B"])


def _stats(a: np.ndarray, b: np.ndarray) -> dict:
    ea = a / a.mean() - 1.0
    eb = b / b.mean() - 1.0
    ok = (a > 0) & (b > 0)
    ratio = np.log(b[ok] / a[ok])
    return {
        "corr_relative_noise": float(np.corrcoef(ea.ravel(), eb.ravel())[0, 1]),
        "sd_log_ratio_BA": float(ratio.std()),
        "sd_relative_noise_A": float(ea.std()),
        "fraction_pixels_zero_in_one_only": float(np.mean((a > 0) != (b > 0))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    a = ap.parse_args()
    crn.set_variant(a.variant)
    seeds = s1lib.derive_seeds(BASE_SEED, N_SEEDS)
    rows = []
    for name, (bsdf, pab, verdict) in CASES.items():
        if not pab:
            continue
        r = measure(None, bsdf, pab, seeds)
        r.update({"case": name, "expected_from_source": verdict, "spp": SPP, "n_seeds": N_SEEDS})
        rows.append(r)
        print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "case"}, flush=True)
    # plastic with two different interior IORs (dispersion): rebuild the scene, same seeds
    imgs = []
    for ior in (1.3, 1.7):
        sc, _ = _scene({"type": "roughplastic", "alpha": 0.3, "int_ior": ior, "diffuse_reflectance": {"type": "uniform", "value": 0.5}})
        imgs.append(np.array([crn.render(sc, SPP, s) for s in seeds]))
    r = _stats(imgs[0], imgs[1])
    r.update(
        {
            "case": "roughplastic (int_ior 1.3 vs 1.7: dispersion), diffuse fixed",
            "expected_from_source": "unsafe",
            "spp": SPP,
            "n_seeds": N_SEEDS,
        }
    )
    rows.append(r)
    print(r["case"], {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "case"}, flush=True)
    inv = plugin_inventory()
    s1lib.write_json(
        f"q7_limits_{a.variant}.json", {"variant": a.variant, "base_seed": BASE_SEED, "seeds": seeds, "cases": rows, "inventory": inv}
    )
    print(inv["bsdf_present"], "ABSENT", inv["bsdf_absent"])


if __name__ == "__main__":
    main()
