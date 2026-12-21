"""WP-0.3b renders: C2 (dome radius and receiver offset), C4 (``constant`` vs the dome's isotropic basis on a
tilted plate), C8 (bilinear index maps by block size), C9 (``blendbsdf`` weight clipping and brightness).

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/w3b_renders.py PART [PART...]
PART: radius | parallax | tilt | blend | bilinear.   Output: outputs/w3b_renders_PART.json.
Every part derives render seeds with s1lib.derive_seeds from the base seeds below; they are written to the JSON.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

import b_material_checks as B
import material as M
import s1lib
import w3b_lib as W
from w3b_numerics import g_parallax

BASE = {"radius": 20263110, "parallax": 20263120, "tilt": 20263130, "blend": 20263140, "bilinear": 20263150}


def _cmp(per_seed: np.ndarray, expected: np.ndarray) -> dict:
    c = s1lib.compare_bands(per_seed, expected)
    return {
        "mean_rel_err": float(np.mean(c["rel_err"])),
        "max_abs_rel_err": float(np.max(np.abs(c["rel_err"]))),
        "max_abs_z": float(np.max(np.abs(c["z"]))),
        "worst_rel_se": float(np.max(c["rel_se"])),
        "rel_err_by_band": c["rel_err"].tolist(),
    }


def part_radius() -> dict:
    """R = 1e3 m (the spike's) against R = 1e7 m, receiver at the dome centre; expected G from the sun-centred / midpoint integrals."""
    bs, rows = W.bands14(), []
    rho_int = W.rho_integrals(bs)
    seeds = s1lib.derive_seeds(BASE["radius"], 32)
    for basis, geometry, spp in (("iso", "open", 256), ("cs_hz", "well", 512), ("cs_hz", "open", 512)):
        m0 = 0.0 if geometry == "open" else math.cos(math.radians(45))
        g_cont = math.pi * (1 - m0**2) if basis == "iso" else g_parallax((0, 0, 0), 5.0, m0)
        for radius in (1.0e3, 1.0e7):
            t0 = time.perf_counter()
            scene = W.texdome_scene(bs, basis, geometry, radius)
            ps = W.band_means(scene, seeds, spp)
            r = {
                "basis": basis,
                "geometry": geometry,
                "radius_m": radius,
                "spp": spp,
                "n_seeds": len(seeds),
                "G_expected_sr": g_cont,
                **_cmp(ps, g_cont / math.pi * rho_int),
            }
            r["per_seed_band_means_mean"] = ps.mean(axis=0).tolist()
            rows.append(r)
            print(
                f"R {radius:.0e} {basis}_{geometry}: mean rel err {r['mean_rel_err']:+.2e} max|rel| {r['max_abs_rel_err']:.2e} max|z| {r['max_abs_z']:.2f} worst rel SE {r['worst_rel_se']:.1e} [{time.perf_counter() - t0:.0f} s]",
                flush=True,
            )
    # direct comparison of the two radii: ratio of band means with SE from both
    for basis, geometry in (("iso", "open"), ("cs_hz", "well"), ("cs_hz", "open")):
        a = next(r for r in rows if (r["basis"], r["geometry"], r["radius_m"]) == (basis, geometry, 1e3))
        b = next(r for r in rows if (r["basis"], r["geometry"], r["radius_m"]) == (basis, geometry, 1e7))
        ratio = np.array(b["per_seed_band_means_mean"]) / np.array(a["per_seed_band_means_mean"]) - 1
        print(f"  {basis}_{geometry}: R=1e7 / R=1e3 - 1: mean {ratio.mean():+.2e}, max|.| {np.abs(ratio).max():.2e}")
    return {"seeds": seeds, "rows": rows}


def part_parallax() -> dict:
    """Receiver offset d from the centre of a dome of radius 20 m (cs_hz, 5 deg cusp, sun azimuth 180 = -x); offset towards +x."""
    bs, rows = W.bands14(), []
    rho_int = W.rho_integrals(bs)
    seeds = s1lib.derive_seeds(BASE["parallax"], 32)
    radius = 20.0
    for geometry, d_over_r, spp in (("open", 0.0, 512), ("open", 0.05, 512), ("open", 0.1, 512), ("well", 0.0, 1024), ("well", 0.05, 1024)):
        m0 = 0.0 if geometry == "open" else math.cos(math.radians(45))
        pred_ratio = g_parallax((d_over_r, 0, 0), 5.0, m0) / g_parallax((0, 0, 0), 5.0, m0)
        g_off = g_parallax((d_over_r, 0, 0), 5.0, m0)
        scene = W.texdome_scene(bs, "cs_hz", geometry, radius, target=(d_over_r * radius, 0.0, 0.0))
        ps = W.band_means(scene, seeds, spp)
        r = {
            "geometry": geometry,
            "d_over_R": d_over_r,
            "radius_m": radius,
            "spp": spp,
            "n_seeds": len(seeds),
            "predicted_ratio_to_centred": pred_ratio,
            "G_offset_sr": g_off,
            **_cmp(ps, g_off / math.pi * rho_int),
        }
        centred = g_parallax((0, 0, 0), 5.0, m0)
        r["rendered_ratio_to_centred_prediction_minus_1"] = float(np.mean(ps.mean(axis=0) / (centred / math.pi * rho_int)) - 1)
        rows.append(r)
        print(
            f"{geometry} d/R {d_over_r}: predicted offset/centre - 1 {pred_ratio - 1:+.4f}; rendered/centre-oracle - 1 {r['rendered_ratio_to_centred_prediction_minus_1']:+.4f}; vs offset prediction: max|rel| {r['max_abs_rel_err']:.2e} max|z| {r['max_abs_z']:.2f}",
            flush=True,
        )
    return {"seeds": seeds, "rows": rows}


def part_tilt() -> dict:
    import mitsuba as mi

    bs = W.bands14()
    rho_int = W.rho_integrals(bs)
    seeds = s1lib.derive_seeds(BASE["tilt"], 16)
    out = []
    flat = s1lib.flat_spectrum(1.0).to_mitsuba()
    for beta in (0.0, 60.0):
        tw = mi.ScalarTransform4f().rotate([1, 0, 0], beta) @ mi.ScalarTransform4f().scale([10.0, 10.0, 1.0])
        d = W.plate_scene_dict(bs, to_world=tw)
        d["sky"] = {"type": "constant", "radiance": flat}
        ps = W.band_means(mi.load_dict(d), seeds, 256)
        dome = W.texdome_scene(bs, "iso", "open", 1.0e3, to_world=tw)
        pd = W.band_means(dome, seeds, 256)
        row = {
            "tilt_deg": beta,
            "constant_ratio": float(np.mean(ps.mean(axis=0) / rho_int)),
            "constant_vs_1": _cmp(ps, rho_int),
            "dome_ratio": float(np.mean(pd.mean(axis=0) / rho_int)),
            "dome_vs_closed_form": _cmp(pd, (1 + math.cos(math.radians(beta))) / 2 * rho_int),
            "closed_form_dome": (1 + math.cos(math.radians(beta))) / 2,
        }
        out.append(row)
        print(
            f"tilt {beta:4.0f} deg: constant film/(rho int R) = {row['constant_ratio']:.4f} (max|z| vs 1.0: {row['constant_vs_1']['max_abs_z']:.1f}); dome = {row['dome_ratio']:.4f} vs (1 + cos)/2 = {row['closed_form_dome']:.4f} (max|z| {row['dome_vs_closed_form']['max_abs_z']:.1f})",
            flush=True,
        )
    return {"seeds": seeds, "rows": out}


def part_blend() -> dict:
    """blendbsdf(weight w, black, X) under a constant sky: film = w x film(X) for w <= 1; w = 1.5 is clipped to 1."""
    import mitsuba as mi

    bs = W.bands14()
    rho = s1lib.plate_reflectance_spectrum()
    rho_int = W.rho_integrals(bs)
    seeds = s1lib.derive_seeds(BASE["blend"], 32)
    black, diffuse = M.BLACK_DIFFUSE, {"type": "diffuse", "reflectance": rho.to_mitsuba()}
    out = []
    for w in (0.5, 1.0, 1.5):
        d = W.plate_scene_dict(bs, bsdf={"type": "blendbsdf", "weight": w, "bsdf_0": black, "bsdf_1": diffuse})
        d["sky"] = {"type": "constant", "radiance": s1lib.flat_spectrum(1.0).to_mitsuba()}
        ps = W.band_means(mi.load_dict(d), seeds, 256)
        w_eff = min(w, 1.0)
        row = {
            "weight": w,
            "expected_effective_weight": w_eff,
            **_cmp(ps, w_eff * rho_int),
            "ratio_to_unblended": float(np.mean(ps.mean(axis=0) / rho_int)),
        }
        out.append(row)
        print(
            f"weight {w}: film/(rho int R) = {row['ratio_to_unblended']:.4f}; vs min(w,1) x rho: max|rel| {row['max_abs_rel_err']:.2e} max|z| {row['max_abs_z']:.1f}",
            flush=True,
        )
    return {"seeds": seeds, "rows": out}


def part_bilinear() -> dict:
    """Bilinear against nearest filtering of an index map made of random labels on b x b texel blocks (b = 1, 4, 15),
    4 independent label draws per block size (the error depends on the draw), 16 seeds x 256 spp each."""
    bs = W.bands14()
    spectra = M.material_library(6)
    seeds = s1lib.derive_seeds(BASE["bilinear"], 16)
    rng = np.random.default_rng(np.random.SeedSequence(BASE["bilinear"] + 1))
    out = []
    for block in (1, 4, 15):
        for draw in range(4):
            labels = rng.integers(0, 6, size=(60 // block, 60 // block))
            idx = np.kron(labels, np.ones((block, block), dtype=np.int64))
            for mech in ("chain", "bitplane"):
                row = {"block_texels": block, "block_px": block / 3.75, "draw": draw, "mechanism": mech}
                for filt in ("nearest", "bilinear"):
                    case = B.MapCase(f"blk{block}", idx, None, 6, filt)
                    scene = B.build_scene(mech, case, bs, spectra)
                    exp = B.expected_image(case, bs, spectra)
                    imgs = np.array([s1lib.render_band_images(scene, 256, s) for s in seeds])
                    mean = imgs.mean(axis=0)
                    row[filt] = {
                        "image_mean_max_abs_rel_err": float(np.max(np.abs(mean.mean(axis=(0, 1)) / exp.mean(axis=(0, 1)) - 1))),
                        "pixel_max_abs_rel_err": float(np.max(np.abs(mean / exp - 1))),
                    }
                out.append(row)
        for mech in ("chain", "bitplane"):
            rs = [r for r in out if r["block_texels"] == block and r["mechanism"] == mech]

            def f(filt: str, key: str, rs: list = rs) -> list[float]:
                return [r[filt][key] for r in rs]

            print(
                f"block {block:2d} texels, {mech:8s}: nearest image-mean {np.mean(f('nearest', 'image_mean_max_abs_rel_err')):.4f} "
                f"(pixel max {max(f('nearest', 'pixel_max_abs_rel_err')):.2f}) | bilinear image-mean mean {np.mean(f('bilinear', 'image_mean_max_abs_rel_err')):.4f} "
                f"range [{min(f('bilinear', 'image_mean_max_abs_rel_err')):.4f}, {max(f('bilinear', 'image_mean_max_abs_rel_err')):.4f}] (pixel max {max(f('bilinear', 'pixel_max_abs_rel_err')):.2f})",
                flush=True,
            )
    return {"seeds": seeds, "spp": 256, "rows": out}


PARTS = {"radius": part_radius, "parallax": part_parallax, "tilt": part_tilt, "blend": part_blend, "bilinear": part_bilinear}


def main() -> None:
    import mitsuba as mi

    mi.set_variant("scalar_spectral")
    for name in sys.argv[1:]:
        t0 = time.perf_counter()
        res = PARTS[name]()
        res.update(
            {
                "script": "w3b_renders.py",
                "part": name,
                "seed_base": BASE[name],
                "environment": s1lib.environment_info(),
                "wall_s": time.perf_counter() - t0,
            }
        )
        s1lib.write_json(f"w3b_renders_{name}.json", res)
        print(f"[{name}: {res['wall_s']:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
