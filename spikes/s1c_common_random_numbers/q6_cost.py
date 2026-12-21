"""Q6: cost of the per-wavelength monochrome method.

Usage: python q6_cost.py VARIANT          (VARIANT: scalar_rgb | metal_ad_mono | scalar_spectral | metal_ad_spectral)

Mono variants: scene load time, in-place update time, render time per wavelength after update vs after reloading,
acceleration-structure rebuild check, JIT kernel reuse (Metal: ``dr.kernel_history``). Spectral variants: per-sample cost of a
421-channel and a 14-channel ``specfilm``. Image sizes 64 and 512 px at spp 256 (512 px measured at reduced spp and scaled;
the output records which numbers are measured and which are scaled). Timings share the machine with other processes: rough.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

import crn
import s1lib

N_WL = 421


def t(fn, n=1):
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return xs


def mono(variant: str) -> dict:
    import drjit as dr
    import mitsuba as mi

    crn.set_variant(variant)
    sp = crn.library()
    out: dict = {"variant": variant, "kind": "mono"}
    for px, spp_measured in ((64, 256), (512, 16 if variant.startswith("scalar") else 256)):
        res: dict = {"px": px, "spp_measured": spp_measured}
        loads = t(lambda px=px: crn.mixed_pixel_scene("B2", px=px), 3)
        res["load_s_each"] = loads
        scene, params, _case, present = crn.mixed_pixel_scene("B2", px=px)
        wls = [500.0, 800.0, 1100.0, 1400.0, 1700.0, 2000.0]
        times_render, times_update = [], []
        for wl in wls:
            r = crn.rho_at(sp, wl)
            t0 = time.perf_counter()
            crn.set_reflectances(params, {k: r[k] for k in present})
            times_update.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            img = mi.render(scene, spp=spp_measured, seed=1)
            _ = np.array(img)  # force evaluation on JIT variants
            times_render.append(time.perf_counter() - t0)
        res["update_s_each"] = times_update
        res["render_s_each_after_update"] = times_render  # first entry includes JIT compile on Metal
        res["render_first_s"] = times_render[0]
        res["render_later_median_s"] = statistics.median(times_render[1:])
        # reload each wavelength: load + render
        rel = []
        for wl in wls[:3]:
            r = crn.rho_at(sp, wl)
            t0 = time.perf_counter()
            sc2, p2, _, pres2 = crn.mixed_pixel_scene("B2", px=px)
            crn.set_reflectances(p2, {k: r[k] for k in pres2})
            _ = np.array(mi.render(sc2, spp=spp_measured, seed=1))
            rel.append(time.perf_counter() - t0)
        res["reload_plus_render_s_each"] = rel
        # acceleration structure: time params.update() after changing only reflectance vs after rewriting vertex positions
        key = crn.reflectance_key(params, present[0])
        vkey = f"mat_{present[0]:03d}.vertex_positions"
        # acceleration structure: scenes rebuild their BVH lazily, so time update + a 1-spp render (which forces the rebuild)
        # after changing only a reflectance, and after really moving vertices (shifted by 1e-3 m, back and forth)
        t_refl, t_vert, t_none = [], [], []
        for i in range(5):
            params[key] = mi.Float(0.3 + 0.01 * i) if dr.is_jit_v(mi.Float) else 0.3 + 0.01 * i
            t0 = time.perf_counter()
            params.update()
            _ = np.array(mi.render(scene, spp=1, seed=3))
            t_refl.append(time.perf_counter() - t0)
        for _i in range(5):
            t0 = time.perf_counter()
            _ = np.array(mi.render(scene, spp=1, seed=3))
            t_none.append(time.perf_counter() - t0)
        v0 = np.array(params[vkey]).copy()
        for i in range(5):
            v = v0.copy()
            v[2::3] += 1e-3 * (i % 2)  # z of every vertex
            params[vkey] = mi.Float(v) if dr.is_jit_v(mi.Float) else v.tolist()
            t0 = time.perf_counter()
            params.update()
            _ = np.array(mi.render(scene, spp=1, seed=3))
            t_vert.append(time.perf_counter() - t0)
        res["update_plus_1spp_render_after_reflectance_s_median"] = statistics.median(t_refl)
        res["render_1spp_without_update_s_median"] = statistics.median(t_none)
        res["update_plus_1spp_render_after_vertex_move_s_median"] = statistics.median(t_vert)
        if dr.is_jit_v(mi.Float):
            dr.set_flag(dr.JitFlag.KernelHistory, True)
            hist = []
            for wl in wls[:4]:
                r = crn.rho_at(sp, wl)
                crn.set_reflectances(params, {k: r[k] for k in present})
                dr.kernel_history_clear()
                _ = np.array(mi.render(scene, spp=spp_measured, seed=2))
                h = dr.kernel_history([dr.KernelType.JIT])
                hist.append(
                    [
                        {
                            "cache_hit": bool(x["cache_hit"]),
                            "backend_s": x.get("backend_time", 0) / 1e6,
                            "codegen_s": x.get("codegen_time", 0) / 1e6,
                            "execution_s": x.get("execution_time", 0) / 1e6,
                        }
                        for x in h
                    ]
                )
            res["kernel_history_per_wavelength"] = hist
        out[f"px{px}"] = res
        print(variant, px, {k: v for k, v in res.items() if k != "kernel_history_per_wavelength"}, flush=True)
    return out


def rgb_packing(n_triples: int = 12, spp: int = 256) -> dict:
    """CPU ``scalar_rgb`` only: three wavelengths per render through an `rgb` reflectance (channel c carries wavelength c).
    Paths are shared exactly as in the one-wavelength case when no roulette depends on the throughput (rr_depth beyond max_depth would be needed
    for multiple bounces; the plate has one bounce). Checks equality with three separate renders and the speed-up."""
    crn.set_variant("scalar_rgb")
    sp = crn.library()
    sc1, p1, _, pres = crn.mixed_pixel_scene("B2")
    sc3, p3, _, _ = crn.mixed_pixel_scene("B2", rgb=True)
    grid = crn.grid_nm()
    wl = grid[: 3 * n_triples].reshape(n_triples, 3)
    t1 = t3 = 0.0
    worst = 0.0
    for tri in wl:
        r = [crn.rho_at(sp, w) for w in tri]
        t0 = time.perf_counter()
        singles = []
        for c in range(3):
            crn.set_reflectances(p1, {k: r[c][k] for k in pres})
            singles.append(crn.render(sc1, spp, 5))
        t1 += time.perf_counter() - t0
        t0 = time.perf_counter()
        crn.set_reflectances(p3, {k: np.array([r[0][k], r[1][k], r[2][k]]) for k in pres})
        packed = crn.render(sc3, spp, 5, channels=True)
        t3 += time.perf_counter() - t0
        for c in range(3):
            worst = max(worst, float(np.max(np.abs(packed[..., c] - singles[c]) / singles[c])))
    return {
        "n_triples": n_triples,
        "spp": spp,
        "max_rel_diff_packed_vs_single": worst,
        "time_single_x3_s": t1,
        "time_packed_s": t3,
        "speedup": t1 / t3,
    }


def spectral(variant: str) -> dict:
    import mitsuba as mi

    mi.set_variant(variant)
    mi.set_log_level(mi.LogLevel.Error)
    out: dict = {"variant": variant, "kind": "spectral"}
    sp = crn.library()
    e_sun = s1lib.solar_like_irradiance_spectrum()
    for px in (64, 512):
        for n_bands in (14, 64, 128, 256, 421):  # contiguous tiling bandsets (S1 tiling_bandset) except 14 (S1b's separated bands)
            bs = crn.bandset(n_bands)
            case = crn.B.b_cases()["B2"]
            old_px = crn.B.IMAGE_PX
            try:
                crn.B.IMAGE_PX = px  # film size only; materials/expected are not used here
                spp = 4 if (px == 512 and variant.startswith("scalar")) else 16
                scene = crn.B.build_scene("geometry", case, bs, sp)
                _ = np.array(mi.render(scene, spp=2, seed=1))  # warm
                t0 = time.perf_counter()
                _ = np.array(mi.render(scene, spp=spp, seed=1))
                dt = time.perf_counter() - t0
                out[f"px{px}_bands{n_bands}"] = {"spp_measured": spp, "render_s": dt, "us_per_sample": dt / (px * px * spp) * 1e6}
            except Exception as e:  # noqa: BLE001
                out[f"px{px}_bands{n_bands}"] = {"error": str(e).splitlines()[0][:200]}
            finally:
                crn.B.IMAGE_PX = old_px
            print(variant, px, n_bands, out[f"px{px}_bands{n_bands}"], flush=True)
    del e_sun
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    a = ap.parse_args()
    res = spectral(a.variant) if a.variant.endswith("spectral") else mono(a.variant)
    if a.variant == "scalar_rgb":
        res["rgb_packing"] = rgb_packing()
        print(res["rgb_packing"])
    s1lib.write_json(f"q6_cost_{a.variant}.json", res)


if __name__ == "__main__":
    main()
