"""A0: which sky mechanisms work at all, and how the stock alternatives fail (spike S1b).

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/a0_probes.py [--metal-timeout-s 120]

Writes outputs/a0_probes.json. Each probe renders a tiny scene and reports numbers or the error.

Reference for the plate probes: a Lambertian plate of reflectance rho under a sky of radiance
L(lambda) uniform over the upper hemisphere reflects L_r = rho L, so film_j = rho * integral R_j L dl.
For a "white" sky (L = 1 at every wavelength) film_j / (rho * integral R_j dl) should be 1.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import s1lib
import sky as S

SEED = s1lib.derive_seeds(20261221, 1)[0]  # hashed render seed for every probe
PROBE_BANDS_NM = [450.0, 550.0, 700.0, 800.0, 900.0, 1650.0, 2200.0]
RHO = 0.5


def _bands() -> s1lib.BandSet:
    srfs = tuple(s1lib.gaussian_srf(c, 20.0) for c in PROBE_BANDS_NM)
    return s1lib.BandSet(tuple(f"band_{i:03d}" for i in range(len(srfs))), np.array(PROBE_BANDS_NM), np.full(len(srfs), 20.0), srfs)


def _plate_scene(sky_emitter: dict | None, extra: dict | None = None, width_px: int = 8) -> dict:
    import mitsuba as mi

    bs = _bands()
    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    rho = s1lib.TabulatedSpectrum(wl, np.full_like(wl, RHO))
    film = {"type": "specfilm", "width": width_px, "height": width_px, "rfilter": {"type": "box"}, "component_format": "float32"}
    film.update(bs.specfilm_entries())
    d = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX},
        "sensor": {
            "type": "orthographic",
            "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": film,
        },
        "plate": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": rho.to_mitsuba()},
        },
    }
    if sky_emitter is not None:
        d["sky"] = sky_emitter
    if extra:
        d.update(extra)
    return d


def _white_ratio(img: np.ndarray) -> list[float]:
    bs = _bands()
    return [float(img[..., j].mean() / (RHO * s1lib.srf_integral_nm(bs.srfs[j]))) for j in range(len(bs))]


def probe_envmap(spp: int) -> dict:
    """envmap from a white RGB bitmap, and with its spectral 'data' tensor set to sigmoid coefficients ~ 1."""
    import mitsuba as mi

    out = {}
    bmp = mi.Bitmap(np.ones((16, 32, 3), dtype=np.float32))
    scene = mi.load_dict(_plate_scene({"type": "envmap", "bitmap": bmp}))
    out["white_rgb_bitmap_ratio_per_band"] = dict(
        zip(map(str, PROBE_BANDS_NM), _white_ratio(np.array(mi.render(scene, spp=spp, seed=SEED))), strict=True)
    )
    params = mi.traverse(scene)
    key = next(k for k in params.keys() if k.endswith("data"))  # noqa: SIM118 (iterating SceneParameters yields tuples)
    t = np.array(params[key])
    out["spectral_data_tensor_shape"] = list(t.shape)
    t[..., 0:2] = 0.0
    t[..., 2] = 30.0  # sigmoid(30) = 1 - 1e-13: a flat spectrum of 1 before the D65 factor
    t[..., 3] = 1.0
    params[key] = mi.TensorXf(t)
    params.update()
    out["flat_coefficients_ratio_per_band"] = dict(
        zip(map(str, PROBE_BANDS_NM), _white_ratio(np.array(mi.render(scene, spp=spp, seed=SEED))), strict=True)
    )
    out["note"] = "spectral envmap = srgb_model(coefficients) * scale * D65; D65 is 0 beyond 830 nm"
    return out


def probe_sunsky(spp: int) -> dict:
    import mitsuba as mi

    scene = mi.load_dict(_plate_scene({"type": "sunsky", "sun_direction": [0.5, 0.0, 0.866]}))
    img = np.array(mi.render(scene, spp=spp, seed=SEED))
    bs = _bands()
    return {
        "film_per_band_W_m2_sr": {str(c): float(img[..., j].mean()) for j, c in enumerate(PROBE_BANDS_NM)},
        "band_avg_radiance_W_m2_sr_nm": {
            str(c): float(img[..., j].mean() / s1lib.srf_integral_nm(bs.srfs[j])) for j, c in enumerate(PROBE_BANDS_NM)
        },
        "note": "sunsky tabulates 11 wavelengths 320-720 nm (include/mitsuba/render/sunsky.h) and returns 0 outside",
    }


def probe_constant(spp: int) -> dict:
    import mitsuba as mi

    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    white = s1lib.TabulatedSpectrum(wl, np.ones_like(wl))
    scene = mi.load_dict(_plate_scene({"type": "constant", "radiance": white.to_mitsuba()}))
    return {
        "white_tabulated_ratio_per_band": dict(
            zip(map(str, PROBE_BANDS_NM), _white_ratio(np.array(mi.render(scene, spp=spp, seed=SEED))), strict=True)
        )
    }


def probe_two_environments() -> dict:
    import mitsuba as mi

    S.register_tabulated_sky_emitter()
    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    white = s1lib.TabulatedSpectrum(wl, np.ones_like(wl))
    sky_tab = S.TabulatedSky.from_separable_model(white, S.sky_anisotropy_spectrum("uniform"))
    try:
        mi.load_dict(_plate_scene({"type": "constant", "radiance": white.to_mitsuba()}, {"sky2": S.install_sky("two", sky_tab)}))
        return {"loads": True}
    except Exception as e:  # noqa: BLE001 -- the error text is the result
        return {"loads": False, "error": str(e).splitlines()[-1][:300]}


def probe_zero_regular() -> dict:
    import mitsuba as mi

    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    try:
        mi.load_dict({"type": "diffuse", "reflectance": s1lib.TabulatedSpectrum(wl, np.zeros_like(wl)).to_mitsuba()})
        return {"loads": True}
    except Exception as e:  # noqa: BLE001
        return {
            "loads": False,
            "error": str(e).splitlines()[-1][:300],
            "workaround": "{'type': 'uniform', 'value': 0.0} is exactly 0 at every wavelength",
        }


def probe_dome_default_bsdf(spp: int) -> dict:
    """A dome mesh without an explicit BSDF gets diffuse(0.5) and reflects the plate's light back."""
    import mitsuba as mi

    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    white = s1lib.TabulatedSpectrum(wl, np.ones_like(wl))
    patches = S.dome_patches(8, 16, 1000.0)
    psa = sum(p.projected_solid_angle_sr for p in patches)
    out = {"dome_projected_solid_angle_sr": psa, "pi": math.pi}
    for label, bsdf in (("black_bsdf", {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}}), ("default_bsdf", None)):
        meshes = {}
        for i, p in enumerate(patches):
            props = mi.Properties()
            props["emitter"] = mi.load_dict({"type": "area", "radiance": white.to_mitsuba()})
            if bsdf is not None:
                props["bsdf"] = mi.load_dict(bsdf)
            m = mi.Mesh(f"d{i}", 3, 1, props)
            prm = mi.traverse(m)
            prm["vertex_positions"] = p.vertices_m.astype(np.float32).ravel().tolist()
            prm["faces"] = [0, 1, 2]
            prm.update()
            meshes[f"d{i}"] = m
        scene = mi.load_dict(_plate_scene(None, meshes))
        ratio = _white_ratio(np.array(mi.render(scene, spp=spp, seed=SEED)))
        # expected ratio for the black dome: PSA / pi (the flat patches subtend slightly less than pi)
        out[label] = {"ratio_per_band": dict(zip(map(str, PROBE_BANDS_NM), ratio, strict=True)), "expected_black_ratio": psa / math.pi}
    return out


def probe_python_plugin_determinism() -> dict:
    """Python sky emitter + Python texture in scalar_spectral: same seed twice, different thread counts.

    S1's recipe for bit-identical CPU output is a box filter and a fixed integrator block_size.
    Python plugins run under the GIL, so check that their call order does not leak into results.
    """
    import hashlib

    import mitsuba as mi

    import material as M

    S.register_tabulated_sky_emitter()
    M.register_spectral_index_texture()
    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    l0 = S.sky_base_radiance_spectrum()
    sky_tab = S.TabulatedSky.from_separable_model(l0, S.sky_anisotropy_spectrum("non_separable"), 9, 4)
    rng = np.random.default_rng(5)
    spectra = tuple(s1lib.TabulatedSpectrum(wl, np.full_like(wl, v)) for v in (0.1, 0.3, 0.5, 0.7))
    tex = M.install_map("det", M.IndexedSpectralMap(rng.integers(0, 4, (32, 32)), np.ones((32, 32)), spectra))
    d = _plate_scene(S.install_sky("det", sky_tab), width_px=32)
    d["plate"]["bsdf"] = {"type": "diffuse", "reflectance": tex}
    d["plate"]["to_world"] = mi.ScalarTransform4f().scale([1.0, 1.0, 1.0])
    import drjit as dr

    hashes = {}
    for label, threads in (("threads_default", None), ("threads_1", 1), ("threads_3", 3), ("threads_3_repeat", 3)):
        if threads is not None:
            dr.set_thread_count(threads)
        scene = mi.load_dict(d)
        img = np.array(mi.render(scene, spp=16, seed=SEED), dtype=np.float32)
        hashes[label] = hashlib.sha256(img.tobytes()).hexdigest()[:16]
    # Control: without a fixed block_size S1 found that the thread count changes the result. If the
    # thread-count change above took effect, these two hashes differ.
    del d["integrator"]["block_size"]
    control = {}
    for label, threads in (("no_block_size_threads_1", 1), ("no_block_size_threads_8", 8)):
        dr.set_thread_count(threads)
        img = np.array(mi.render(mi.load_dict(d), spp=16, seed=SEED), dtype=np.float32)
        control[label] = hashlib.sha256(img.tobytes()).hexdigest()[:16]
    dr.set_thread_count(8)
    return {
        "sha256_prefix": hashes,
        "all_identical": len(set(hashes.values())) == 1,
        "control_without_block_size": control,
        "control_differs": len(set(control.values())) == 2,
    }


# ---------------------------------------------------------------------------
# Metal (JIT) probes for the Python emitter, each in a subprocess with a timeout
# ---------------------------------------------------------------------------


def metal_python_emitter(direction_sampler: str, integrator: str, symbolic_loops: bool) -> dict:
    import drjit as dr
    import mitsuba as mi

    mi.set_variant("metal_ad_spectral")
    dr.set_flag(dr.JitFlag.SymbolicLoops, symbolic_loops)
    S.register_tabulated_sky_emitter(direction_sampler=direction_sampler)
    wl = s1lib.regular_grid_nm(s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM, 5.0)
    white = s1lib.TabulatedSpectrum(wl, np.ones_like(wl))
    sky_tab = S.TabulatedSky.from_separable_model(white, S.sky_anisotropy_spectrum("uniform"), 9, 4)
    d = _plate_scene(S.install_sky("m", sky_tab))
    d["integrator"] = (
        {"type": integrator, "block_size": s1lib.BLOCK_SIZE_PX}
        if integrator == "direct"
        else {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX}
    )
    scene = mi.load_dict(d)
    t = time.perf_counter()
    img = np.array(mi.render(scene, spp=64, seed=SEED))
    return {"first_render_s_incl_compile": time.perf_counter() - t, "white_ratio_per_band": _white_ratio(img)}


METAL_CONFIGS = [
    ("discrete_distribution", "direct", True),
    ("alias", "direct", True),
    ("alias", "path", True),
    ("alias", "path", False),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal-timeout-s", type=float, default=120.0)
    ap.add_argument("--metal-one", nargs=3)
    args = ap.parse_args()
    if args.metal_one:
        sampler, integ, sym = args.metal_one
        print("RESULT " + json.dumps(metal_python_emitter(sampler, integ, sym == "1")), flush=True)
        return

    import mitsuba as mi

    mi.set_variant("scalar_spectral")
    spp = 256
    out: dict = {"script": "a0_probes.py", "environment": s1lib.environment_info(), "rho": RHO, "spp": spp, "seed": SEED}
    out["constant_tabulated"] = probe_constant(spp)
    out["envmap"] = probe_envmap(spp)
    out["sunsky"] = probe_sunsky(spp)
    out["two_environment_emitters"] = probe_two_environments()
    out["zero_regular_spectrum"] = probe_zero_regular()
    out["dome_default_bsdf"] = probe_dome_default_bsdf(spp)
    out["python_plugin_determinism"] = probe_python_plugin_determinism()
    metal = []
    for sampler, integ, sym in METAL_CONFIGS:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--metal-one", sampler, integ, "1" if sym else "0"]
        t = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.metal_timeout_s, cwd=Path(__file__).resolve().parent)
            line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
            r = json.loads(line[7:]) if line else {"error": (p.stderr or "").strip().splitlines()[-1:]}
            r["status"] = "ok" if line else "error"
        except subprocess.TimeoutExpired:
            r = {"status": f"did not finish within {args.metal_timeout_s:.0f} s (killed)"}
        r.update({"direction_sampler": sampler, "integrator": integ, "symbolic_loops": sym, "wall_s": time.perf_counter() - t})
        metal.append(r)
        print(json.dumps(r), flush=True)
    out["metal_python_emitter"] = metal
    s1lib.write_json("a0_probes.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("environment", "metal_python_emitter")}, indent=1))


if __name__ == "__main__":
    main()
