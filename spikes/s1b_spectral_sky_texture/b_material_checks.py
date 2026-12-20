"""B1-B3: spatially varying spectral reflectance against closed forms (spike S1b).

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/b_material_checks.py \
        MECHANISM VARIANT [N_SEEDS] [SPP] [--cases B1,B2,...]

MECHANISM: chain | bitplane | geometry | pytexture
VARIANT:   scalar_spectral | metal_ad_spectral

Scene: the plate z = 0 spans [-1, 1]^2 m; a nadir orthographic camera sees exactly that square
on a 16 x 16 px film (pixel = 0.125 m). Directional sun at 35 deg zenith with S1's solar-like
irradiance E(lambda). No sky, so the only noise is wavelength selection and the sub-pixel
position. 14 Gaussian bands (FWHM 20 nm, 420..2480 nm).

Material maps (texel convention in material.py: texel row r covers y in [-1 + 2r/T, -1 + 2(r+1)/T]):
- B1: K = 6 spectra; a 64 x 64 index map that is constant on 2 x 2-pixel blocks (8 x 8 texels),
  random block labels (seeded): every pixel sees exactly one material.
- B2: K = 6; a 60 x 60 map with a random label per texel. 60 texels over 16 px gives 3.75
  texels per pixel, so texel edges cut pixels at fractional positions: each pixel mixes up to
  25 partial texels of several materials.
- B3: the B2 map plus a brightness map s in [0.2, 1.0] (random per texel): rho(x) = s(x) rho_k(x).
- B2_bilinear: the B2 map with bilinear texture filtering (chain and bitplane only): shows
  what interpolating an index map does.

Expected film value for pixel p, band j (sun only, Lambertian: L = rho E cos(theta_s) / pi):

    film_pj = (cos(theta_s) / pi) * sum_k f_pk * integral R_j rho_k E dl,
    f_pk = sum_{texels t with index k} s_t * area(pixel p intersect texel t) / area(pixel p)

(s_t = 1 without brightness). The overlap areas are products of 1-D interval overlaps.
"""

from __future__ import annotations

import argparse
import math
import resource
import sys
import time
from dataclasses import dataclass

import numpy as np

import material as M
import s1lib

IMAGE_PX = 16
SUN_ZENITH_DEG = 35.0
MAP_SEED = 7  # numpy PCG64 seed for the B maps


@dataclass(frozen=True)
class MapCase:
    name: str
    index_map: np.ndarray
    brightness: np.ndarray | None
    n_materials: int
    filter_type: str = "nearest"


def b_cases() -> dict[str, MapCase]:
    rng = np.random.default_rng(MAP_SEED)
    k = 6
    blocks = rng.integers(0, k, size=(8, 8))
    b1 = np.kron(blocks, np.ones((8, 8), dtype=np.int64))  # 64 x 64, constant on 2x2-pixel blocks
    b2 = rng.integers(0, k, size=(60, 60))
    s = rng.uniform(0.2, 1.0, size=(60, 60))
    return {
        "B1": MapCase("B1", b1, None, k),
        "B2": MapCase("B2", b2, None, k),
        "B3": MapCase("B3", b2, s, k),
        "B2_bilinear": MapCase("B2_bilinear", b2, None, k, "bilinear"),
    }


def overlap_matrix(n_pixels: int, n_texels: int, flip: bool) -> np.ndarray:
    """O[p, t] = length(pixel p interval intersect texel t interval) / pixel length, on [-1, 1].

    Pixels along x (columns) run from -1 upwards; along y (rows) the film's row 0 is the top
    of the image (y = +1), hence ``flip``. Texels always run from -1 upwards.
    """
    px_edges = np.linspace(-1.0, 1.0, n_pixels + 1)
    tx_edges = np.linspace(-1.0, 1.0, n_texels + 1)
    lo = np.maximum(px_edges[:-1, None], tx_edges[None, :-1])
    hi = np.minimum(px_edges[1:, None], tx_edges[None, 1:])
    o = np.clip(hi - lo, 0.0, None) / (2.0 / n_pixels)
    return o[::-1] if flip else o


def material_fractions(case: MapCase) -> np.ndarray:
    """f[p_row, p_col, k] (brightness-weighted area fractions), shape (IMAGE_PX, IMAGE_PX, K)."""
    t_rows, t_cols = case.index_map.shape
    oy = overlap_matrix(IMAGE_PX, t_rows, flip=True)
    ox = overlap_matrix(IMAGE_PX, t_cols, flip=False)
    s = case.brightness if case.brightness is not None else np.ones(case.index_map.shape)
    out = np.zeros((IMAGE_PX, IMAGE_PX, case.n_materials))
    for k in range(case.n_materials):
        out[:, :, k] = oy @ ((case.index_map == k) * s) @ ox.T
    return out


def expected_image(case: MapCase, bs: s1lib.BandSet, spectra: list[s1lib.TabulatedSpectrum]) -> np.ndarray:
    e_sun = s1lib.solar_like_irradiance_spectrum()
    c = math.cos(math.radians(SUN_ZENITH_DEG)) / math.pi
    per_material = np.array([[c * s1lib.integrate_product(srf, [rho, e_sun]) for srf in bs.srfs] for rho in spectra])  # (K, N)
    return material_fractions(case) @ per_material  # (H, W, N)


def build_scene(mechanism: str, case: MapCase, bs: s1lib.BandSet, spectra: list[s1lib.TabulatedSpectrum], sampler: str = "independent"):
    import mitsuba as mi

    for k, spec in enumerate([*spectra, s1lib.solar_like_irradiance_spectrum()]):
        s1lib.assert_covers(spec, bs, f"spectrum {k}")  # Mitsuba returns 0 beyond a table (S1 P6)

    film = {"type": "specfilm", "width": IMAGE_PX, "height": IMAGE_PX, "rfilter": {"type": "box"}, "component_format": "float32"}
    film.update(bs.specfilm_entries())
    d: dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX},
        "sensor": {
            "type": "orthographic",
            "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]),
            "sampler": {"type": sampler, "sample_count": 1},
            "film": film,
        },
        "sun": {
            "type": "directional",
            "direction": s1lib.directional_direction(SUN_ZENITH_DEG),
            "irradiance": s1lib.solar_like_irradiance_spectrum().to_mitsuba(),
        },
    }
    if mechanism in ("chain", "bitplane"):
        builder = M.blend_chain_bsdf if mechanism == "chain" else M.blend_bitplane_bsdf
        bsdf = builder(case.index_map, spectra, case.filter_type)
        if case.brightness is not None:
            bsdf = M.brightness_blend(bsdf, case.brightness, case.filter_type)
        d["plate"] = {"type": "rectangle", "bsdf": bsdf}
    elif mechanism == "pytexture":
        if case.filter_type != "nearest":
            raise ValueError("the Python texture does nearest-texel lookups only")
        bri = case.brightness if case.brightness is not None else np.ones(case.index_map.shape)
        tex = M.install_map(case.name, M.IndexedSpectralMap(case.index_map, bri, tuple(spectra)))
        d["plate"] = {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": tex}}
    elif mechanism == "geometry":
        if case.filter_type != "nearest":
            raise ValueError("geometry split has no texture filtering")
        for k in range(case.n_materials):
            bsdf = M._diffuse(spectra[k])
            if case.brightness is not None:
                # per-face brightness: blend(weight = face attribute, black, rho_k)
                bsdf = {
                    "type": "blendbsdf",
                    "weight": {"type": "mesh_attribute", "name": "face_brightness"},
                    "bsdf_0": M.BLACK_DIFFUSE,
                    "bsdf_1": bsdf,
                }
            mesh = M.texel_quads_mesh(f"mat_{k:03d}", case.index_map, k, 1.0, bsdf, case.brightness)
            if mesh is not None:
                d[f"mat_{k:03d}"] = mesh
    else:
        raise ValueError(f"unknown mechanism {mechanism!r}")
    return mi.load_dict(d)


SUPPORTED = {
    "chain": ["B1", "B2", "B3", "B2_bilinear"],
    "bitplane": ["B1", "B2", "B3", "B2_bilinear"],
    "geometry": ["B1", "B2", "B3"],
    "pytexture": ["B1", "B2", "B3"],
}


BASE_SEED = 20261230  # numpy SeedSequence base for render seeds


def run(mechanism: str, variant: str, n_seeds: int, spp: int, names: list[str]) -> dict:
    import mitsuba as mi

    mi.set_variant(variant)
    if mechanism == "pytexture":
        M.register_spectral_index_texture()
    bs = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)
    cases = b_cases()
    results = {}
    for name in names:
        case = cases[name]
        spectra = M.material_library(case.n_materials)
        t0 = time.perf_counter()
        scene = build_scene(mechanism, case, bs, spectra)
        build_s = time.perf_counter() - t0
        exp = expected_image(case, bs, spectra)
        if variant.startswith("metal"):
            mi.render(scene, spp=4, seed=s1lib.derive_seeds(BASE_SEED + 999_999, 1)[0])
        imgs = []
        cpu0 = resource.getrusage(resource.RUSAGE_SELF)
        t1 = time.perf_counter()
        for seed in s1lib.derive_seeds(BASE_SEED, n_seeds):
            imgs.append(s1lib.render_band_images(scene, spp, seed))
        render_s = time.perf_counter() - t1
        cpu1 = resource.getrusage(resource.RUSAGE_SELF)
        cpu_s = (cpu1.ru_utime - cpu0.ru_utime) + (cpu1.ru_stime - cpu0.ru_stime)
        imgs = np.array(imgs)  # (seeds, H, W, N)
        mean = imgs.mean(axis=0)
        se = imgs.std(axis=0, ddof=1) / math.sqrt(n_seeds)
        z = (mean - exp) / se
        rel = mean / exp - 1.0
        # Per-band summary: image-mean over pixels (all pixels equally weighted) and per-pixel stats.
        band_rows = []
        for j in range(len(bs)):
            per_seed_mean = imgs[..., j].mean(axis=(1, 2))
            m, s_ = per_seed_mean.mean(), per_seed_mean.std(ddof=1) / math.sqrt(n_seeds)
            e = exp[..., j].mean()
            band_rows.append(
                {
                    "band": bs.names[j],
                    "centre_nm": float(bs.centres_nm[j]),
                    "expected_image_mean": float(e),
                    "rendered_image_mean": float(m),
                    "se_image_mean": float(s_),
                    "rel_err_image_mean": float(m / e - 1.0),
                    "z_image_mean": float((m - e) / s_),
                    "max_abs_pixel_z": float(np.abs(z[..., j]).max()),
                    "max_abs_pixel_rel_err": float(np.abs(rel[..., j]).max()),
                    "median_pixel_rel_se": float(np.median(se[..., j] / exp[..., j])),
                    "rms_pixel_z": float(np.sqrt(np.mean(z[..., j] ** 2))),
                }
            )
        # Mixed pixels only: how far is each from the nearest pure-material value (shows the test discriminates)?
        frac = material_fractions(case)
        n_mixed = int(np.sum(frac.max(axis=2) < 0.999 * frac.sum(axis=2)))
        n_samples = n_seeds * spp * IMAGE_PX * IMAGE_PX
        results[name] = {
            "build_s": build_s,
            "render_s": render_s,
            "samples": n_samples,
            "us_per_sample": 1e6 * render_s / n_samples,
            "cpu_s_per_wall_s": cpu_s / render_s,
            "n_pixels": IMAGE_PX * IMAGE_PX,
            "n_mixed_pixels": n_mixed,
            "pixel_z_rms_all_bands": float(np.sqrt(np.mean(z**2))),
            "pixel_z_max_all_bands": float(np.abs(z).max()),
            "fraction_pixels_abs_z_gt_3": float(np.mean(np.abs(z) > 3)),
            "pixel_rel_err_max_all_bands": float(np.abs(rel).max()),
            "pixel_rel_se_median": float(np.median(se / exp)),
            "image_mean_rel_err_max": max(abs(r["rel_err_image_mean"]) for r in band_rows),
            "image_mean_z_max": max(abs(r["z_image_mean"]) for r in band_rows),
            "bands": band_rows,
        }
        print(
            f"{mechanism:9s} {variant:17s} {name:12s} pixel z rms {results[name]['pixel_z_rms_all_bands']:.2f} max {results[name]['pixel_z_max_all_bands']:.1f}"
            f" | pixel max|rel err| {results[name]['pixel_rel_err_max_all_bands']:.2e} (median rel SE {results[name]['pixel_rel_se_median']:.1e})"
            f" | image-mean max|rel err| {results[name]['image_mean_rel_err_max']:.1e} max|z| {results[name]['image_mean_z_max']:.2f}"
            f" | {results[name]['us_per_sample']:.2f} us/sample, build {build_s:.2f} s, mixed px {n_mixed}",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mechanism", choices=sorted(SUPPORTED))
    ap.add_argument("variant")
    ap.add_argument("n_seeds", type=int, nargs="?", default=16)
    ap.add_argument("spp", type=int, nargs="?", default=1024)
    ap.add_argument("--cases", default=None)
    args = ap.parse_args()
    names = args.cases.split(",") if args.cases else SUPPORTED[args.mechanism]
    bad = [n for n in names if n not in SUPPORTED[args.mechanism]]
    if bad:
        sys.exit(f"cases {bad} are not supported by mechanism {args.mechanism}; supported: {SUPPORTED[args.mechanism]}")
    results = run(args.mechanism, args.variant, args.n_seeds, args.spp, names)
    stem = f"b_{args.mechanism}_{args.variant}"
    header = list(next(iter(results.values()))["bands"][0].keys())
    rows = [[name] + [r[h] for h in header] for name, res in results.items() for r in res["bands"]]
    s1lib.write_csv(stem + ".csv", ["case", *header], rows)
    s1lib.write_json(
        stem + ".json",
        {
            "script": "b_material_checks.py",
            "args": vars(args),
            "seed_base": BASE_SEED,
            "seeds": s1lib.derive_seeds(BASE_SEED, args.n_seeds),
            "map_seed": MAP_SEED,
            "material_library_seed": 20261220,
            "environment": s1lib.environment_info(),
            "results": {k: {kk: vv for kk, vv in v.items() if kk != "bands"} for k, v in results.items()},
        },
    )


if __name__ == "__main__":
    main()
