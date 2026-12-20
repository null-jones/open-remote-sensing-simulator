"""Q4b: multi-bounce transport is per wavelength: closed spectral furnace, 21 bands, 400-2500 nm.

Scene: the inside of a closed cube (Mitsuba's 2 m 'cube' mesh, normals flipped inwards) whose
walls are Lambertian with reflectance rho(lambda) and also emit radiance L_e(lambda) (area emitter);
perspective camera at the centre; 'path' integrator with unlimited depth (Russian
roulette from depth 5, which is unbiased here because rho <= 0.75; see s09_roulette.py).

Closed form (any closed enclosure with uniform walls): radiance is the same everywhere and
in every direction, L = L_e + rho L, so
    L(lambda) = L_e(lambda) / (1 - rho(lambda))        [W m^-2 sr^-1 nm^-1]
and film_j = integral R_j L_e / (1 - rho) d lambda.

rho(lambda) = 0.45 + 0.30 sin(2 pi lambda / 50 nm) swings between 0.15 and 0.75 inside every
60 nm wide band. Because 1/(1 - rho) is convex, the per-wavelength answer is about 19-22%
higher than the answer from band-averaged inputs, film_j_coarse = integral R_j L_e d lambda /
(1 - rho_bar_j). An RGB-like or band-averaged transport would land on the coarse value; a
per-wavelength one on the exact value. This is the discriminating test.

The analytic sphere is biased in Mitsuba 3.9.1 when it is both emitter and reflector (see
s04b_sphere_emitter_bias.py); pass "sphere" as the 4th argument to reproduce that.

The script exits with status 1 if any band has |z| > 5 (Z_LIMIT).

Outputs: outputs/04b_furnace_<variant>[_sphere].csv and .json
Run:     uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s04b_furnace.py [variant] [n_seeds] [spp] [enclosure]
         Defaults reproduce the committed outputs: 256 seeds x 1024 spp on both
         scalar_spectral and metal_ad_spectral (see run_all.sh).
"""

from __future__ import annotations

import sys

import mitsuba as mi
import numpy as np

import s1lib

SIZE_PX = 32
N_BANDS = 21
FWHM_NM = 60.0
BASE_SEED = 402
Z_LIMIT = 5.0
DEFAULT_SEEDS_SPP = {"scalar_spectral": (256, 1024), "metal_ad_spectral": (256, 1024)}


def furnace_bandset() -> s1lib.BandSet:
    """21 Gaussian bands, FWHM 60 nm, centres 450, 550, ..., 2450 nm."""
    return s1lib.even_bandset(N_BANDS, 450.0, 2450.0, fwhm_nm=FWHM_NM)


def expected_film(bands: s1lib.BandSet) -> tuple[np.ndarray, np.ndarray]:
    """(exact per-wavelength film_j, coarse band-averaged-input film_j), W m^-2 sr^-1."""
    rho = s1lib.furnace_reflectance_spectrum()
    le = s1lib.furnace_emission_spectrum()
    exact = np.array(
        [s1lib.integrate_product(s, [le, rho], transform=lambda v: v[0] / (1.0 - v[1]), subdivisions=16) for s in bands.srfs]
    )
    coarse = []
    for s in bands.srfs:
        r_int = s1lib.srf_integral_nm(s)
        rho_bar = s1lib.integrate_product(s, [rho]) / r_int
        coarse.append(s1lib.integrate_product(s, [le]) / (1.0 - rho_bar))
    return exact, np.array(coarse)


def build_scene(bands: s1lib.BandSet, size_px: int, enclosure: str = "cube"):
    rho = s1lib.furnace_reflectance_spectrum()
    le = s1lib.furnace_emission_spectrum()
    return mi.load_dict(s1lib.furnace_scene_dict(bands, rho, le, size_px, size_px, enclosure=enclosure))


def main(argv: list[str]) -> int:
    variant = argv[1] if len(argv) > 1 else "scalar_spectral"
    default_seeds, default_spp = DEFAULT_SEEDS_SPP.get(variant, (256, 1024))
    n_seeds = int(argv[2]) if len(argv) > 2 else default_seeds
    spp = int(argv[3]) if len(argv) > 3 else default_spp
    enclosure = argv[4] if len(argv) > 4 else "cube"
    suffix = "" if enclosure == "cube" else f"_{enclosure}"
    seeds = s1lib.derive_seeds(BASE_SEED, n_seeds)
    mi.set_variant(variant)

    bands = furnace_bandset()
    scene = build_scene(bands, SIZE_PX, enclosure)
    expected, coarse = expected_film(bands)
    srf_int = np.array([s1lib.srf_integral_nm(s) for s in bands.srfs])

    per_seed = []
    pixel_rel_std = []
    with s1lib.Timer() as timer:
        for seed in seeds:
            img = s1lib.render_band_images(scene, spp, seed)
            per_seed.append(img.mean(axis=(0, 1)))
            pixel_rel_std.append(img.std(axis=(0, 1), ddof=1) / img.mean(axis=(0, 1)))
    per_seed_arr = np.array(per_seed)
    cmp = s1lib.compare_bands(per_seed_arr, expected)
    mean, se, rel_err, z = cmp["mean"], cmp["se"], cmp["rel_err"], cmp["z"]
    coarse_gap = coarse / expected - 1.0
    z_coarse = (mean - coarse) / se

    header = [
        "band",
        "centre_nm",
        "fwhm_nm",
        "expected_film_W_m2_sr",
        "coarse_film_W_m2_sr",
        "rendered_film_W_m2_sr",
        "standard_error_W_m2_sr",
        "expected_band_avg_W_m2_sr_nm",
        "rendered_band_avg_W_m2_sr_nm",
        "relative_error",
        "relative_standard_error",
        "z_score",
        "coarse_relative_gap",
        "z_vs_coarse",
        "within_1pct",
    ]
    rows = [
        [
            bands.names[j],
            float(bands.centres_nm[j]),
            FWHM_NM,
            expected[j],
            coarse[j],
            mean[j],
            se[j],
            expected[j] / srf_int[j],
            mean[j] / srf_int[j],
            rel_err[j],
            se[j] / expected[j],
            z[j],
            coarse_gap[j],
            z_coarse[j],
            bool(abs(rel_err[j]) < 0.01),
        ]
        for j in range(len(bands))
    ]
    csv_path = s1lib.write_csv(f"04b_furnace_{variant}{suffix}.csv", header, rows)
    summary = {
        "environment": s1lib.environment_info(),
        "config": {
            "n_bands": N_BANDS,
            "fwhm_nm": FWHM_NM,
            "size_px": SIZE_PX,
            "spp": spp,
            "n_seeds": n_seeds,
            "base_seed": BASE_SEED,
            "seeds": seeds,
            "integrator": "path, max_depth=-1, rr_depth=5",
            "enclosure": enclosure,
            "rfilter": "box",
            "block_size_px": s1lib.BLOCK_SIZE_PX,
        },
        "max_abs_relative_error": float(np.max(np.abs(rel_err))),
        "max_relative_standard_error": float(np.max(cmp["rel_se"])),
        "max_abs_z": float(np.max(np.abs(z))),
        "z_limit": Z_LIMIT,
        "effective_dof_correlation_rank": s1lib.effective_dof(per_seed_arr),
        "all_within_1pct": bool(np.all(np.abs(rel_err) < 0.01)),
        "min_abs_coarse_gap": float(np.min(np.abs(coarse_gap))),
        "min_abs_z_vs_coarse": float(np.min(np.abs(z_coarse))),
        "median_pixel_relative_std_single_seed": float(np.median(np.array(pixel_rel_std))),
        "samples_total": n_seeds * spp * SIZE_PX * SIZE_PX,
        "wall_time_s": timer.elapsed_s,
    }
    s1lib.write_json(f"04b_furnace_{variant}{suffix}.json", summary)
    print(f"{'band':9s} {'centre':>7s} {'expected':>10s} {'coarse':>10s} {'rendered':>10s} {'rel_err':>9s} {'rel_SE':>9s} {'z':>6s}")
    for j in range(len(bands)):
        print(
            f"{bands.names[j]:9s} {bands.centres_nm[j]:7.1f} {expected[j]:10.5g} {coarse[j]:10.5g} {mean[j]:10.5g} "
            f"{rel_err[j]:9.2e} {se[j] / expected[j]:9.2e} {z[j]:6.2f}"
        )
    print({k: v for k, v in summary.items() if k not in ("environment", "config")})
    print(f"wrote {csv_path}")
    if np.max(np.abs(z)) > Z_LIMIT:
        print(f"FAIL: max |z| = {np.max(np.abs(z)):.2f} exceeds {Z_LIMIT}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
