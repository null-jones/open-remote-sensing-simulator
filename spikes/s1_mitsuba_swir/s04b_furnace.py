"""Q4b: multi-bounce transport is per wavelength: closed spectral furnace, 21 bands, 400-2500 nm.

Scene: the inside of a closed cube (Mitsuba's 2 m 'cube' mesh, normals flipped inwards) whose
walls are Lambertian with reflectance rho(lambda) and also emit radiance L_e(lambda) (area emitter);
perspective camera at the centre; 'path' integrator with unlimited depth (Russian
roulette from depth 5, which is unbiased).

Closed form (any closed enclosure with uniform walls): radiance is the same everywhere and
in every direction, L = L_e + rho L, so
    L(lambda) = L_e(lambda) / (1 - rho(lambda))        [W m^-2 sr^-1 nm^-1]
and film_j = integral R_j L_e / (1 - rho) d lambda.

rho(lambda) = 0.45 + 0.30 sin(2 pi lambda / 50 nm) swings between 0.15 and 0.75 inside every
60 nm wide band. Because 1/(1 - rho) is convex, the per-wavelength answer is about 19-22%
higher than the answer from band-averaged inputs, film_j_coarse = integral R_j L_e d lambda /
(1 - rho_bar_j). An RGB-like or band-averaged transport would land on the coarse value; a
per-wavelength one on the exact value. This is the discriminating test.

An analytic sphere was tried first and is biased (+0.65% per bounce) in Mitsuba 3.9.1 for
reasons unrelated to spectra; see s04b_sphere_emitter_bias.py. Pass "sphere" as the 4th
argument to reproduce that.

Outputs: outputs/04b_furnace_<variant>[_sphere].csv and .json
Run:     uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s04b_furnace.py [variant] [n_seeds] [spp]
"""

from __future__ import annotations

import sys

import mitsuba as mi
import numpy as np

import s1lib

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "scalar_spectral"
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
SPP = int(sys.argv[3]) if len(sys.argv) > 3 else 256
ENCLOSURE = sys.argv[4] if len(sys.argv) > 4 else "cube"
SUFFIX = "" if ENCLOSURE == "cube" else f"_{ENCLOSURE}"
SIZE_PX = 32
N_BANDS = 21
FWHM_NM = 60.0


def furnace_bandset() -> s1lib.BandSet:
    """21 Gaussian bands, FWHM 60 nm, centres 450, 550, ..., 2450 nm."""
    return s1lib.even_bandset(N_BANDS, 450.0, 2450.0, fwhm_nm=FWHM_NM)


def expected_film(bands: s1lib.BandSet) -> tuple[np.ndarray, np.ndarray]:
    """(exact per-wavelength film_j, coarse band-averaged-input film_j), W m^-2 sr^-1."""
    rho = s1lib.furnace_reflectance_spectrum()
    le = s1lib.furnace_emission_spectrum()
    exact = np.array([s1lib.integrate_product(s, [le, rho], transform=lambda v: v[0] / (1.0 - v[1]), subdivisions=16) for s in bands.srfs])
    coarse = []
    for s in bands.srfs:
        r_int = s1lib.srf_integral_nm(s)
        rho_bar = s1lib.integrate_product(s, [rho]) / r_int
        coarse.append(s1lib.integrate_product(s, [le]) / (1.0 - rho_bar))
    return exact, np.array(coarse)


def main() -> None:
    mi.set_variant(VARIANT)
    bands = furnace_bandset()
    rho = s1lib.furnace_reflectance_spectrum()
    le = s1lib.furnace_emission_spectrum()
    scene = mi.load_dict(s1lib.furnace_scene_dict(bands, rho.to_mitsuba(), le.to_mitsuba(), SIZE_PX, SIZE_PX, enclosure=ENCLOSURE))
    expected, coarse = expected_film(bands)
    srf_int = np.array([s1lib.srf_integral_nm(s) for s in bands.srfs])

    per_seed = []
    pixel_rel_std = []
    with s1lib.Timer() as timer:
        for seed in range(N_SEEDS):
            img = s1lib.render_band_images(scene, SPP, seed)
            per_seed.append(img.mean(axis=(0, 1)))
            pixel_rel_std.append(img.std(axis=(0, 1), ddof=1) / img.mean(axis=(0, 1)))
    mean, se = s1lib.seed_statistics(np.array(per_seed))
    rel_err = mean / expected - 1.0
    z = (mean - expected) / se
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
    csv_path = s1lib.write_csv(f"04b_furnace_{VARIANT}{SUFFIX}.csv", header, rows)
    summary = {
        "environment": s1lib.environment_info(),
        "config": {
            "n_bands": N_BANDS,
            "fwhm_nm": FWHM_NM,
            "size_px": SIZE_PX,
            "spp": SPP,
            "n_seeds": N_SEEDS,
            "seeds": f"0..{N_SEEDS - 1}",
            "integrator": "path, max_depth=-1, rr_depth=5 (default)",
            "enclosure": ENCLOSURE,
        },
        "max_abs_relative_error": float(np.max(np.abs(rel_err))),
        "max_abs_z": float(np.max(np.abs(z))),
        "chi2_sum_z2": float(np.sum(z**2)),
        "chi2_dof": len(bands),
        "all_within_1pct": bool(np.all(np.abs(rel_err) < 0.01)),
        "min_abs_coarse_gap": float(np.min(np.abs(coarse_gap))),
        "min_abs_z_vs_coarse": float(np.min(np.abs(z_coarse))),
        "median_pixel_relative_std_single_seed": float(np.median(np.array(pixel_rel_std))),
        "wall_time_s": timer.elapsed_s,
    }
    s1lib.write_json(f"04b_furnace_{VARIANT}{SUFFIX}.json", summary)
    print(
        f"{'band':9s} {'centre':>7s} {'expected':>10s} {'coarse':>10s} {'rendered':>10s} {'rel_err':>9s} {'rel_SE':>9s} {'z':>6s} {'coarse_gap':>10s}"
    )
    for j in range(len(bands)):
        print(
            f"{bands.names[j]:9s} {bands.centres_nm[j]:7.1f} {expected[j]:10.5g} {coarse[j]:10.5g} {mean[j]:10.5g} {rel_err[j]:9.2e} {se[j] / expected[j]:9.2e} {z[j]:6.2f} {coarse_gap[j]:10.3f}"
        )
    print({k: v for k, v in summary.items() if k != "environment"})
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
