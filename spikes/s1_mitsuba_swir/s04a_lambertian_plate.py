"""Q4a: absolute radiometry of a Lambertian plate under a directional emitter, 24 bands, 400-2500 nm.

Scene: diffuse plate (normal +z) of reflectance rho(lambda) (s1lib.plate_reflectance_spectrum),
directional emitter of spectral irradiance E(lambda) on a surface normal to the beam
(s1lib.solar_like_irradiance_spectrum), incidence 35 deg, orthographic camera at nadir
that sees only the plate. Integrator 'path' (the only light path is sun -> plate -> camera).

Closed form: L(lambda) = rho(lambda) E(lambda) cos(theta) / pi  [W m^-2 sr^-1 nm^-1].
Expected specfilm value of band j (derivation in RESULT.md, section 4a):
    film_j = integral R_j(lambda) L(lambda) d lambda                  [W m^-2 sr^-1]
and the band-averaged radiance is film_j / integral R_j d lambda.
rho, E and R_j are piecewise linear (exactly what Mitsuba's 'regular' plugin evaluates);
the integral is computed exactly by s1lib.integrate_product.

Noise: the only Monte Carlo noise is from wavelength sampling (the directional light
is sampled deterministically and every pixel sees the same flat plate). The estimate
is the mean over K independent seeds of the per-seed image mean; the standard error
is the sample standard deviation over seeds / sqrt(K). Render seeds are derived from
BASE_SEED with numpy SeedSequence (s1lib.derive_seeds) and recorded in the JSON.

The script exits with status 1 if any band has |z| > 5 (Z_LIMIT).

Outputs: outputs/04a_lambertian_<variant>.csv and .json
Run:     uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s04a_lambertian_plate.py [variant] [n_seeds] [spp]
         Defaults reproduce the committed outputs: scalar_spectral -> 32 seeds x 4096 spp,
         metal_ad_spectral -> 256 seeds x 4096 spp (see run_all.sh).
"""

from __future__ import annotations

import math
import sys

import mitsuba as mi
import numpy as np

import s1lib

SIZE_PX = 32
INCIDENCE_DEG = 35.0
BASE_SEED = 401
Z_LIMIT = 5.0
DEFAULT_SEEDS_SPP = {"scalar_spectral": (32, 4096), "metal_ad_spectral": (256, 4096)}
N_BANDS = 24
FWHM_NM = 20.0


def plate_bandset() -> s1lib.BandSet:
    """24 Gaussian bands, FWHM 20 nm, centres evenly spaced from 420 to 2480 nm (89.6 nm apart)."""
    return s1lib.even_bandset(N_BANDS, 420.0, 2480.0, fwhm_nm=FWHM_NM)


def expected_film(bands: s1lib.BandSet, incidence_deg: float) -> np.ndarray:
    """film_j = cos(theta)/pi * integral R_j rho E d lambda, W m^-2 sr^-1."""
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    cos_t = math.cos(math.radians(incidence_deg))
    return np.array([s1lib.integrate_product(srf, [rho, e]) for srf in bands.srfs]) * cos_t / math.pi


def build_scene(bands: s1lib.BandSet, size_px: int, sampler_type: str = "independent"):
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    return mi.load_dict(s1lib.plate_scene_dict(bands, rho, e, INCIDENCE_DEG, size_px, size_px, sampler_type=sampler_type))


def main(argv: list[str]) -> int:
    variant = argv[1] if len(argv) > 1 else "scalar_spectral"
    default_seeds, default_spp = DEFAULT_SEEDS_SPP.get(variant, (32, 4096))
    n_seeds = int(argv[2]) if len(argv) > 2 else default_seeds
    spp = int(argv[3]) if len(argv) > 3 else default_spp
    seeds = s1lib.derive_seeds(BASE_SEED, n_seeds)
    mi.set_variant(variant)
    bands = plate_bandset()
    scene = build_scene(bands, SIZE_PX)
    expected = expected_film(bands, INCIDENCE_DEG)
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
    mean, se, rel_err, rel_se, z = cmp["mean"], cmp["se"], cmp["rel_err"], cmp["rel_se"], cmp["z"]
    dof = s1lib.effective_dof(per_seed_arr)
    corr = np.corrcoef(per_seed_arr, rowvar=False)
    group = len(bands) // 4  # the 4 shifted wavelengths of a sample land in bands j, j+6, j+12, j+18
    within_group_corr = float(np.mean([corr[j, j + group] for j in range(len(bands) - group)]))

    header = [
        "band",
        "centre_nm",
        "fwhm_nm",
        "srf_integral_nm",
        "expected_film_W_m2_sr",
        "rendered_film_W_m2_sr",
        "standard_error_W_m2_sr",
        "expected_band_avg_W_m2_sr_nm",
        "rendered_band_avg_W_m2_sr_nm",
        "relative_error",
        "relative_standard_error",
        "z_score",
        "within_1pct",
    ]
    rows = []
    for j in range(len(bands)):
        rows.append(
            [
                bands.names[j],
                float(bands.centres_nm[j]),
                float(bands.fwhm_nm[j]),
                srf_int[j],
                expected[j],
                mean[j],
                se[j],
                expected[j] / srf_int[j],
                mean[j] / srf_int[j],
                rel_err[j],
                rel_se[j],
                z[j],
                bool(abs(rel_err[j]) < 0.01),
            ]
        )
    csv_path = s1lib.write_csv(f"04a_lambertian_{variant}.csv", header, rows)

    summary = {
        "environment": s1lib.environment_info(),
        "config": {
            "n_bands": N_BANDS,
            "fwhm_nm": FWHM_NM,
            "incidence_deg": INCIDENCE_DEG,
            "size_px": SIZE_PX,
            "spp": spp,
            "n_seeds": n_seeds,
            "sampler": "independent",
            "base_seed": BASE_SEED,
            "seeds": seeds,
            "rfilter": "box",
            "block_size_px": s1lib.BLOCK_SIZE_PX,
        },
        "max_abs_relative_error": float(np.max(np.abs(rel_err))),
        "max_abs_z": float(np.max(np.abs(z))),
        "z_limit": Z_LIMIT,
        "mean_within_group_correlation_j_j_plus_6": within_group_corr,
        "effective_dof_correlation_rank": dof,
        "all_within_1pct": bool(np.all(np.abs(rel_err) < 0.01)),
        "bands_beyond_830nm": int(np.sum(bands.centres_nm > 830.0)),
        "bands_beyond_2000nm": int(np.sum(bands.centres_nm > 2000.0)),
        "median_pixel_relative_std_single_seed": float(np.median(np.array(pixel_rel_std))),
        "wall_time_s": timer.elapsed_s,
        "samples_total": n_seeds * spp * SIZE_PX * SIZE_PX,
    }
    s1lib.write_json(f"04a_lambertian_{variant}.json", summary)

    print(f"{'band':9s} {'centre':>7s} {'expected':>12s} {'rendered':>12s} {'rel_err':>9s} {'rel_SE':>9s} {'z':>6s}")
    for j in range(len(bands)):
        print(
            f"{bands.names[j]:9s} {bands.centres_nm[j]:7.1f} {expected[j]:12.6g} {mean[j]:12.6g} {rel_err[j]:9.2e} {rel_se[j]:9.2e} {z[j]:6.2f}"
        )
    print({k: v for k, v in summary.items() if k not in ("environment", "config")})
    print(f"wrote {csv_path}")
    if np.max(np.abs(z)) > Z_LIMIT:
        print(f"FAIL: max |z| = {np.max(np.abs(z)):.2f} exceeds {Z_LIMIT}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
