"""Mixed pixels: stratified wavelength sampling does not remove per-band noise when a pixel has
sub-pixel contrast (review item A1).

Scene: the case-4a plate geometry (orthographic nadir camera, 64x64 px over 2 m x 2 m),
spectrally flat illumination E = 1 W m^-2 nm^-1 at 35 deg, and either
  uniform  reflectance 0.35 everywhere, or
  mixed    a checkerboard of reflectance 0.1 and 0.6 whose period equals one pixel and is
           aligned with the pixel grid, so every pixel is exactly 50/50 (mean 0.35).
Both are spectrally flat, so the true band-averaged radiance is the same in every band and
every pixel; any pixel-to-pixel or band-to-band variation is Monte Carlo noise.

Why it matters: with spp >> N a stratified sampler gives each band its fair share of the
wavelength samples, which removes the "which band did the sample land in" noise. But the
samples that land in a band are then a random subset of the pixel's sub-pixel positions, so
for a pixel with sub-pixel contrast each band sees a different random mix of 0.1 and 0.6:
per-band noise returns to about sqrt(N / spp), and it is decorrelated between bands, so the
mixed pixel's spectrum acquires band-to-band jitter that is not a physical mixture.

Metrics, per configuration:
  noise          median over bands of the per-pixel relative noise (std over pixels / mean)
  adj_band_corr  mean over adjacent band pairs (j, j+1) of the across-pixel correlation of
                 the per-pixel relative errors (0 = independent jitter between bands)
  spectral_jitter median over pixels of the std across bands of the pixel's relative error

Output: outputs/07_mixed_pixel_<variant>.csv and .json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s07_mixed_pixel.py [variant]
"""

from __future__ import annotations

import math
import sys

import mitsuba as mi
import numpy as np

import s1lib

SIZE_PX = 64
INCIDENCE_DEG = 35.0
BASE_SEED = 701
RHO_DARK = 0.1
RHO_BRIGHT = 0.6
# The rectangle's uv runs 0..1 over 20 m; a checkerboard period of 1/32 m (one pixel) needs
# 640 periods per unit uv. Pixel edges sit at x = -1 + k/32 m, which are period boundaries.
CHECKER_UV_SCALE = 640.0


def scene(kind: str, bands: s1lib.BandSet, sampler: str):
    if kind == "uniform":
        reflectance: s1lib.TabulatedSpectrum | dict = s1lib.flat_spectrum(0.5 * (RHO_DARK + RHO_BRIGHT))
    else:
        reflectance = {
            "type": "checkerboard",
            "color0": RHO_DARK,
            "color1": RHO_BRIGHT,
            "to_uv": mi.ScalarTransform4f().scale([CHECKER_UV_SCALE, CHECKER_UV_SCALE, 1.0]),
        }
    d = s1lib.plate_scene_dict(bands, reflectance, s1lib.flat_spectrum(1.0), INCIDENCE_DEG, SIZE_PX, SIZE_PX, sampler_type=sampler)
    return mi.load_dict(d)


def metrics(img: np.ndarray, truth_band_avg: float, srf_int: np.ndarray) -> dict:
    band_avg = img / srf_int  # (H, W, N) band-averaged radiance
    rel = band_avg / truth_band_avg - 1.0  # per-pixel relative error
    flat = rel.reshape(-1, rel.shape[2])
    mean = band_avg.reshape(-1, rel.shape[2]).mean(axis=0)
    noise = band_avg.reshape(-1, rel.shape[2]).std(axis=0, ddof=1) / mean
    adj = [np.corrcoef(flat[:, j], flat[:, j + 1])[0, 1] for j in range(flat.shape[1] - 1)]
    return {
        "noise": float(np.median(noise)),
        "adj_band_corr": float(np.mean(adj)),
        "spectral_jitter": float(np.median(flat.std(axis=1))),
        "max_abs_rel_err_of_image_mean": float(np.max(np.abs(mean / truth_band_avg - 1.0))),
    }


def main(argv: list[str]) -> int:
    variant = argv[1] if len(argv) > 1 else "scalar_spectral"
    mi.set_variant(variant)
    truth = 0.5 * (RHO_DARK + RHO_BRIGHT) * 1.0 * math.cos(math.radians(INCIDENCE_DEG)) / math.pi
    configs = [(n, spp) for n in (30, 200) for spp in (256, 1024, 4096)]
    seeds = s1lib.derive_seeds(BASE_SEED, len(configs) * 4)
    rows, records = [], []
    i = 0
    for n, spp in configs:
        bands = s1lib.tiling_bandset(n)
        srf_int = np.array([s1lib.srf_integral_nm(s) for s in bands.srfs])
        for kind in ("uniform", "mixed"):
            for sampler in ("independent", "stratified"):
                seed = seeds[i % len(seeds)]
                i += 1
                sc = scene(kind, bands, sampler)
                with s1lib.Timer() as t:
                    img = s1lib.render_band_images(sc, spp, seed)
                m = metrics(img, truth, srf_int)
                used = sc.sensors()[0].sampler().sample_count()
                rec = {"n_bands": n, "spp": used, "pixels": kind, "sampler": sampler, "seed": seed, "wall_time_s": t.elapsed_s, **m}
                records.append(rec)
                rows.append(
                    [
                        n,
                        used,
                        kind,
                        sampler,
                        seed,
                        m["noise"],
                        m["adj_band_corr"],
                        m["spectral_jitter"],
                        m["max_abs_rel_err_of_image_mean"],
                        t.elapsed_s,
                    ]
                )
                print(rec)
    header = [
        "n_bands",
        "spp",
        "pixels",
        "sampler",
        "seed",
        "median_pixel_rel_noise",
        "adjacent_band_error_corr",
        "median_spectral_jitter",
        "max_abs_rel_err_of_image_mean",
        "wall_time_s",
    ]
    s1lib.write_csv(f"07_mixed_pixel_{variant}.csv", header, rows)

    # Projection row for 512 x 512 px, 200 bands, 1 % per-pixel per-band noise, mixed pixels,
    # stratified sampler: local log-log slope between 1024 and 4096 spp.
    pts = [
        (r["spp"], r["noise"], r["wall_time_s"])
        for r in records
        if r["n_bands"] == 200 and r["pixels"] == "mixed" and r["sampler"] == "stratified"
    ]
    (s1, n1, _), (s2, n2, t2) = pts[-2], pts[-1]
    slope = math.log(n2 / n1) / math.log(s2 / s1)
    spp_needed = s2 * (0.01 / n2) ** (1.0 / slope)
    throughput = s2 * SIZE_PX * SIZE_PX / t2
    projection = {
        "loglog_slope": slope,
        "spp_needed_for_1pct": spp_needed,
        "samples_total": spp_needed * 512 * 512,
        "throughput_samples_per_s": throughput,
        "wall_time_h_estimate": spp_needed * 512 * 512 / throughput / 3600.0,
    }
    s1lib.write_json(
        f"07_mixed_pixel_{variant}.json",
        {
            "environment": s1lib.environment_info(),
            "truth_band_avg_W_m2_sr_nm": truth,
            "checker": {"rho_dark": RHO_DARK, "rho_bright": RHO_BRIGHT, "period_px": 1, "uv_scale": CHECKER_UV_SCALE},
            "records": records,
            "projection_512x512_200_bands_1pct_mixed_stratified": projection,
        },
    )
    print(projection)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
