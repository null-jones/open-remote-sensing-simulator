"""Q5: cost. Per-band noise versus samples per pixel and number of bands, and wall time.

Scenes
  plate    the case-4a Lambertian plate. Every pixel sees the same flat plate and the sun is
           sampled deterministically, so the pixel-to-pixel scatter is *pure spectral-sampling
           noise* (which band each wavelength sample lands in).
  furnace  the case-4b cube furnace: spectral noise plus multi-bounce path noise.

Band sets: N contiguous Gaussian bands tiling 400-2500 nm, FWHM = centre spacing = 2100/N nm,
tabulated at 1 nm (N = 30: 70 nm; N = 300: 7 nm).

Metric: per-pixel relative noise of band j = std over pixels / mean over pixels (pixels are
statistically identical in both scenes); we report the median over bands. Wall time is for
mi.render() only, after one warm-up render (JIT variants compile kernels on first use).

Experiments
  A  noise and time vs spp for N = 30 and N = 300 (independent sampler)
  B  noise and time vs N at fixed spp (independent sampler)
  C  sampler comparison (independent, stratified, multijitter, ldsampler) at N = 30 and 300
  D  accuracy of each sampler against the exact plate answer (16 hashed seeds, 256 spp):
     per-band relative error, relative SE and z for every band (05_cost_accuracy_bands_*.csv),
     plus whether different seeds give different results
  E  noise vs spp for N = 200 with independent, stratified and ldsampler, for the projection

Seeds: derived from base seeds 501 (noise renders) and 502 (experiment D) with s1lib.derive_seeds.

Outputs: outputs/05_cost_<variant>.csv and .json, outputs/05_cost_accuracy_<variant>.csv,
         outputs/05_cost_accuracy_bands_<variant>.csv
Run:     uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s05_cost.py [variant]
"""

from __future__ import annotations

import math
import sys

import mitsuba as mi
import numpy as np

import s1lib

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "scalar_spectral"
mi.set_variant(VARIANT)
SIZE_PX = 64
INCIDENCE_DEG = 35.0
JIT = not VARIANT.startswith("scalar")
NOISE_SEED, WARMUP_SEED = s1lib.derive_seeds(501, 2)
ACCURACY_SEEDS = s1lib.derive_seeds(502, 16)
tiling_bandset = s1lib.tiling_bandset


def build(scene_kind: str, bands: s1lib.BandSet, sampler: str):
    if scene_kind == "plate":
        d = s1lib.plate_scene_dict(
            bands,
            s1lib.plate_reflectance_spectrum(),
            s1lib.solar_like_irradiance_spectrum(),
            INCIDENCE_DEG,
            SIZE_PX,
            SIZE_PX,
            sampler_type=sampler,
        )
    else:
        d = s1lib.furnace_scene_dict(
            bands,
            s1lib.furnace_reflectance_spectrum(),
            s1lib.furnace_emission_spectrum(),
            SIZE_PX,
            SIZE_PX,
            sampler_type=sampler,
        )
    return mi.load_dict(d)


def measure(scene, spp: int, seed: int = NOISE_SEED) -> tuple[float, float, int]:
    """(median per-pixel relative noise over bands, render wall time in s, spp actually used)."""
    if JIT:
        s1lib.render_band_images(scene, spp, WARMUP_SEED)  # warm-up / kernel compile
    with s1lib.Timer() as t:
        img = s1lib.render_band_images(scene, spp, seed)
    mean = img.mean(axis=(0, 1))
    rel = img.std(axis=(0, 1), ddof=1) / np.where(mean > 0, mean, np.nan)
    used_spp = scene.sensors()[0].sampler().sample_count()
    return float(np.nanmedian(rel)), t.elapsed_s, int(used_spp)


def main() -> None:
    rows: list[list[object]] = []
    header = ["experiment", "scene", "n_bands", "sampler", "spp", "median_pixel_rel_noise", "wall_time_s", "samples_per_s", "c_fit"]

    def record(exp: str, kind: str, n: int, sampler: str, spp: int) -> None:
        bands = tiling_bandset(n)
        scene = build(kind, bands, sampler)
        noise, secs, used = measure(scene, spp)
        samples = used * SIZE_PX * SIZE_PX
        c = noise / math.sqrt(n / used)  # noise model: rel = c * sqrt(N / spp)
        rows.append([exp, kind, n, sampler, used, noise, secs, samples / secs, c])
        print(
            f"{exp} {kind:7s} N={n:4d} {sampler:12s} spp={used:5d} noise={noise:.4f} time={secs:7.3f}s  {samples / secs / 1e6:6.2f} Msamples/s  c={c:.3f}"
        )

    spp_list = [4, 16, 64, 256, 1024]
    for kind in ["plate", "furnace"]:
        for n in [30, 300]:
            for spp in spp_list:
                if JIT and n == 300 and spp > 256:
                    continue  # keep GPU memory bounded on this laptop
                record("A", kind, n, "independent", spp)
    # N = 10 is omitted: its 210 nm wide responses run past the 250-2650 nm scene tables.
    for n in [30, 100, 200, 300, 1000]:
        record("B", "plate", n, "independent", 64)
    for kind in ["plate", "furnace"]:
        for n in [30, 300]:
            for sampler in ["independent", "stratified", "multijitter", "ldsampler"]:
                record("C", kind, n, sampler, 256)

    csv_path = s1lib.write_csv(f"05_cost_{VARIANT}.csv", header, rows)

    # D: accuracy per sampler (plate; exact expected values as in case 4a).
    accuracy_rows = []
    band_rows = []
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    cos_t = math.cos(math.radians(INCIDENCE_DEG))
    for n in [30, 300]:
        bands = tiling_bandset(n)
        expected = np.array([s1lib.integrate_product(s, [rho, e]) for s in bands.srfs]) * cos_t / math.pi
        for sampler in ["independent", "stratified", "multijitter", "ldsampler"]:
            scene = build("plate", bands, sampler)
            per_seed = np.array([s1lib.render_band_images(scene, 256, seed).mean(axis=(0, 1)) for seed in ACCURACY_SEEDS])
            mean, se = s1lib.seed_statistics(per_seed)
            rel_err = mean / expected - 1.0
            z = (mean - expected) / se
            seeds_change_result = bool(np.any(per_seed.std(axis=0) > 0))
            for j in range(n):
                band_rows.append([n, sampler, j, float(bands.centres_nm[j]), rel_err[j], se[j] / expected[j], z[j]])
            accuracy_rows.append(
                [
                    n,
                    sampler,
                    float(np.max(np.abs(rel_err))),
                    float(np.median(np.abs(rel_err))),
                    float(np.median(se / expected)),
                    float(np.max(np.abs(z))),
                    float(np.mean(rel_err)),
                    float(np.mean(np.abs(z) < 3.0)),
                    seeds_change_result,
                ]
            )
            print(
                f"D N={n:4d} {sampler:12s} max|rel_err|={np.max(np.abs(rel_err)):.2e} median rel SE={np.median(se / expected):.2e} max|z|={np.max(np.abs(z)):.2f} mean rel_err={np.mean(rel_err):+.2e}"
            )
    s1lib.write_csv(
        f"05_cost_accuracy_{VARIANT}.csv",
        [
            "n_bands",
            "sampler",
            "max_abs_rel_err",
            "median_abs_rel_err",
            "median_rel_se",
            "max_abs_z",
            "mean_rel_err",
            "fraction_bands_abs_z_below_3",
            "seeds_change_result",
        ],
        accuracy_rows,
    )
    s1lib.write_csv(
        f"05_cost_accuracy_bands_{VARIANT}.csv",
        ["n_bands", "sampler", "band", "centre_nm", "rel_err", "rel_se", "z"],
        band_rows,
    )

    # E: noise vs spp at N = 200 for three samplers, both scenes.
    e_rows = []
    for kind in ["plate", "furnace"]:
        for sampler in ["independent", "stratified", "ldsampler"]:
            scene = build(kind, tiling_bandset(200), sampler)
            for spp in [64, 256, 1024, 4096]:
                if JIT and spp > 1024:
                    continue
                noise, secs, used = measure(scene, spp)
                e_rows.append(["E", kind, 200, sampler, used, noise, secs, used * SIZE_PX * SIZE_PX / secs, noise / math.sqrt(200 / used)])
                print(f"E {kind:7s} N= 200 {sampler:12s} spp={used:5d} noise={noise:.4f} time={secs:7.3f}s")
    rows.extend(e_rows)
    csv_path = s1lib.write_csv(f"05_cost_{VARIANT}.csv", header, rows)

    # Projection: 512 x 512 pixels, 200 bands, 1 % per-pixel per-band noise.
    # Local log-log slope from the two highest-spp E rows (the asymptotic regime; a fit over
    # all points would be optimistic once path noise dominates), solved for 1 %; throughput
    # from the largest-spp E render of the same scene and sampler.
    projection = {}
    for kind in ["plate", "furnace"]:
        for sampler in ["independent", "stratified", "ldsampler"]:
            pts = [r for r in e_rows if r[1] == kind and r[3] == sampler and r[5] > 0][-2:]
            if len(pts) < 2:
                continue
            slope, intercept = np.polyfit(np.log([r[4] for r in pts]), np.log([r[5] for r in pts]), 1)
            spp_needed = float(np.exp((np.log(0.01) - intercept) / slope))
            tput = float(pts[-1][7])
            projection[f"{kind}_{sampler}"] = {
                "loglog_slope": float(slope),
                "spp_needed_for_1pct": spp_needed,
                "samples_total": spp_needed * 512 * 512,
                "throughput_samples_per_s": tput,
                "wall_time_h_estimate": spp_needed * 512 * 512 / tput / 3600.0,
            }
    payload = {
        "environment": s1lib.environment_info(),
        "size_px": SIZE_PX,
        "noise_model": "independent sampler: median_pixel_rel_noise = c * sqrt(N_bands / spp)",
        "projection_512x512_200_bands_1pct": projection,
        "projection_caveat": "plate = spectral-sampling noise only (lower bound); furnace = heavy multi-bounce case (rho up to 0.75), pessimistic for outdoor scenes. Extrapolated with the local log-log slope of the two highest-spp points.",
    }
    s1lib.write_json(f"05_cost_{VARIANT}.json", payload)
    print(projection)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
