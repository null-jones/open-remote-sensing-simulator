"""Q6: from the measurements in q6_cost_*.json to the time for a 421-wavelength transfer cube at 256 spp per wavelength.

Measured (q6_cost.py): one mono render per wavelength after an in-place update (64 px at 256 spp; 512 px at 16 spp on the CPU, 256 spp on
Metal) and the spectral variant's per-sample cost for 14 ... 421 contiguous ``specfilm`` channels (64 px at 16 spp, 512 px at 4 spp CPU / 16 spp Metal).
Extrapolated here: x421 wavelengths; 512 px CPU spp 16 -> 256 (linear in spp, checked at 64 px: 4 -> 256 spp); the spectral render at
the same samples per wavelength: spp_eq = 256 x 421 / 4 (each hero-wavelength sample serves 4 wavelengths) = 26,944 spp x measured us/sample.
"""

import json

import s1lib

N_WL, SPP, HERO = 421, 256, 4


def load(name):
    return json.loads((s1lib.OUTPUT_DIR / name).read_text())


def main() -> None:
    out = {
        "assumptions": {
            "n_wavelengths": N_WL,
            "spp_per_wavelength": SPP,
            "wavelengths_per_hero_sample": HERO,
            "spp_equal_samples_per_wavelength": SPP * N_WL / HERO,
        },
        "rows": [],
    }
    pk = load("q6_cost_scalar_rgb.json")
    pm = load("q6_cost_metal_ad_mono.json")
    sc = load("q6_cost_scalar_spectral.json")
    sm = load("q6_cost_metal_ad_spectral.json")
    pack = pk["rgb_packing"]["speedup"]
    for px in (64, 512):
        cpu = pk[f"px{px}"]
        cpu_per_wl = cpu["render_later_median_s"] * (SPP / cpu["spp_measured"])
        met = pm[f"px{px}"]
        met_per_wl = met["render_later_median_s"] * (SPP / met["spp_measured"])
        spp_eq = SPP * N_WL / HERO
        for label, variant, per_wl, spec in (
            ("CPU", "scalar_rgb / scalar_spectral", cpu_per_wl, sc),
            ("Metal", "metal_ad_mono / metal_ad_spectral", met_per_wl, sm),
        ):
            us = spec[f"px{px}_bands{N_WL}"]["us_per_sample"]
            t_spec = px * px * spp_eq * us * 1e-6
            row = {
                "px": px,
                "backend": label,
                "variants": variant,
                "mono_s_per_wavelength": per_wl,
                "mono_total_s_421": per_wl * N_WL,
                "spectral_us_per_sample_421ch": us,
                "spectral_total_s_equal_samples_per_wavelength": t_spec,
                "ratio_spectral_over_mono": t_spec / (per_wl * N_WL),
            }
            if label == "CPU":
                row["mono_total_s_421_with_rgb_packing"] = per_wl * N_WL / pack
                row["rgb_packing_speedup_measured"] = pack
            out["rows"].append(row)
            print(row)
    s1lib.write_json("q6_extrapolation.json", out)


if __name__ == "__main__":
    main()
