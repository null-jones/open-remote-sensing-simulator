"""Q3, continued: more failure modes of 400-2500 nm rendering in stock Mitsuba 3.9.1 (review item A7).

Each probe records one line of evidence. Plate of case 4a unless stated (bands at 450, 650, 800,
900, 1200, 1600, 2100 and 2450 nm, FWHM 20 nm; 8x8 px; 256 spp).

  Q1  'sunsky' emitter                        -> zero from about 750 nm upward
  Q2  negative table values / all-zero table  -> load errors
  Q3  one NaN knot in a reflectance table     -> every band NaN
  Q4  reflectance > 1 (percent units)         -> not clamped: 100x too bright
  Q5  wavelengths given in micrometres        -> silently zero
  Q6  response truncated short of its support -> silently loses signal
  Q7  noise share and response rescaling      -> per-band noise follows the band's share of the
                                                 summed response area; film_j / integral R_j is
                                                 invariant to response height
  Q8  plugin inventory                        -> no diffuse-transmitting BSDF, no rpv / hapke
  Q9  dielectric with a spectral IOR          -> rejected (scalar IOR only)
  Q10 float32 wavelengths                     -> spacing of representable wavelengths
  Q11 version pin                             -> installed version recorded; see RESULT.md for
                                                 the pending upstream change (PR #1710)

Output: outputs/03b_more_pitfalls.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s03b_more_pitfalls.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mitsuba as mi
import numpy as np

import s1lib

CENTRES_NM = [450.0, 650.0, 800.0, 900.0, 1200.0, 1600.0, 2100.0, 2450.0]
SPP = 256
SIZE_PX = 8
INCIDENCE_DEG = 35.0
BASE_SEED = 302
# Known Mitsuba 3 BSDF plugin names, plus names that would provide what the plan needs
# (diffuse transmission, RPV, Hapke), to check which ones the wheel ships.
BSDF_NAMES = {
    "diffuse", "roughconductor", "conductor", "dielectric", "roughdielectric", "thindielectric",
    "plastic", "roughplastic", "principled", "principledthin", "twosided", "blendbsdf", "mask",
    "bumpmap", "normalmap", "measured", "hair", "null", "polarizer", "retarder", "pplastic",
    "measured_polarized", "difftrans", "rpv", "hapke",
}  # fmt: skip


def bandset() -> s1lib.BandSet:
    srfs = tuple(s1lib.gaussian_srf(c, 20.0) for c in CENTRES_NM)
    return s1lib.BandSet(tuple(f"band_{i:03d}" for i in range(len(srfs))), np.array(CENTRES_NM), np.full(len(srfs), 20.0), srfs)


def err(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc).strip().splitlines()[-1][:240]}"


def plate_film(bands: s1lib.BandSet, reflectance: object, irradiance: object, seed: int) -> np.ndarray:
    sc = mi.load_dict(s1lib.plate_scene_dict(bands, reflectance, irradiance, INCIDENCE_DEG, SIZE_PX, SIZE_PX))
    return s1lib.render_band_images(sc, SPP, seed).mean(axis=(0, 1))


def implied_rho(film: np.ndarray, bands: s1lib.BandSet, e: s1lib.TabulatedSpectrum) -> np.ndarray:
    cos_t = math.cos(math.radians(INCIDENCE_DEG))
    unit = np.array([s1lib.integrate_product(s, [e]) for s in bands.srfs]) * cos_t / math.pi
    return film / unit


def main(argv: list[str]) -> int:
    mi.set_variant(argv[1] if len(argv) > 1 else "scalar_spectral")
    seeds = s1lib.derive_seeds(BASE_SEED, 16)
    bands = bandset()
    e = s1lib.solar_like_irradiance_spectrum()
    rho = s1lib.plate_reflectance_spectrum()
    out: dict = {"environment": s1lib.environment_info(), "band_centres_nm": CENTRES_NM}

    # Q1 sunsky: plate lit by the sunsky emitter (sun + sky), band-averaged radiance per band.
    d = s1lib.plate_scene_dict(bands, s1lib.flat_spectrum(1.0), 0.0, INCIDENCE_DEG, SIZE_PX, SIZE_PX)
    del d["sun"]
    d["sky"] = {"type": "sunsky"}
    film = s1lib.render_band_images(mi.load_dict(d), SPP, seeds[0]).mean(axis=(0, 1))
    srf_int = np.array([s1lib.srf_integral_nm(s) for s in bands.srfs])
    fine_centres_nm = np.arange(650.0, 875.0, 20.0)
    fine = s1lib.BandSet(
        tuple(f"band_{i:03d}" for i in range(len(fine_centres_nm))),
        fine_centres_nm,
        np.full(len(fine_centres_nm), 10.0),
        tuple(s1lib.gaussian_srf(c, 10.0) for c in fine_centres_nm),
    )
    d2 = s1lib.plate_scene_dict(fine, s1lib.flat_spectrum(1.0), 0.0, INCIDENCE_DEG, SIZE_PX, SIZE_PX)
    del d2["sun"]
    d2["sky"] = {"type": "sunsky"}
    film_fine = s1lib.render_band_images(mi.load_dict(d2), SPP, seeds[1]).mean(axis=(0, 1))
    srf_int_fine = np.array([s1lib.srf_integral_nm(s) for s in fine.srfs])
    out["Q1_sunsky_band_avg_radiance"] = {
        "bands_nm": CENTRES_NM,
        "values": (film / srf_int).tolist(),
        "fine_bands_nm": fine.centres_nm.tolist(),
        "fine_values": (film_fine / srf_int_fine).tolist(),
    }

    # Q2 negative values / all-zero table.
    q2 = {}
    for name, values in {"negative_value": [0.3, -0.01, 0.3], "all_zero": [0.0, 0.0, 0.0]}.items():
        spec = {"type": "regular", "wavelength_min": 250.0, "wavelength_max": 2650.0, "values": ", ".join(str(v) for v in values)}
        try:
            plate_film(bands, spec, e, seeds[2])
            q2[name] = "loaded without error"
        except Exception as exc:  # noqa: BLE001 - recording the exact error is the point
            q2[name] = err(exc)
    out["Q2_table_values"] = q2

    # Q3 one NaN knot at 1200 nm (inside the 1200 nm band).
    values = rho.values.copy()
    values[np.argmin(np.abs(rho.wavelength_nm - 1200.0))] = np.nan
    nan_spec = {
        "type": "regular",
        "wavelength_min": rho.min_nm,
        "wavelength_max": rho.max_nm,
        "values": ", ".join(f"{v:.17g}" for v in values),
    }
    try:
        out["Q3_one_nan_knot_band_values"] = plate_film(bands, nan_spec, e, seeds[3]).tolist()
    except Exception as exc:  # noqa: BLE001
        out["Q3_one_nan_knot_band_values"] = err(exc)

    # Q4 reflectance in percent.
    pct = s1lib.TabulatedSpectrum(rho.wavelength_nm, 100.0 * rho.values)
    out["Q4_percent_reflectance_implied_rho_over_true"] = (
        implied_rho(plate_film(bands, pct, e, seeds[4]), bands, e)
        / np.array([s1lib.integrate_product(s, [rho, e]) / s1lib.integrate_product(s, [e]) for s in bands.srfs])
    ).tolist()

    # Q5 wavelengths in micrometres.
    um = {"type": "regular", "wavelength_min": 0.25, "wavelength_max": 2.65, "values": ", ".join(f"{v:.17g}" for v in rho.values)}
    out["Q5_micrometre_table_implied_rho"] = implied_rho(plate_film(bands, um, e, seeds[5]), bands, e).tolist()

    # Q6 truncated response: Gaussian FWHM 20 nm at 1200 nm, cut at +/-0.5 FWHM versus +/-2 FWHM,
    # constant radiance L = 1: film = integral R, i.e. the signal the band actually collects.
    def env_film(srf: s1lib.TabulatedSpectrum) -> float:
        film_d = {
            "type": "specfilm",
            "width": 2,
            "height": 2,
            "component_format": "float32",
            "rfilter": {"type": "box"},
            "band_000": srf.to_mitsuba(),
        }
        sc = mi.load_dict(
            {
                "type": "scene",
                "integrator": {"type": "path"},
                "sensor": {"type": "perspective", "film": film_d},
                "emitter": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}},
            }
        )
        return float(s1lib.render_band_images(sc, 64, seeds[6]).mean())

    full = s1lib.gaussian_srf(1200.0, 20.0, half_width_fwhm=2.0)
    cut = s1lib.gaussian_srf(1200.0, 20.0, half_width_fwhm=0.5)
    analytic_integral = 20.0 / (2.0 * math.sqrt(2.0 * math.log(2.0))) * math.sqrt(2.0 * math.pi)
    out["Q6_truncated_response"] = {
        "analytic_gaussian_integral_nm": analytic_integral,
        "film_support_2fwhm": env_film(full),
        "film_support_0p5fwhm": env_film(cut),
        "signal_ratio_cut_over_analytic": env_film(cut) / analytic_integral,
    }

    # Q7 noise share: two non-overlapping 50 nm boxes (1000-1050, 2000-2050), heights 1 and h,
    # plate scene, 16 seeds; per-band relative SE of film / integral R.
    q7 = {}
    for h in (1.0, 0.1):
        b1 = s1lib.TabulatedSpectrum(np.array([1000.0, 1050.0]), np.ones(2))
        b2 = s1lib.TabulatedSpectrum(np.array([2000.0, 2050.0]), np.full(2, h))
        pair = s1lib.BandSet(("band_000", "band_001"), np.array([1025.0, 2025.0]), np.array([50.0, 50.0]), (b1, b2))
        sc = mi.load_dict(s1lib.plate_scene_dict(pair, rho, e, INCIDENCE_DEG, SIZE_PX, SIZE_PX))
        per_seed = np.array([s1lib.render_band_images(sc, 64, s).mean(axis=(0, 1)) for s in seeds])
        ints = np.array([s1lib.srf_integral_nm(b1), s1lib.srf_integral_nm(b2)])
        band_avg = per_seed / ints
        q7[f"height_{h}"] = {
            "band_avg_mean": band_avg.mean(axis=0).tolist(),
            "per_seed_rel_std": (band_avg.std(axis=0, ddof=1) / band_avg.mean(axis=0)).tolist(),
            "share_of_summed_area": (ints / ints.sum()).tolist(),
        }
    out["Q7_noise_share_and_rescaling"] = q7

    # Q8 plugin inventory from the wheel.
    plugins = sorted(p.stem for p in (Path(mi.__file__).parent / "plugins").glob("*.dylib")) or sorted(
        p.stem for p in (Path(mi.__file__).parent / "plugins").glob("*.so")
    )
    out["Q8_plugins"] = {
        "all": plugins,
        "has_rpv": "rpv" in plugins,
        "has_hapke": "hapke" in plugins,
        "bsdfs_present": [p for p in plugins if p in BSDF_NAMES],
        "has_difftrans": "difftrans" in plugins,
    }

    # Q9 dielectric with a spectral IOR.
    try:
        mi.load_dict({"type": "dielectric", "int_ior": rho.to_mitsuba()})
        out["Q9_dielectric_spectral_ior"] = "accepted"
    except Exception as exc:  # noqa: BLE001
        out["Q9_dielectric_spectral_ior"] = err(exc)

    # Q10 float32 wavelength spacing.
    out["Q10_float32_wavelength_spacing_nm"] = {str(w): float(np.spacing(np.float32(w))) for w in (400.0, 1000.0, 2500.0)}

    # Q11 version pin.
    out["Q11_versions"] = {"mitsuba": mi.__version__}

    for k, v in out.items():
        if k not in ("environment", "Q8_plugins"):
            print(k, v)
    print("Q8", {k: v for k, v in out["Q8_plugins"].items() if k != "all"})
    s1lib.write_json("03b_more_pitfalls.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
