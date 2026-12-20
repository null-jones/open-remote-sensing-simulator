"""Q3: what silently goes wrong when 400-2500 nm rendering is set up naively.

Every probe renders the Lambertian plate of case 4a (or a constant environment)
with a correct, known reference and one deliberately wrong ingredient, and reports
what Mitsuba does. None of these raise an error or a warning unless stated.

  P1  emitter irradiance given as a float      -> becomes D65 (zero beyond 830 nm)
  P2  emitter irradiance given as RGB          -> D65 x sRGB upsampling (zero beyond 830 nm)
  P3  reflectance given as RGB                 -> sRGB sigmoid upsampling extrapolated into the SWIR
  P4  reflectance given as a float             -> 'uniform', constant at every wavelength (safe)
  P5  SRF given as 'uniform'                   -> specfilm construction fails (std::bad_alloc)
  P6  spectrum table shorter than the band     -> zero outside the table, no warning (a band
                                                  straddling the table end is biased low; the
                                                  ~1 % end-band shortfall fixed in s1lib shows it)
  P7  blackbody emitter with default range     -> zero outside 360-830 nm
  P8  specfilm channel order                   -> definition order (the plugin docs say alphabetical)
  P9  specfilm component_format default        -> float16 when written to EXR
  P10 sensor 'srf' together with specfilm      -> error (good)
  P11 'spectrum' dict with (lambda, value) pairs -> 'regular'/'irregular' plugin (safe)
  P12 bitmap textures                          -> 1 channel: spectrally flat; 3 channels: sRGB
                                                  upsampling; 3-channel 'data' tensor without
                                                  raw=true: reflectance ~1 at all wavelengths

Output: outputs/03_pitfalls.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s03_pitfalls.py
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import mitsuba as mi
import numpy as np

import s1lib

mi.set_variant("scalar_spectral")

INCIDENCE_DEG = 35.0
CENTRES_NM = [450.0, 650.0, 800.0, 900.0, 1200.0, 1600.0, 2100.0, 2450.0]
SPP = 256
SIZE_PX = 8


def bandset() -> s1lib.BandSet:
    srfs = tuple(s1lib.gaussian_srf(c, 20.0) for c in CENTRES_NM)
    names = tuple(f"band_{i:03d}" for i in range(len(srfs)))
    return s1lib.BandSet(names, np.array(CENTRES_NM), np.full(len(srfs), 20.0), srfs)


def band_average(img: np.ndarray, bands: s1lib.BandSet) -> np.ndarray:
    """Film value / integral R  ->  band-averaged spectral radiance, W m^-2 sr^-1 nm^-1."""
    return img.mean(axis=(0, 1)) / np.array([s1lib.srf_integral_nm(s) for s in bands.srfs])


def plate(bands: s1lib.BandSet, reflectance: dict | float, irradiance: dict | float) -> np.ndarray:
    scene = mi.load_dict(s1lib.plate_scene_dict(bands, reflectance, irradiance, INCIDENCE_DEG, SIZE_PX, SIZE_PX))
    return band_average(s1lib.render_band_images(scene, SPP, seed=0), bands)


def expected_plate(bands: s1lib.BandSet, rho: s1lib.TabulatedSpectrum, e: s1lib.TabulatedSpectrum) -> np.ndarray:
    cos_t = math.cos(math.radians(INCIDENCE_DEG))
    return np.array([s1lib.integrate_product(s, [rho, e]) * cos_t / math.pi / s1lib.srf_integral_nm(s) for s in bands.srfs])


def flat(value: float) -> s1lib.TabulatedSpectrum:
    return s1lib.TabulatedSpectrum(np.array([300.0, 2600.0]), np.array([value, value]))


def main() -> None:
    bands = bandset()
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    out: dict = {"environment": s1lib.environment_info(), "band_centres_nm": CENTRES_NM, "incidence_deg": INCIDENCE_DEG}
    cos_t = math.cos(math.radians(INCIDENCE_DEG))

    # Reference: everything given as explicit spectra.
    ref = plate(bands, rho.to_mitsuba(), e.to_mitsuba())
    out["reference"] = {"expected": expected_plate(bands, rho, e), "rendered": ref}

    # P1 / P2: emitter irradiance as float / RGB; reflectance correct.
    one = flat(1.0)
    exp_e1 = expected_plate(bands, rho, one)
    p1 = plate(bands, rho.to_mitsuba(), 1.0)
    p2 = plate(bands, rho.to_mitsuba(), {"type": "rgb", "value": [1.0, 1.0, 1.0]})
    out["P1_float_irradiance"] = {"intended_E_W_m2_nm": 1.0, "expected_if_E_were_1": exp_e1, "rendered": p1, "ratio": p1 / exp_e1}
    out["P2_rgb_irradiance"] = {"intended_E_W_m2_nm": 1.0, "expected_if_E_were_1": exp_e1, "rendered": p2, "ratio": p2 / exp_e1}

    # P3 / P4: reflectance as RGB / float; irradiance correct. Report the reflectance Mitsuba effectively used.
    def implied_rho(rendered: np.ndarray) -> np.ndarray:
        exp_unit = expected_plate(bands, flat(1.0), e)  # rho = 1
        return rendered / exp_unit

    p3_grey = implied_rho(plate(bands, {"type": "rgb", "value": [0.5, 0.5, 0.5]}, e.to_mitsuba()))
    p3_green = implied_rho(plate(bands, {"type": "rgb", "value": [0.05, 0.30, 0.04]}, e.to_mitsuba()))
    p3_soil = implied_rho(plate(bands, {"type": "rgb", "value": [0.35, 0.25, 0.15]}, e.to_mitsuba()))
    p4 = implied_rho(plate(bands, 0.5, e.to_mitsuba()))
    out["P3_rgb_reflectance_implied_rho"] = {
        "grey_0.5": p3_grey,
        "green_vegetation_rgb_0.05_0.30_0.04": p3_green,
        "soil_rgb_0.35_0.25_0.15": p3_soil,
    }
    out["P4_float_reflectance_0.5_implied_rho"] = p4

    # P5: 'uniform' SRF without a range. Constant environment radiance 1 everywhere;
    # a correct 400-2500 nm box would give integral = 2100 nm.
    def env(film_bands: dict, radiance: dict) -> np.ndarray:
        film = {"type": "specfilm", "width": 4, "height": 4, "component_format": "float32", "rfilter": {"type": "box"}}
        film.update(film_bands)
        scene = mi.load_dict(
            {
                "type": "scene",
                "integrator": {"type": "path"},
                "sensor": {"type": "perspective", "film": film},
                "emitter": {"type": "constant", "radiance": radiance},
            }
        )
        return s1lib.render_band_images(scene, 64, seed=0).mean(axis=(0, 1))

    swir_radiance = s1lib.TabulatedSpectrum(np.array([1000.0, 2500.0]), np.array([1.0, 1.0])).to_mitsuba()

    def try_env(film_bands: dict) -> object:
        try:
            return env(film_bands, swir_radiance).tolist()
        except Exception as exc:  # noqa: BLE001 - recording the exact error is the point
            return f"{type(exc).__name__}: {str(exc).strip().splitlines()[-1][:300]}"

    out["P5_non_tabulated_srf"] = {
        "radiance": "1 W m^-2 sr^-1 nm^-1 in 1000-2500 nm, 0 elsewhere",
        "uniform_srf_default_range": try_env({"band": {"type": "uniform", "value": 1.0}}),
        "uniform_srf_400_2500": try_env({"band": {"type": "uniform", "value": 1.0, "wavelength_min": 400.0, "wavelength_max": 2500.0}}),
        "regular_box_srf_400_2500": try_env({"band": s1lib.TabulatedSpectrum(np.array([400.0, 2500.0]), np.ones(2)).to_mitsuba()}),
        "expected_film_for_box_400_2500": 1500.0,
    }

    # P6: irradiance table ending at 2400 nm; band at 2450 nm (FWHM 20) lies beyond it.
    e_short = s1lib.TabulatedSpectrum(e.wavelength_nm[e.wavelength_nm <= 2400.0], e.values[e.wavelength_nm <= 2400.0])
    p6 = plate(bands, rho.to_mitsuba(), e_short.to_mitsuba())
    out["P6_short_irradiance_table"] = {
        "table_max_nm": 2400.0,
        "rendered": p6,
        "reference": out["reference"]["expected"],
        "ratio": p6 / out["reference"]["expected"],
    }

    # P7: blackbody emitter (constant environment) at 1500 K, default range vs explicit range.
    def bb_env(props: dict) -> np.ndarray:
        return band_average(
            np.broadcast_to(env(bands.specfilm_entries(), props), (1, 1, len(bands))).copy(),
            bands,
        )

    bb_default = bb_env({"type": "blackbody", "temperature": 1500.0})
    bb_ranged = bb_env({"type": "blackbody", "temperature": 1500.0, "wavelength_min": 400.0, "wavelength_max": 2500.0})
    planck = np.array(
        [
            s1lib.integrate_product(
                s,
                [
                    s1lib.TabulatedSpectrum(
                        s1lib.regular_grid_nm(300, 2600, 0.5),
                        s1lib.planck_spectral_radiance_w_m2_sr_nm(s1lib.regular_grid_nm(300, 2600, 0.5), 1500.0),
                    )
                ],
            )
            / s1lib.srf_integral_nm(s)
            for s in bands.srfs
        ]
    )
    out["P7_blackbody_1500K"] = {
        "default_range": bb_default,
        "range_400_2500": bb_ranged,
        "planck_expected": planck,
        "ratio_ranged": bb_ranged / planck,
    }

    # P8: channel order. Boxes with distinct widths under L = 1 give film = width.
    order_bands = {
        "zeta_400_410": s1lib.TabulatedSpectrum(np.array([400.0, 410.0]), np.ones(2)).to_mitsuba(),
        "alpha_1000_1020": s1lib.TabulatedSpectrum(np.array([1000.0, 1020.0]), np.ones(2)).to_mitsuba(),
        "b10_2000_2030": s1lib.TabulatedSpectrum(np.array([2000.0, 2030.0]), np.ones(2)).to_mitsuba(),
        "b9_1500_1540": s1lib.TabulatedSpectrum(np.array([1500.0, 1540.0]), np.ones(2)).to_mitsuba(),
    }
    film = {"type": "specfilm", "width": 2, "height": 2, "component_format": "float32", "rfilter": {"type": "box"}}
    film.update(order_bands)
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path"},
            "sensor": {"type": "perspective", "film": film},
            "emitter": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}},
        }
    )
    img = s1lib.render_band_images(scene, 4096, seed=0).mean(axis=(0, 1))
    bitmap = scene.sensors()[0].film().bitmap()
    out["P8_channel_order"] = {
        "definition_order": list(order_bands),
        "expected_film_by_name": {"zeta_400_410": 10, "alpha_1000_1020": 20, "b10_2000_2030": 30, "b9_1500_1540": 40},
        "rendered_tensor_channels_in_output_order": img.tolist(),
        "bitmap_channel_names": [bitmap.struct_()[i].name for i in range(bitmap.channel_count())],
    }

    # P9: float16 EXR output. Write the reference plate with the default component_format and read back.
    scene_dict = s1lib.plate_scene_dict(bands, rho.to_mitsuba(), e.to_mitsuba(), INCIDENCE_DEG, SIZE_PX, SIZE_PX)
    del scene_dict["sensor"]["film"]["component_format"]
    scene = mi.load_dict(scene_dict)
    tensor = s1lib.render_band_images(scene, 16, seed=0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "p9.exr"
        scene.sensors()[0].film().write(str(path))
        bmp = mi.Bitmap(str(path))
        read_back = np.array(bmp, dtype=np.float64)
        component = str(bmp.component_format())
    out["P9_float16_exr"] = {
        "component_format_read_back": component,
        "max_relative_difference_tensor_vs_exr": float(np.max(np.abs(read_back / tensor - 1.0))),
        "note": "mi.render() tensor is float32; only Film.write() quantises to float16 by default",
    }

    # P10: sensor-level srf together with specfilm.
    try:
        bad = s1lib.plate_scene_dict(bands, 0.5, e.to_mitsuba(), INCIDENCE_DEG, 2, 2)
        bad["sensor"]["srf"] = flat(1.0).to_mitsuba()
        mi.load_dict(bad)
        out["P10_sensor_srf_with_specfilm"] = "no error"
    except Exception as exc:  # noqa: BLE001 - recording the exact error is the point
        out["P10_sensor_srf_with_specfilm"] = f"{type(exc).__name__}: {str(exc).strip().splitlines()[-1][:300]}"

    # P11: 'spectrum' dict with wavelength/value pairs, irregular spacing, over the whole table.
    pairs = [(float(w), float(v)) for w, v in zip(rho.wavelength_nm[::7], rho.values[::7], strict=True)]
    if pairs[-1][0] != rho.max_nm:
        pairs.append((rho.max_nm, float(rho.values[-1])))
    p11 = plate(bands, {"type": "spectrum", "value": pairs}, e.to_mitsuba())
    # expected value: np.interp on the pairs, tabulated finely enough to be exact at these knots
    wl_p = np.array([p[0] for p in pairs])
    v_p = np.array([p[1] for p in pairs])
    grid = s1lib.regular_grid_nm(rho.min_nm, rho.max_nm, 0.25)
    rho_irregular_on_grid = s1lib.TabulatedSpectrum(grid, np.interp(grid, wl_p, v_p))
    exp11 = expected_plate(bands, rho_irregular_on_grid, e)
    out["P11_spectrum_pairs"] = {"rendered": p11, "expected": exp11, "ratio": p11 / exp11}

    # P12: bitmap textures as reflectance (4x4 constant images), implied rho per band.
    def bitmap_case(tex: dict) -> object:
        try:
            return implied_rho(plate(bands, tex, e.to_mitsuba()))
        except Exception as exc:  # noqa: BLE001 - recording the exact error is the point
            return f"{type(exc).__name__}: ...{str(exc).strip()[-160:]}"

    grey1 = np.full((4, 4, 1), 0.4, dtype=np.float32)
    grey3 = np.full((4, 4, 3), 0.4, dtype=np.float32)
    green3 = np.tile(np.array([0.05, 0.30, 0.04], dtype=np.float32), (4, 4, 1))
    nearest = {"type": "bitmap", "filter_type": "nearest"}
    out["P12_bitmap_reflectance_implied_rho"] = {
        "bitmap_1ch_0.4": bitmap_case({**nearest, "bitmap": mi.Bitmap(grey1)}),
        "bitmap_3ch_grey_0.4": bitmap_case({**nearest, "bitmap": mi.Bitmap(grey3)}),
        "bitmap_3ch_green_0.05_0.30_0.04": bitmap_case({**nearest, "bitmap": mi.Bitmap(green3)}),
        "data_tensor_1ch_0.4": bitmap_case({**nearest, "data": mi.TensorXf(grey1)}),
        "data_tensor_3ch_grey_0.4_raw_false": bitmap_case({**nearest, "data": mi.TensorXf(grey3)}),
        "data_tensor_3ch_green_raw_false": bitmap_case({**nearest, "data": mi.TensorXf(green3)}),
        "data_tensor_3ch_grey_0.4_raw_true": bitmap_case({**nearest, "data": mi.TensorXf(grey3), "raw": True}),
    }

    for key, value in out.items():
        if key != "environment":
            print(
                key,
                value
                if not isinstance(value, dict)
                else {k: (np.round(v, 4) if isinstance(v, np.ndarray) else v) for k, v in value.items()},
            )
    print("cos(theta)/pi =", cos_t / math.pi)
    path = s1lib.write_json("03_pitfalls.json", out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
