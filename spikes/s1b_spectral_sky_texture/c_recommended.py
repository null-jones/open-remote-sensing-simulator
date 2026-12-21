"""C: minimal working samples of the recommended mechanisms for WP-1.5 (spike S1b).

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/c_recommended.py

Writes outputs/c_recommended.json. Two self-checking samples, each compared with its closed form:

1. ``sky_sample``: a directional sun plus a tabulated spectral sky L(mu, phi, lambda) from the
   Python-registered ``orss_tabulated_sky`` emitter, over a ground plate with a material map.
2. ``material_sample``: a material-index map rendered by geometry split (one mesh per material),
   with a per-texel brightness carried as a face attribute and applied by ``blendbsdf``.

Both run in ``scalar_spectral``. Everything spectral is an explicit tabulated spectrum
(S1 guard rail 1); the only non-tabulated spectrum is ``uniform`` 0 for black, which is exact.
"""

from __future__ import annotations

import math
import time

import numpy as np

import material as M
import s1lib
import sky as S

BASE_SEED = 20261250  # numpy SeedSequence base for render seeds


def _film(bs: s1lib.BandSet, width_px: int) -> dict:
    film = {"type": "specfilm", "width": width_px, "height": width_px, "rfilter": {"type": "box"}, "component_format": "float32"}
    film.update(bs.specfilm_entries())
    return film


def sky_sample(n_seeds: int = 8, spp: int = 256) -> dict:
    """Sun + tabulated sky over a uniform plate; expected film_j = (1/pi) int R rho (E_sun cos + pi L0 (1 + 2a/3))."""
    import mitsuba as mi

    S.register_tabulated_sky_emitter()
    bs = s1lib.even_bandset(6, 450.0, 2400.0, fwhm_nm=20.0)
    l0, a = S.sky_base_radiance_spectrum(), S.sky_anisotropy_spectrum("non_separable")
    sky_table = S.TabulatedSky.from_separable_model(l0, a, n_mu=9, n_phi=4)  # in WP-1.5: from the atmosphere LUT
    rho = s1lib.plate_reflectance_spectrum()
    sun = s1lib.solar_like_irradiance_spectrum()
    sun_zenith_deg = 35.0
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX},
            "sensor": {
                "type": "orthographic",
                "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]),
                "sampler": {"type": "independent", "sample_count": spp},
                "film": _film(bs, 16),
            },
            "ground": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]),
                "bsdf": {"type": "diffuse", "reflectance": rho.to_mitsuba()},
            },
            "sun": {"type": "directional", "direction": s1lib.directional_direction(sun_zenith_deg), "irradiance": sun.to_mitsuba()},
            "sky": S.install_sky("c_sample", sky_table),
        }
    )
    t = time.perf_counter()
    per_seed = np.array([s1lib.render_band_images(scene, spp, seed).mean(axis=(0, 1)) for seed in s1lib.derive_seeds(BASE_SEED, n_seeds)])
    render_s = time.perf_counter() - t
    mean, se = s1lib.seed_statistics(per_seed)
    f = S.horizontal_irradiance_factor(a)
    cos_s = math.cos(math.radians(sun_zenith_deg))
    exp = np.array(
        [s1lib.integrate_product(srf, [rho, l0, f]) + cos_s / math.pi * s1lib.integrate_product(srf, [rho, sun]) for srf in bs.srfs]
    )
    return {
        "centre_nm": bs.centres_nm.tolist(),
        "expected": exp.tolist(),
        "rendered": mean.tolist(),
        "se": se.tolist(),
        "rel_err": (mean / exp - 1.0).tolist(),
        "z": ((mean - exp) / se).tolist(),
        "render_s": render_s,
    }


def material_sample(n_seeds: int = 8, spp: int = 256) -> dict:
    """K = 8 materials on a 40 x 40 texel map with brightness in [0.3, 1]; geometry split + face attribute."""
    import mitsuba as mi

    import b_material_checks as B

    rng = np.random.default_rng(3)
    index_map = rng.integers(0, 8, size=(40, 40))
    brightness = rng.uniform(0.3, 1.0, size=(40, 40))
    spectra = M.material_library(8)
    bs = s1lib.even_bandset(6, 450.0, 2400.0, fwhm_nm=20.0)
    shapes = {}
    for k, rho_k in enumerate(spectra):
        # rho(x) = s(x) rho_k: blend(weight = s from the face attribute, black, rho_k)
        bsdf = {
            "type": "blendbsdf",
            "weight": {"type": "mesh_attribute", "name": "face_brightness"},
            "bsdf_0": M.BLACK_DIFFUSE,
            "bsdf_1": M._diffuse(rho_k),
        }
        mesh = M.texel_quads_mesh(f"material_{k:03d}", index_map, k, 1.0, bsdf, brightness)
        if mesh is not None:
            shapes[f"material_{k:03d}"] = mesh
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX},
            "sensor": {
                "type": "orthographic",
                "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]),
                "sampler": {"type": "independent", "sample_count": spp},
                "film": _film(bs, 16),
            },
            "sun": {
                "type": "directional",
                "direction": s1lib.directional_direction(B.SUN_ZENITH_DEG),
                "irradiance": s1lib.solar_like_irradiance_spectrum().to_mitsuba(),
            },
            **shapes,
        }
    )
    case = B.MapCase("c_sample", index_map, brightness, 8)
    t = time.perf_counter()
    imgs = np.array([s1lib.render_band_images(scene, spp, seed) for seed in s1lib.derive_seeds(BASE_SEED + 1, n_seeds)])
    render_s = time.perf_counter() - t
    exp = B.expected_image(case, bs, spectra)
    mean = imgs.mean(axis=0)
    se = imgs.std(axis=0, ddof=1) / math.sqrt(n_seeds)
    z = (mean - exp) / se
    img_mean = imgs.mean(axis=(1, 2))
    return {
        "centre_nm": bs.centres_nm.tolist(),
        "image_mean_rel_err": (img_mean.mean(axis=0) / exp.mean(axis=(0, 1)) - 1.0).tolist(),
        "pixel_z_rms": float(np.sqrt(np.mean(z**2))),
        "pixel_frac_abs_z_gt_4": float(np.mean(np.abs(z) > 4.0)),
        "render_s": render_s,
    }


def main() -> None:
    import mitsuba as mi

    mi.set_variant("scalar_spectral")
    out = {
        "script": "c_recommended.py",
        "environment": s1lib.environment_info(),
        "seed_base": BASE_SEED,
        "seeds_sky": s1lib.derive_seeds(BASE_SEED, 8),
        "seeds_material": s1lib.derive_seeds(BASE_SEED + 1, 8),
    }
    out["sky_sample"] = sky_sample()
    print("sky sample rel err per band:", np.round(out["sky_sample"]["rel_err"], 5), "z:", np.round(out["sky_sample"]["z"], 2))
    out["material_sample"] = material_sample()
    print(
        "material sample image-mean rel err:",
        np.round(out["material_sample"]["image_mean_rel_err"], 5),
        "pixel z rms",
        round(out["material_sample"]["pixel_z_rms"], 3),
    )
    s1lib.write_json("c_recommended.json", out)


if __name__ == "__main__":
    main()
