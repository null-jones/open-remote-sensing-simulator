"""Shared helpers for the WP-0.3b scripts and tests (mixed-pixel band-noise statistics)."""

from __future__ import annotations

import math

import numpy as np

import b_material_checks as B
import material as M
import s1lib

N_BANDS = 14


def bands14() -> s1lib.BandSet:
    return s1lib.even_bandset(N_BANDS, 420.0, 2480.0, fwhm_nm=20.0)


def single_band(bs: s1lib.BandSet, j: int) -> s1lib.BandSet:
    return s1lib.BandSet((bs.names[j],), bs.centres_nm[j : j + 1], bs.fwhm_nm[j : j + 1], (bs.srfs[j],))


def material_band_matrix(bs: s1lib.BandSet, spectra: list) -> np.ndarray:
    """X[k, j] = (cos(theta_s)/pi) int R_j rho_k E dlambda, film value of a pure pixel of material k."""
    e_sun = s1lib.solar_like_irradiance_spectrum()
    c = math.cos(math.radians(B.SUN_ZENITH_DEG)) / math.pi
    return np.array([[c * s1lib.integrate_product(srf, [rho, e_sun]) for srf in bs.srfs] for rho in spectra])


def render_hero(scene, seeds: list[int], spp: int) -> np.ndarray:
    """One multi-channel specfilm render per seed: (seeds, H, W, N)."""
    return np.array([s1lib.render_band_images(scene, spp, s) for s in seeds])


def render_per_channel(case: B.MapCase, bs: s1lib.BandSet, spectra: list, sampler: str, seeds: list[int], spp: int) -> np.ndarray:
    """One single-band render per channel, the SAME seed for every channel: (seeds, H, W, N)."""
    cube = np.zeros((len(seeds), B.IMAGE_PX, B.IMAGE_PX, len(bs)))
    for j in range(len(bs)):
        scene = B.build_scene("geometry", case, single_band(bs, j), spectra, sampler=sampler)
        for i, s in enumerate(seeds):
            cube[i, :, :, j] = s1lib.render_band_images(scene, spp, s)[..., 0]
    return cube


def lag_correlations(e: np.ndarray) -> tuple[float, float]:
    """Mean over band pairs of the correlation of relative errors at lag 1 and lag 7 (pooled over seeds and pixels)."""
    n = e.shape[-1]
    flat = e.reshape(-1, n)
    flat = flat - flat.mean(axis=0)
    cm = np.corrcoef(flat, rowvar=False)
    return float(np.mean([cm[j, j + 1] for j in range(n - 1)])), float(np.mean([cm[j, j + 7] for j in range(n - 7)]))


def noise_metrics(imgs: np.ndarray, exp: np.ndarray, x_mat: np.ndarray, rng: np.random.Generator, n_boot: int = 300) -> dict:
    """Noise statistics of renders imgs (seeds, H, W, N) against the exact mixture exp (H, W, N).

    corr_*: pooled over pixels and seeds; the 95% CI is a bootstrap over pixels and seeds (pixels are
    independent mixtures, seeds are independent renders). shape_jitter: median over pixels and seeds of the
    SD over bands of the relative error after removing its band mean. span_residual: median over pixels
    and seeds of the RMS over bands of the relative residual of the rendered spectrum from the least-squares
    fit by the K material spectra.
    """
    k, n = imgs.shape[0], imgs.shape[-1]
    e = imgs / exp[None] - 1.0
    l1, l7 = lag_correlations(e)
    ep = e.reshape(k, -1, n)
    boots = []
    for _ in range(n_boot):
        pi = rng.integers(0, ep.shape[1], ep.shape[1])
        si = rng.integers(0, k, k)
        boots.append(lag_correlations(ep[si][:, pi]))
    boots = np.array(boots)
    a_mat = x_mat.T
    proj = a_mat @ np.linalg.pinv(a_mat)
    v = imgs.reshape(-1, n)
    res = (v - v @ proj.T) / np.broadcast_to(exp[None], imgs.shape).reshape(-1, n)
    return {
        "rel_sd_one_render_median": float(np.median(e.std(axis=0, ddof=1))),
        "corr_adjacent": l1,
        "corr_adjacent_ci95": np.percentile(boots[:, 0], [2.5, 97.5]).tolist(),
        "corr_lag7": l7,
        "corr_lag7_ci95": np.percentile(boots[:, 1], [2.5, 97.5]).tolist(),
        "shape_jitter_median": float(np.median((e - e.mean(axis=3, keepdims=True)).std(axis=3))),
        "span_residual_rms_rel_median": float(np.median(np.sqrt(np.mean(res**2, axis=1)))),
        "image_mean_max_abs_rel_err": float(np.max(np.abs(imgs.mean(axis=(0, 1, 2)) / exp.mean(axis=(0, 1)) - 1.0))),
    }


def case_setup(map_name: str = "B2"):
    case = B.b_cases()[map_name]
    bs = bands14()
    spectra = M.material_library(case.n_materials)
    return case, bs, spectra, B.expected_image(case, bs, spectra), material_band_matrix(bs, spectra)


# ---------------------------------------------------------------------------
# Sky scenes: a Lambertian plate seen by a 1 cm x 1 cm nadir orthographic camera under a basis emitter
# ---------------------------------------------------------------------------


def plate_film_dict(bs: s1lib.BandSet, px: int = 16) -> dict:
    film = {"type": "specfilm", "width": px, "height": px, "rfilter": {"type": "box"}, "component_format": "float32"}
    film.update(bs.specfilm_entries())
    return film


def plate_scene_dict(
    bs: s1lib.BandSet,
    bsdf: dict | None = None,
    to_world=None,
    target=(0.0, 0.0, 0.0),
    half_m: float = 0.005,
    px: int = 16,
    sampler: str = "independent",
) -> dict:
    """Plate (20 m x 20 m, default horizontal) and the camera; emitters are added by the caller."""
    import mitsuba as mi

    tf = mi.ScalarTransform4f
    tx, ty, tz = target
    return {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX},
        "sensor": {
            "type": "orthographic",
            "to_world": tf().look_at(origin=[tx, ty, tz + 5], target=[tx, ty, tz], up=[0, 1, 0]) @ tf().scale([half_m, half_m, 1.0]),
            "sampler": {"type": sampler, "sample_count": 1},
            "film": plate_film_dict(bs, px),
        },
        "plate": {
            "type": "rectangle",
            "to_world": to_world if to_world is not None else tf().scale([10.0, 10.0, 1.0]),
            "bsdf": bsdf or {"type": "diffuse", "reflectance": s1lib.plate_reflectance_spectrum().to_mitsuba()},
        },
    }


def texdome_scene(bs: s1lib.BandSet, basis: str, geometry: str, radius_m: float, target=(0.0, 0.0, 0.0), to_world=None):
    """Textured dome (a5_sky_basis.texdome_shape) of the given radius; a black well centred on ``target`` for geometry 'well'."""
    import mitsuba as mi

    import a5_sky_basis as A5

    d = plate_scene_dict(bs, target=target, to_world=to_world)
    if geometry == "well":
        tx, ty, _ = target
        d["well"] = {
            "type": "cylinder",
            "p0": [tx, ty, 0],
            "p1": [tx, ty, 1.0],
            "radius": 1.0,
            "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}},
        }
    old = A5.DOME_RADIUS_M
    A5.DOME_RADIUS_M = radius_m
    try:
        d["sky"] = A5.texdome_shape(basis)
    finally:
        A5.DOME_RADIUS_M = old
    return mi.load_dict(d)


def band_means(scene, seeds: list[int], spp: int, n_bands: int = N_BANDS) -> np.ndarray:
    """Image-mean band values per seed: (seeds, bands)."""
    return np.array([s1lib.render_band_images(scene, spp, s).reshape(-1, n_bands).mean(axis=0) for s in seeds])


def rho_integrals(bs: s1lib.BandSet) -> np.ndarray:
    """int R_j rho dlambda (nm) of the plate reflectance, per band."""
    rho = s1lib.plate_reflectance_spectrum()
    return np.array([s1lib.integrate_product(srf, [rho]) for srf in bs.srfs])
