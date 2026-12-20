"""Q2: by what mechanism does stock Mitsuba sample wavelengths beyond 830 nm?

Four probes, each with a closed-form answer:

M1  specfilm + box SRFs tiling 400-2500 nm, constant environment radiance L = 1
    (a ``uniform`` spectrum, which evaluates to its value at every wavelength).
    Expected film value for a box of height 1 and width w: integral R L = w nm.
    Each wavelength sample lands in one band, so individual bands are noisy
    (Bernoulli-like); the mean over bands is close to exact.

M2  A custom integrator written in Python that returns L(lambda) = lambda, i.e. the
    sampled wavelength itself. Expected film_j = integral R_j lambda d lambda, so
    film_j / integral R_j is the SRF centroid. This shows (a) Python-registered
    integrators work, (b) the wavelengths the integrator actually receives are the
    SWIR wavelengths requested by the SRFs, and it records the min/max wavelength seen.
    (The per-seed values are not independent in this set-up, so no z-scores are given.)

M4  Radiometric normalisation: two box SRFs over the same 2000-2100 nm range with peak
    heights 1.0 and 0.25 under L = 1. If the film stores integral R L (not normalised by
    integral R), the values are 100 and 25; if normalised, both are 1.

M3  The same SWIR-only scene with the default film (hdrfilm), with and without a
    sensor-level ``srf``: shows that the RGB/XYZ development discards everything
    outside 360-830 nm, so hdrfilm cannot be used (pitfall, see s03).

Output: outputs/02_mechanism_<variant>.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s02_mechanism.py [variant]
"""

from __future__ import annotations

import itertools
import sys

import mitsuba as mi
import numpy as np

import s1lib

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "scalar_spectral"
mi.set_variant(VARIANT)


def box_srf(lo_nm: float, hi_nm: float) -> s1lib.TabulatedSpectrum:
    return s1lib.TabulatedSpectrum(np.array([lo_nm, hi_nm]), np.array([1.0, 1.0]))


def env_scene(film: dict, radiance: dict) -> dict:
    return {
        "type": "scene",
        "integrator": {"type": "path", "block_size": s1lib.BLOCK_SIZE_PX},
        "sensor": {"type": "perspective", "sampler": {"type": "independent"}, "film": film},
        "emitter": {"type": "constant", "radiance": radiance},
    }


class WavelengthIntegrator(mi.SamplingIntegrator):
    """Returns the sampled wavelengths themselves as the 'radiance' (scalar variants only)."""

    def __init__(self, props: mi.Properties) -> None:
        super().__init__(props)
        self.min_seen_nm = np.inf
        self.max_seen_nm = -np.inf
        self.count = 0

    def sample(self, scene, sampler, ray, medium=None, active=True):
        wl = np.array(ray.wavelengths, dtype=np.float64)
        self.min_seen_nm = min(self.min_seen_nm, float(wl.min()))
        self.max_seen_nm = max(self.max_seen_nm, float(wl.max()))
        self.count += wl.size
        return mi.Spectrum(ray.wavelengths), True, []


def main() -> None:
    edges_nm = np.arange(400.0, 2501.0, 100.0)
    boxes = [box_srf(lo, hi) for lo, hi in itertools.pairwise(edges_nm)]
    names = tuple(f"band_{i:03d}" for i in range(len(boxes)))
    bands = s1lib.BandSet(names, 0.5 * (edges_nm[:-1] + edges_nm[1:]), np.full(len(boxes), 100.0), tuple(boxes))
    film = {"type": "specfilm", "width": 4, "height": 4, "component_format": "float32", "rfilter": {"type": "box"}}
    film.update(bands.specfilm_entries())

    # M1
    scene = mi.load_dict(env_scene(film, {"type": "uniform", "value": 1.0}))
    img = s1lib.render_band_images(scene, spp=64, seed=0)
    m1 = {
        "description": "specfilm, 21 box SRFs of 100 nm tiling 400-2500, uniform L=1",
        "expected_per_band": 100.0,
        "rendered_band_mean": img.mean(axis=(0, 1)).tolist(),
        "rendered_band_pixel_std": img.std(axis=(0, 1)).tolist(),
        "band_centres_nm": bands.centres_nm.tolist(),
    }
    print("M1 band means:", np.round(img.mean(axis=(0, 1)), 6))

    # M2 (Python integrators are only practical in scalar variants here)
    m2: dict = {"skipped": True}
    if VARIANT.startswith("scalar"):
        mi.register_integrator("wavelength_probe", lambda props: WavelengthIntegrator(props))
        gbands = s1lib.even_bandset(8, 450.0, 2450.0, fwhm_nm=40.0)
        gfilm = {"type": "specfilm", "width": 8, "height": 8, "component_format": "float32", "rfilter": {"type": "box"}}
        gfilm.update(gbands.specfilm_entries())
        scene_dict = env_scene(gfilm, {"type": "uniform", "value": 1.0})
        scene_dict["integrator"] = {"type": "wavelength_probe", "block_size": s1lib.BLOCK_SIZE_PX}
        scene = mi.load_dict(scene_dict)
        n_seeds = 8
        m2_seeds = s1lib.derive_seeds(201, n_seeds)
        per_seed = np.array([s1lib.render_band_images(scene, spp=1024, seed=seed).mean(axis=(0, 1)) for seed in m2_seeds])
        integrator = scene.integrator()
        film_mean = per_seed.mean(axis=0)
        centroid_expected = np.array(
            [
                s1lib.integrate_product(s, [s1lib.TabulatedSpectrum(np.array([0.0, 3000.0]), np.array([0.0, 3000.0]))])
                / s1lib.srf_integral_nm(s)
                for s in gbands.srfs
            ]
        )
        centroid_rendered = film_mean / np.array([s1lib.srf_integral_nm(s) for s in gbands.srfs])
        m2 = {
            "description": "Python-registered integrator returning L(lambda)=lambda; film_j / int R_j = SRF centroid",
            "band_centres_nm": gbands.centres_nm.tolist(),
            "centroid_expected_nm": centroid_expected.tolist(),
            "centroid_rendered_nm": centroid_rendered.tolist(),
            "relative_error": (centroid_rendered / centroid_expected - 1).tolist(),
            "n_seeds": n_seeds,
            "seeds": m2_seeds,
            "spp_per_seed": 1024,
            "min_wavelength_seen_nm": integrator.min_seen_nm,
            "max_wavelength_seen_nm": integrator.max_seen_nm,
            "wavelengths_seen": integrator.count,
        }
        print("M2 centroids rendered:", np.round(centroid_rendered, 3))
        print("M2 seen range:", integrator.min_seen_nm, integrator.max_seen_nm)

    # M4: is the film value normalised by the SRF integral?
    film4 = {
        "type": "specfilm",
        "width": 4,
        "height": 4,
        "component_format": "float32",
        "rfilter": {"type": "box"},
        "band_a_peak_1": s1lib.TabulatedSpectrum(np.array([2000.0, 2100.0]), np.array([1.0, 1.0])).to_mitsuba(),
        "band_b_peak_0p25": s1lib.TabulatedSpectrum(np.array([2000.0, 2100.0]), np.array([0.25, 0.25])).to_mitsuba(),
    }
    img = s1lib.render_band_images(mi.load_dict(env_scene(film4, {"type": "uniform", "value": 1.0})), spp=16, seed=0)
    m4 = {"expected_if_integral_R_L": [100.0, 25.0], "expected_if_normalised": [1.0, 1.0], "rendered": img.mean(axis=(0, 1)).tolist()}
    print("M4:", m4)

    # M3: hdrfilm in a spectral variant with radiance only in 2000-2400 nm
    swir_only = s1lib.TabulatedSpectrum(np.array([2000.0, 2400.0]), np.array([1.0, 1.0])).to_mitsuba()
    m3 = {}
    hdr = {"type": "hdrfilm", "width": 4, "height": 4, "pixel_format": "rgb", "rfilter": {"type": "box"}}
    img = s1lib.render_band_images(mi.load_dict(env_scene(hdr, swir_only)), spp=64, seed=0)
    m3["hdrfilm_rgb_mean"] = img.mean(axis=(0, 1)).tolist()
    scene_dict = env_scene(hdr, swir_only)
    scene_dict["sensor"]["srf"] = swir_only
    img = s1lib.render_band_images(mi.load_dict(scene_dict), spp=64, seed=0)
    m3["hdrfilm_with_sensor_srf_2000_2400_rgb_mean"] = img.mean(axis=(0, 1)).tolist()
    m3["note"] = "SWIR-only radiance (2000-2400 nm, L=1). Any nonzero value would mean hdrfilm sees SWIR."
    print("M3:", m3)

    payload = {
        "environment": s1lib.environment_info(),
        "M1_specfilm_box_tiling": m1,
        "M2_python_integrator_wavelengths": m2,
        "M3_hdrfilm": m3,
        "M4_srf_normalisation": m4,
    }
    path = s1lib.write_json(f"02_mechanism_{VARIANT}.json", payload)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
