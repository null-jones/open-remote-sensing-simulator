"""Side finding of Q4b: Mitsuba 3.9.1's analytic 'sphere' used as an inward-facing area emitter is biased.

Not a spectral problem (scalar_rgb shows the same bias); recorded because WP-1.5 must not
use an analytic sphere as an enclosing emitter (e.g. a sky dome) without checking this.

Scene: closed enclosure (analytic sphere, radius 1, or the 2 m 'cube' mesh) with flipped
normals, grey diffuse walls rho = 0.5 that emit L_e = 1; camera at the centre.
Expected: L_e (1 + rho + ... + rho^(n-1)) for max_depth = n, L_e / (1 - rho) unbounded,
and 1.5 for the 'direct' integrator (emission + one bounce).

Hypothesis from reading src/shapes/sphere.cpp (v3.9.1): sample_direction() classifies a
reference point on the sphere as inside (threshold radius * (1 + RayEpsilon) when
flip_normals) and uses the area pdf, while pdf_direction() uses
sin_alpha < OneMinusEpsilon and can classify the same point as outside (cone pdf). The
MIS weights then use a pdf that differs from the sampling pdf and no longer sum to one.
Consistent with that: emitter-only and BSDF-only sampling are unbiased; MIS is not.

Output: outputs/04b_sphere_emitter_bias.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s04b_sphere_emitter_bias.py
"""

from __future__ import annotations

import mitsuba as mi
import numpy as np

import s1lib

N_SEEDS = 32
SPP = 256
RHO = 0.5


def render(variant: str, enclosure: str, integrator: dict) -> tuple[float, float]:
    mi.set_variant(variant)
    film = {"type": "hdrfilm", "width": 16, "height": 16, "pixel_format": "luminance", "rfilter": {"type": "box"}}
    norm = 1.0
    if "spectral" in variant:
        film = {
            "type": "specfilm",
            "width": 16,
            "height": 16,
            "component_format": "float32",
            "rfilter": {"type": "box"},
            "band": s1lib.TabulatedSpectrum(np.array([900.0, 1100.0]), np.ones(2)).to_mitsuba(),
        }
        norm = 200.0  # integral of the 900-1100 nm box SRF
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": integrator,
            "sensor": {
                "type": "perspective",
                "fov": 60.0,
                "to_world": mi.ScalarTransform4f().look_at([0, 0, 0], [0, 0, 1], [0, 1, 0]),
                "film": film,
            },
            "walls": {
                "type": enclosure,
                "flip_normals": True,
                "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": RHO}},
                "emitter": {"type": "area", "radiance": {"type": "uniform", "value": 1.0}},
            },
        }
    )
    values = np.array([s1lib.render_band_images(scene, SPP, seed).mean() / norm for seed in range(N_SEEDS)])
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(N_SEEDS))


def main() -> None:
    cases = [
        ("path max_depth=2", {"type": "path", "max_depth": 2}, 1.0 + RHO),
        ("path max_depth=3", {"type": "path", "max_depth": 3}, 1.0 + RHO + RHO**2),
        ("path unbounded", {"type": "path", "max_depth": -1}, 1.0 / (1.0 - RHO)),
        ("direct, MIS", {"type": "direct"}, 1.0 + RHO),
        ("direct, emitter sampling only", {"type": "direct", "emitter_samples": 1, "bsdf_samples": 0}, 1.0 + RHO),
        ("direct, BSDF sampling only", {"type": "direct", "emitter_samples": 0, "bsdf_samples": 1}, 1.0 + RHO),
    ]
    rows = []
    for variant in ["scalar_rgb", "scalar_spectral"]:
        for enclosure in ["sphere", "cube"]:
            for name, integrator, expected in cases:
                mean, se = render(variant, enclosure, integrator)
                z = (mean - expected) / se if se > 0 else (0.0 if mean == expected else float("inf"))
                rows.append(
                    {
                        "variant": variant,
                        "enclosure": enclosure,
                        "case": name,
                        "expected": expected,
                        "rendered": mean,
                        "standard_error": se,
                        "relative_error": mean / expected - 1.0,
                        "z": z,
                    }
                )
                print(
                    f"{variant:16s} {enclosure:6s} {name:30s} expected {expected:.4f} rendered {mean:.5f} rel {mean / expected - 1:+.3%} z {z:+.1f}"
                )
    s1lib.write_json(
        "04b_sphere_emitter_bias.json", {"environment": s1lib.environment_info(), "n_seeds": N_SEEDS, "spp": SPP, "rho": RHO, "rows": rows}
    )


if __name__ == "__main__":
    main()
