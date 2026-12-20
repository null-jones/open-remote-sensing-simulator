"""Side finding of Q4b: in Mitsuba 3.9.1 an analytic 'sphere' that is both an area emitter and a
reflector is biased under MIS, for reference points on its own surface.

Not a spectral problem (scalar_rgb shows the same bias). The size of the bias depends on the
sphere's radius and centre (review measured -0.007 % at r = 10, +0.30 % at r = 0.37,
+0.64 % at r = 1 at the origin, +1.22 % at r = 1 centred at (3, -2, 5)); a receiver strictly
inside an emitting sphere is unaffected. Per the review it is fixed upstream after 3.9.1
(mitsuba3 pull request #1965). This script only reproduces the r = 1, origin case.

Scene: closed enclosure (analytic sphere, radius 1, or the 2 m 'cube' mesh) with flipped
normals, grey diffuse walls rho = 0.5 that emit L_e = 1; camera at the centre.
Expected: L_e (1 + rho + ... + rho^(n-1)) for max_depth = n, L_e / (1 - rho) unbounded,
and 1.5 for the 'direct' integrator (emission + one bounce).

Mechanism (src/shapes/sphere.cpp, v3.9.1; the disagreement was confirmed by the review through
the Python API): for a reference point on the sphere's own surface, sample_direction() and
pdf_direction() return different pdfs, so the MIS weights no longer sum to one. Consistent
with that: emitter-only and BSDF-only sampling are unbiased here; MIS is not.

Output: outputs/04b_sphere_emitter_bias.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s04b_sphere_emitter_bias.py
"""

from __future__ import annotations

import mitsuba as mi
import numpy as np

import s1lib

N_SEEDS = 32
SEEDS = s1lib.derive_seeds(403, N_SEEDS)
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
            "integrator": {**integrator, "block_size": s1lib.BLOCK_SIZE_PX},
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
    values = np.array([s1lib.render_band_images(scene, SPP, seed).mean() / norm for seed in SEEDS])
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
        "04b_sphere_emitter_bias.json",
        {"environment": s1lib.environment_info(), "n_seeds": N_SEEDS, "seeds": SEEDS, "spp": SPP, "rho": RHO, "rows": rows},
    )


if __name__ == "__main__":
    main()
