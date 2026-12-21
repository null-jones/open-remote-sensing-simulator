"""Q6: abundance, instance and shadow labels from the same paths, against geometric oracles."""

from __future__ import annotations

import math

import numpy as np

import common as C
import scenes as S
import tracer as T

# not multiples of the 0.25 m pixel, so that edges cross pixels
BOX_HALF_M, BOX_HEIGHT_M, VIEW_HALF_M, SUN_ZENITH_DEG = 2.1, 3.2, 8.0, 45.0


def box_on_plane(res: int = 64, spp: int = 256, seed: int = 3):
    shapes = {
        "ground": {"type": "rectangle", "to_world": S._transform().scale([50, 50, 1])},
        "box": {
            "type": "cube",
            "to_world": S._transform()
            .translate([0, 0, BOX_HEIGHT_M / 2])
            .scale([BOX_HALF_M, BOX_HALF_M, BOX_HEIGHT_M / 2]),
        },
    }
    scene = S.build(shapes, [0, 1], S.lambert(2), 2)
    camera = T.Camera(res, res, VIEW_HALF_M, 100.0)
    sun = T.sun_direction(SUN_ZENITH_DEG, 0.0)  # towards +x, so the shadow falls towards -x
    return T.trace(scene, camera, sun, (), spp, 2, C.generator(seed)), scene


def overlap(res, lo_x, hi_x, lo_y, hi_y):
    """Exact fraction of each pixel covered by a rectangle; row 0 is +y."""
    edges = np.linspace(-VIEW_HALF_M, VIEW_HALF_M, res + 1)
    size = edges[1] - edges[0]

    def cover(lo, hi):
        return np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None) / size

    return cover(lo_y, hi_y)[::-1, None] * cover(lo_x, hi_x)[None, :]


def run(res: int = 64, spp: int = 256) -> dict:
    trace, scene = box_on_plane(res, spp)
    length = BOX_HEIGHT_M * math.tan(math.radians(SUN_ZENITH_DEG))
    a = BOX_HALF_M
    box = overlap(res, -a, a, -a, a)
    shadow = overlap(res, -a - length, -a, -a, a)
    truth = trace.truth
    errors = {
        "box_abundance": truth.abundance[..., 1] - box,
        "shadow_fraction": truth.shadow_fraction - shadow,
    }
    sigma = 0.5 / math.sqrt(spp)  # largest binomial standard deviation of a fraction
    out = {
        name: {
            "max_abs": float(np.abs(e).max()),
            "max_z": float(np.abs(e).max() / sigma),
            "mean": float(e.mean()),
        }
        for name, e in errors.items()
    }
    pure = (box == 0) | (box == 1)
    names = scene.geometry.names
    expected = np.where(box > 0.5, names.index("box"), names.index("ground"))
    out["instance_wrong_pure_pixels"] = int(np.sum((truth.instance != expected) & pure))
    out["abundance_sum_error_max"] = float(np.abs(truth.abundance.sum(-1) - 1).max())

    import crn  # S1c: mixed pixels with up to 25 texels of 6 materials

    case = crn.B.b_cases()["B2"]
    shapes, material = {}, []
    for k in range(case.n_materials):
        mesh = crn.M.texel_quads_mesh(
            f"mat_{k:03d}",
            case.index_map,
            k,
            1.0,
            crn.uniform_bsdf(0.4 + 0.01 * k),
            case.brightness,
        )
        if mesh is not None:
            shapes[f"mat_{k:03d}"] = mesh
            material.append(k)
    n = case.n_materials
    mixed = S.build(shapes, material, S.lambert(n), n)
    t = T.trace(
        mixed, T.Camera(crn.IMAGE_PX, crn.IMAGE_PX, 1.0, 5.0), S.SUN, (), 1024, 2, C.generator(4)
    )
    fractions = crn.B.material_fractions(case)
    e = t.truth.abundance - fractions
    out["mixed_pixel_abundance"] = {
        "max_abs": float(np.abs(e).max()),
        "max_z": float(
            np.max(np.abs(e) / np.sqrt(np.maximum(fractions * (1 - fractions), 1 / 1024) / 1024))
        ),
        "mean": float(e.mean()),
    }
    return out


if __name__ == "__main__":
    C.setup()
    C.save("q6_truth", run())
