"""Textured surfaces (owner's addition): a two-material mix and a grey reflectance map.

The reference is Mitsuba's ``path`` with a ``blendbsdf`` (weight bitmap) and a ``diffuse`` with a
reflectance bitmap, nearest texel, one render per wavelength.
"""

from __future__ import annotations

import numpy as np

import common as C
import scenes as S
import tracer as T
from geometry import diffuse

DEPTH, RES = 4, 64
# soil/paint, dirt, box paint; three wavelengths
SPECTRA = np.array([[0.60, 0.10, 0.45], [0.08, 0.50, 0.30], [0.30, 0.70, 0.05]])


def textures(seed: int = 9):
    """A 256 x 256 mix fraction and grey factor, texels of 0.47 m on the 120 m ground."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    mix = rng.random((256, 256)).astype(np.float32)
    scale = (1.0 + 0.4 * (2 * rng.random((256, 256)) - 1)).astype(np.float32)  # 0.6 to 1.4
    return mix, scale


def scene_and_camera(kind: str):
    """The box city; the ground (material 0) is textured, material 1 is the dirt."""
    shapes, material, _, _ = S.boxes(3)
    material = [0] + [2] * (len(material) - 1)  # ground, then boxes
    mix, scale = textures()
    ground = (
        T.Surface(T.LAMBERT, 0, 1, mix=mix)
        if kind == "mix"
        else T.Surface(T.LAMBERT, 0, scale=scale)
    )
    surfaces = [ground, T.Surface(T.LAMBERT, 1), T.Surface(T.LAMBERT, 2)]
    return shapes, material, surfaces, T.Camera(RES, RES, 20.0, 100.0)


def reference(kind: str, n_seeds: int, spp: int) -> np.ndarray:
    """(n_seeds, 2 channels, rows, cols, wavelengths)."""
    import mitsuba as mi

    from reference import dome

    shapes, material, _, _ = scene_and_camera(kind)
    mix, scale = textures()

    def bitmap(values):
        return {
            "type": "bitmap",
            "bitmap": mi.Bitmap(values),
            "raw": True,
            "filter_type": "nearest",
        }

    to_world = mi.ScalarTransform4f().look_at(origin=[0, 0, 100], target=[0, 0, 0], up=[0, 1, 0])
    to_world = to_world @ mi.ScalarTransform4f().scale([20, 20, 1])
    out = np.zeros((n_seeds, 2, RES, RES, SPECTRA.shape[1]))
    for channel, source in enumerate(("sun", "iso")):
        for w in range(SPECTRA.shape[1]):
            rho = SPECTRA[:, w]
            d = {
                "type": "scene",
                "integrator": {"type": "path", "max_depth": DEPTH + 1, "rr_depth": DEPTH + 2},
                "sensor": {
                    "type": "orthographic",
                    "to_world": to_world,
                    "film": {
                        "type": "hdrfilm", "width": RES, "height": RES, "rfilter": {"type": "box"},
                        "pixel_format": "luminance", "component_format": "float32",
                    },
                },
            }  # fmt: skip
            for i, (name, shape) in enumerate(shapes.items()):
                if i == 0 and kind == "mix":
                    bsdf = {
                        "type": "blendbsdf",
                        "weight": bitmap(mix),
                        "a": diffuse(rho[0]),
                        "b": diffuse(rho[1]),
                    }
                elif i == 0:
                    bsdf = {
                        "type": "diffuse",
                        "reflectance": bitmap((scale * rho[0]).astype(np.float32)),
                    }
                else:
                    bsdf = diffuse(rho[material[i]])
                d[name] = shape | {"bsdf": bsdf}
            if source == "sun":
                d["sun"] = {
                    "type": "directional",
                    "direction": (-S.SUN).tolist(),
                    "irradiance": 1.0,
                }
            else:
                d["dome"] = dome(S.iso)
            scene = mi.load_dict(d)
            for k, seed in enumerate(C.seeds(1100 + 10 * channel + w, n_seeds)):
                out[k, channel, :, :, w] = np.array(mi.render(scene, spp=spp, seed=seed)).reshape(
                    RES, RES
                )
    return out


def history(kind: str, split: str, n_seeds: int, spp: int):
    shapes, material, surfaces, camera = scene_and_camera(kind)
    scene = S.build(shapes, material, surfaces, 3)
    out, stats = [], None
    for seed in C.seeds(1200, n_seeds):
        t = T.trace(scene, camera, S.SUN, (S.iso,), spp, DEPTH, C.generator(seed), split_mix=split)
        out.append(t.histories.expand(SPECTRA).reshape(2, RES, RES, -1))
        h = t.histories
        stats = {"records": h.n_records, "distinct_histories": h.n_histories, "pairs": h.n_pairs}
    return np.array(out, np.float64), stats


def run(n_seeds: int = 16, spp: int = 128) -> dict:
    result = {"n_seeds": n_seeds, "spp": spp, "depth": DEPTH}
    for kind, splits in (("mix", ("none", "sun", "all")), ("grey_map", ("none",))):
        ref = reference(kind, n_seeds, spp)
        for split in splits:
            images, stats = history(kind, split, n_seeds, spp)
            entry = dict(stats)
            for c, name in enumerate(("sun", "iso")):
                entry[name] = C.compare(images[:, c], ref[:, c])
            result[f"{kind}_split_{split}" if kind == "mix" else kind] = entry
    return result


if __name__ == "__main__":
    C.setup()
    C.save("q9_textures", run())
