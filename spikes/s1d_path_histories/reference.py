"""Reference renders: Mitsuba's own ``path`` integrator, one monochrome render per wavelength.

The same shapes as the history tracer, with ``uniform`` diffuse reflectances updated in place
(spike S1c's mechanism). The sun is a ``directional`` emitter; a sky basis is S1b's textured dome.
"""

from __future__ import annotations

import numpy as np

import common  # noqa: F401  (puts spike S1c on the path, for S1b's dome mesh)
from geometry import diffuse

DOME_RADIUS_M = 1.0e6  # S1c: parallax below 1e-3 for scenes of tens of metres, safe on Metal


def dome(basis):
    """A mesh ``area`` emitter whose radiance is ``basis`` sampled into a 1-channel bitmap."""
    import a5_sky_basis as a5
    import mitsuba as mi

    a5.DOME_RADIUS_M = DOME_RADIUS_M
    vertices, uv, faces = a5.dome_mesh_arrays()
    mu = (np.arange(256) + 0.5) / 256
    phi = (np.arange(512) + 0.5) / 512 * 2 * np.pi
    s = np.sqrt(1 - mu**2)[:, None]
    d = np.stack(
        [s * np.cos(phi), s * np.sin(phi), np.broadcast_to(mu[:, None], (256, 512))], axis=2
    )
    texture = basis(d.reshape(-1, 3)).reshape(256, 512).astype(np.float32)
    props = mi.Properties()
    props["emitter"] = mi.load_dict(
        {
            "type": "area",
            "radiance": {
                "type": "bitmap",
                "bitmap": mi.Bitmap(texture),
                "raw": True,
                "wrap_mode": "clamp",
            },
        }
    )
    props["bsdf"] = mi.load_dict(diffuse(0.0))
    mesh = mi.Mesh("dome", len(vertices), len(faces), props, has_vertex_texcoords=True)
    params = mi.traverse(mesh)
    params["vertex_positions"] = mi.Float(np.ascontiguousarray(vertices.ravel(), np.float32))
    params["vertex_texcoords"] = mi.Float(np.ascontiguousarray(uv.ravel(), np.float32))
    params["faces"] = mi.UInt32(np.ascontiguousarray(faces.ravel(), np.uint32))
    params.update()
    return mesh


class Reference:
    """Mitsuba ``path`` render of one transfer channel: the sun (``sun``) or a sky basis."""

    def __init__(
        self, shapes, material_of, camera, max_depth, sun=None, basis=None, constant=False
    ):
        import mitsuba as mi

        half_y = camera.half_width_m * camera.rows / camera.cols
        to_world = mi.ScalarTransform4f().look_at(
            origin=[0, 0, camera.height_m], target=[0, 0, 0], up=[0, 1, 0]
        ) @ mi.ScalarTransform4f().scale([camera.half_width_m, half_y, 1])
        d = {
            "type": "scene",
            "integrator": {
                "type": "path",
                "max_depth": max_depth + 1,
                "rr_depth": max_depth + 2,
                "block_size": 16,
            },
            "sensor": {
                "type": "orthographic",
                "to_world": to_world,
                "sampler": {"type": "independent", "sample_count": 1},
                "film": {
                    "type": "hdrfilm",
                    "width": camera.cols,
                    "height": camera.rows,
                    "rfilter": {"type": "box"},
                    "pixel_format": "luminance",
                    "component_format": "float32",
                },
            },
        }
        for i, (name, shape) in enumerate(shapes.items()):
            d[name] = shape | {"bsdf": diffuse((i + 1) / (len(shapes) + 1))}
        if sun is not None:
            d["sun"] = {
                "type": "directional",
                "direction": (-np.asarray(sun)).tolist(),
                "irradiance": 1.0,
            }
        if basis is not None:
            d["dome"] = dome(basis)
        if constant:
            d["sky"] = {"type": "constant", "radiance": 1.0}
        self.scene = mi.load_dict(d)
        self.params = mi.traverse(self.scene)
        self.keys = [f"{name}.bsdf.reflectance.value" for name in shapes]
        missing = [k for k in self.keys if k not in self.params]
        if missing:
            raise KeyError(f"Mitsuba merged or renamed shapes: {missing[:3]}")
        self.material_of = list(material_of)
        self.shape = (camera.rows, camera.cols)

    def render(self, reflectance: np.ndarray, spp: int, seed: int) -> np.ndarray:
        """(rows, cols) float64 for one wavelength; reflectance: (n_materials,)."""
        import mitsuba as mi

        for key, material in zip(self.keys, self.material_of, strict=True):
            self.params[key] = mi.Float(float(reflectance[material]))
        self.params.update()
        image = mi.render(self.scene, spp=spp, seed=seed)
        return np.array(image, dtype=np.float64).reshape(self.shape)
