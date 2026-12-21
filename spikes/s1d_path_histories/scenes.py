"""Test scenes and sky basis functions for spike S1d."""

from __future__ import annotations

import math

import numpy as np

import tracer as T
from geometry import Geometry

SUN = np.array([math.sin(math.radians(50)), 0.2, math.cos(math.radians(50))])
SUN /= np.linalg.norm(SUN)


# --- sky bases: radiance (W m-2 sr-1 nm-1) as a function of unit direction; 0 below the horizon ---


def iso(d):
    return np.where(d[:, 2] > 0, 1.0, 0.0)


def zenith(d):
    return np.where(d[:, 2] > 0, 1.0 + 1.5 * d[:, 2], 0.0)


def sunward(d):
    """1 + sin(theta) cos(phi - phi_sun): brighter on the sun's side."""
    a = math.atan2(SUN[1], SUN[0])
    return np.where(d[:, 2] > 0, 1.0 + d[:, 0] * math.cos(a) + d[:, 1] * math.sin(a), 0.0)


def circumsolar(d):
    """exp(-gamma / 20 deg) + 0.5 exp(-mu / 0.2): an aureole around the sun and a horizon band."""
    gamma = np.arccos(np.clip(d @ SUN, -1, 1))
    mu = np.maximum(d[:, 2], 0)
    return np.where(d[:, 2] > 0, np.exp(-gamma / math.radians(20)) + 0.5 * np.exp(-mu / 0.2), 0.0)


def sphere(d):
    """Radiance 1 from every direction (Mitsuba's ``constant`` emitter); not a sky basis."""
    return np.ones(len(d))


BASES = (iso, zenith, sunward, circumsolar)


def spectra(n: int, wavelengths: int = 421) -> np.ndarray:
    """(n, wavelengths) distinct smooth synthetic reflectances in [0.05, 0.90]."""
    x = np.linspace(0, 1, wavelengths)
    k = np.arange(n)[:, None]
    wave = np.sin((2 + 3 * (k % 7)) * x * 3 + k * 1.3)
    return 0.05 + 0.85 * (0.5 + 0.5 * wave) ** 2


# --- scenes ---


def _transform():
    import mitsuba as mi

    return mi.ScalarTransform4f()


def build(shapes: dict, material_of: list, surfaces: list, n_symbols: int) -> T.Scene:
    return T.Scene(Geometry(shapes), surfaces, np.array(material_of), n_symbols)


def lambert(n: int) -> list:
    return [T.Surface(T.LAMBERT, k) for k in range(n)]


def boxes(n_materials: int = 6, n_boxes: int = 40, ground_patches: int = 1, seed: int = 11):
    """Boxes on a ground plane (the reviewer's prototype scene when the defaults are used;
    n_boxes=70, seed=20261221 is the orchestrator's repeat of it).

    ground_patches > 1 cuts the central 40 m of ground into that many strips squared, cycling
    through all materials, so that large material counts are actually visible.
    Returns (shapes, material_of_shape, surfaces, camera).
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    shapes: dict = {}
    material: list = []
    if ground_patches == 1:
        shapes["ground"] = {"type": "rectangle", "to_world": _transform().scale([60, 60, 1])}
        material.append(0)
    else:
        step = 40.0 / ground_patches
        for i in range(ground_patches):
            for j in range(ground_patches):
                x, y = -20 + (i + 0.5) * step, -20 + (j + 0.5) * step
                shapes[f"g{i:02d}_{j:02d}"] = {
                    "type": "rectangle",
                    "to_world": _transform().translate([x, y, 0]).scale([step / 2, step / 2, 1]),
                }
                material.append((i * ground_patches + j) % n_materials)
    for k in range(n_boxes):
        x, y = rng.uniform(-18, 18, 2)
        h, a = rng.uniform(1, 8), rng.uniform(1, 3)
        to_world = _transform().translate([x, y, h / 2]).rotate([0, 0, 1], rng.uniform(0, 90))
        shapes[f"b{k:03d}"] = {"type": "cube", "to_world": to_world.scale([a, a, h / 2])}
        material.append(1 + k % (n_materials - 1))
    camera = T.Camera(64, 64, 20.0, 100.0)
    return shapes, material, lambert(n_materials), camera


def leaf_mesh(n_leaves: int, extent_m: float, height_m: float, leaf_m: float, seed: int = 5):
    """A merged mesh of square leaves with spherically distributed normals, uniformly placed."""
    import mitsuba as mi

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    centre = rng.uniform(
        [-extent_m / 2, -extent_m / 2, leaf_m],
        [extent_m / 2, extent_m / 2, height_m],
        (n_leaves, 3),
    )
    normal = rng.normal(size=(n_leaves, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    t, bt = T._frame(normal.astype(np.float32))
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * leaf_m / 2
    vertices = centre[:, None, :] + corners[None, :, 0:1] * t[:, None, :]
    vertices = vertices + corners[None, :, 1:2] * bt[:, None, :]
    faces = np.arange(n_leaves)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])[None]
    props = mi.Properties()
    props["bsdf"] = mi.load_dict(
        {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.123}}
    )
    mesh = mi.Mesh("leaves", 4 * n_leaves, 2 * n_leaves, props)
    params = mi.traverse(mesh)
    params["vertex_positions"] = mi.Float(np.ascontiguousarray(vertices.ravel(), np.float32))
    params["faces"] = mi.UInt32(np.ascontiguousarray(faces.ravel(), np.uint32))
    params.update()
    return mesh


def canopy(lai: float = 5.0, leaf_m: float = 0.1, extent_m: float = 30.0, height_m: float = 2.0):
    """Leaves over soil, viewed over the central 10 m. Symbols: 0 soil, 1 leaf R, 2 leaf T."""
    n_leaves = int(lai * extent_m**2 / leaf_m**2)
    shapes = {
        "soil": {"type": "rectangle", "to_world": _transform().scale([extent_m, extent_m, 1])},
        "leaves": leaf_mesh(n_leaves, extent_m, height_m, leaf_m),
    }
    surfaces = [T.Surface(T.LAMBERT, 0), T.Surface(T.LEAF, 1, 2)]
    return shapes, [0, 1], surfaces, T.Camera(64, 64, 5.0, 100.0)


def leaf_sheet():
    """One horizontal leaf sheet 1 m above a Lambertian floor, both far larger than the view."""
    shapes = {
        "floor": {"type": "rectangle", "to_world": _transform().scale([500, 500, 1])},
        "sheet": {
            "type": "rectangle",
            "to_world": _transform().translate([0, 0, 1]).scale([500, 500, 1]),
        },
    }
    surfaces = [T.Surface(T.LAMBERT, 0), T.Surface(T.LEAF, 1, 2)]
    return shapes, [0, 1], surfaces, T.Camera(8, 8, 1.0, 10.0)


def groove(surfaces_lr: list, half_length_m: float = 25.0):
    """S1c's V-groove: two 2 m faces, opening 60 degrees, seen from above (16 columns)."""
    beta = math.radians(60.0)

    def face(sign):
        centre = [-sign * math.cos(beta), 0.0, math.sin(beta)]
        return (
            _transform().translate(centre)
            @ _transform().rotate([0, 1, 0], sign * 60.0)
            @ _transform().scale([1.0, half_length_m, 1.0])
        )

    shapes = {
        "face_l": {"type": "rectangle", "to_world": face(+1.0)},
        "face_r": {"type": "rectangle", "to_world": face(-1.0)},
    }
    return shapes, [0, 1], surfaces_lr, T.Camera(16, 16, 1.0, 5.0)
