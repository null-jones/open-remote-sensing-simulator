"""The only part that touches Mitsuba: nearest hit and occlusion for arrays of rays.

A scene is a dict of named Mitsuba shape dicts (or ``mi.Mesh`` objects). Any backend that can
answer these two queries could replace this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

VARIANT = "metal_ad_mono"
# Offset of a spawned ray origin from the surface, relative to 1 + max |coordinate|
# (Mitsuba's RayEpsilon for float32: 1500 * 2**-24).
RAY_EPSILON = 1500.0 * 2.0**-24


def set_variant(variant: str = VARIANT) -> None:
    import mitsuba as mi

    mi.set_variant(variant)
    mi.set_log_level(mi.LogLevel.Error)


@dataclass(frozen=True)
class Hits:
    """Nearest hits of n rays. Arrays have one row per *hit* ray; ``index`` says which ray."""

    index: np.ndarray  # (h,) int64 ray indices that hit something
    point: np.ndarray  # (h, 3) float32, m
    normal: np.ndarray  # (h, 3) float32, unit geometric normal as wound (not flipped)
    shape: np.ndarray  # (h,) int32 index into Geometry.names
    instance: np.ndarray  # (h,) int32 object id: the shape, or len(names) + k for the k-th instance
    uv: np.ndarray  # (h, 2) float32 surface parameterisation


def diffuse(value: float) -> dict:
    return {"type": "diffuse", "reflectance": {"type": "uniform", "value": float(value)}}


class Geometry:
    """Ray queries against a set of named shapes and, optionally, instanced meshes.

    instances: (name, mesh, transforms): the ``mi.Mesh`` is stored once and placed once per
    ``mi.ScalarTransform4f``; ``name`` joins ``names``, so the mesh has one material.
    """

    def __init__(self, shapes: Mapping[str, object], instances: tuple | None = None) -> None:
        import drjit as dr
        import mitsuba as mi

        self.names = list(shapes)
        d: dict = {"type": "scene"}
        for i, (name, shape) in enumerate(shapes.items()):
            if isinstance(shape, dict):
                # distinct BSDF values: Mitsuba may merge shapes whose BSDFs are identical
                d[name] = shape | {"bsdf": diffuse((i + 1) / (len(shapes) + 1))}
            else:
                d[name] = shape

        def registry(shape) -> int:
            return int(np.array(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(shape)))[0])

        if instances is not None:
            name, mesh, transforms = instances
            d["group"] = {"type": "shapegroup", "mesh": mesh}
            for k, to_world in enumerate(transforms):
                group = {"type": "ref", "id": "group"}
                d[f"instance{k:05d}"] = {"type": "instance", "group": group, "to_world": to_world}
        self.scene = mi.load_dict(d)
        ids, placed = {}, {}
        for shape in self.scene.shapes():
            if shape.id() in self.names:
                ids[registry(shape)] = self.names.index(shape.id())
            elif shape.id().startswith("instance"):
                placed[registry(shape)] = int(shape.id()[8:])
        if len(ids) != len(self.names):
            raise ValueError("Mitsuba merged shapes; give each shape its own BSDF")
        if instances is not None:
            ids[registry(mesh)] = len(self.names)
            self.names.append(name)
        self._lookup = _table(ids)
        self._instances = _table(placed)

    def _rays(self, origin: np.ndarray, direction: np.ndarray):
        import mitsuba as mi

        o = [mi.Float(np.ascontiguousarray(origin[:, i], np.float32)) for i in range(3)]
        v = [mi.Float(np.ascontiguousarray(direction[:, i], np.float32)) for i in range(3)]
        return mi.Ray3f(mi.Point3f(*o), mi.Vector3f(*v))

    def intersect(self, origin: np.ndarray, direction: np.ndarray) -> Hits:
        import drjit as dr
        import mitsuba as mi

        si = self.scene.ray_intersect(self._rays(origin, direction))
        valid = si.is_valid()
        shape = dr.reinterpret_array(mi.UInt32, si.shape)
        instance = dr.reinterpret_array(mi.UInt32, si.instance)
        point, normal, uv = si.p, si.n, si.uv
        dr.eval(valid, shape, instance, point, normal, uv)
        index = np.flatnonzero(np.array(valid))
        material_shape = self._lookup[np.array(shape)[index]]
        placed = np.array(instance)[index]
        object_id = np.where(
            placed > 0,
            len(self.names) + self._instances[np.minimum(placed, len(self._instances) - 1)],
            material_shape,
        ).astype(np.int32)
        return Hits(
            index=index,
            point=np.array(point).T[index],
            normal=np.array(normal).T[index],
            shape=material_shape,
            instance=object_id,
            uv=np.array(uv).T[index],
        )

    def occluded(self, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """(n,) bool: does the ray hit anything?"""
        if not len(origin):
            return np.zeros(0, bool)
        return np.array(self.scene.ray_test(self._rays(origin, direction)))


def _table(ids: dict) -> np.ndarray:
    """Array mapping Mitsuba's registry ids to our indices (-1 elsewhere)."""
    table = np.full(max(ids, default=0) + 1, -1, np.int32)
    for registry, index in ids.items():
        table[registry] = index
    return table


def offset_origin(point: np.ndarray, normal: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Ray origin moved off the surface, to the side that ``direction`` leaves from."""
    scale = RAY_EPSILON * (1.0 + np.abs(point).max(axis=1, keepdims=True))
    side = np.sign(np.sum(normal * direction, axis=1, keepdims=True))
    return point + (scale * side).astype(np.float32) * normal
