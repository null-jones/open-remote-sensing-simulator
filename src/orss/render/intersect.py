"""Ray intersection behind a small interface, with an Embree and a Mitsuba implementation.

An intersector answers two questions about arrays of rays against the triangles of a
:class:`~orss.render.geometry.Geometry`: the nearest hit (which instance and face, and where on
it) and whether anything is in the way. The ground plane is not part of it; the tracer handles
it exactly.

* ``"embree"``: CPU, `embreex` wheels (BSD-2-Clause, bundling Intel Embree, Apache-2.0).
  Instances are flattened into one mesh, so memory grows with instances times triangles.
* ``"mitsuba"``: Mitsuba 3 (BSD-3-Clause), ``metal_ad_mono`` on Apple silicon,
  ``llvm_ad_mono`` elsewhere (needs LLVM). True instancing.

Both are optional: ``pip install 'orss[render]'``.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError
from orss.render.geometry import Geometry

__all__ = [
    "BACKENDS",
    "Hits",
    "Intersector",
    "MaskedIntersector",
    "available_backends",
    "make_intersector",
    "triangle_intersector",
]

Float32 = NDArray[np.float32]

BACKENDS = ("embree", "mitsuba")
MAX_FLATTENED_TRIANGLES = 20_000_000
"""Most triangles (instances expanded) the Embree backend builds (about 1 GB)."""


@dataclass(frozen=True, eq=False)
class Hits:
    """Nearest hits of n rays; one row per ray that hit, ``index`` says which."""

    index: NDArray[np.int64]
    t: Float32  # distance along the ray
    instance: NDArray[np.int64]
    face: NDArray[np.int64]  # face of the instance's mesh
    u: Float32  # barycentric weight of the face's second vertex
    v: Float32  # and of its third


class Intersector(Protocol):
    """Ray queries. Rays are ``(n, 3)`` float32; directions are unit vectors."""

    name: str
    thread_safe: bool

    def intersect(self, origin: Float32, direction: Float32) -> Hits:
        """The nearest hit of each ray."""
        ...

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        """``(n,)``: does the ray hit anything?"""
        ...


def _no_hits() -> Hits:
    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0, np.float32)
    return Hits(empty_i, empty_f, empty_i, empty_i, empty_f, empty_f)


class _Empty:
    name = "empty"
    thread_safe = True

    def intersect(self, origin: Float32, direction: Float32) -> Hits:
        return _no_hits()

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        return np.zeros(len(origin), bool)


def _world_triangles(geometry: Geometry, instances: list[int]) -> tuple[Float32, np.ndarray]:
    """Vertices (float32) and faces of the given instances, placed."""
    vertices, faces, start = [], [], 0
    for k in instances:
        mesh = geometry.meshes[geometry.mesh_of[k]]
        world = mesh.vertices @ geometry.linear[k].T + geometry.translation[k]
        vertices.append(world.astype(np.float32))
        faces.append(mesh.faces + start)
        start += len(world)
    return (
        np.ascontiguousarray(np.concatenate(vertices), np.float32),
        np.ascontiguousarray(np.concatenate(faces), np.int32),
    )


def _face_lookup(geometry: Geometry, instances: list[int]) -> tuple[np.ndarray, np.ndarray]:
    counts = [len(geometry.meshes[geometry.mesh_of[k]].faces) for k in instances]
    owner = np.repeat(np.array(instances, np.int64), counts)
    face = np.concatenate([np.arange(c, dtype=np.int64) for c in counts])
    return owner, face


class EmbreeIntersector:
    """Intel Embree through ``embreex``, in robust mode (watertight)."""

    name = "embree"
    thread_safe = True

    def __init__(self, geometry: Geometry) -> None:
        try:
            from embreex import mesh_construction, rtcore_scene
        except ImportError as exc:  # pragma: no cover - depends on the installation
            raise RenderError("the embree backend needs embreex: install orss[render]") from exc
        if geometry.n_triangles > MAX_FLATTENED_TRIANGLES:
            raise RenderError(
                f"the scene has {geometry.n_triangles} triangles with instances expanded; the "
                f"embree backend builds at most {MAX_FLATTENED_TRIANGLES}"
            )
        instances = list(range(len(geometry.instances)))
        vertices, faces = _world_triangles(geometry, instances)
        self._owner, self._face = _face_lookup(geometry, instances)
        self._scene = rtcore_scene.EmbreeScene(robust=True)
        self._mesh = mesh_construction.TriangleMesh(self._scene, vertices, faces)

    def _whose(self, primitive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(instance, face)`` of Embree's triangles."""
        return self._owner[primitive], self._face[primitive]

    def intersect(self, origin: Float32, direction: Float32) -> Hits:
        if not len(origin):
            return _no_hits()
        found: Any = self._scene.run(
            np.ascontiguousarray(origin, np.float32),
            np.ascontiguousarray(direction, np.float32),
            output=1,
        )
        index = np.flatnonzero(found["primID"] >= 0)
        primitive = found["primID"][index]
        instance, face = self._whose(primitive)
        return Hits(
            index,
            found["tfar"][index],
            instance,
            face,
            found["u"][index],
            found["v"][index],
        )

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        if not len(origin):
            return np.zeros(0, bool)
        found: Any = self._scene.run(
            np.ascontiguousarray(origin, np.float32),
            np.ascontiguousarray(direction, np.float32),
            query="OCCLUDED",
        )
        out: NDArray[np.bool_] = np.asarray(found) != -1
        return out


class _EmbreeMesh(EmbreeIntersector):
    """One mesh and no tables beside it: Embree keeps its own copy of the arrays."""

    def __init__(self, vertices: Float32, faces: NDArray[np.uint32]) -> None:
        try:
            from embreex import mesh_construction, rtcore_scene
        except ImportError as exc:  # pragma: no cover - depends on the installation
            raise RenderError("the embree backend needs embreex: install orss[render]") from exc
        self._scene = rtcore_scene.EmbreeScene(robust=True)
        mesh_construction.TriangleMesh(self._scene, vertices, faces)

    def _whose(self, primitive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(len(primitive), np.int64), primitive.astype(np.int64)


def mitsuba_variant() -> str:
    """The Mitsuba variant ORSS uses on this platform."""
    return "metal_ad_mono" if sys.platform == "darwin" else "llvm_ad_mono"


class MitsubaIntersector:
    """Mitsuba 3. Meshes placed more than once are stored once and instanced."""

    name = "mitsuba"
    thread_safe = False

    def _load(self) -> None:
        try:
            import drjit as dr
            import mitsuba as mi

            mi.set_variant(mitsuba_variant())
            mi.set_log_level(mi.LogLevel.Error)
        except (ImportError, AttributeError) as exc:  # pragma: no cover - installation
            raise RenderError(f"the mitsuba backend is not available: {exc}") from exc
        self._dr, self._mi = dr, mi

    def __init__(self, geometry: Geometry) -> None:
        self._load()
        mi = self._mi
        uses = np.bincount(geometry.mesh_of, minlength=len(geometry.meshes))
        single = [k for k in range(len(geometry.instances)) if uses[geometry.mesh_of[k]] == 1]
        shared = [k for k in range(len(geometry.instances)) if uses[geometry.mesh_of[k]] > 1]
        scene: dict[str, Any] = {"type": "scene"}
        placed: list[Any] = []
        if single:
            vertices, faces = _world_triangles(geometry, single)
            scene["flat"] = self._mesh("flat", vertices, faces)
        for m in sorted({int(geometry.mesh_of[k]) for k in shared}):
            mesh = geometry.meshes[m]
            scene[f"group{m}"] = {
                "type": "shapegroup",
                "mesh": self._mesh(
                    f"mesh{m}",
                    mesh.vertices.astype(np.float32),
                    mesh.faces.astype(np.int32),
                ),
            }
        for k in shared:
            matrix = np.eye(4)
            matrix[:3, :3] = geometry.linear[k]
            matrix[:3, 3] = geometry.translation[k]
            scene[f"instance{k:07d}"] = {
                "type": "instance",
                "group": {"type": "ref", "id": f"group{geometry.mesh_of[k]}"},
                "to_world": mi.ScalarTransform4f(matrix.tolist()),
            }
        self._scene = mi.load_dict(scene)
        flat_id = None
        for shape in self._scene.shapes():
            if shape.id() == "flat":
                flat_id = self._registry(shape)
            elif shape.id().startswith("instance"):
                placed.append((self._registry(shape), int(shape.id()[8:])))
        self._flat_id = flat_id
        size = max((r for r, _ in placed), default=0) + 1
        self._instances = np.full(size, -1, np.int64)
        for registry, k in placed:
            self._instances[registry] = k
        self._owner, self._face = (
            _face_lookup(geometry, single) if single else (np.zeros(0, int), np.zeros(0, int))
        )

    def _registry(self, shape: Any) -> int:
        mi, dr = self._mi, self._dr
        return int(np.array(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(shape)))[0])

    def _mesh(self, name: str, vertices: np.ndarray, faces: np.ndarray) -> Any:
        mi = self._mi
        mesh = mi.Mesh(name, len(vertices), len(faces))
        params = mi.traverse(mesh)
        params["vertex_positions"] = mi.Float(np.ascontiguousarray(vertices.ravel(), np.float32))
        params["faces"] = mi.UInt32(np.ascontiguousarray(faces.ravel(), np.uint32))
        params.update()
        return mesh

    def _rays(self, origin: Float32, direction: Float32) -> Any:
        mi = self._mi
        o = [mi.Float(np.ascontiguousarray(origin[:, i], np.float32)) for i in range(3)]
        d = [mi.Float(np.ascontiguousarray(direction[:, i], np.float32)) for i in range(3)]
        return mi.Ray3f(mi.Point3f(*o), mi.Vector3f(*d))

    def intersect(self, origin: Float32, direction: Float32) -> Hits:
        if not len(origin):
            return _no_hits()
        dr, mi = self._dr, self._mi
        pi = self._scene.ray_intersect_preliminary(self._rays(origin, direction))
        valid = pi.is_valid()
        t, prim, uv = pi.t, pi.prim_index, pi.prim_uv
        instance = dr.reinterpret_array(mi.UInt32, pi.instance)
        dr.eval(valid, t, prim, uv, instance)
        index = np.flatnonzero(np.array(valid))
        primitive = np.array(prim)[index].astype(np.int64)
        registry = np.array(instance)[index].astype(np.int64)
        barycentric = np.array(uv)[:, index]
        owner, face = self._whose(primitive, registry)
        return Hits(
            index,
            np.array(t)[index],
            owner,
            face,
            barycentric[0],
            barycentric[1],
        )

    def _whose(self, primitive: np.ndarray, registry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        owner = np.zeros(len(primitive), np.int64)
        face = primitive.copy()
        flat = registry == 0
        owner[flat] = self._owner[primitive[flat]]
        face[flat] = self._face[primitive[flat]]
        owner[~flat] = self._instances[registry[~flat]]
        return owner, face

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        if not len(origin):
            return np.zeros(0, bool)
        out: NDArray[np.bool_] = np.array(self._scene.ray_test(self._rays(origin, direction)))
        return out


class _MitsubaMesh(MitsubaIntersector):
    def __init__(self, vertices: Float32, faces: NDArray[np.uint32]) -> None:
        self._load()
        self._scene = self._mi.load_dict(
            {"type": "scene", "mesh": self._mesh("mesh", vertices, faces)}
        )

    def _whose(self, primitive: np.ndarray, registry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(len(primitive), np.int64), primitive


MAX_CUTOUT_LAYERS = 64
"""Most transparent parts of leaf cards a ray passes through before the next hit counts."""


class MaskedIntersector:
    """Skips hits that fall in the transparent parts of alpha masks, whatever the backend."""

    def __init__(self, inner: Intersector, geometry: Geometry) -> None:
        self.inner, self.geometry = inner, geometry
        self.name, self.thread_safe = inner.name, inner.thread_safe

    def intersect(self, origin: Float32, direction: Float32) -> Hits:
        found: list[tuple[np.ndarray, ...]] = []
        rays = np.arange(len(origin))
        travelled = np.zeros(len(origin))
        start = origin.astype(np.float64)
        for layer in range(MAX_CUTOUT_LAYERS):
            hit = self.inner.intersect(start.astype(np.float32), direction[rays])
            if not len(hit.index):
                break
            solid = self.geometry.covered(hit.instance, hit.face, hit.u, hit.v)
            if layer == MAX_CUTOUT_LAYERS - 1:
                solid[:] = True
            keep = hit.index[solid]
            found.append(
                (
                    rays[keep],
                    (travelled[keep] + hit.t[solid]).astype(np.float32),
                    hit.instance[solid],
                    hit.face[solid],
                    hit.u[solid],
                    hit.v[solid],
                )
            )
            through = hit.index[~solid]
            if not len(through):
                break
            t = hit.t[~solid].astype(np.float64)
            point = start[through] + t[:, None] * direction[rays[through]]
            step = 2.0**-18 * (1.0 + np.abs(point).max(axis=1))
            travelled = travelled[through] + t + step
            rays = rays[through]
            start = point + step[:, None] * direction[rays]
        if not found:
            return _no_hits()
        columns = [np.concatenate(column) for column in zip(*found, strict=True)]
        order = np.argsort(columns[0])
        return Hits(*(column[order] for column in columns))

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        """Whether anything solid is met. Rays that meet no triangle at all are answered by
        the backend's cheaper occlusion query; only the others are walked through the masks."""
        blocked = np.flatnonzero(self.inner.occluded(origin, direction))
        out = np.zeros(len(origin), bool)
        out[blocked[self.intersect(origin[blocked], direction[blocked]).index]] = True
        return out


def available_backends() -> tuple[str, ...]:
    """The backends that can be imported (and, for Mitsuba, initialised) here."""
    found = []
    try:
        import embreex.rtcore_scene  # noqa: F401

        found.append("embree")
    except ImportError:  # pragma: no cover - installation
        pass
    try:
        import mitsuba as mi

        mi.set_variant(mitsuba_variant())
        found.append("mitsuba")
    except (ImportError, AttributeError):  # pragma: no cover - installation
        pass
    return tuple(found)


def _choose(backend: str) -> str:
    if backend not in ("auto", *BACKENDS):
        raise RenderError(f"backend must be 'auto' or one of {BACKENDS}, got {backend!r}")
    if backend == "auto":
        # Embree first, without initialising Mitsuba
        return "embree" if importlib.util.find_spec("embreex") else "mitsuba"
    return backend


def triangle_intersector(
    vertices: Float32, faces: NDArray[np.uint32], backend: str = "auto"
) -> Intersector:
    """An intersector for one mesh, ``(nv, 3)`` positions and ``(nf, 3)`` indices, without
    the tables of a :class:`~orss.render.geometry.Geometry`: hits give the face, instance 0.
    Neither array is kept."""
    return (_EmbreeMesh if _choose(backend) == "embree" else _MitsubaMesh)(vertices, faces)


def make_intersector(geometry: Geometry, backend: str = "auto") -> Intersector:
    """An intersector for ``geometry``; ``"auto"`` prefers Embree."""
    backend = _choose(backend)
    if not geometry.instances:
        return _Empty()
    found: Intersector
    found = EmbreeIntersector(geometry) if backend == "embree" else MitsubaIntersector(geometry)
    return MaskedIntersector(found, geometry) if geometry.masks else found
