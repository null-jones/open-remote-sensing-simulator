"""Ray intersection behind a small interface, with an Embree and a Mitsuba implementation.

An intersector answers two questions about arrays of rays against the triangles of a
:class:`~orss.render.geometry.Geometry`: the nearest hit (which instance and face, and where on
it) and whether anything is in the way. The ground plane is not part of it; the tracer handles
it exactly.

* ``"embree"``: CPU, `embreex` wheels (BSD-2-Clause, bundling Intel Embree, Apache-2.0).
  Small scenes are flattened into one mesh. Large ones with repeated meshes are *instanced*
  (:class:`InstancedEmbreeIntersector`): each repeated mesh is stored once. :func:`plan_storage`
  chooses, from the scene alone.
* ``"mitsuba"``: Mitsuba 3 (BSD-3-Clause), ``metal_ad_mono`` on Apple silicon,
  ``llvm_ad_mono`` elsewhere (needs LLVM). True instancing.

Both are optional. A source checkout gets Embree from ``mise run setup``; elsewhere
``pip install 'embreex>=4.4.0.post1'`` (or ``'mitsuba==3.9.1'``).
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError
from orss.render import embree_c
from orss.render.geometry import Geometry

__all__ = [
    "BACKENDS",
    "Hits",
    "InstancedEmbreeIntersector",
    "Intersector",
    "MaskedIntersector",
    "StoragePlan",
    "available_backends",
    "make_intersector",
    "plan_storage",
    "triangle_intersector",
]

Float32 = NDArray[np.float32]

BACKENDS = ("embree", "mitsuba")
MAX_STORED_TRIANGLES = 20_000_000
"""Most triangles actually stored: every triangle of the written-out part, each repeated mesh
once, and one more for each placement of a repeated mesh."""

FLAT_TRIANGLES = 5_000_000
"""Scenes of at most this many triangles (copies written out) are flattened whole: about 1 GB,
and the fastest to trace. Above it, repeated meshes are stored once."""

MIN_SAVED_TRIANGLES = 100_000
"""A mesh is instanced when storing it once saves at least this many triangles (about 20 MB);
rays trace copies of small meshes faster when they are written out."""

#: fewest placements of a mesh for it to be instanced
MIN_COPIES = 2
#: a placement with a column shorter than this has no usable inverse, so it is written out
_SINGULAR = 1e-6
#: a placement is written out if its axes, each scaled to length 1, span less volume than this:
#: it is sheared, and the ray carried into its mesh's frame loses digits (against float64, a
#: sphere at 0.01 had missed and wrong hits and at 0.1 none). Rotation and scaling give 1.
_MIN_AXIS_VOLUME = 0.1

_NEEDS_EMBREEX = "the embree backend needs embreex: pip install 'embreex>=4.4.0.post1'"


@dataclass(frozen=True, eq=False)
class StoragePlan:
    """How the Embree backend stores a scene's instances."""

    instanced: NDArray[np.bool_]  # (n instances,): placed by a transform, mesh stored once
    placed_triangles: int  # with every copy written out
    flat_triangles: int  # of the copies written out
    shared_triangles: int  # of the meshes stored once

    @property
    def placements(self) -> int:
        """Copies that are placed by a transform."""
        return int(np.count_nonzero(self.instanced))

    @property
    def stored(self) -> int:
        """What counts against :data:`MAX_STORED_TRIANGLES`."""
        return self.flat_triangles + self.shared_triangles + self.placements


def plan_storage(
    face_counts: Sequence[int],
    mesh_of: Sequence[int] | NDArray[np.int64],
    linear: NDArray[np.float64],
) -> StoragePlan:
    """Which instances share their mesh. It depends on the scene only.

    ``face_counts`` are the triangles of each mesh, ``mesh_of`` the mesh of each instance and
    ``linear`` the ``(n, 3, 3)`` part of each placement. A scene of at most
    :data:`FLAT_TRIANGLES` with its copies written out is flattened whole. In a larger one a
    mesh is instanced if it has two or more usable placements and sharing it saves
    :data:`MIN_SAVED_TRIANGLES`; a placement that squashes a mesh flat (no inverse) or shears
    it strongly is written out.
    """
    of = np.asarray(mesh_of, np.int64)
    counts = np.asarray(face_counts, np.int64)
    placed = int(counts[of].sum()) if of.size else 0
    instanced = np.zeros(of.size, bool)
    if placed > FLAT_TRIANGLES:
        a = np.asarray(linear, np.float64).reshape(-1, 3, 3)
        length = np.linalg.norm(a, axis=1)
        volume = np.abs(np.linalg.det(a))
        square_enough = volume >= _MIN_AXIS_VOLUME * length.prod(axis=1)
        usable = (length.min(axis=1) > _SINGULAR) & square_enough
        copies = np.bincount(of[usable], minlength=counts.size)
        shared = (copies >= MIN_COPIES) & ((copies - 1) * counts >= MIN_SAVED_TRIANGLES)
        instanced = usable & shared[of]
    flat = int(counts[of[~instanced]].sum()) if of.size else 0
    once = int(counts[np.unique(of[instanced])].sum()) if of.size else 0
    return StoragePlan(instanced, placed, flat, once)


def _plan(geometry: Geometry) -> StoragePlan:
    return plan_storage([len(m.faces) for m in geometry.meshes], geometry.mesh_of, geometry.linear)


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
    #: what the user should be told about how the scene is stored
    note: str | None = None

    def __init__(self, geometry: Geometry) -> None:
        try:
            from embreex import mesh_construction, rtcore_scene
        except ImportError as exc:  # pragma: no cover - depends on the installation
            raise RenderError(_NEEDS_EMBREEX) from exc
        if geometry.n_triangles > MAX_STORED_TRIANGLES:
            raise RenderError(
                f"the scene has {geometry.n_triangles} triangles with instances expanded; a "
                f"flattened embree scene holds at most {MAX_STORED_TRIANGLES}: use fewer "
                "objects or meshes with fewer triangles"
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
            raise RenderError(_NEEDS_EMBREEX) from exc
        self._scene = rtcore_scene.EmbreeScene(robust=True)
        mesh_construction.TriangleMesh(self._scene, vertices, faces)

    def _whose(self, primitive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(len(primitive), np.int64), primitive.astype(np.int64)


class InstancedEmbreeIntersector:
    """Embree's two levels: each repeated mesh once, placed by transforms.

    The top scene holds one Embree instance for each placement in ``plan.instanced``, with the
    ORSS instance number as its id, and one triangle mesh of everything else (id ``n``, the
    number of instances), flattened as in :class:`EmbreeIntersector`. A repeated mesh is a
    scene of its own, in its own frame. Both levels are in robust mode. Embree traverses the
    top tree front to back and, in each instance it meets, carries the ray into the mesh's
    frame without normalising the direction, so distances stay those of the scene and the
    nearest hit over all instances, overlapping or not, is found. Embree's own normal of such
    a hit is in the mesh's frame; it is not used (:meth:`Geometry.surface` computes normals
    in the scene's frame).
    """

    name = "embree-instanced"
    thread_safe = True

    def __init__(self, geometry: Geometry, plan: StoragePlan | None = None) -> None:
        plan = plan or _plan(geometry)
        if plan.stored > MAX_STORED_TRIANGLES:
            raise RenderError(
                f"the scene would store {plan.stored} triangles and placements; the embree "
                f"backend holds at most {MAX_STORED_TRIANGLES}: use fewer different meshes, "
                "meshes with fewer triangles, or fewer copies"
            )
        self._scene = embree_c.Scene()
        children: dict[int, tuple[embree_c.Scene, np.ndarray]] = {}
        for m in np.unique(geometry.mesh_of[plan.instanced]):
            mesh = geometry.meshes[m]
            low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
            centre, half = (low + high) / 2, (high - low).max() / 2
            # float32 keeps fewer digits far from the mesh's own origin: move it there
            if np.abs(centre).max() <= 4 * half:
                centre = np.zeros(3)
            child = embree_c.Scene()
            child.add_triangles(0, (mesh.vertices - centre).astype(np.float32), mesh.faces)
            child.commit()
            children[int(m)] = child, centre
        for k in np.flatnonzero(plan.instanced):
            child, centre = children[int(geometry.mesh_of[k])]
            linear = geometry.linear[k]
            moved = geometry.translation[k] + linear @ centre
            self._scene.add_instance(int(k), child, np.column_stack([linear, moved]))
        rest = [int(k) for k in np.flatnonzero(~plan.instanced)]
        if rest:
            vertices, faces = _world_triangles(geometry, rest)
            self._scene.add_triangles(len(geometry.instances), vertices, faces)
            self._owner, self._face = _face_lookup(geometry, rest)
        self._scene.commit()

    def intersect(self, origin: Float32, direction: Float32) -> Hits:
        if not len(origin):
            return _no_hits()
        t, u, v, primitive, geometry, instance = self._scene.intersect(origin, direction)
        index = np.flatnonzero(geometry != embree_c.INVALID)
        owner = instance[index].astype(np.int64)
        face = primitive[index].astype(np.int64)
        flat = instance[index] == embree_c.INVALID
        if flat.any():
            row = face[flat]
            owner[flat], face[flat] = self._owner[row], self._face[row]
        return Hits(index, t[index], owner, face, u[index], v[index])

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        if not len(origin):
            return np.zeros(0, bool)
        return self._scene.occluded(origin, direction)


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
        self.note: str | None = getattr(inner, "note", None)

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


class _SharedMesh(_EmbreeMesh):
    """One mesh on the Embree device that every scene of :mod:`orss.render.embree_c` shares:
    ``embreex`` makes a device for each of its scenes, and some hundreds of those crash."""

    def __init__(self, vertices: Float32, faces: NDArray[np.uint32]) -> None:
        self._shared = embree_c.Scene()
        self._shared.add_triangles(0, vertices, faces)
        self._shared.commit()

    def intersect(self, origin: Float32, direction: Float32) -> Hits:
        if not len(origin):
            return _no_hits()
        t, u, v, primitive, geometry, _ = self._shared.intersect(origin, direction)
        index = np.flatnonzero(geometry != embree_c.INVALID)
        face = primitive[index].astype(np.int64)
        return Hits(index, t[index], np.zeros(len(index), np.int64), face, u[index], v[index])

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        if not len(origin):
            return np.zeros(0, bool)
        return self._shared.occluded(origin, direction)


def shared_intersector(vertices: Float32, faces: NDArray[np.uint32]) -> Intersector:
    """:func:`triangle_intersector` of which a scene may make thousands."""
    if _choose("auto") == "embree" and embree_c.problem() is None:
        return _SharedMesh(vertices, faces)
    return triangle_intersector(vertices, faces)


def _embree(geometry: Geometry) -> Intersector:
    """Flattened or instanced, as :func:`plan_storage` says; flattened, with a note, where
    Embree's instancing cannot be used."""
    plan = _plan(geometry)
    if not plan.placements:
        return EmbreeIntersector(geometry)
    reason = embree_c.problem()
    if reason is None:
        return InstancedEmbreeIntersector(geometry, plan)
    if geometry.n_triangles > MAX_STORED_TRIANGLES:
        raise RenderError(
            f"the scene has {geometry.n_triangles} triangles with instances expanded, more than "
            f"the {MAX_STORED_TRIANGLES} that can be written out, and repeated meshes cannot "
            f"be stored once here ({reason}); use fewer objects or meshes with fewer triangles"
        )
    found = EmbreeIntersector(geometry)
    found.note = (
        f"repeated meshes could not be stored once ({reason}): every copy was written out, "
        "which needs more memory"
    )
    return found


def make_intersector(geometry: Geometry, backend: str = "auto") -> Intersector:
    """An intersector for ``geometry``; ``"auto"`` prefers Embree."""
    backend = _choose(backend)
    if not geometry.instances:
        return _Empty()
    found: Intersector
    found = _embree(geometry) if backend == "embree" else MitsubaIntersector(geometry)
    return MaskedIntersector(found, geometry) if geometry.masks else found
