"""Triangle geometry: meshes, primitives, instances and what a hit looks like.

Everything the tracer needs at a hit point (position, normals, texture coordinates, material)
is computed here from ORSS's own triangle tables, from the instance, face and barycentric
coordinates that an intersector returns, so the intersectors can differ only in which triangle
they find. Positions are metres in a frame relative to the scene, x east, y north, z up, and are
held in float64; only the rays handed to an intersector are float32.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from orss.render.materials import Texture, sample_texture

__all__ = [
    "AlphaMask",
    "Geometry",
    "Instance",
    "SurfacePoints",
    "TriangleMesh",
    "box_mesh",
    "cylinder_mesh",
    "plane_mesh",
    "sphere_mesh",
    "transform_matrix",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class AlphaMask:
    """Cut-out coverage of a face: the surface exists where ``alpha >= cutoff``."""

    alpha: Texture
    cutoff: float = 0.5


@dataclass(frozen=True, eq=False)
class TriangleMesh:
    """A mesh in its own frame.

    Attributes:
        vertices: ``(nv, 3)`` positions.
        faces: ``(nf, 3)`` vertex indices, counter-clockwise seen from the front.
        normals: ``(nf, 3, 3)`` unit normal of each corner for smooth shading, or ``None``
            for flat shading.
        uvs: ``(nf, 3, 2)`` texture coordinates of each corner (u right, v up), or ``None``.
        face_slot: ``(nf,)`` index into ``slots``; ``None`` means all 0.
        slots: material slot names of the file; ``None`` for faces without a named material.
        masks: alpha masks (leaf cards).
        face_mask: ``(nf,)`` index into ``masks``, -1 for an opaque face; ``None``: all opaque.
        face_uv: ``(nf,)`` whether the face has texture coordinates of its own (its ``uvs`` are
            zero if not); ``None``: all of them do.
    """

    vertices: FloatArray
    faces: IntArray
    normals: FloatArray | None = None
    uvs: FloatArray | None = None
    face_slot: IntArray | None = None
    slots: tuple[str | None, ...] = (None,)
    masks: tuple[AlphaMask, ...] = ()
    face_mask: IntArray | None = None
    face_uv: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices, np.float64)
        faces = np.asarray(self.faces, np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("vertices must be a finite (nv, 3) array")
        if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
            raise ValueError("faces must be a non-empty (nf, 3) array")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError(f"face indices must lie in [0, {len(vertices) - 1}]")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)
        slot = self.face_slot
        slot = np.zeros(len(faces), np.int64) if slot is None else np.asarray(slot, np.int64)
        if slot.shape != (len(faces),) or slot.min() < 0 or slot.max() >= len(self.slots):
            raise ValueError("face_slot must give each face an index into slots")
        object.__setattr__(self, "face_slot", slot)
        mask = self.face_mask
        mask = np.full(len(faces), -1) if mask is None else np.asarray(mask, np.int64)
        if mask.shape != (len(faces),) or mask.min() < -1 or mask.max() >= len(self.masks):
            raise ValueError("face_mask must give each face -1 or an index into masks")
        if mask.max() >= 0 and self.uvs is None:
            raise ValueError("a mesh with alpha masks needs texture coordinates")
        object.__setattr__(self, "face_mask", mask)


def _quad(corners: Sequence[Sequence[float]]) -> list[list[float]]:
    a, b, c, d = corners
    return [list(a), list(b), list(c), list(a), list(c), list(d)]


def _soup(points: list[list[float]], uvs: list[list[float]] | None = None) -> TriangleMesh:
    """A mesh from three vertices per face, shaded flat."""
    vertices = np.array(points, np.float64)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    uv = None if uvs is None else np.array(uvs, np.float64).reshape(-1, 3, 2)
    return TriangleMesh(vertices, faces, uvs=uv)


def plane_mesh() -> TriangleMesh:
    """The unit square in the xy plane, centred, facing +z; (u, v) runs east and north."""
    square = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]
    uv = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return _soup(_quad(square), _quad(uv))


def box_mesh() -> TriangleMesh:
    """The cube of side 1 centred on the origin, outward faces."""
    h = 0.5
    points: list[list[float]] = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            corners = []
            for i, j in ((-h, -h), (h, -h), (h, h), (-h, h)):
                p = [0.0, 0.0, 0.0]
                p[axis], p[a], p[b] = sign * h, i, j
                corners.append(p)
            points += _quad(corners if sign > 0 else corners[::-1])
    return _soup(points)


def sphere_mesh(subdivisions: int = 5) -> TriangleMesh:
    """An icosphere of 20 * 4**subdivisions faces with smooth normals.

    The vertices are moved out so that the facets enclose the same area as the unit sphere,
    which keeps the silhouette within 0.02% of the radius at the default.
    """
    t = (1.0 + math.sqrt(5.0)) / 2.0
    v = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
        (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]  # fmt: skip
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
        (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
        (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]  # fmt: skip
    vertices = np.array(v, np.float64)
    vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)
    tri = np.array(faces, np.int64)
    for _ in range(subdivisions):
        edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        middle = vertices[unique].sum(axis=1)
        middle /= np.linalg.norm(middle, axis=1, keepdims=True)
        m = inverse.reshape(3, -1).T + len(vertices)
        vertices = np.concatenate([vertices, middle])
        a, b, c = tri.T
        ab, bc, ca = m.T
        tri = np.concatenate(
            [
                np.stack([a, ab, ca], 1),
                np.stack([ab, b, bc], 1),
                np.stack([ca, bc, c], 1),
                np.stack([ab, bc, ca], 1),
            ]
        )
    normals = vertices[tri]
    p = vertices[tri]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()
    return TriangleMesh(vertices * math.sqrt(4 * math.pi / area), tri, normals=normals)


def cylinder_mesh(segments: int = 128) -> TriangleMesh:
    """A closed cylinder of radius 1 and height 1 along z, smooth side and flat caps.

    The radius of the polygon is chosen so that its area is that of the circle.
    """
    step = 2 * math.pi / segments
    radius = math.sqrt(step / math.sin(step))
    angle = step * np.arange(segments)
    ring = np.stack([np.cos(angle), np.sin(angle), np.zeros(segments)], axis=1)
    bottom = ring * radius + (0, 0, -0.5)
    top = ring * radius + (0, 0, 0.5)
    vertices = np.concatenate([bottom, top, [(0, 0, -0.5), (0, 0, 0.5)]])
    faces, normals = [], []
    up, down = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
    for i in range(segments):
        j = (i + 1) % segments
        faces += [(i, j, segments + j), (i, segments + j, segments + i)]
        normals += [(ring[i], ring[j], ring[j]), (ring[i], ring[j], ring[i])]
        faces += [(segments + i, segments + j, 2 * segments + 1), (j, i, 2 * segments)]
        normals += [(up, up, up), (down, down, down)]
    return TriangleMesh(vertices, np.array(faces), normals=np.array(normals, np.float64))


def transform_matrix(
    translation_m: Sequence[float] = (0, 0, 0),
    rotation_deg: Sequence[float] = (0, 0, 0),
    scale: Sequence[float] = (1, 1, 1),
) -> FloatArray:
    """``(3, 4)`` matrix of a scene transform: scale, then R = Rz Ry Rx, then translate."""
    rotation = np.eye(3)
    for axis, angle_deg in enumerate(rotation_deg):
        angle_rad = math.radians(angle_deg)
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        a, b = (axis + 1) % 3, (axis + 2) % 3
        r = np.eye(3)
        r[a, a] = r[b, b] = c
        r[a, b], r[b, a] = -s, s
        rotation = r @ rotation
    out = np.empty((3, 4))
    out[:, :3] = rotation * np.asarray(scale, np.float64)
    out[:, 3] = translation_m
    return out


@dataclass(frozen=True, eq=False)
class Instance:
    """One placement of a mesh.

    Attributes:
        mesh: index into the geometry's meshes.
        matrix: ``(3, 4)``, mesh frame to scene frame.
        materials: material index of each of the mesh's slots.
        instance_id: the value written to the instance labels.
        class_index: index of the semantic class.
    """

    mesh: int
    matrix: FloatArray
    materials: tuple[int, ...]
    instance_id: int = 0
    class_index: int = 0


@dataclass(frozen=True, eq=False)
class SurfacePoints:
    """The surface at n hits."""

    point: FloatArray  # (n, 3) float64, m
    geometric: NDArray[np.float32]  # (n, 3) unit normal of the triangle, as wound
    shading: NDArray[np.float32]  # (n, 3) unit normal for scattering, on the same side
    uv: NDArray[np.float32]  # (n, 2)
    material: IntArray


@dataclass(eq=False)
class Geometry:
    """Meshes and their instances, packed for vectorised lookups."""

    meshes: Sequence[TriangleMesh]
    instances: Sequence[Instance]
    #: subtracted from every instance translation: the origin of the render frame
    origin_m: FloatArray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        self.origin_m = np.asarray(self.origin_m, np.float64)
        counts = np.array([len(m.faces) for m in self.meshes], np.int64)
        self.face_offset = np.concatenate([[0], np.cumsum(counts)])[:-1].astype(np.int64)
        v0, e1, e2, slot, normals, uvs, smooth = [], [], [], [], [], [], []
        for mesh in self.meshes:
            p = mesh.vertices[mesh.faces]
            v0.append(p[:, 0])
            e1.append(p[:, 1] - p[:, 0])
            e2.append(p[:, 2] - p[:, 0])
            slot.append(np.asarray(mesh.face_slot))
            n = len(mesh.faces)
            normals.append(np.zeros((n, 3, 3)) if mesh.normals is None else mesh.normals)
            smooth.append(np.full(n, mesh.normals is not None))
            uvs.append(np.zeros((n, 3, 2)) if mesh.uvs is None else mesh.uvs)

        def join(parts: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
            return np.concatenate(parts) if parts else np.zeros((0, *shape))

        self.masks: list[AlphaMask] = []
        face_mask: list[np.ndarray] = []
        for mesh in self.meshes:
            start = len(self.masks)
            self.masks += mesh.masks
            own = np.asarray(mesh.face_mask)
            face_mask.append(np.where(own >= 0, own + start, -1))
        self.face_mask = (np.concatenate(face_mask) if face_mask else np.zeros(0, np.int64)).astype(
            np.int64
        )
        self.v0, self.e1, self.e2 = join(v0, (3,)), join(e1, (3,)), join(e2, (3,))
        self.slot = join(slot, ()).astype(np.int64)
        self.normals = join(normals, (3, 3))
        self.smooth = join(smooth, ()).astype(bool)
        self.uvs = join(uvs, (3, 2))

        for inst in self.instances:
            if len(inst.materials) != len(self.meshes[inst.mesh].slots):
                raise ValueError("an instance needs one material for each slot of its mesh")
        self.mesh_of = np.array([i.mesh for i in self.instances], np.int64)
        matrices = np.array([i.matrix for i in self.instances], np.float64).reshape(-1, 3, 4)
        self.linear = matrices[:, :, :3]
        self.translation = matrices[:, :, 3] - self.origin_m
        # normals transform by the cofactor matrix (det(A) A^-T), which also handles scales
        a = self.linear
        cofactor = np.stack(
            [np.cross(a[:, :, i - 2], a[:, :, i - 1]) for i in range(3)], axis=2
        ).reshape(-1, 3, 3)
        self.normal_matrix = cofactor
        sizes = [len(i.materials) for i in self.instances]
        self.slot_offset = np.concatenate([[0], np.cumsum(sizes)])[:-1].astype(np.int64)
        self.material_table = np.array([m for i in self.instances for m in i.materials], np.int64)
        self.instance_id = np.array([i.instance_id for i in self.instances], np.int64)
        self.class_index = np.array([i.class_index for i in self.instances], np.int64)

    @property
    def n_triangles(self) -> int:
        """Triangles with instances expanded."""
        return int(sum(len(self.meshes[i.mesh].faces) for i in self.instances))

    def bounds(self) -> tuple[FloatArray, FloatArray]:
        """Lowest and highest corner over all instances (zeros when there are none)."""
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        boxes = [(m.vertices.min(axis=0), m.vertices.max(axis=0)) for m in self.meshes]
        for k, inst in enumerate(self.instances):
            lo, hi = boxes[inst.mesh]
            corners = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            )
            world = corners @ self.linear[k].T + self.translation[k]
            low, high = np.minimum(low, world.min(axis=0)), np.maximum(high, world.max(axis=0))
        if not self.instances:
            return np.zeros(3), np.zeros(3)
        return low, high

    def covered(
        self, instance: IntArray, face: IntArray, u: np.ndarray, v: np.ndarray
    ) -> NDArray[np.bool_]:
        """Whether the surface exists at these hits (False in the cut-outs of alpha masks)."""
        face = self.face_offset[self.mesh_of[instance]] + face
        mask = self.face_mask[face]
        out = np.ones(len(face), bool)
        for m in np.unique(mask[mask >= 0]):
            at = mask == m
            t = self.uvs[face[at]]
            us, vs = u[at, None].astype(np.float64), v[at, None].astype(np.float64)
            uv = (1 - us - vs) * t[:, 0] + us * t[:, 1] + vs * t[:, 2]
            out[at] = sample_texture(self.masks[m].alpha, uv) >= self.masks[m].cutoff
        return out

    def surface(
        self, instance: IntArray, face: IntArray, u: np.ndarray, v: np.ndarray
    ) -> SurfacePoints:
        """The surface at barycentric ``(u, v)`` (weights of the second and third vertex)."""
        face = self.face_offset[self.mesh_of[instance]] + face
        u64 = u.astype(np.float64)[:, None]
        v64 = v.astype(np.float64)[:, None]
        e1, e2 = self.e1[face], self.e2[face]
        local = self.v0[face] + u64 * e1 + v64 * e2
        point = _apply(self.linear[instance], local) + self.translation[instance]
        nm = self.normal_matrix[instance]
        geometric = _unit(_apply(nm, np.cross(e1, e2)))
        shading = geometric
        smooth = self.smooth[face]
        if smooth.any():
            n = self.normals[face[smooth]]
            us, vs = u64[smooth], v64[smooth]
            mixed = (1 - us - vs) * n[:, 0] + us * n[:, 1] + vs * n[:, 2]
            shading = geometric.copy()
            mixed = _unit(_apply(nm[smooth], mixed))
            # keep the shading normal on the geometric normal's side
            flip = np.sum(mixed * geometric[smooth], axis=1) < 0
            mixed[flip] = -mixed[flip]
            shading[smooth] = mixed
        t = self.uvs[face]
        uv = (1 - u64 - v64) * t[:, 0] + u64 * t[:, 1] + v64 * t[:, 2]
        material = self.material_table[self.slot_offset[instance] + self.slot[face]]
        return SurfacePoints(
            point,
            geometric.astype(np.float32),
            shading.astype(np.float32),
            uv.astype(np.float32),
            material,
        )


def _apply(matrix: np.ndarray, vector: np.ndarray) -> FloatArray:
    """``matrix[i] @ vector[i]`` for stacks of 3 by 3 matrices."""
    out: FloatArray = np.einsum("nij,nj->ni", matrix, vector)
    return out


def _unit(vector: FloatArray) -> FloatArray:
    length = np.sqrt(np.sum(vector * vector, axis=1, keepdims=True))
    out: FloatArray = vector / np.maximum(length, 1e-300)
    return out
