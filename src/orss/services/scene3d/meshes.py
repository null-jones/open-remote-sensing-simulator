"""Triangle meshes for the view: the primitives, and the interface to mesh files.

Meshes are in the scene's frame convention (x east, y north, z up), counter-clockwise seen from
the front. The primitives are unit shapes, sized by the node's scale exactly as the renderer
sizes them: a box of side 1, a unit square, a sphere of radius 1, a cylinder of radius 1 and
height 1 along z.

Mesh files are read by whatever :data:`MeshLoader` is given; :class:`ViewMesh` has the fields of
``orss.render.geometry.TriangleMesh``, so that reader plugs in unchanged.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = ["CutOut", "MeshLoader", "SimpleMesh", "ViewMesh", "primitive"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CutOut:
    """An alpha mask: the surface exists where ``alpha >= cutoff``; ``alpha`` is ``(h, w)``
    uint8 with its first row at v = 1."""

    alpha: NDArray[np.uint8]
    cutoff: float = 0.5


class ViewMesh(Protocol):
    """A mesh in its own frame: the fields of the renderer's triangle mesh."""

    @property
    def vertices(self) -> FloatArray:
        """``(nv, 3)`` positions."""
        ...

    @property
    def faces(self) -> NDArray[np.int64]:
        """``(nf, 3)`` vertex indices."""
        ...

    @property
    def uvs(self) -> FloatArray | None:
        """``(nf, 3, 2)`` of each corner, u right and v up."""
        ...

    @property
    def face_slot(self) -> NDArray[np.int64] | None:
        """``(nf,)`` index into ``slots``."""
        ...

    @property
    def slots(self) -> tuple[str | None, ...]:
        """Material slot names of the file."""
        ...

    @property
    def masks(self) -> Sequence[CutOut]:
        """Alpha masks."""
        ...

    @property
    def face_mask(self) -> NDArray[np.int64] | None:
        """``(nf,)`` index into ``masks``, -1 for opaque."""
        ...


MeshLoader = Callable[[str], ViewMesh]
"""Reads the mesh at a path as the scene writes it. Raises an ``OrssError`` if it cannot."""


@dataclass(frozen=True)
class SimpleMesh:
    """A :class:`ViewMesh` of plain arrays."""

    vertices: FloatArray
    faces: NDArray[np.int64]
    uvs: FloatArray | None = None
    face_slot: NDArray[np.int64] | None = None
    slots: tuple[str | None, ...] = (None,)
    masks: tuple[CutOut, ...] = ()
    face_mask: NDArray[np.int64] | None = None
    normals: FloatArray | None = None
    """``(nv, 3)`` smooth vertex normals; ``None`` shades flat."""


def _soup(triangles: list[list[list[float]]], uvs: list[list[list[float]]]) -> SimpleMesh:
    vertices = np.array(triangles, dtype=np.float64).reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    return SimpleMesh(vertices, faces, np.array(uvs, dtype=np.float64))


def _quads(quads: list[list[tuple[float, float, float]]]) -> SimpleMesh:
    triangles: list[list[list[float]]] = []
    uvs: list[list[list[float]]] = []
    corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    for quad in quads:
        for order in ((0, 1, 2), (0, 2, 3)):
            triangles.append([list(quad[i]) for i in order])
            uvs.append([corners[i] for i in order])
    return _soup(triangles, uvs)


def _box() -> SimpleMesh:
    h = 0.5
    quads = [
        [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)],  # top
        [(-h, h, -h), (h, h, -h), (h, -h, -h), (-h, -h, -h)],  # bottom
        [(-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h)],  # south
        [(h, h, -h), (-h, h, -h), (-h, h, h), (h, h, h)],  # north
        [(h, -h, -h), (h, h, -h), (h, h, h), (h, -h, h)],  # east
        [(-h, h, -h), (-h, -h, -h), (-h, -h, h), (-h, h, h)],  # west
    ]
    return _quads(quads)


def _plane() -> SimpleMesh:
    return _quads([[(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]])


def _sphere(segments: int) -> SimpleMesh:
    rings = segments // 2
    theta = np.linspace(0.0, math.pi, rings + 1)
    phi = np.linspace(0.0, 2 * math.pi, segments + 1)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    vertices = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    index = np.arange((rings + 1) * (segments + 1)).reshape(rings + 1, segments + 1)
    a, b = index[:-1, :-1], index[1:, :-1]
    c, d = index[1:, 1:], index[:-1, 1:]
    faces = np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    )
    flat = vertices.reshape(-1, 3)
    uv = np.stack([p / (2 * math.pi), 1 - t / math.pi], -1).reshape(-1, 2)
    return SimpleMesh(
        np.asarray(flat, dtype=np.float64), faces.astype(np.int64), uv[faces], normals=flat
    )


def _cylinder(segments: int) -> SimpleMesh:
    angle = np.linspace(0.0, 2 * math.pi, segments + 1)
    ring = [(math.cos(a), math.sin(a)) for a in angle]
    triangles: list[list[list[float]]] = []
    uvs: list[list[list[float]]] = []
    for i in range(segments):
        (x0, y0), (x1, y1) = ring[i], ring[i + 1]
        u0, u1 = i / segments, (i + 1) / segments
        triangles += [
            [[x0, y0, -0.5], [x1, y1, -0.5], [x1, y1, 0.5]],
            [[x0, y0, -0.5], [x1, y1, 0.5], [x0, y0, 0.5]],
            [[0, 0, 0.5], [x0, y0, 0.5], [x1, y1, 0.5]],
            [[0, 0, -0.5], [x1, y1, -0.5], [x0, y0, -0.5]],
        ]
        uvs += [
            [[u0, 0], [u1, 0], [u1, 1]],
            [[u0, 0], [u1, 1], [u0, 1]],
            [[0.5, 0.5], [u0, 0], [u1, 0]],
            [[0.5, 0.5], [u1, 1], [u0, 1]],
        ]
    return _soup(triangles, uvs)


def primitive(kind: str, segments: int = 24) -> SimpleMesh:
    """The unit mesh of ``box``, ``plane``, ``sphere`` or ``cylinder``; ``segments`` round the
    round ones."""
    if kind == "box":
        return _box()
    if kind == "plane":
        return _plane()
    if kind == "sphere":
        return _sphere(segments)
    if kind == "cylinder":
        return _cylinder(segments)
    raise ValueError(f"no primitive {kind!r}")
