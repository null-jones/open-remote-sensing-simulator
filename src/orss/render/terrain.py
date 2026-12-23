"""Terrain as the renderer's ground (ADR-0003; see ``docs/science/physics/rendering.md``).

The mesh of an :class:`~orss.geo.TerrainSurface` has its own intersector and takes the place
of the endless plane z = 0: same material, class and instance id, and an object lying on it
wins. Facets are flat. Beyond the mesh there is nothing: the edge heights are not carried
outwards, because the sky is already dark below the horizon and invented ground would shade and
reflect.
Rays that leave the mesh sideways lower than its highest point are counted, since ground
beyond it could have stopped them.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from orss.geo import TerrainSurface
from orss.render.intersect import triangle_intersector

__all__ = ["TerrainMesh"]

Float32 = NDArray[np.float32]
FloatArray = NDArray[np.float64]

#: a ray that leaves this far below the highest terrain, metres, is counted (more than rounding)
_LOW_M = 1e-3


class TerrainMesh:
    """A terrain surface ready for ray queries in the render frame (relative to ``origin_m``).

    The intersector holds the posts in single precision: at 20 km from the origin a
    coordinate is off by at most 1 mm, at 4000 m of height by 0.12 mm. Normals and hit points
    are computed from the surface's double precision posts when a ray hits, not stored.
    """

    def __init__(
        self, surface: TerrainSurface, origin_m: FloatArray, backend: str = "auto"
    ) -> None:
        self.surface = surface
        self.origin_m = np.asarray(origin_m, np.float64)
        self._posts = surface.vertices_m.reshape(-1, 3)  # a view
        self._cols = surface.vertices_m.shape[1]
        vertices = np.empty(self._posts.shape, np.float32)
        for axis in range(3):
            vertices[:, axis] = self._posts[:, axis] - self.origin_m[axis]
        self.intersector = triangle_intersector(vertices, _faces(*surface.filled.shape), backend)
        #: the largest difference in x, y or z between two corners of a facet, metres: how far
        #: single precision can put a ray's hit off the surface grows with it
        self.cell_m = _largest_edge(surface.vertices_m)
        heights = surface.vertices_m[..., 2]
        #: lowest and highest ground, render frame, metres
        self.low_m = float(heights.min()) - float(self.origin_m[2])
        self.top_m = float(heights.max()) - float(self.origin_m[2])
        v = surface.vertices_m
        # the four corners, anticlockwise from above: the outline bends by millimetres only
        corners = np.array([v[0, 0], v[-1, 0], v[-1, -1], v[0, -1]])[:, :2] - self.origin_m[:2]
        edge = np.roll(corners, -1, axis=0) - corners
        outward = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
        self._outward = outward / np.linalg.norm(outward, axis=1, keepdims=True)
        self._offset = np.einsum("ij,ij->i", self._outward, corners)

    def _facets(self, face: NDArray[np.int64]) -> tuple[FloatArray, FloatArray]:
        """``(corner, normal)`` of faces: the north-west post in the render frame and the
        upward unit normal. Face numbering is that of :func:`_faces`."""
        cell, second = np.divmod(face, 2)
        row, col = np.divmod(cell, self._cols - 1)
        nw = row * self._cols + col
        first = self._posts[nw]
        south_east = self._posts[nw + self._cols + 1]
        b = np.where(second[:, None] == 1, south_east, self._posts[nw + self._cols])
        c = np.where(second[:, None] == 1, self._posts[nw + 1], south_east)
        cross = np.cross(b - first, c - first)
        normal = cross / np.linalg.norm(cross, axis=1, keepdims=True)
        return first - self.origin_m, normal

    def hits(self, origin: Float32, direction: Float32) -> tuple[FloatArray, NDArray[np.int64]]:
        """``(distance, face)`` of each ray: infinity and -1 where it misses the terrain."""
        found = self.intersector.intersect(origin, direction)
        distance = np.full(len(origin), np.inf)
        face = np.full(len(origin), -1, np.int64)
        distance[found.index] = found.t
        face[found.index] = found.face
        return distance, face

    def from_below(self, direction: FloatArray, face: NDArray[np.int64]) -> NDArray[np.bool_]:
        """``(n,)``: does the ray meet facet ``face`` on its underside (False where -1)?"""
        out = np.zeros(len(face), bool)
        hit = face >= 0
        _, normal = self._facets(face[hit])
        out[hit] = np.einsum("ij,ij->i", normal, direction[hit]) > 0
        return out

    def surface_points(
        self, origin: Float32, direction: Float32, distance: FloatArray, face: NDArray[np.int64]
    ) -> tuple[FloatArray, Float32]:
        """``(point, normal)`` of hits: the point put back onto its facet (the distance is
        single precision), and the facet's upward unit normal."""
        corner, normal = self._facets(face)
        point = origin.astype(np.float64) + distance[:, None] * direction
        off = np.einsum("ij,ij->i", normal, point - corner)
        point[:, 2] -= off / normal[:, 2]
        return point, normal.astype(np.float32)

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        """``(n,)``: does the ray meet the terrain?"""
        return self.intersector.occluded(origin, direction)

    def overhang_m(self, point_m: FloatArray) -> FloatArray:
        """How far each point ``(n, 3)`` lies outside the mesh's outline, horizontally, m;
        0 or less inside."""
        out: FloatArray = (point_m[:, :2] @ self._outward.T - self._offset).max(axis=1)
        return out

    def side_of(self, point_m: FloatArray) -> str:
        """The compass side of the mesh that the farthest of the points ``(n, 3)`` is beyond."""
        out = point_m[:, :2] @ self._outward.T - self._offset
        east, north = self._outward[np.unravel_index(int(out.argmax()), out.shape)[1]]
        if abs(east) > abs(north):
            return "east" if east > 0 else "west"
        return "north" if north > 0 else "south"

    def leaves_low(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        """``(n,)``: does the ray, which hits nothing, cross the mesh's outline lower than the
        highest terrain?"""
        o, d = origin.astype(np.float64), direction.astype(np.float64)
        towards = d[:, :2] @ self._outward.T
        room = self._offset - o[:, :2] @ self._outward.T
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = np.where(towards > 0, room / towards, np.inf)
        leave = np.maximum(distance.min(axis=1), 0.0)
        with np.errstate(invalid="ignore"):
            height = o[:, 2] + np.where(np.isfinite(leave), leave * d[:, 2], np.inf)
        out: NDArray[np.bool_] = height < self.top_m - _LOW_M
        return out


def _largest_edge(vertices_m: FloatArray) -> float:
    """The largest component of any edge of the facets, a band of rows at a time."""
    largest = 0.0
    for start in range(0, len(vertices_m) - 1, 256):
        band = vertices_m[start : start + 257]
        for edge in (
            band[1:] - band[:-1],
            band[:, 1:] - band[:, :-1],
            band[1:, 1:] - band[:-1, :-1],
        ):
            largest = max(largest, float(np.abs(edge).max()))
    return largest


def _faces(rows: int, cols: int) -> NDArray[np.uint32]:
    """:meth:`TerrainSurface.triangles` as ``uint32``, without the 64-bit arrays on the way."""
    north_west = (
        np.arange(rows - 1, dtype=np.uint32)[:, None] * np.uint32(cols)
        + np.arange(cols - 1, dtype=np.uint32)
    ).ravel()
    out = np.empty((2 * north_west.size, 3), np.uint32)
    out[0::2, 0] = out[1::2, 0] = north_west
    out[0::2, 1] = north_west + np.uint32(cols)
    out[0::2, 2] = out[1::2, 1] = north_west + np.uint32(cols + 1)
    out[1::2, 2] = north_west + np.uint32(1)
    return out
