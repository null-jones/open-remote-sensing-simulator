"""Terrain as the renderer's ground (ADR-0003; see ``docs/physics/rendering.md``).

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
from orss.render.geometry import Geometry, Instance, TriangleMesh
from orss.render.intersect import make_intersector

__all__ = ["TerrainGround"]

Float32 = NDArray[np.float32]
FloatArray = NDArray[np.float64]

#: a ray that leaves this far below the highest terrain, metres, is counted (more than rounding)
_LOW_M = 1e-3


class TerrainGround:
    """A terrain surface ready for ray queries in the render frame (relative to ``origin_m``)."""

    def __init__(
        self, surface: TerrainSurface, origin_m: FloatArray, backend: str = "auto"
    ) -> None:
        mesh = TriangleMesh(surface.vertices(), surface.triangles())
        identity = np.eye(3, 4)
        geometry = Geometry([mesh], [Instance(0, identity, (0,), 0, 0)], origin_m)
        self.surface = surface
        self.origin_m = geometry.origin_m
        self.intersector = make_intersector(geometry, backend)
        cross = np.cross(geometry.e1, geometry.e2)
        self._normal = cross / np.linalg.norm(cross, axis=1, keepdims=True)
        self._corner = geometry.v0 - self.origin_m
        low, high = geometry.bounds()
        #: lowest and highest ground, render frame, metres
        self.low_m, self.top_m = float(low[2]), float(high[2])
        v = surface.vertices_m
        # the four corners, anticlockwise from above: the outline bends by millimetres only
        corners = np.array([v[0, 0], v[-1, 0], v[-1, -1], v[0, -1]])[:, :2] - self.origin_m[:2]
        edge = np.roll(corners, -1, axis=0) - corners
        outward = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
        self._outward = outward / np.linalg.norm(outward, axis=1, keepdims=True)
        self._offset = np.einsum("ij,ij->i", self._outward, corners)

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
        up = np.einsum("ij,ij->i", self._normal[face], direction) > 0
        out: NDArray[np.bool_] = up & (face >= 0)
        return out

    def surface_points(
        self, origin: Float32, direction: Float32, distance: FloatArray, face: NDArray[np.int64]
    ) -> tuple[FloatArray, Float32]:
        """``(point, normal)`` of hits: the point put back onto its facet (the distance is
        single precision), and the facet's upward unit normal."""
        normal = self._normal[face]
        point = origin.astype(np.float64) + distance[:, None] * direction
        off = np.einsum("ij,ij->i", normal, point - self._corner[face])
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
