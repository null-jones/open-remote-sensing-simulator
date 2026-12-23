"""Solids that follow the ground: ``seat: drape`` (ADR-0003, decision 4).

A kerb, a wall or a hedge keeps its height above the ground all along. Its footprint is cut by
the triangles of the terrain mesh, so that each piece of the top (and of the base) is parallel
to the piece of ground under it, and its walls are cut where their outline crosses a mesh edge.
The result is an ordinary triangle mesh in scene coordinates: nothing for a tracer to know.

Flat paint needs none of this and no geometry at all: it belongs in the layers of the ground's
material, which are functions of horizontal position and lie on any ground.
"""

import numpy as np
from numpy.typing import NDArray

from orss.geo import TerrainSurface
from orss.render.geometry import TriangleMesh
from orss.scene.placement import GROUND_CONTACT_M, footprint
from orss.scene.polygon import make_polygon, triangulate
from orss.scene.scatter import MeshBounds
from orss.scene.spec.models import Box, SceneObject

__all__ = ["draped_mesh"]

FloatArray = NDArray[np.float64]

_SLIVER_M2 = 1e-9
_SAME = 1e-9  # crossings of a wall's edge closer than this share of its length are one


class _Cells:
    """The mesh cells near a box, without a look at the whole mesh each time."""

    def __init__(self, surface: TerrainSurface) -> None:
        self.mesh = surface.vertices_m
        x, y = self.mesh[..., 0], self.mesh[..., 1]
        columns = x.min(axis=0), x.max(axis=0)
        rows = y.min(axis=1), y.max(axis=1)
        self.column_low = np.minimum(columns[0][:-1], columns[0][1:])
        self.column_high = np.maximum(columns[1][:-1], columns[1][1:])
        self.row_low = np.minimum(rows[0][:-1], rows[0][1:])
        self.row_high = np.maximum(rows[1][:-1], rows[1][1:])

    def window(self, low: FloatArray, high: FloatArray) -> FloatArray:
        """The posts of the cells that come near the box ``low``..``high`` (x, y)."""
        cols = np.flatnonzero((self.column_high >= low[0]) & (self.column_low <= high[0]))
        rows = np.flatnonzero((self.row_high >= low[1]) & (self.row_low <= high[1]))
        if not cols.size or not rows.size:
            return self.mesh[:0, :0]
        return self.mesh[rows[0] : rows[-1] + 2, cols[0] : cols[-1] + 2]


def _mesh_triangles(window: FloatArray) -> FloatArray:
    """``(n, 3, 3)``: the triangles of a window of posts, anticlockwise from above."""
    nw, ne = window[:-1, :-1], window[:-1, 1:]
    sw, se = window[1:, :-1], window[1:, 1:]
    first = np.stack([nw, sw, se], axis=2).reshape(-1, 3, 3)
    second = np.stack([nw, se, ne], axis=2).reshape(-1, 3, 3)
    return np.concatenate([first, second])


def _outside_an_edge(triangles: FloatArray, points: FloatArray) -> NDArray[np.bool_]:
    """For ``(n, 3, 2)`` anticlockwise triangles and ``(n or 1, 3, 2)`` points: whether all
    three points lie on the outer side of one edge of the triangle."""
    start = triangles[:, :, None, :]
    edge = np.roll(triangles, -1, axis=1)[:, :, None, :] - start
    to = points[:, None, :, :] - start
    side = edge[..., 0] * to[..., 1] - edge[..., 1] * to[..., 0]
    return np.asarray((side <= 0).all(axis=2).any(axis=1))


def _clip(subject: list[FloatArray], by: FloatArray) -> list[FloatArray]:
    """A convex polygon cut to an anticlockwise triangle (Sutherland-Hodgman)."""
    for k in range(3):
        a, b = by[k], by[(k + 1) % 3]
        edge = b - a
        sides = [edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0]) for p in subject]
        kept: list[FloatArray] = []
        for i, p in enumerate(subject):
            q, s, t = subject[(i + 1) % len(subject)], sides[i], sides[(i + 1) % len(subject)]
            if s >= 0:
                kept.append(p)
            if (s > 0 and t < 0) or (s < 0 and t > 0):
                kept.append(p + (q - p) * (s / (s - t)))
        subject = kept
        if len(subject) < 3:
            return []
    return subject


def _caps(cells: _Cells, corners: FloatArray) -> FloatArray:
    """``(n, 3, 3)``: the triangle ``corners`` (anticlockwise, x y) cut by the mesh, each piece
    on the ground."""
    found: list[FloatArray] = []
    triangles = _mesh_triangles(cells.window(corners.min(axis=0), corners.max(axis=0)))
    if not len(triangles):
        return np.empty((0, 3, 3))
    flat = triangles[..., :2]
    apart = _outside_an_edge(flat, corners[None]) | _outside_an_edge(
        corners[None], flat
    )  # separated: the two triangles have no area in common
    for triangle in triangles[~apart]:
        piece = _clip(list(corners), triangle[:, :2])
        if not piece:
            continue
        xy = np.array(piece)
        # the plane of the mesh triangle at the corners of the piece
        design = np.column_stack([triangle[:, :2] - triangle[0, :2], np.ones(3)])
        plane = np.linalg.solve(design, triangle[:, 2])
        z = (xy - triangle[0, :2]) @ plane[:2] + plane[2]
        points = np.column_stack([xy, z])
        for k in range(1, len(points) - 1):
            u, v = xy[k] - xy[0], xy[k + 1] - xy[0]
            if u[0] * v[1] - u[1] * v[0] > 2 * _SLIVER_M2:
                found.append(points[[0, k, k + 1]])
    return np.array(found) if found else np.empty((0, 3, 3))


def _cuts(cells: _Cells, a: FloatArray, b: FloatArray) -> FloatArray:
    """The shares of the way from ``a`` to ``b`` at which it crosses a mesh edge, with 0 and 1."""
    window = cells.window(np.minimum(a, b), np.maximum(a, b))[..., :2]
    if not window.size:
        return np.array([0.0, 1.0])
    start = np.concatenate(
        [window[:, :-1].reshape(-1, 2), window[:-1].reshape(-1, 2), window[:-1, :-1].reshape(-1, 2)]
    )
    end = np.concatenate(
        [window[:, 1:].reshape(-1, 2), window[1:].reshape(-1, 2), window[1:, 1:].reshape(-1, 2)]
    )
    along, edge, d = b - a, end - start, start - a
    across = along[0] * edge[:, 1] - along[1] * edge[:, 0]
    safe = np.where(across != 0, across, 1.0)
    s = (d[:, 0] * edge[:, 1] - d[:, 1] * edge[:, 0]) / safe
    u = (d[:, 0] * along[1] - d[:, 1] * along[0]) / safe
    crossing = (across != 0) & (s > _SAME) & (s < 1 - _SAME) & (u >= -_SAME) & (u <= 1 + _SAME)
    shares = np.sort(np.concatenate([[0.0, 1.0], s[crossing]]))
    return np.asarray(shares[np.concatenate([[True], np.diff(shares) > _SAME])])


def draped_mesh(
    name: str, obj: SceneObject, surface: TerrainSurface, meshes: MeshBounds | None = None
) -> TriangleMesh:
    """The mesh of a draped ``box`` or ``extruded_polygon``, in scene coordinates.

    A point of the base or the top of the solid as the document places it, ``h`` metres above
    the document's height 0 at ``(x, y)``, is put at ``surface.height(x, y) + h``. The underside
    is left out where it rests on the ground (``h`` no more than ``GROUND_CONTACT_M``), where
    nothing can see it. A box has one unnamed slot, a polygon ``walls`` and ``roof``.

    The footprint must lie on the terrain (:func:`~orss.scene.placement.seat_scene` checks it).

    Args:
        name: the object's id.
        obj: an upright object with a box or extruded polygon.
        surface: the ground; heights and positions in metres of the local frame.
    """
    shape = footprint(name, obj, meshes or {})
    rings = shape.rings
    outline: list[list[int]] = []
    seen = np.zeros(len(rings.points), bool)
    following = rings.following
    for first in range(len(rings.points)):
        ring: list[int] = []
        at = first
        while not seen[at]:
            seen[at] = True
            ring.append(at)
            at = int(following[at])
        if ring:
            outline.append(ring)
    polygon = make_polygon(
        rings.points[outline[0]].tolist(), [rings.points[r].tolist() for r in outline[1:]]
    )
    cells = _Cells(surface)
    caps = np.concatenate(
        [_caps(cells, polygon.points_m[corners]) for corners in triangulate(polygon)]
    )

    base, top = shape.base_m, shape.top_m
    up = np.array([0.0, 0.0, 1.0])
    roof = caps + top * up
    under = caps[:, ::-1] + base * up
    walls: list[FloatArray] = []
    points = polygon.points_m
    for i, j in enumerate(polygon.following()):
        a, b = points[i], points[j]
        xy = a + _cuts(cells, a, b)[:, None] * (b - a)
        z = np.asarray(surface.height(xy[:, 0], xy[:, 1]), np.float64)
        low = np.column_stack([xy, z + base])
        high = np.column_stack([xy, z + top])
        walls.append(np.stack([low[:-1], low[1:], high[1:]], axis=1))
        walls.append(np.stack([low[:-1], high[1:], high[:-1]], axis=1))
    sides = np.concatenate(walls)
    if base > GROUND_CONTACT_M:
        sides = np.concatenate([sides, under])
    triangles = np.concatenate([sides, roof])
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    if isinstance(obj.geometry, Box):
        return TriangleMesh(vertices, faces)
    slot = np.concatenate([np.zeros(len(sides), np.int64), np.ones(len(roof), np.int64)])
    return TriangleMesh(vertices, faces, face_slot=slot, slots=("walls", "roof"))
