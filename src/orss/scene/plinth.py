"""Plinths: what a building on a slope stands on (``seat: plinth``, ADR-0003, decision 4).

The object is upright with its document height 0 at the median ground under it. The plinth is
the walls of its footprint from there down to just below the lowest ground: a few ordinary
triangles, hidden where they are under ground. Uphill, the ground rises against the walls.
"""

import numpy as np

from orss.render.geometry import TriangleMesh
from orss.scene.placement import GROUND_CONTACT_M, Placement, footprint
from orss.scene.polygon import extrude, make_polygon
from orss.scene.scatter import MeshBounds
from orss.scene.spec.models import SceneObject

__all__ = ["plinth_mesh"]

_BURIED_M = 0.1  # how far the plinth reaches under the lowest ground, so that no gap shows
_LEAST_M = 0.05  # a lower plinth is not built


def plinth_mesh(
    name: str, obj: SceneObject, seat: Placement, meshes: MeshBounds | None = None
) -> TriangleMesh | None:
    """The plinth of one object in scene coordinates; ``None`` if it does not reach the ground
    in the document (a roof part) or the ground under it is level."""
    part = footprint(name, obj, meshes or {})
    top = float(seat.pivot[2])
    if part.base_m > GROUND_CONTACT_M or top - seat.ground_low_m < _LEAST_M:
        return None
    rings = part.rings
    closing = np.flatnonzero(rings.following != np.arange(len(rings.points)) + 1)
    loops = np.split(rings.points, closing[:-1] + 1)
    shape = make_polygon(loops[0].tolist(), [loop.tolist() for loop in loops[1:]])
    prism = extrude(shape, seat.ground_low_m - _BURIED_M, top + part.base_m)
    walls = slice(0, 2 * len(shape.points_m))  # extrude puts the walls first
    return TriangleMesh(
        prism.vertices, prism.faces[walls], uvs=prism.uvs_m[walls], slots=("plinth",)
    )
