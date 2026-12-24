"""Every object of an expanded scene as arrays of oriented bounding boxes.

Boxes and planes are exact. Spheres, upright cylinders and their pairs are treated exactly
where it matters; meshes are represented by their oriented bounding box, which is larger than
the shape. An upright extruded polygon also keeps its footprint (``outlines``).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from orss.scene.copies import Expansion
from orss.scene.footprints import Rings, to_world
from orss.scene.placement import Placement
from orss.scene.polygon import make_polygon
from orss.scene.scatter import Bounds
from orss.scene.spec.models import (
    Box,
    Cylinder,
    ExtrudedPolygon,
    Geometry,
    Mesh,
    Plane,
    SceneSpec,
    Sphere,
)

__all__ = [
    "BOX",
    "CYLINDER",
    "MESH",
    "PLANE",
    "POLYGON",
    "SPHERE",
    "Instances",
    "instances_of",
]

FloatArray = NDArray[np.float64]

BOX, PLANE, SPHERE, CYLINDER, MESH, POLYGON = range(6)

_SIGNS = np.array(
    [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], dtype=np.float64
)


@dataclass(frozen=True)
class Instances:
    """``n`` objects. ``center`` and ``half`` are the oriented box's centre (scene frame) and
    half sides along its own axes, the columns of ``rotation``. ``extent`` is the half size of
    the world-aligned box round the shape itself."""

    names: tuple[str, ...]
    classes: tuple[str, ...]
    kind: NDArray[np.int8]
    center: FloatArray  # (n, 3)
    rotation: FloatArray  # (n, 3, 3)
    half: FloatArray  # (n, 3)
    extent: FloatArray  # (n, 3)
    round_radius: FloatArray  # spheres and upright cylinders; NaN otherwise
    things: tuple[str, ...]
    """What each object is part of: its group, or its own name."""
    translation: FloatArray = field(default_factory=lambda: np.empty((0, 3)))
    """``(n, 3)``: each object's own ``translation_m``, which need not be its box's centre."""
    outlines: Mapping[int, Rings] = field(default_factory=dict)
    """The ground covered by each upright extruded polygon, by index."""

    def __len__(self) -> int:
        return len(self.names)

    @property
    def low(self) -> FloatArray:
        """Lowest corner of each world-aligned box."""
        return np.asarray(self.center - self.extent, dtype=np.float64)

    @property
    def high(self) -> FloatArray:
        """Highest corner of each world-aligned box."""
        return np.asarray(self.center + self.extent, dtype=np.float64)

    def corners(self) -> FloatArray:
        """The eight corners of each oriented box, ``(n, 8, 3)``."""
        local = _SIGNS[None, :, :] * self.half[:, None, :]
        return np.asarray(
            self.center[:, None, :] + np.einsum("nij,nkj->nki", self.rotation, local),
            dtype=np.float64,
        )


def _rotations(degrees: FloatArray) -> FloatArray:
    """``Rz Ry Rx`` for each row of ``(n, 3)`` degrees."""
    rad = np.radians(degrees)
    (cx, cy, cz), (sx, sy, sz) = np.cos(rad).T, np.sin(rad).T
    r = np.empty((len(degrees), 3, 3))
    r[:, 0, 0] = cz * cy
    r[:, 0, 1] = cz * sy * sx - sz * cx
    r[:, 0, 2] = cz * sy * cx + sz * sx
    r[:, 1, 0] = sz * cy
    r[:, 1, 1] = sz * sy * sx + cz * cx
    r[:, 1, 2] = sz * sy * cx - cz * sx
    r[:, 2, 0] = -sy
    r[:, 2, 1] = cy * sx
    r[:, 2, 2] = cy * cx
    # Right angles give exact zeros, so that touching faces touch exactly.
    r[np.abs(r) < 1e-12] = 0.0
    return r


def seated(items: Instances, seats: Mapping[str, Placement]) -> Instances:
    """``items`` as they stand on terrain (see :func:`orss.scene.placement.seat_scene`)."""
    center, rotation = items.center.copy(), items.rotation.copy()
    extent, radius = items.extent.copy(), items.round_radius.copy()
    half = items.half.copy()
    for k, name in enumerate(items.names):
        seat = seats[name]
        px, py = seat.pivot[:2]
        if seat.seat == "drape":  # as tall as it is, over all the ground it follows
            rise = seat.ground_high_m - seat.ground_low_m
            center[k, 2] += seat.ground_low_m + rise / 2
            half[k, 2] += rise / 2
            extent[k, 2] += rise / 2
            continue
        center[k] = seat.pivot + seat.rotation @ (items.center[k] - (px, py, 0.0))
        rotation[k] = seat.rotation @ items.rotation[k]
        if seat.seat == "tilt":
            # the oriented box's own reach, not that of the box round its upright one
            extent[k] = np.abs(rotation[k]) @ items.half[k]
            radius[k] = np.nan
    return replace(
        items, center=center, rotation=rotation, half=half, extent=extent, round_radius=radius
    )


def _solid(
    g: Geometry, mesh_bounds: Mapping[str, Bounds]
) -> tuple[int, tuple[float, float, float], tuple[float, float, float]] | None:
    """Kind, half sides and centre offset of a shape that is not an extruded polygon, before
    scaling; ``None`` for a mesh without bounds."""
    offset = (0.0, 0.0, 0.0)
    if isinstance(g, Box):
        kind, half = BOX, (g.size_m[0] / 2, g.size_m[1] / 2, g.size_m[2] / 2)
    elif isinstance(g, Plane):
        kind, half = PLANE, (g.size_m[0] / 2, g.size_m[1] / 2, 0.0)
    elif isinstance(g, Sphere):
        kind, half = SPHERE, (g.radius_m, g.radius_m, g.radius_m)
    elif isinstance(g, Cylinder):
        kind, half = CYLINDER, (g.radius_m, g.radius_m, g.height_m / 2)
    elif isinstance(g, Mesh) and g.path in mesh_bounds:
        low, high = mesh_bounds[g.path]
        kind = MESH
        half = ((high[0] - low[0]) / 2, (high[1] - low[1]) / 2, (high[2] - low[2]) / 2)
        offset = ((high[0] + low[0]) / 2, (high[1] + low[1]) / 2, (high[2] + low[2]) / 2)
    else:
        return None
    return kind, half, offset


def instances_of(scene: SceneSpec | Expansion, mesh_bounds: Mapping[str, Bounds]) -> Instances:
    """The objects of an expanded scene. Meshes without bounds are left out."""
    expansion = scene if isinstance(scene, Expansion) else Expansion.of(scene)
    total = len(expansion)
    # by the expansion's index; put in the order of the objects at the end
    kinds = np.full(total, -1, dtype=np.int8)
    every = np.zeros((total, 15))
    classes = np.empty(total, dtype=object)
    things = np.empty(total, dtype=object)
    outlined: dict[int, Rings] = {}
    for index, (name, obj) in enumerate(expansion.written.objects.items()):
        g, t = obj.geometry, obj.transform
        if isinstance(g, ExtrudedPolygon):
            shape = make_polygon(g.outer_m, g.holes_m)
            west, south = shape.ring(0).min(axis=0).tolist()
            east, north = shape.ring(0).max(axis=0).tolist()
            kind = POLYGON
            top = g.top_m
            if g.roof is not None:
                (west, south, _), (east, north, top) = g.extent_m
            half = ((east - west) / 2, (north - south) / 2, (top - g.base_m) / 2)
            offset = ((east + west) / 2, (north + south) / 2, (top + g.base_m) / 2)
            outlined[index] = Rings.of(*(shape.ring(k) for k in range(shape.rings)))
        elif (solid := _solid(g, mesh_bounds)) is not None:
            kind, half, offset = solid
        else:
            continue
        kinds[index] = kind
        every[index] = (*t.translation_m, *t.rotation_deg, *t.scale, *half, *offset)
        classes[index] = obj.semantic_class
        things[index] = obj.group or name
    first = len(expansion.written.objects)
    names = expansion.index_names
    for entry in expansion.entries:
        for number, choice in enumerate(entry.choices):
            chosen = np.flatnonzero(entry.choice == number)
            if not len(chosen) or (solid := _solid(choice.geometry, mesh_bounds)) is None:
                continue
            kind, half, offset = solid
            at = first + chosen
            kinds[at] = kind
            every[at, 0] = entry.x_m[chosen]
            every[at, 1] = entry.y_m[chosen]
            every[at, 2] = entry.z_m[chosen]
            every[at, 5] = entry.heading_deg[chosen]
            every[at, 6:9] = entry.scale[chosen, None]
            every[at, 9:12] = half
            every[at, 12:15] = offset
            classes[at] = choice.semantic_class
            for k in at.tolist():
                things[k] = names[k]
        first += len(entry)

    order = np.array(expansion.order, dtype=np.intp)
    order = order[kinds[order] >= 0]
    data = every[order]
    kind_array = kinds[order]
    local_outlines = {
        k: outlined[index] for k, index in enumerate(order.tolist()) if index in outlined
    }
    kept = tuple(names[index] for index in order.tolist())
    translation, turns, scale = data[:, 0:3], data[:, 3:6], data[:, 6:9]
    half_array = data[:, 9:12] * scale
    rotation = _rotations(turns)
    center = translation + np.einsum("nij,nj->ni", rotation, data[:, 12:15] * scale)

    extent = np.einsum("nij,nj->ni", np.abs(rotation), half_array)
    squared = (rotation * half_array[:, None, :]) ** 2
    sphere = kind_array == SPHERE  # an ellipsoid if scaled unevenly
    extent[sphere] = np.sqrt(squared[sphere].sum(axis=2))
    cylinder = kind_array == CYLINDER
    extent[cylinder] = np.sqrt(squared[cylinder, :, :2].sum(axis=2)) + np.abs(
        rotation[cylinder, :, 2] * half_array[cylinder, 2:3]
    )

    even = np.isclose(half_array[:, 0], half_array[:, 1])
    upright = np.abs(rotation[:, 2, 2]) > 1 - 1e-9
    radius = np.full(len(kept), np.nan)
    is_round = (cylinder & upright & even) | (
        sphere & even & np.isclose(half_array[:, 0], half_array[:, 2])
    )
    radius[is_round] = half_array[is_round, 0]
    outlines = {
        k: Rings(
            to_world(rings.points, rotation[k], scale[k].tolist(), translation[k].tolist()),
            rings.following,
        )
        for k, rings in local_outlines.items()
        if upright[k]
    }
    return Instances(
        kept,
        tuple(classes[order].tolist()),
        kind_array,
        center,
        rotation,
        half_array,
        extent,
        radius,
        tuple(things[order].tolist()),
        translation,
        outlines,
    )
