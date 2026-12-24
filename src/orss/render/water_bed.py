"""The shape of the water's bed: level zones, a sloping rest and the walls between them and at
the outline (ADR-0009, sections 1.4 and 4; WP-8.9a).

The bed is one function of the place seen from above, ``D(x, y)``, the depth below the water
level, m: 0 outside the outline (the bank), the depth of a zone inside it, and elsewhere the
rest, which is level or a plane

    D(x, y) = depth_m + tan(slope) * ((x, y) - at) . (sin(azimuth), cos(azimuth)),

``azimuth`` the compass direction (clockwise from north) towards which it gets deeper. What is
below the bed is solid. A ray under the water stops at the first place where it is as deep as
the bed: on the bed itself, or, where it crosses into a part whose bed is above it, on the
upright wall along that edge. The walls are never listed: they are what this rule meets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from orss.scene.surface.areas import InsideAreas

if TYPE_CHECKING:
    from orss.render.water import Water

__all__ = ["Bed", "Hit", "Slope", "bed_of"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

#: lengths below this are none, m: far below anything drawn, far above float64 rounding at the
#: size of a scene
_NONE_M = 1e-9
#: how far off a wall the sun's ray from a point on it starts, into the water, m
_OFF_WALL_M = 1e-6
#: how much deeper than the bed a point may be and still be in the water, m: a point of the bed
#: itself, as float64 rounds it
_ON_BED_M = 1e-7
#: cells along the longer side of the grid of clearances
_CELLS = 128
#: cells times edges beyond which the cells are fewer: the grid then takes about a second
_CELL_EDGES = 20_000_000
#: ray and edge pairs compared at a time
_PAIRS = 1_000_000


@dataclass(frozen=True)
class Slope:
    """A sloping rest of the bed: its depth is that of the last zone at :attr:`at_m`.

    Attributes:
        at_m: ``(east, north)`` where the depth is the zone's ``depth_m``, metres.
        slope_deg: of the plane against the level, 0 to 45 degrees.
        down_toward_deg: compass direction (clockwise from north) in which it gets deeper.
    """

    at_m: tuple[float, float]
    slope_deg: float
    down_toward_deg: float

    @property
    def gradient(self) -> FloatArray:
        """``(east, north)``: how much deeper the bed is per metre that way."""
        azimuth = np.radians(self.down_toward_deg)
        towards = np.array([np.sin(azimuth), np.cos(azimuth)])
        out: FloatArray = np.tan(np.radians(self.slope_deg)) * towards
        return out


class Hit(NamedTuple):
    """Where rays meet the bed.

    Attributes:
        depth_m: ``(n,)``, below the water level.
        material: ``(n,)``, of the bed or the wall there.
        normal: ``(n, 3)``, unit, out of the solid: up for a level bed, level for a wall.
        wall: ``(n,)``, whether it is a wall.
    """

    depth_m: FloatArray
    material: IntArray
    normal: FloatArray
    wall: BoolArray


class _Intervals(NamedTuple):
    """The stretches of rays between the edges they cross, in order along each ray."""

    ray: IntArray
    start: FloatArray
    end: FloatArray
    #: the edge crossed at the start; -1 for the first stretch
    edge: IntArray
    #: -1 outside the water, else the number of the zone (the last: the rest)
    region: IntArray


class Bed:
    """The bed of a water body, ready for rays. All places are in world metres."""

    def __init__(
        self,
        zones: Sequence[tuple[float, int, InsideAreas | None]],
        outline: InsideAreas | None,
        slope: Slope | None,
        wall_material: int | None,
    ) -> None:
        """``zones`` are ``(depth_m, material, areas)``, the last without areas: the rest."""
        self._outline = outline
        self._zones = list(zones)
        self._depth = np.array([z[0] for z in zones], np.float64)
        self._material = np.array([z[1] for z in zones], np.int64)
        self._wall_material = wall_material
        self.slope = slope if slope is not None and slope.slope_deg > 0 else None
        self._gradient = np.zeros(2) if self.slope is None else self.slope.gradient
        rings = []
        for areas in (outline, *(z[2] for z in self._zones)):
            if areas is not None:
                for outer, holes in areas.areas:
                    rings += [np.asarray(r, np.float64) for r in (outer, *holes)]
        a = np.concatenate(rings) if rings else np.empty((0, 2))
        b = np.concatenate([np.roll(r, -1, axis=0) for r in rings]) if rings else a
        keep = np.any(a != b, axis=1)
        self._a, self._b = a[keep], b[keep]
        deepest = float(self._depth.max())
        if self.slope is not None:
            assert outline is not None  # noqa: S101 - checked by Water
            corners = np.concatenate([np.asarray(o, np.float64) for o, _ in outline.areas])
            deepest = max(deepest, float(self._plane(corners).max()))
        #: no place of the bed is deeper, m
        self.deepest_m = deepest

    @property
    def walled(self) -> bool:
        """Whether the bed has walls or is tilted: whether a normal can be other than up."""
        return len(self._a) > 0

    @cached_property
    def _grid(self) -> tuple[FloatArray, float, FloatArray, IntArray]:
        """``(origin, cell, clearance, region)`` of a grid over the edges: from anywhere in a
        cell no edge is nearer than its clearance, m (negative: an edge may cross the cell),
        and where it is above 0 the whole cell is of one region."""
        low = np.minimum(self._a, self._b).min(axis=0)
        high = np.maximum(self._a, self._b).max(axis=0)
        along_longer = int(np.clip(np.sqrt(_CELL_EDGES / len(self._a)), 16, _CELLS))
        cell = max(float((high - low).max()) / along_longer, 1e-3)
        count = np.maximum(np.ceil((high - low) / cell).astype(np.int64), 1)
        x, y = (low[k] + cell * (np.arange(count[k]) + 0.5) for k in (0, 1))
        centres = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
        along = self._b - self._a
        squared = np.sum(along**2, axis=1)
        nearest = np.empty(len(centres))
        rows = max(_PAIRS // len(self._a), 1)
        for first in range(0, len(centres), rows):
            to = centres[first : first + rows, None, :] - self._a[None]
            t = np.clip(np.sum(to * along, axis=2) / squared, 0.0, 1.0)
            apart = np.linalg.norm(to - t[..., None] * along, axis=2)
            nearest[first : first + rows] = apart.min(axis=1)
        clearance = nearest - cell * np.sqrt(0.5) - _OFF_WALL_M
        shape = (int(count[0]), int(count[1]))
        return low, cell, clearance.reshape(shape), self._region(centres).reshape(shape)

    def _clear(self, xy_m: FloatArray) -> tuple[FloatArray, IntArray]:
        """``(clearance, region)`` at ``xy_m``: no edge is nearer than the clearance, m, and
        within it the region is the one given (-1: beside the water, or not known)."""
        if not len(self._a):
            return np.full(len(xy_m), np.inf), np.full(len(xy_m), len(self._zones) - 1)
        low, cell, clearance, region = self._grid
        at = np.floor((xy_m - low) / cell).astype(np.int64)
        inside = np.all((at >= 0) & (at < clearance.shape), axis=1)
        out, found = np.full(len(xy_m), -1.0), np.full(len(xy_m), -1, np.int64)
        i, j = at[inside, 0], at[inside, 1]
        out[inside], found[inside] = clearance[i, j], region[i, j]
        return out, found

    def _plane(self, xy_m: FloatArray) -> FloatArray:
        """The depth of the rest of the bed at ``xy_m``, m."""
        if self.slope is None:
            return np.full(len(xy_m), self._depth[-1])
        out: FloatArray = self._depth[-1] + (xy_m - self.slope.at_m) @ self._gradient
        return out

    def _region(self, xy_m: FloatArray) -> IntArray:
        rest = len(self._zones) - 1
        region = np.full(len(xy_m), rest, np.int64)
        free = np.ones(len(xy_m), bool)
        if self._outline is not None:
            free = self._outline.evaluate(xy_m) > 0
            region[~free] = -1
        order = np.argsort(self._depth[:rest], kind="stable")
        for k in order:
            at = np.flatnonzero(free)
            areas = self._zones[k][2]
            assert areas is not None  # noqa: S101 - checked by Water
            hit = at[areas.evaluate(xy_m[at]) > 0]
            region[hit], free[hit] = k, False
        return region

    def _crossings(
        self, start: FloatArray, step: FloatArray, length: float
    ) -> tuple[IntArray, FloatArray, IntArray]:
        """``(ray, t, edge)`` of every crossing of ``start + t step``, ``0 < t < length``, with
        an edge."""
        empty = np.empty(0, np.int64), np.empty(0), np.empty(0, np.int64)
        if not len(self._a) or not len(start):
            return empty
        reach = float(np.max(np.abs(step))) * length + _NONE_M
        low, high = np.minimum(self._a, self._b), np.maximum(self._a, self._b)
        # rays near each other share the edges that any of them can reach
        cell = max(reach, float(np.ptp(start, axis=0).max()) / 32, 1e-3)
        keys = np.floor(start / cell).astype(np.int64)
        _, group = np.unique(keys[:, 0] * 2**32 + keys[:, 1], return_inverse=True)
        group = group.ravel()
        order = np.argsort(group, kind="stable")
        ends = np.cumsum(np.bincount(group))
        found: list[tuple[IntArray, FloatArray, IntArray]] = [empty]
        first = 0
        for last in ends.tolist():
            rays = order[first:last]
            first = last
            box_low = start[rays].min(axis=0) - reach
            box_high = start[rays].max(axis=0) + reach
            edges = np.flatnonzero(np.all((high >= box_low) & (low <= box_high), axis=1))
            if not len(edges):
                continue
            rows = max(_PAIRS // len(edges), 1)
            for at in range(0, len(rays), rows):
                part = rays[at : at + rows]
                h = step[part][:, None, :]
                e = (self._b - self._a)[edges][None, :, :]
                to = self._a[edges][None, :, :] - start[part][:, None, :]
                denom = h[..., 0] * e[..., 1] - h[..., 1] * e[..., 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (to[..., 0] * e[..., 1] - to[..., 1] * e[..., 0]) / denom
                    u = (to[..., 0] * h[..., 1] - to[..., 1] * h[..., 0]) / denom
                # a ray at a corner meets one of the two edges, whatever the rounding
                on = (u >= -_NONE_M) & (u <= 1 + _NONE_M)
                i, j = np.nonzero((denom != 0) & (t > 0) & (t < length) & on)
                found.append((part[i], t[i, j], edges[j]))
        return (
            np.concatenate([f[0] for f in found]),
            np.concatenate([f[1] for f in found]),
            np.concatenate([f[2] for f in found]),
        )

    def _intervals(self, start: FloatArray, step: FloatArray, length: FloatArray) -> _Intervals:
        """The stretches of ``start + t step``, ``0 <= t <= length``. The last stretch of a ray
        ends at its length."""
        n = len(start)
        longest = float(length.max()) if n else 0.0
        ray, t, edge = self._crossings(start, step, longest)
        near = t < length[ray]
        ray, t, edge = ray[near], t[near], edge[near]
        ray = np.concatenate([np.arange(n), ray])
        t = np.concatenate([np.zeros(n), t])
        edge = np.concatenate([np.full(n, -1), edge])
        order = np.lexsort((t, ray))
        ray, t, edge = ray[order], t[order], edge[order]
        end = np.empty_like(t)
        if len(t):
            end[:-1] = t[1:]
            last = np.concatenate([ray[1:] != ray[:-1], [True]])
            end[last] = length[ray[last]]
        # a stretch of no length is none: two edges drawn on each other
        keep = (end - t > _NONE_M) | (edge < 0)
        ray, t, end, edge = ray[keep], t[keep], end[keep], edge[keep]
        middle = start[ray] + step[ray] * ((t + end) / 2)[:, None]
        return _Intervals(ray, t, end, edge, self._region(middle))

    def vertical(self, xy_m: FloatArray) -> Hit:
        """The bed straight below the places ``xy_m`` ``(n, 2)``: depth 0 outside the water."""
        region = self._region(xy_m)
        here = np.maximum(region, 0)
        depth = np.where(region >= 0, self._depth[here], 0.0)
        normal = np.zeros((len(xy_m), 3))
        normal[:, 2] = 1.0
        if self.slope is not None:
            sloped = region == len(self._zones) - 1
            depth[sloped] = np.maximum(self._plane(xy_m[sloped]), 0.0)
            up = np.array([*self._gradient, 1.0])
            normal[sloped] = up / np.linalg.norm(up)
        return Hit(depth, self._material[here], normal, np.zeros(len(xy_m), bool))

    def walls(self, pieces: int = 64) -> list[tuple[FloatArray, FloatArray, FloatArray, int, int]]:
        """The upright walls for drawing them: ``(ends (2, 2), top (2,), bottom (2,),
        shallower, deeper)`` of each stretch of edge whose two sides differ in depth, depths in
        m at its two ends, the sides as the number of their zone (-1: outside the water). Each
        edge is looked at in ``pieces``, and neighbouring pieces with the same two sides are one
        stretch; a change of side within a piece is missed."""
        if not len(self._a):
            return []
        along = self._b - self._a
        normal = np.stack([-along[:, 1], along[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        share = np.linspace(0.0, 1.0, pieces + 1)
        middles = self._a[:, None] + along[:, None] * ((share[1:] + share[:-1]) / 2)[:, None]
        rows = max(_PAIRS // len(self._a), 1)  # places at a time, so that memory is bounded
        sides = []
        for sign in (1.0, -1.0):
            at = (middles + sign * _OFF_WALL_M * normal[:, None]).reshape(-1, 2)
            parts = [self._region(at[i : i + rows]) for i in range(0, len(at), rows)]
            sides.append(np.concatenate(parts).reshape(len(self._a), pieces))
        done: set[tuple[tuple[float, ...], ...]] = set()
        found = []
        for edge, (first, second) in enumerate(zip(*sides, strict=True)):
            a = self._a[edge]
            turns = np.flatnonzero((np.diff(first) != 0) | (np.diff(second) != 0)) + 1
            for low, high in pairwise([0, *turns.tolist(), pieces]):
                one, two = int(first[low]), int(second[low])
                if one == two:
                    continue
                ends = a + along[edge] * share[[low, high]][:, None]
                # the same stretch may be drawn by two rings
                key = tuple(sorted(tuple(np.round(p, 6).tolist()) for p in ends))
                if key in done:
                    continue
                done.add(key)
                depths = []
                for side in (one, two):
                    if side < 0:
                        deep = np.zeros(2)
                    elif side == len(self._zones) - 1:
                        deep = np.maximum(self._plane(ends), 0.0)
                    else:
                        deep = np.full(2, self._depth[side])
                    depths.append((deep, side))
                depths.sort(key=lambda d: float(d[0].sum()))
                (top, shallower), (bottom, deeper) = depths
                if np.any(bottom - top > _NONE_M):
                    found.append((ends, top, bottom, shallower, deeper))
        return found

    def cast(self, start_xy_m: FloatArray, step_xy: FloatArray) -> Hit:
        """Where rays that enter the water at ``start_xy_m`` ``(n, 2)`` first meet the bed or a
        wall. ``step_xy`` ``(n, 2)``: metres along east and north per metre of depth (0: straight
        down). The entry places are in the water."""
        n = len(start_xy_m)
        if not n:
            return Hit(np.empty(0), np.empty(0, np.int64), np.empty((0, 3)), np.empty(0, bool))
        # a ray farther from every edge than it travels before its own level bed meets that bed
        clearance, region = self._clear(start_xy_m)
        level_bed = region >= 0
        if self.slope is not None:
            level_bed &= region != len(self._zones) - 1
        depth = self._depth[np.maximum(region, 0)]
        far = level_bed & (np.hypot(step_xy[:, 0], step_xy[:, 1]) * depth < clearance)
        material = self._material[np.maximum(region, 0)]
        normal = np.zeros((n, 3))
        normal[:, 2] = 1.0
        wall = np.zeros(n, bool)
        near = np.flatnonzero(~far)
        if len(near):
            found = self._march(start_xy_m[near], step_xy[near])
            depth[near], material[near] = found.depth_m, found.material
            normal[near], wall[near] = found.normal, found.wall
        return Hit(depth, material, normal, wall)

    def _march(self, start_xy_m: FloatArray, step_xy: FloatArray) -> Hit:
        """:meth:`cast`, stretch by stretch between the edges."""
        n = len(start_xy_m)
        # deeper than any part of the bed, every ray has met it or left the water
        length = self.deepest_m * (1.0 + 1e-6) + 1e-3
        at = self._intervals(start_xy_m, step_xy, np.full(n, length))
        region, s, e = at.region, at.start, at.end
        last = np.concatenate([at.ray[1:] != at.ray[:-1], [True]])
        level = np.where(region >= 0, self._depth[np.maximum(region, 0)], 0.0)
        plane = region == len(self._zones) - 1
        sloped = plane if self.slope is not None else np.zeros_like(plane)
        # where in the stretch the ray is as deep as the bed: at its start (a wall, or a bed
        # met exactly there), or further on
        here = level.copy()
        grows = np.zeros(len(s))
        if sloped.any():
            grows[sloped] = step_xy[at.ray[sloped]] @ self._gradient
            here[sloped] = self._plane(start_xy_m[at.ray[sloped]])
        under = s - (here + grows * s)
        with np.errstate(divide="ignore", invalid="ignore"):
            meets = np.where(grows < 1.0, here / (1.0 - grows), np.inf)
        wall = under > _NONE_M
        hit = wall | (under >= -_NONE_M) | (meets <= e) | (last & ~sloped)
        depth = np.where(under >= -_NONE_M, s, meets)
        which = np.flatnonzero(hit)
        ray, first = np.unique(at.ray[which], return_index=True)
        assert len(ray) == n  # noqa: S101 - deeper than the deepest, a ray has met something
        row = which[first]
        entered = region[row]
        # out of the water: the wall of the part that the ray was in
        before = np.maximum(row - 1, 0)
        was = np.where(at.ray[before] == ray, region[before], -1)  # -1: the rest
        material_region = np.where(entered < 0, was, entered)
        material = self._material[material_region]
        is_wall = wall[row]
        if self._wall_material is not None:
            material = np.where(is_wall, self._wall_material, material)
        normal = np.zeros((n, 3))
        normal[:, 2] = 1.0
        tilted = np.flatnonzero(~is_wall & sloped[row])
        if len(tilted):
            up = np.array([*self._gradient, 1.0])
            normal[tilted] = up / np.linalg.norm(up)
        upright = np.flatnonzero(is_wall)
        if len(upright):
            edge = at.edge[row[upright]]
            along = self._b[edge] - self._a[edge]
            across = np.stack([-along[:, 1], along[:, 0]], axis=1)
            across /= np.linalg.norm(across, axis=1, keepdims=True)
            # it faces the side the ray comes from
            facing = -np.sign(np.sum(across * step_xy[upright], axis=1))
            normal[upright, :2] = across * facing[:, None]
            normal[upright, 2] = 0.0
        return Hit(depth[row], material, normal, is_wall)

    def blocked(
        self, start_xy_m: FloatArray, depth_m: FloatArray, normal: FloatArray, step_xy: FloatArray
    ) -> BoolArray:
        """Whether the bed or a wall stands between points of the bed (``start_xy_m``,
        ``depth_m``, their ``normal``) and the surface, along ``step_xy`` ``(2,)``: metres along
        east and north per metre risen (towards the sun in the water)."""
        n = len(start_xy_m)
        start = start_xy_m + _OFF_WALL_M * normal[:, :2] * (normal[:, 2:] == 0.0)
        # a ray that rises to the surface before it is near any edge is free
        clearance, known = self._clear(start)
        free = (known >= 0) & (np.hypot(*step_xy) * np.maximum(depth_m, 0.0) < clearance)
        if self.slope is not None:
            free &= known != len(self._zones) - 1
        out = np.zeros(n, bool)
        near = np.flatnonzero(~free)
        start, depth_m = start[near], depth_m[near]
        steps = np.broadcast_to(step_xy, (len(near), 2))
        at = self._intervals(start, steps, np.maximum(depth_m, 0.0))
        region, s, e = at.region, at.start, at.end
        floor = np.where(region >= 0, self._depth[np.maximum(region, 0)], 0.0)
        over = depth_m[at.ray] - s - floor
        if self.slope is not None:
            sloped = np.flatnonzero(region == len(self._zones) - 1)
            ray = at.ray[sloped]
            here = self._plane(start[ray])
            grows = float(step_xy @ self._gradient)
            over[sloped] = np.maximum(
                depth_m[ray] - s[sloped] - here - grows * s[sloped],
                depth_m[ray] - e[sloped] - here - grows * e[sloped],
            )
        out[near[at.ray[(over > _ON_BED_M) & (e - s > _NONE_M)]]] = True
        return out


def bed_of(water: Water) -> Bed:
    """The bed of ``water``."""
    return Bed(
        [(z.depth_m, z.material, z.areas) for z in water.bottom],
        water.outline,
        water.slope,
        water.wall_material,
    )
