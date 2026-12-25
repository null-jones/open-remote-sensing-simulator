"""Which objects are near each other, without comparing all pairs."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from orss.scene.footprints import (
    Rings,
    Work,
    boundary_distance,
    quad_boundary_distance,
    quad_shared_area,
    shared_area,
)
from orss.services.geometry.instances import MESH, PLANE, SPHERE, Instances

__all__ = [
    "MAX_CANDIDATES",
    "MAX_FOOTPRINT_WORK",
    "PLANT_TREES_FROM",
    "depths",
    "flat",
    "footprint_of",
    "meeting_footprints",
    "near_pairs",
]

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]

_CIRCLE = np.stack([np.cos(np.arange(32) * np.pi / 16), np.sin(np.arange(32) * np.pi / 16)], axis=1)
MAX_CANDIDATES = 4_000_000
"""Most pairs compared. Beyond it the objects are piled so thickly that only a part is looked
at, which the report says."""
_CHUNK = 200_000
PLANT_TREES_FROM = 20_000
"""Above this many objects, those whose pairs are not wanted are kept in trees of their own,
which are never searched against each other. Below it they are found with the rest and dropped
before any is compared, which keeps the order of the other pairs."""
MAX_FOOTPRINT_WORK = 100_000_000
"""Most work on pairs of outlines (:class:`~orss.scene.footprints.Work`, a few seconds): beyond
it the remaining pairs are not judged, which the report says."""
_PAIR_WORK = 3_000
"""What any pair costs besides its edges."""
_SIGNS = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])


def _classes(radius: FloatArray) -> list[IndexArray]:
    """Objects grouped by size (factors of two), so one large object does not widen every
    search."""
    level = np.floor(np.log2(np.maximum(radius, 1e-3))).astype(np.int64)
    return [np.flatnonzero(level == k) for k in np.unique(level)]


def near_pairs(
    items: Instances, tolerance_m: float, skip: NDArray[np.bool_] | None = None
) -> tuple[IndexArray, IndexArray, int]:
    """Pairs ``(i, j)`` whose footprints' bounding rectangles come within ``tolerance_m``,
    and how many objects were looked at (all of them unless :data:`MAX_CANDIDATES` was
    reached). Two objects that are both in ``skip`` are no pair."""
    count = len(items)
    while True:
        i, j = _pairs(items, count, tolerance_m, skip)
        if i is not None and j is not None:
            return i, j, count
        count //= 2


def _pairs(
    items: Instances, count: int, tolerance_m: float, skip: NDArray[np.bool_] | None
) -> tuple[IndexArray | None, IndexArray | None]:
    xy = items.center[:count, :2]
    half = items.extent[:count, :2]
    radius = half.max(axis=1, initial=0.0)
    groups = _classes(radius) if count else []
    skipped = [False] * len(groups)
    if skip is not None and len(items) > PLANT_TREES_FROM:
        parts = [(g[skip[g] == is_skipped], is_skipped) for g in groups for is_skipped in (0, 1)]
        groups = [g for g, _ in parts if len(g)]
        skipped = [bool(is_skipped) for g, is_skipped in parts if len(g)]
    trees = [cKDTree(xy[g]) for g in groups]
    found_i: list[IndexArray] = [np.empty(0, dtype=np.intp)]
    found_j: list[IndexArray] = [np.empty(0, dtype=np.intp)]
    candidates = 0
    for a in range(len(groups)):
        for b in range(a, len(groups)):
            if skipped[a] and skipped[b]:
                continue
            reach = float(radius[groups[a]].max() + radius[groups[b]].max() + tolerance_m)
            candidates += int(trees[a].count_neighbors(trees[b], reach, p=np.inf))
            if candidates > MAX_CANDIDATES * (2 if a == b else 1) and count > 1000:
                return None, None
            near = trees[a].sparse_distance_matrix(trees[b], reach, p=np.inf, output_type="ndarray")
            i, j = groups[a][near["i"]], groups[b][near["j"]]
            keep = (i < j) if a == b else np.ones(len(i), dtype=bool)
            if skip is not None:
                keep &= ~(skip[i] & skip[j])
            i, j = i[keep], j[keep]
            keep = np.all(np.abs(xy[i] - xy[j]) <= half[i] + half[j] + tolerance_m, axis=1)
            found_i.append(i[keep])
            found_j.append(j[keep])
    return np.concatenate(found_i), np.concatenate(found_j)


def _separating_axes(items: Instances, i: IndexArray, j: IndexArray) -> FloatArray:
    """Penetration depth of oriented boxes by the separating-axis test: the least distance one
    must move to come apart (negative: they are apart)."""
    a, b = items.rotation[i], items.rotation[j]
    columns_a, columns_b = np.swapaxes(a, 1, 2), np.swapaxes(b, 1, 2)  # (n, 3 axes, 3)
    cross = np.cross(columns_a[:, :, None, :], columns_b[:, None, :, :]).reshape(len(i), 9, 3)
    axes = np.concatenate([columns_a, columns_b, cross], axis=1)  # (n, 15, 3)
    length = np.linalg.norm(axes, axis=2)
    usable = length > 1e-6  # parallel edges give no axis
    axes = axes / np.where(usable, length, 1.0)[:, :, None]
    reach_a = np.abs(np.einsum("nkd,nda->nka", axes, a)) @ items.half[i][:, :, None]
    reach_b = np.abs(np.einsum("nkd,nda->nka", axes, b)) @ items.half[j][:, :, None]
    centres = np.abs(np.einsum("nkd,nd->nk", axes, items.center[i] - items.center[j]))
    # The least translation, which for a box inside another is not the overlap of projections.
    overlap = reach_a[:, :, 0] + reach_b[:, :, 0] - centres
    overlap[~usable] = np.inf
    return np.asarray(overlap.min(axis=1), dtype=np.float64)


def depths(items: Instances, i: IndexArray, j: IndexArray, tolerance_m: float) -> FloatArray:
    """How far each pair reaches into each other, in metres; below ``-tolerance_m`` the value
    only says that they are apart. Spheres and upright cylinders among themselves are exact."""
    low, high = items.low, items.high
    world = np.minimum(high[i], high[j]) - np.maximum(low[i], low[j])
    result = np.asarray(world.min(axis=1), dtype=np.float64)
    near = result >= -tolerance_m
    # World-aligned boxes are their own separating axes; so are flat meshes for this purpose.
    turned = np.abs(np.abs(items.rotation).max(axis=2) - 1).max(axis=1) > 1e-9
    round_pair = ~np.isnan(items.round_radius[i]) & ~np.isnan(items.round_radius[j])
    general = np.flatnonzero(near & (turned[i] | turned[j]) & ~round_pair)
    for start in range(0, len(general), _CHUNK):
        part = general[start : start + _CHUNK]
        result[part] = _separating_axes(items, i[part], j[part])
    ri, rj = items.round_radius[i], items.round_radius[j]
    rounds = np.flatnonzero(near & round_pair)
    if len(rounds):
        a, b = i[rounds], j[rounds]
        flat = np.hypot(*(items.center[a, :2] - items.center[b, :2]).T)
        both = (items.kind[a] == SPHERE) & (items.kind[b] == SPHERE)
        full = np.linalg.norm(items.center[a] - items.center[b], axis=1)
        upright = np.minimum(ri[rounds] + rj[rounds] - flat, world[rounds, 2])
        result[rounds] = np.where(both, ri[rounds] + rj[rounds] - full, upright)
    # An axis-aligned box inside another: the least translation exceeds the shared extent.
    inside = np.flatnonzero(near & ~(turned[i] | turned[j]) & ~round_pair)
    if len(inside):
        a, b = i[inside], j[inside]
        push = np.minimum(high[a] - low[b], high[b] - low[a])
        result[inside] = push.min(axis=1)
    return result


def footprint_of(items: Instances, k: int) -> Rings:
    """The ground under object ``k``: its outline if it has one, a circle for a sphere or an
    upright cylinder, else the convex hull of its box seen from above."""
    found = items.outlines.get(k)
    if found is not None:
        return found
    radius = items.round_radius[k]
    if not np.isnan(radius):
        return Rings.of(items.center[k, :2] + radius * _CIRCLE)
    local = _SIGNS * items.half[k]
    return Rings.of(_hull(items.center[k, :2] + local @ items.rotation[k, :2].T))


def _hull(points: FloatArray) -> FloatArray:
    """Convex hull, counter-clockwise (monotone chain)."""
    ordered = sorted(set(map(tuple, np.round(points, 9).tolist())))
    if len(ordered) < 3:
        return np.array(ordered * 3)[:3]

    def half(sequence: list[tuple[float, ...]]) -> list[tuple[float, ...]]:
        out: list[tuple[float, ...]] = []
        for p in sequence:
            while len(out) > 1:
                (ax, ay), (bx, by) = out[-2], out[-1]
                if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) > 0:
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


def _quad(rings: Rings) -> FloatArray | None:
    """The corners of a convex four-corner footprint, counter-clockwise."""
    p = rings.points
    if len(p) != 4 or not np.array_equal(rings.following, (1, 2, 3, 0)):
        return None
    e = rings.ends - p
    if not (np.sum(e * e, axis=1) > 0).all():
        return None
    turn = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
    if (turn > 0).all():
        return p
    return p[::-1] if (turn < 0).all() else None


def meeting_footprints(
    items: Instances, i: IndexArray, j: IndexArray, reach: FloatArray, tolerance_m: float
) -> tuple[IndexArray, IndexArray, FloatArray, FloatArray, int]:
    """Judge the pairs with an outline by the ground they cover, not by their boxes.

    Returns ``(i, j, reach, shared_m2, unjudged)``. Pairs with an outline whose footprints are
    farther apart than ``tolerance_m`` are dropped (a car in the yard of an L); for the others
    ``reach`` becomes the shared height and ``shared_m2`` the shared ground area. Pairs
    without an outline are unchanged, with ``shared_m2`` NaN. Once
    :data:`MAX_FOOTPRINT_WORK` is used up the remaining ``unjudged`` pairs keep their
    ``reach`` with ``shared_m2`` 0: they can carry each other but are not called overlapping.
    """
    reach = reach.copy()
    shared = np.full(len(i), np.nan)
    keep = np.ones(len(i), bool)
    unjudged = 0
    if items.outlines:
        outlined = np.zeros(len(items), bool)
        outlined[list(items.outlines)] = True
        low, high = items.low[:, 2], items.high[:, 2]
        height = np.minimum(high[i], high[j]) - np.maximum(low[i], low[j])
        chosen = np.flatnonzero((outlined[i] | outlined[j]) & (reach >= -tolerance_m))
        cache = {int(k): footprint_of(items, int(k)) for k in np.union1d(i[chosen], j[chosen])}
        corners = np.zeros((len(items), 4, 2))
        quad = np.zeros(len(items), bool)
        for k, rings in cache.items():
            found = _quad(rings)
            if found is not None:
                corners[k], quad[k] = found, True

        # pairs of simple shapes (most buildings of a town) all at once
        simple = chosen[quad[i[chosen]] & quad[j[chosen]]]
        for start in range(0, len(simple), _CHUNK // 8):
            part = simple[start : start + _CHUNK // 8]
            a, b = corners[i[part]], corners[j[part]]
            area = quad_shared_area(a, b)
            area[area < 1e-9] = 0.0
            meets = (area > 0) | (quad_boundary_distance(a, b) <= tolerance_m)
            keep[part] = meets
            shared[part[meets]], reach[part[meets]] = area[meets], height[part[meets]]

        work = Work(MAX_FOOTPRINT_WORK)
        for n in chosen[~(quad[i[chosen]] & quad[j[chosen]])].tolist():
            one, two = cache[int(i[n])], cache[int(j[n])]
            apart = np.maximum(
                two.points.min(axis=0) - one.points.max(axis=0),
                one.points.min(axis=0) - two.points.max(axis=0),
            )
            if apart.max() > tolerance_m:
                keep[n] = False
                continue
            both = shared_area(one, two, work) if work.spend(_PAIR_WORK) else float("nan")
            if both == 0 and not work.spend(len(one.points) * len(two.points)):
                both = float("nan")
            if np.isnan(both):
                shared[n], unjudged = 0.0, unjudged + 1
            elif both > 0 or boundary_distance(one, two) <= tolerance_m:
                shared[n], reach[n] = both, height[n]
            else:
                keep[n] = False
    return i[keep], j[keep], reach[keep], shared[keep], unjudged


def flat(items: Instances) -> NDArray[np.bool_]:
    """Planes and meshes flatter than 1 cm: painted patches, which nothing collides with."""
    return np.asarray(
        (items.kind == PLANE) | ((items.kind == MESH) & (items.half[:, 2] < 0.005)), dtype=bool
    )
