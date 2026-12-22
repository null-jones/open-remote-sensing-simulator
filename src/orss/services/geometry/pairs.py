"""Which objects are near each other, without comparing all pairs."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from orss.services.geometry.instances import MESH, PLANE, SPHERE, Instances

__all__ = ["MAX_CANDIDATES", "depths", "flat", "near_pairs"]

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]

MAX_CANDIDATES = 4_000_000
"""Most pairs compared. Beyond it the objects are piled so thickly that only a part is looked
at, which the report says."""
_CHUNK = 200_000


def _classes(radius: FloatArray) -> list[IndexArray]:
    """Objects grouped by size (factors of two), so one large object does not widen every
    search."""
    level = np.floor(np.log2(np.maximum(radius, 1e-3))).astype(np.int64)
    return [np.flatnonzero(level == k) for k in np.unique(level)]


def near_pairs(items: Instances, tolerance_m: float) -> tuple[IndexArray, IndexArray, int]:
    """Pairs ``(i, j)`` whose footprints' bounding rectangles come within ``tolerance_m``,
    and how many objects were looked at (all of them unless :data:`MAX_CANDIDATES` was
    reached)."""
    count = len(items)
    while True:
        i, j = _pairs(items, count, tolerance_m)
        if i is not None and j is not None:
            return i, j, count
        count //= 2


def _pairs(
    items: Instances, count: int, tolerance_m: float
) -> tuple[IndexArray | None, IndexArray | None]:
    xy = items.center[:count, :2]
    half = items.extent[:count, :2]
    radius = half.max(axis=1, initial=0.0)
    groups = _classes(radius) if count else []
    trees = [cKDTree(xy[g]) for g in groups]
    found_i: list[IndexArray] = [np.empty(0, dtype=np.intp)]
    found_j: list[IndexArray] = [np.empty(0, dtype=np.intp)]
    candidates = 0
    for a in range(len(groups)):
        for b in range(a, len(groups)):
            reach = float(radius[groups[a]].max() + radius[groups[b]].max() + tolerance_m)
            candidates += int(trees[a].count_neighbors(trees[b], reach, p=np.inf))
            if candidates > MAX_CANDIDATES * (2 if a == b else 1) and count > 1000:
                return None, None
            near = trees[a].sparse_distance_matrix(trees[b], reach, p=np.inf, output_type="ndarray")
            i, j = groups[a][near["i"]], groups[b][near["j"]]
            keep = (i < j) if a == b else np.ones(len(i), dtype=bool)
            keep &= np.all(np.abs(xy[i] - xy[j]) <= half[i] + half[j] + tolerance_m, axis=1)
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


def flat(items: Instances) -> NDArray[np.bool_]:
    """Planes and meshes flatter than 1 cm: painted patches, which nothing collides with."""
    return np.asarray(
        (items.kind == PLANE) | ((items.kind == MESH) & (items.half[:, 2] < 0.005)), dtype=bool
    )
