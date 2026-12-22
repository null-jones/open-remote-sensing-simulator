"""How much two car park (or other) layouts share, whatever their shift and turn.

A dataset must not show a val or test layout that it trained on. Names and sizes do not say
whether two layouts are the same, so this compares where the bays lie.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["bay_overlap"]

_ANGLE_STEP_RAD = math.radians(0.5)


def _outline(polygon: ArrayLike) -> NDArray[np.float64]:
    out = np.asarray(polygon, np.float64)
    if out.ndim != 2 or out.shape[0] < 3 or out.shape[1] != 2:
        raise ValueError("a bay is a polygon of at least 3 (x, y) vertices")
    return out


def _same(a: NDArray[np.float64], b: NDArray[np.float64], tol_m: float) -> bool:
    """Whether every vertex of each polygon has one of the other within ``tol_m``."""
    apart = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return bool(apart.min(axis=1).max() <= tol_m and apart.min(axis=0).max() <= tol_m)


def bay_overlap(a: Sequence[ArrayLike], b: Sequence[ArrayLike], tol_m: float = 0.1) -> float:
    """The share of the bays of ``a`` that lie on a bay of ``b``, at the best rigid motion.

    Each bay is a polygon, ``(n, 2)`` vertices in metres in any order around it. A motion is a
    turn and a shift (no mirroring); a bay of ``a`` lies on one of ``b`` if every vertex of
    either is within ``tol_m`` of a vertex of the other. The motions tried are those that lay
    some edge of an ``a`` bay along an edge of a ``b`` bay with the two centres together, so
    that bays at any angle are compared. ``bay_overlap(a, b)`` and ``bay_overlap(b, a)``
    differ when the layouts differ in size.

    Returns:
        A share from 0 to 1.

    Raises:
        ValueError: no bays, or a bay that is not a polygon.
    """
    ours, theirs = [_outline(p) for p in a], [_outline(p) for p in b]
    if not ours or not theirs:
        raise ValueError("both layouts need at least one bay")
    centres_a = [p.mean(axis=0) for p in ours]
    centres_b = [p.mean(axis=0) for p in theirs]
    votes: dict[tuple[int, int, int], set[int]] = {}
    motions: dict[tuple[int, int, int], tuple[float, NDArray[np.float64]]] = {}
    for j, (q, to) in enumerate(zip(theirs, centres_b, strict=True)):
        edges = np.roll(q, -1, axis=0) - q
        headings = np.arctan2(edges[:, 1], edges[:, 0])
        lengths = np.linalg.norm(edges, axis=1)
        for i, (p, at) in enumerate(zip(ours, centres_a, strict=True)):
            if len(p) != len(q):
                continue
            edge = p[1] - p[0]
            for k in np.flatnonzero(np.abs(lengths - np.linalg.norm(edge)) <= 2 * tol_m):
                turn = float(headings[k] - math.atan2(edge[1], edge[0])) % (2 * math.pi)
                c, s = math.cos(turn), math.sin(turn)
                rotation = np.array([[c, -s], [s, c]])
                if not _same((p - at) @ rotation.T, theirs[j] - to, tol_m):
                    continue
                shift = to - rotation @ at
                key = (
                    round(turn / _ANGLE_STEP_RAD) % round(2 * math.pi / _ANGLE_STEP_RAD),
                    round(float(shift[0]) / tol_m),
                    round(float(shift[1]) / tol_m),
                )
                votes.setdefault(key, set()).add(i)
                motions.setdefault(key, (turn, shift))
    best = 0
    # the most voted motions, each then counted exactly (votes can split between neighbouring keys)
    for key in sorted(votes, key=lambda k: -len(votes[k]))[:20]:
        turn, shift = motions[key]
        c, s = math.cos(turn), math.sin(turn)
        rotation = np.array([[c, -s], [s, c]])
        moved = [p @ rotation.T + shift for p in ours]
        found = 0
        for p in moved:
            centre = p.mean(axis=0)
            found += any(
                len(p) == len(q) and math.dist(centre, to) <= tol_m and _same(p, q, tol_m)
                for q, to in zip(theirs, centres_b, strict=True)
            )
        best = max(best, found)
    return best / len(ours)
