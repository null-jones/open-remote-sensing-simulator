"""Wavelength ranges: validating, merging and subtracting ``(low_nm, high_nm)`` pairs, the grid
points a range needs, and the runs of a mask as ranges. Used by the per-run view."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.errors import InvalidRunRequestError

__all__ = [
    "OVERLAP_TOL_NM",
    "mask_to_ranges",
    "merge_ranges",
    "node_mask",
    "parse_pair",
    "parse_ranges",
    "subtract_ranges",
    "unit_hint",
]

#: Overlap shorter than this (nm) between a grid bin and a needed range does not count; a needed
#: range narrower than this cannot be told from a rounding error and is refused.
OVERLAP_TOL_NM: Final = 1e-6


def unit_hint(low: float, high: float) -> str:
    """A sentence to append to a range error if the numbers look like micrometres (every value
    below 50, where a nanometre range for a remote-sensing sensor would be in the hundreds), else
    the empty string."""
    if 0.0 < low < high <= 50.0:
        return (
            f" These look like micrometres: wavelengths are in nanometres, so write "
            f"({low * 1000.0:.6g}, {high * 1000.0:.6g}) for ({low:.6g}, {high:.6g}) um."
        )
    return ""


def parse_pair(item: object, name: str) -> tuple[float, float]:
    """One ``(low_nm, high_nm)`` pair, validated.

    Raises:
        InvalidRunRequestError: not two finite numbers with ``0 < low < high``.
    """
    if isinstance(item, str | bytes) or not isinstance(item, Iterable):
        raise InvalidRunRequestError(
            f"{name} entries must be (low_nm, high_nm) pairs, got {item!r}"
        )
    pair = tuple(item)
    ok = (
        len(pair) == 2
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in pair)
        and all(math.isfinite(v) for v in pair)
    )
    if not ok:
        raise InvalidRunRequestError(
            f"{name} entries must be (low_nm, high_nm) pairs of finite numbers, got {item!r}"
        )
    low, high = float(pair[0]), float(pair[1])
    if not 0.0 < low < high:
        raise InvalidRunRequestError(
            f"{name} entries must satisfy 0 < low_nm < high_nm, got {item!r}"
        )
    return low, high


def parse_ranges(value: object, name: str) -> list[tuple[float, float]]:
    """A sequence of validated ``(low_nm, high_nm)`` pairs."""
    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
        raise InvalidRunRequestError(
            f"{name} must be a sequence of (low_nm, high_nm) pairs such as ((450.0, 900.0),), "
            f"got {value!r}"
        )
    return [parse_pair(item, name) for item in value]


def merge_ranges(ranges: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort and union ranges that overlap or touch."""
    merged: list[tuple[float, float]] = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def subtract_ranges(
    ranges: Sequence[tuple[float, float]], holes: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """``ranges`` (merged, sorted) with ``holes`` (merged, sorted) removed; empty pieces
    dropped."""
    result: list[tuple[float, float]] = []
    for low, high in ranges:
        start = low
        for hole_low, hole_high in holes:
            if hole_high <= start or hole_low >= high:
                continue
            if hole_low > start:
                result.append((start, hole_low))
            start = max(start, hole_high)
        if start < high:
            result.append((start, high))
    return result


def node_mask(grid: SpectralGrid, ranges: Sequence[tuple[float, float]]) -> NDArray[np.bool_]:
    """The grid nodes whose bin overlaps any of ``ranges`` by more than :data:`OVERLAP_TOL_NM`."""
    edges = grid.bin_edges_nm
    lo_edge, hi_edge = edges[:-1], edges[1:]
    mask = np.zeros(grid.size, dtype=bool)
    for low, high in ranges:
        overlap = np.minimum(hi_edge, high) - np.maximum(lo_edge, low)
        mask |= overlap > OVERLAP_TOL_NM
    return mask


def mask_to_ranges(
    edges_nm: NDArray[np.float64], mask: NDArray[np.bool_]
) -> tuple[tuple[float, float], ...]:
    """``(low, high)`` nm of each run of True in ``mask``, from the lower bin edge of its first
    node to the upper bin edge of its last (``edges_nm`` are a grid's ``bin_edges_nm``)."""
    if not mask.any():
        return ()
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    change = np.diff(padded)
    starts = np.flatnonzero(change == 1)
    stops = np.flatnonzero(change == -1) - 1
    return tuple(
        (float(edges_nm[a]), float(edges_nm[b + 1])) for a, b in zip(starts, stops, strict=True)
    )
