"""Completing, at use, a measured spectrum that lacks a little of what a run needs.

A pack keeps NaN where a spectrum is unmeasured. :func:`bridge_row` estimates the values of a
short gap or end for one view of the pack (:meth:`~orss.materials.MaterialPack.for_run`, its
``bridge`` argument) and says what it did. The method, the limits and the measured errors are in
``docs/science/physics/gap-filling.md``; ``validation/gap_filling/measure.py`` repeats them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Final

import numpy as np
import yaml
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.materials._ranges import OVERLAP_TOL_NM

__all__ = ["BridgedRange", "GapBridge", "bridge_row", "error_group"]

#: Class names (and their sub-classes) whose narrow mineral features are guarded.
_MINERAL: Final = ("soil", "rock", "sand", "mineral")
#: Branches that are plants, green or dry: the red edge is guarded in them.
_PLANTS: Final = ("vegetation", "surface", "npv")
#: Branches that can be green vegetation, if their NDVI says so.
_LIVING: Final = ("vegetation", "surface")


@dataclass(frozen=True, slots=True)
class GapBridge:
    """Limits within which a spectrum that lacks a little of what a run needs is completed.

    Lengths are in nm.

    * A gap with measurements on both sides is filled by the straight line between them, if
      the missing width (bin widths of the unmeasured pack points, not counting ranges left out
      of the run's needs) is at most ``max_gap_nm``.
    * A missing long-wave end is filled if every needed wavelength is at most
      ``max_end_green_nm`` (green vegetation: a vegetation or surface class with NDVI >=
      ``green_ndvi``) or ``max_end_nm`` (everything else) beyond the last measurement: start at
      the mean of the last ``end_mean_nm``, follow the least-squares slope of the last
      ``end_slope_nm`` if it falls (never below half that mean), else hold.
    * A missing short-wave end of at most ``max_start_nm`` holds the mean of the first
      ``end_mean_nm``.
    * A missing stretch that contains one of ``features_nm`` is never filled (liquid-water
      bands: a line there removes a real absorption feature). Nor is one that overlaps: for
      soil, rock, sand and concrete classes, ``mineral_features_nm`` (clay Al-OH and carbonate
      bands; Clark et al. 1990, J. Geophys. Res. 95, 12653-12680) and, for a gap between
      measurements, the wider ``mineral_gap_features_nm``; for ``polymer`` classes,
      ``polymer_features_nm`` (C-H first overtone); for plants, ``red_edge_nm``.

    A spectrum with any needed stretch outside these rules is left out.
    """

    max_gap_nm: float = 50.0
    max_end_green_nm: float = 100.0
    max_end_nm: float = 75.0
    max_start_nm: float = 25.0
    green_ndvi: float = 0.5
    end_mean_nm: float = 10.0
    end_slope_nm: float = 25.0
    features_nm: tuple[float, ...] = (970.0, 1200.0)
    mineral_features_nm: tuple[tuple[float, float], ...] = ((2160.0, 2210.0), (2300.0, 2350.0))
    mineral_gap_features_nm: tuple[tuple[float, float], ...] = (
        (2110.0, 2290.0),
        (2290.0, 2400.0),
    )
    polymer_features_nm: tuple[tuple[float, float], ...] = ((1710.0, 1755.0),)
    red_edge_nm: tuple[float, float] = (680.0, 750.0)


@dataclass(frozen=True, slots=True)
class BridgedRange:
    """One stretch of a spectrum estimated by a :class:`GapBridge`.

    Attributes:
        low_nm, high_nm: the stretch, nm, from bin edge to bin edge of the pack grid: all of
            it, including any part in the water-vapour bands.
        width_nm: the width the limits and the error table are read at: the missing width
            outside the left-out ranges for a gap, the distance from the last measurement to
            the farthest needed wavelength for an end.
        method: ``"linear"``, ``"end_trend"`` or ``"end_hold"``.
        error_p95: 95th percentile of the absolute reflectance error of this method on spectra
            of the same group and width, measured by cutting complete ones: at the far edge of
            an end, at the worst point of a gap. None if there is no measurement.
        level: the estimated value at the far edge of an end, or in the middle of a gap
            (fraction), for comparison with the error.
        error_vapour_p95: for a gap that crosses a water-vapour band the run leaves out, the
            same percentile for the worst point inside that band; else None.
    """

    low_nm: float
    high_nm: float
    width_nm: float
    method: str
    error_p95: float | None
    level: float = 0.0
    error_vapour_p95: float | None = None


def _branch(class_name: str) -> str:
    return class_name.split(".")[0]


def _is_mineral(class_name: str) -> bool:
    return _branch(class_name) in _MINERAL or "concrete" in class_name


def _ndvi(row: NDArray[np.float64], wavelength_nm: NDArray[np.float64]) -> float:
    good = np.isfinite(row)
    red, nir = np.interp((670.0, 860.0), wavelength_nm[good], row[good])
    return float((nir - red) / (nir + red)) if nir + red > 0 else 0.0


def _is_green(
    row: NDArray[np.float64],
    wavelength_nm: NDArray[np.float64],
    class_name: str,
    bridge: GapBridge,
) -> bool:
    return _branch(class_name) in _LIVING and _ndvi(row, wavelength_nm) >= bridge.green_ndvi


def error_group(class_name: str, green: bool) -> str:
    """The group of the error table a spectrum is read from."""
    if green:
        return "green_vegetation"
    branch = _branch(class_name)
    if branch in _PLANTS:
        return "dry_vegetation"
    if branch in ("snow", "snow_ice"):
        return "snow"
    if "concrete" in class_name:
        return "concrete"
    return "soil_rock" if branch in _MINERAL else "man_made"


@cache
def _errors() -> dict[str, dict[str, dict[int, float]]]:
    text = (files("orss.materials") / "catalog" / "fill_errors.yaml").read_text(encoding="utf-8")
    table: dict[str, dict[str, dict[int, float]]] = yaml.safe_load(text)["p95"]
    return table


def _typical_error(kind: str, group: str, width_nm: float) -> float | None:
    """The p95 at the smallest tabulated width that is not below ``width_nm``."""
    rows = _errors().get(kind, {}).get(group, {})
    for tabulated in sorted(rows):
        if width_nm <= tabulated + OVERLAP_TOL_NM:
            return rows[tabulated]
    return None


def _guarded(
    class_name: str, low_nm: float, high_nm: float, interior: bool, bridge: GapBridge
) -> str | None:
    """Why the stretch must not be estimated, or None."""
    for feature in bridge.features_nm:
        if low_nm <= feature <= high_nm:
            return f"the liquid-water band at {feature:g} nm"
    guards: list[tuple[str, tuple[tuple[float, float], ...]]] = []
    if _is_mineral(class_name):
        ranges = bridge.mineral_features_nm
        if interior:
            ranges += bridge.mineral_gap_features_nm
        guards.append(("mineral", ranges))
    if _branch(class_name) == "polymer":
        guards.append(("polymer", bridge.polymer_features_nm))
    if _branch(class_name) in _PLANTS:
        guards.append(("red-edge", (bridge.red_edge_nm,)))
    for kind, ranges in guards:
        for a, b in ranges:
            if low_nm < b and high_nm > a:
                return f"the guarded {kind} range {a:g} to {b:g} nm"
    return None


def _larger(a: float | None, b: float | None) -> float | None:
    return b if a is None else a if b is None else max(a, b)


def bridge_row(
    row: NDArray[np.float64],
    grid: SpectralGrid,
    need: NDArray[np.bool_],
    left_out: NDArray[np.bool_],
    class_name: str,
    bridge: GapBridge,
    why: list[str] | None = None,
) -> tuple[BridgedRange, ...] | None:
    """Fill ``row`` (fraction, on ``grid``; modified in place) wherever ``need`` asks for a
    missing value.

    Returns the filled stretches, or None if some needed stretch is outside the limits (the
    spectrum is then unusable and ``row`` is not meaningful); the reason is appended to
    ``why``.
    """

    def refuse(reason: str) -> None:
        if why is not None:
            why.append(reason)

    wavelength, edges = grid.wavelength_nm, grid.bin_edges_nm
    good = np.flatnonzero(np.isfinite(row))
    if good.size == 0:
        refuse("it has no measured value")
        return None
    green = _is_green(row, wavelength, class_name, bridge)
    group = error_group(class_name, green)
    missing = np.concatenate(([False], ~np.isfinite(row), [False]))
    starts = np.flatnonzero(missing[1:] & ~missing[:-1])
    stops = np.flatnonzero(missing[:-1] & ~missing[1:])  # one past each run
    done: list[BridgedRange] = []
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        wanted = start + np.flatnonzero(need[start:stop])
        if wanted.size == 0:
            continue
        interior = start != 0 and stop != row.size
        first, last = start, stop
        if interior:
            kind = "gap"
            width = float(np.diff(edges)[start:stop][~left_out[start:stop]].sum())
            limit = bridge.max_gap_nm
        elif start == 0:
            kind = "start"
            first, anchor = int(wanted[0]), stop
            width = float(wavelength[anchor] - wavelength[first])
            limit = bridge.max_start_nm
        else:
            kind = "end"
            last, anchor = int(wanted[-1]) + 1, start - 1
            width = float(wavelength[last - 1] - wavelength[anchor])
            limit = bridge.max_end_green_nm if green else bridge.max_end_nm
        low, high = float(edges[first]), float(edges[last])
        missing_text = f"it is unmeasured from {low:g} to {high:g} nm"
        if width > limit + OVERLAP_TOL_NM:
            what = {"gap": "gap", "start": "short-wave end", "end": "long-wave end"}[kind]
            refuse(
                f"{missing_text}, {width:g} nm to estimate, and a {what} is filled up to "
                f"{limit:g} nm only"
            )
            return None
        guard = _guarded(class_name, low, high, interior, bridge)
        if guard is not None:
            refuse(f"{missing_text}, which touches {guard}, never estimated")
            return None
        target = wavelength[first:last]
        if interior:
            ends = [start - 1, stop]
            row[first:last] = np.interp(target, wavelength[ends], row[ends])
            method = "linear"
        else:
            span = np.abs(wavelength[good] - wavelength[anchor])
            near = good[span <= bridge.end_mean_nm + OVERLAP_TOL_NM]
            level = float(row[near].mean())
            slope = 0.0
            trend = good[span <= bridge.end_slope_nm + OVERLAP_TOL_NM]
            if kind == "end" and trend.size > 1:
                offset = wavelength[trend] - wavelength[trend].mean()
                slope = min(0.0, float(offset @ row[trend] / (offset @ offset)))
            line = level + slope * (target - wavelength[near].mean())
            row[first:last] = np.clip(np.maximum(line, 0.5 * level), 0.0, 1.0)
            method = "end_trend" if slope < 0 else "end_hold"
        error = _typical_error(kind, group, width)
        inside = None
        wet = left_out[first:last]
        if interior and wet.any():
            band = 1400 if float(target[wet].mean()) < 1600.0 else 1900
            error = _larger(error, _errors().get("vapour_needed", {}).get(group, {}).get(band))
            inside = _errors().get("vapour_inside", {}).get(group, {}).get(band)
        at = {"gap": (first + last - 1) // 2, "start": first, "end": last - 1}[kind]
        done.append(BridgedRange(low, high, width, method, error, float(row[at]), inside))
    return tuple(done)
