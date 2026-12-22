"""Completing, at use, a measured spectrum that lacks a little of what a run needs.

A pack keeps NaN where a spectrum is unmeasured. :func:`bridge_row` estimates the values of a
short gap or end for one view of the pack (:meth:`~orss.materials.MaterialPack.for_run`, its
``bridge`` argument) and says what it did. The method, the limits and the measured errors are in
``docs/physics/gap-filling.md``; ``validation/gap_filling/measure.py`` repeats them.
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


@dataclass(frozen=True, slots=True)
class GapBridge:
    """Limits within which a spectrum that lacks a little of what a run needs is completed.

    Lengths are in nm.

    * A gap with measurements on both sides is filled by the straight line between them, if
      the missing width (bin widths of the unmeasured pack points, not counting ranges left out
      of the run's needs) is at most ``max_gap_nm``.
    * A missing long-wave end is filled if every needed wavelength is at most
      ``max_end_green_nm`` (green vegetation: NDVI >= ``green_ndvi``) or ``max_end_nm``
      (everything else) beyond the last measurement: start at the mean of the last
      ``end_mean_nm``, follow the least-squares slope of the last ``end_slope_nm`` if it falls
      (never below half that mean), else hold. A missing short-wave end holds the mean of the
      first ``end_mean_nm``.
    * A missing stretch that contains one of ``features_nm`` is never filled (liquid-water
      bands: a line there removes a real absorption feature). For soil, rock, sand and concrete
      classes neither is one that overlaps ``mineral_features_nm`` (clay Al-OH and carbonate
      bands; Clark et al. 1990, J. Geophys. Res. 95, 12653-12680), and for vegetation a gap that
      overlaps ``red_edge_nm``: a straight line there is wrong by about 0.1.

    A spectrum with any needed stretch outside these rules is left out.
    """

    max_gap_nm: float = 50.0
    max_end_green_nm: float = 100.0
    max_end_nm: float = 75.0
    green_ndvi: float = 0.5
    end_mean_nm: float = 10.0
    end_slope_nm: float = 25.0
    features_nm: tuple[float, ...] = (970.0, 1200.0)
    mineral_features_nm: tuple[tuple[float, float], ...] = ((2160.0, 2210.0), (2300.0, 2350.0))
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
            of the same group and width, measured by cutting complete ones; None if there is no
            measurement.
    """

    low_nm: float
    high_nm: float
    width_nm: float
    method: str
    error_p95: float | None


def _is_mineral(class_name: str) -> bool:
    return class_name.split(".")[0] in _MINERAL or "concrete" in class_name


def _ndvi(row: NDArray[np.float64], wavelength_nm: NDArray[np.float64]) -> float:
    good = np.isfinite(row)
    red, nir = np.interp((670.0, 860.0), wavelength_nm[good], row[good])
    return float((nir - red) / (nir + red)) if nir + red > 0 else 0.0


def error_group(class_name: str, green: bool) -> str:
    """The group of the error table a spectrum is read from."""
    if green:
        return "green_vegetation"
    branch = class_name.split(".")[0]
    if branch in ("vegetation", "surface", "npv"):
        return "dry_vegetation"
    if branch in ("snow", "snow_ice"):
        return "snow"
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


def bridge_row(
    row: NDArray[np.float64],
    grid: SpectralGrid,
    need: NDArray[np.bool_],
    left_out: NDArray[np.bool_],
    class_name: str,
    bridge: GapBridge,
) -> tuple[BridgedRange, ...] | None:
    """Fill ``row`` (fraction, on ``grid``; modified in place) wherever ``need`` asks for a
    missing value.

    Returns the filled stretches, or None if some needed stretch is outside the limits (the
    spectrum is then unusable and ``row`` is not meaningful).
    """
    wavelength, edges = grid.wavelength_nm, grid.bin_edges_nm
    good = np.flatnonzero(np.isfinite(row))
    if good.size == 0:
        return None
    green = _ndvi(row, wavelength) >= bridge.green_ndvi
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
            width = float(np.diff(edges)[start:stop][~left_out[start:stop]].sum())
            limit = bridge.max_gap_nm
        else:
            if start == 0:
                first, anchor = int(wanted[0]), stop
                width = float(wavelength[anchor] - wavelength[first])
            else:
                last, anchor = int(wanted[-1]) + 1, start - 1
                width = float(wavelength[last - 1] - wavelength[anchor])
            limit = bridge.max_end_green_nm if green else bridge.max_end_nm
        low, high = float(edges[first]), float(edges[last])
        if width > limit + OVERLAP_TOL_NM or any(low <= f <= high for f in bridge.features_nm):
            return None
        if _is_mineral(class_name) and any(
            low < b and high > a for a, b in bridge.mineral_features_nm
        ):
            return None
        a, b = bridge.red_edge_nm
        if interior and group.endswith("vegetation") and low < b and high > a:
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
            if start != 0 and trend.size > 1:
                offset = wavelength[trend] - wavelength[trend].mean()
                slope = min(0.0, float(offset @ row[trend] / (offset @ offset)))
            line = level + slope * (target - wavelength[near].mean())
            row[first:last] = np.clip(np.maximum(line, 0.5 * level), 0.0, 1.0)
            method = "end_trend" if slope < 0 else "end_hold"
        kind = "gap" if interior else "end"
        done.append(BridgedRange(low, high, width, method, _typical_error(kind, group, width)))
    return tuple(done)
