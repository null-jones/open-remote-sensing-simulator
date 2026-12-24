"""The table of sideways spread of WP-8.10a, made by the reference tracer (WP-8.4a).

    mise exec -- uv run python -m validation.reference_water_spread            # writes the table
    mise exec -- uv run python -m validation.reference_water_spread --workers 1 --case blue_10m

A square patch of reflectance 0.05, sides along and across the sun's azimuth, in sand of 0.4.
The view ray that does not scatter meets the bottom at the patch's centre (``centre``), or at a
point spread evenly over the patch (``mean``). Stored are radiance factors and their standard
errors: the patch seen, and uniform bottoms of 0.05 and 0.4; a level column can only say the
first uniform one over the patch. Three comparisons of the two:

* ``ratio``: the whole water-leaving radiance, ``true / dark``;
* ``bottom_ratio``: without the path light ``P`` (the radiance over a black bottom),
  ``(true - P) / (dark - P)``, the light from the bottom alone;
* ``contrast``: ``(sand - true) / (sand - dark)``, the share of the column's contrast that is
  left; ``P`` cancels in it.

Run time: about 20 minutes of processor time.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from validation.reference_water import (
    Bottom,
    FournierForand,
    Molecular,
    Water,
    trace,
    view_directions,
)

__all__ = ["CASES", "PATH", "SIDES", "SUNS_DEG", "VIEWS_DEG", "patch_bottom", "spread"]

PATH = Path(__file__).with_name("reference_water_spread.json")
ROOT_SEED = 8_410
BATCHES = 16
PHOTONS = 640_000
SUNS_DEG = (30.0, 40.0, 60.0)
#: (view zenith, view azimuth from the sun's), degrees
VIEWS_DEG = ((0.0, 0.0), (40.0, 0.0), (40.0, 90.0), (40.0, 180.0))
#: sides of the patch in depths
SIDES = (0.5, 1.0, 2.0, 4.0)
PATCH, SAND = 0.05, 0.4
_UNIFORM = 3  # the bottoms that are the same everywhere come first

_PARTICLES = FournierForand()
#: name: (a in 1/m, b in 1/m, phase function, depth in m). The review's waters as far as the
#: repository states them; ``clear`` is that of its table of tilted bottoms. The values of its
#: blue and pure water are not recorded: the two here are an assumption.
CASES = {
    "a02_b1_2m": (0.2, 1.0, _PARTICLES, 2.0),
    "clear_5m": (0.07, 0.3, _PARTICLES, 5.0),
    "clear_10m": (0.07, 0.3, _PARTICLES, 10.0),
    "coastal_2m": (0.15, 2.0, _PARTICLES, 2.0),
    "coastal_5m": (0.15, 2.0, _PARTICLES, 5.0),
    "blue_10m": (0.02, 0.05, _PARTICLES, 10.0),
    "pure_5m": (0.06, 0.0019, Molecular(), 5.0),
}


def patch_bottom(depth_m: float, offsets: NDArray[np.float64]) -> Bottom:
    """Bottoms: black, all patch, all sand, a patch of each of :data:`SIDES` about the origin,
    and the same moved by ``offsets`` ``(paths, 2)`` (in sides, -0.5 to 0.5), for the mean over
    the patch."""
    sides = np.array(SIDES) * depth_m

    def bottom(
        x: NDArray[np.float64], y: NDArray[np.float64], path: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        rho = np.empty((len(x), _UNIFORM + 2 * len(sides)))
        rho[:, 0], rho[:, 1], rho[:, 2] = 0.0, PATCH, SAND
        for i, side in enumerate(sides):
            columns = ((_UNIFORM + i, 0.0), (_UNIFORM + len(sides) + i, 1.0))
            for column, move in columns:
                px = x + move * side * offsets[path, 0]
                py = y + move * side * offsets[path, 1]
                inside = (np.abs(px) <= side / 2) & (np.abs(py) <= side / 2)
                rho[:, column] = np.where(inside, PATCH, SAND)
        return rho

    return bottom


def spread(case: str, view: int, photons: int = PHOTONS) -> dict[str, Any]:
    """One entry of the table: the water ``case`` seen from ``VIEWS_DEG[view]``."""
    a, b, phase, depth = CASES[case]
    water = Water(a, ((b, phase),), depth)
    zenith, azimuth = VIEWS_DEG[view]
    heading, transmission = view_directions(zenith, azimuth, water.n)
    # the unscattered ray must meet the bottom under the origin
    entry = -heading[:2] / heading[2] * depth
    key = (ROOT_SEED, list(CASES).index(case), view)
    irradiance = [math.cos(math.radians(t)) for t in SUNS_DEG] + [math.pi]
    scale = math.pi * transmission / np.array(irradiance)
    size = photons // BATCHES
    values = []
    for child in np.random.SeedSequence(key).spawn(BATCHES):
        rng = np.random.default_rng(child)
        total: Any = 0.0
        for start in range(0, size, 40_000):
            count = min(40_000, size - start)
            offsets = rng.random((count, 2)) - 0.5
            origin = np.zeros((count, 3))
            origin[:, :2] = entry
            values_ = trace(
                water,
                SUNS_DEG,
                origin,
                np.broadcast_to(heading, (count, 3)),
                rng,
                patch_bottom(depth, offsets),
            )
            total = total + values_.sum(axis=0)
        values.append(total / size * scale[:, None])
    batches = np.array(values)  # (batches, sources, patterns)

    def said(x: NDArray[np.float64]) -> dict[str, Any]:
        """Mean over the batches and its standard error: numbers, or lists by patch side."""
        error = x.std(axis=0, ddof=1) / math.sqrt(BATCHES)
        return {
            "value": np.vectorize(lambda v: float(f"{v:.6g}"))(x.mean(axis=0)).tolist(),
            "se": np.vectorize(lambda v: float(f"{v:.3g}"))(error).tolist(),
        }

    sources = [f"sun_{t:.0f}" for t in SUNS_DEG] + ["sky"]
    entry_out: dict[str, Any] = {
        "case": case,
        "a_per_m": a,
        "b_per_m": b,
        "phase": repr(phase),
        "depth_m": depth,
        "view_zenith_deg": zenith,
        "view_azimuth_deg": azimuth,
        "seed": list(key),
        "sources": {},
    }
    for i, source in enumerate(sources):
        black, dark, sand = batches[:, i, 0], batches[:, i, 1], batches[:, i, 2]
        block: dict[str, Any] = {
            "path_light": said(black),
            "uniform_patch": said(dark),
            "uniform_sand": said(sand),
        }
        for kind, first in (("centre", _UNIFORM), ("mean", _UNIFORM + len(SIDES))):
            true = batches[:, i, first : first + len(SIDES)]
            block[kind] = {
                "radiance": said(true),
                "ratio": said(true / dark[:, None]),
                "bottom_ratio": said((true - black[:, None]) / (dark - black)[:, None]),
                "contrast": said((sand[:, None] - true) / (sand - dark)[:, None]),
            }
        entry_out["sources"][source] = block
    return entry_out


def _one(task: tuple[str, int]) -> dict[str, Any]:
    return spread(*task)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make the table of sideways spread.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case", action="append", choices=list(CASES), help="default: all")
    parser.add_argument("--out", type=Path, default=PATH)
    given = parser.parse_args(arguments)
    tasks = [(c, v) for c in given.case or CASES for v in range(len(VIEWS_DEG))]
    with ProcessPoolExecutor(given.workers) as pool:
        entries = list(pool.map(_one, tasks))
    table = {
        "what": "sideways spread of light over a square patch (WP-8.4a, for WP-8.10a)",
        "made_by": "python -m validation.reference_water_spread",
        "photons": PHOTONS,
        "batches": BATCHES,
        "patch_reflectance": PATCH,
        "sand_reflectance": SAND,
        "sides_in_depths": list(SIDES),
        "index": 1.34,
        "entries": entries,
    }
    text = json.dumps(table, indent=None, separators=(",", ":"))
    given.out.write_text(text.replace('{"case"', '\n{"case"') + "\n", "utf-8")


if __name__ == "__main__":
    main()
