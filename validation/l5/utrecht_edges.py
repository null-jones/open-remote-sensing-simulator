"""B7, the sharpness of straight field edges, and the edges from the map (WP-2.16d)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import optimize, special

from orss.geo.frames import to_utm
from orss.osm import OsmExtract
from validation.l5 import synthetic
from validation.l5.utrecht_register import (
    EDGE_BANDS,
    MIN_EDGES,
    Edge,
    FloatArray,
    band,
    rng_for,
    spread,
    verdict,
)

SIZE_PX = synthetic.TILES * synthetic.TILE_PX
#: the map's field polygons
FIELD_LANDUSE = ("farmland", "meadow", "grass")
MIN_EDGE_M = 100.0
MAX_EDGES = 200

# -------------------------------------------------------------------------------- the map


def field_edges(
    extract: OsmExtract,
    west_m: float = synthetic.WEST_M,
    north_m: float = synthetic.NORTH_M,
    epsg: int = synthetic.EPSG,
) -> list[Edge]:
    """The straight field edges of the map, in pixels of the picture, longest first.

    Sides of the ways tagged as fields (:data:`FIELD_LANDUSE`); consecutive pieces that turn by
    under 2 degrees are one side. Kept: at least 100 m long, both ends 10 pixels inside the
    picture, at least 4 degrees from both axes of the grid, and not the same line as a longer
    one (middles within 2 pixels, directions within 5 degrees).
    """
    found: list[tuple[float, Edge]] = []
    for way_id in sorted(extract.ways):
        way = extract.ways[way_id]
        if way.tags.get("landuse") not in FIELD_LANDUSE:
            continue
        points: list[tuple[float, float]] = []
        for node in (extract.nodes.get(i) for i in way.node_ids):
            if node is None:
                continue
            east, north, _, _ = to_utm(
                node.lat_deg, node.lon_deg, zone=epsg % 100, south=epsg > 32700
            )
            points.append(
                (
                    (float(east) - west_m) / synthetic.PIXEL_M,
                    (north_m - float(north)) / synthetic.PIXEL_M,
                )
            )
        for start, end in _sides(points):
            length = math.dist(start, end) * synthetic.PIXEL_M
            tilt = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0])) % 90
            inside = all(10 <= v <= SIZE_PX - 10 for v in (*start, *end))
            if length >= MIN_EDGE_M and inside and 4 <= tilt <= 86:
                found.append((length, (start, end)))
    found.sort(key=lambda f: (-f[0], f[1]))
    kept: list[Edge] = []
    for _, edge in found:
        if not any(_same_line(edge, other) for other in kept):
            kept.append(edge)
    return kept[:MAX_EDGES]


def _direction_deg(edge: Edge) -> float:
    (x0, y0), (x1, y1) = edge
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def _turn_deg(a: float, b: float) -> float:
    """The angle between two undirected lines."""
    return abs((a - b + 90) % 180 - 90)


def _same_line(a: Edge, b: Edge) -> bool:
    middle = ((a[0][0] + a[1][0]) / 2, (a[0][1] + a[1][1]) / 2)
    (x0, y0), (x1, y1) = b
    length = math.dist(b[0], b[1])
    across = abs((middle[0] - x0) * (y1 - y0) - (middle[1] - y0) * (x1 - x0)) / length
    along = ((middle[0] - x0) * (x1 - x0) + (middle[1] - y0) * (y1 - y0)) / length
    turn = _turn_deg(_direction_deg(a), _direction_deg(b))
    return across <= 2 and 0 <= along <= length and turn <= 5


def _sides(points: Sequence[tuple[float, float]]) -> list[Edge]:
    sides: list[Edge] = []
    for start, end in itertools.pairwise(points):
        if start == end:
            continue
        if sides:
            previous = sides[-1]
            turn = (_direction_deg((start, end)) - _direction_deg(previous) + 180) % 360 - 180
            if previous[1] == start and abs(turn) < 2:
                sides[-1] = (previous[0], end)
                continue
        sides.append((start, end))
    return sides


# ----------------------------------------------------------------------------------- B7


def system_mtf(sigma_px: float) -> float:
    """MTF at Nyquist (0.5 cycle/pixel) of a Gaussian spread of ``sigma_px`` and a square pixel,
    along the grid: ``exp(-2 pi^2 sigma^2 0.25) sinc(0.5)``."""
    return math.exp(-(math.pi**2) * sigma_px**2 / 2) * float(np.sinc(0.5))


def fit_edge(picture: FloatArray, edge: Edge) -> dict[str, float] | None:
    """The sharpness across one straight edge.

    The pixels within 4 of the line are fitted with a step blurred by a Gaussian and integrated
    over the square pixel: ``v = a + step * mean(Phi((d + u nx + w ny - offset) / sigma))``,
    ``d`` the pixel centre's signed distance from the map's line and ``u, w`` over the pixel.
    ``None`` if the edge is unusable: too few pixels, a step under 5 residual deviations, or a
    fit at the bound of the offset (2 pixels) or of the width (3 pixels).
    """
    (x0, y0), (x1, y1) = edge
    length = math.hypot(x1 - x0, y1 - y0)
    tx, ty = (x1 - x0) / length, (y1 - y0) / length
    nx, ny = -ty, tx
    rows, cols = picture.shape
    reach = 5.0
    c0, c1 = max(int(min(x0, x1) - reach), 0), min(int(max(x0, x1) + reach) + 1, cols)
    r0, r1 = max(int(min(y0, y1) - reach), 0), min(int(max(y0, y1) + reach) + 1, rows)
    if c0 >= c1 or r0 >= r1:
        return None
    r, c = np.mgrid[r0:r1, c0:c1]
    dx, dy = c + 0.5 - x0, r + 0.5 - y0
    along, d = dx * tx + dy * ty, dx * nx + dy * ny
    values = picture[r0:r1, c0:c1]
    take = (along >= 1) & (along <= length - 1) & (np.abs(d) <= 4) & np.isfinite(values)
    d, values = d[take], values[take]
    if d.size < 40 or not (d < -1).any() or not (d > 1).any():
        return None
    sub = (np.arange(8) + 0.5) / 8 - 0.5
    offsets = (sub[:, None] * nx + sub[None, :] * ny).ravel()
    z = d[:, None] + offsets[None, :]

    def shape(parameters: FloatArray) -> FloatArray:
        offset, sigma = parameters
        out: FloatArray = special.ndtr((z - offset) / sigma).mean(axis=1)
        return out

    def residual(parameters: FloatArray) -> FloatArray:
        # the two levels are linear: solved for at each offset and width
        basis = np.stack([np.ones(d.size), shape(parameters)], axis=1)
        levels = np.linalg.lstsq(basis, values, rcond=None)[0]
        out: FloatArray = basis @ levels - values
        return out

    starts = [np.array([o, 0.5]) for o in (-1.0, 0.0, 1.0)]
    fits = [
        optimize.least_squares(residual, start, bounds=([-2.0, 0.05], [2.0, 3.0]))
        for start in starts
    ]
    best = min(fits, key=lambda f: float(f.cost))
    offset, sigma = float(best.x[0]), float(best.x[1])
    basis = np.stack([np.ones(d.size), shape(best.x)], axis=1)
    step = float(np.linalg.lstsq(basis, values, rcond=None)[0][1])
    rms = math.sqrt(float(np.mean(residual(best.x) ** 2)))
    if abs(step) < 5 * rms or abs(step) < 0.01 or abs(offset) > 1.9 or sigma > 2.9:
        return None
    return {"mtf": system_mtf(sigma), "sigma_px": sigma, "offset_px": offset, "step": step}


def b7(
    synthetic: FloatArray, real: FloatArray, edges: Sequence[Edge], replicates: int
) -> dict[str, Any]:
    """B7: the median MTF at Nyquist over the field edges (B04 and B08) usable in both."""
    found: list[dict[str, Any]] = []
    alone: dict[str, set[int]] = {"synthetic": set(), "real": set()}
    for number, edge in enumerate(edges):
        for name in EDGE_BANDS:
            a = fit_edge(synthetic[..., band(name)], edge)
            b = fit_edge(real[..., band(name)], edge)
            for label, fit in (("synthetic", a), ("real", b)):
                if fit is not None:
                    alone[label].add(number)
            if a is not None and b is not None:
                # MTF only: nothing here places an edge of the map
                found.append(
                    {
                        "edge": number,
                        "band": name,
                        "mtf_synthetic": a["mtf"],
                        "mtf_real": b["mtf"],
                    }
                )
    numbers: list[int] = sorted({int(str(f["edge"])) for f in found})
    out: dict[str, Any] = {
        "edges_from_map": len(edges),
        "edges_usable_in_both": len(numbers),
        "edges_usable_synthetic": len(alone["synthetic"]),
        "edges_usable_real": len(alone["real"]),
        "measurements": found,
        "limit": 0.10,
    }
    if len(numbers) < MIN_EDGES:
        return out | {"status": "not_computed"}
    table = np.array([[f["mtf_synthetic"], f["mtf_real"]] for f in found])
    owner = np.array([f["edge"] for f in found])
    per_edge = [table[owner == k] for k in numbers]
    draws = rng_for(3).integers(0, len(numbers), (replicates, len(numbers)))
    medians = np.array([np.median(np.concatenate([per_edge[k] for k in d]), 0) for d in draws])
    mtf_a, mtf_b = (float(v) for v in np.median(table, axis=0))
    difference = mtf_a - mtf_b
    return out | {
        "mtf_synthetic": mtf_a,
        "u_mtf_synthetic": spread(medians[:, 0]),
        "mtf_real": mtf_b,
        "u_mtf_real": spread(medians[:, 1]),
        "difference": difference,
        "u_difference": spread(medians[:, 0] - medians[:, 1]),
        "status": verdict(abs(difference) <= 0.10),
    }
