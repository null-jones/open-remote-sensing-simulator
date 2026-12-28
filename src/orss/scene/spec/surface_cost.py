"""What a layered ground is charged: seconds per million evaluated points, one core.

1. Every layer costs :data:`PER_LAYER` for being there, and the base what its spectra cost.
2. A layer costs its work (:data:`LAYER_WORK`, and its masks) only where it can be.
3. Where they can be is read from the boxes of their outlines and lines, never by evaluating.
4. The charge is that of the dearest place: the cell of a grid where the work adds up most.
5. A surface is refused only if this and the older flat sum are both above the limit.

The constants are fitted to ``scripts/ground_cost.py``: none of its grounds is charged less
than was measured (Apple M2, under load). They are not a time forecast for a frame.

**A new kind of layer** needs one entry in :data:`LAYER_WORK` (its class, and a function of
the layer giving seconds per million points at the places it can be, without brightness or
masks) and one in :data:`ADVICE`; measure it with the script. A kind without an entry is
charged the flat figure of ``surface_checks``.

Rule 5 keeps every document that was accepted before this charge accepted.
"""

import functools
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from orss.scene.spec import surface_checks as checks
from orss.scene.spec.surfaces import (
    ArcStroke,
    BaysStroke,
    BlendLayer,
    CracksLayer,
    InsideAreasMask,
    InsidePolygonMask,
    Layer,
    LayeredMaterial,
    MarkingsLayer,
    Mask,
    NearEdgeMask,
    NearFootprintsMask,
    NearPolylineMask,
    NoiseLayer,
    OfLayerMask,
    PatchesLayer,
    PathsLayer,
    PolylineStroke,
    RampArea,
    RampBase,
    RampLayer,
    SegmentStroke,
    SpotsLayer,
    Stroke,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

PER_LAYER = 0.08
"""A layer that is nowhere near a point still costs this."""
PER_SPECTRUM = 0.35
"""Each spectrum of a blend, of the base or of a layer."""
PER_BRIGHTNESS = 0.22
"""Each material whose brightness varies."""
PER_STOP = 0.1
"""Each stop of a ramp: its weight and its share of the points."""
PER_WARP = 0.3
"""The domain warping of a ramp or a noise layer."""
PER_RAMP_EDGE = 0.067
"""Each edge test above :data:`FREE_RAMP_EDGES` of a ramp's areas that lie stacked one on
another: looking up which of many overlapping outlines is last costs more than a mask does (40
octagons one on another: 20 s measured). Areas side by side cost what a mask over them does,
:data:`PER_EDGE_TEST` (15 mapped fields: 1.5 s measured, as the mask)."""
FREE_RAMP_EDGES = 24
STACKED_FROM = 4
STACKED_FULL = 10
"""The surcharge of :data:`PER_RAMP_EDGE` grows from none with at most ``STACKED_FROM`` area
boxes over one place to all of it with ``STACKED_FULL``."""
PER_MASK = 0.1
PER_FOLLOW = 0.5
"""A ``follow``: a lookup on the terrain's grid and the rank of the value (measured 0.55 s per
million points on 4 million cells, one core of a busy laptop)."""
PER_ITEM = {NearPolylineMask: 0.15, NearFootprintsMask: 0.1}
"""Each line piece or outline that lies about a point, on average over the mask's extent."""
PER_AREAS_MASK = 0.4
PER_EDGE_TEST = 0.01
PER_CORNER = {InsidePolygonMask: 0.005, NearEdgeMask: 0.006}
"""Each corner of a polygon mask, which is tried at every point, inside its box or not."""
GRID = 128
"""Cells each way of the grid that finds the dearest place."""
MOST_BOXES = 100_000
"""Most outlines, points and strokes looked at to place the layers of one surface, so that a
hostile document is refused quickly; layers beyond that count as being everywhere."""


def _noise(layer: NoiseLayer) -> float:
    extra = PER_WARP * bool(layer.warp) + 0.2 * bool(layer.cluster) + 0.2 * bool(layer.modulation)
    return 0.13 * len(layer.scales_m) + extra


def _blend(layer: BlendLayer) -> float:
    return PER_SPECTRUM * len(layer.blend)


def _patches(layer: PatchesLayer) -> float:
    seconds = 1.2 + 0.14 * checks._random_shapes(layer)[1]
    if layer.shape == "irregular" or layer.edge_m > 0:
        seconds *= 1.5
    return seconds * (2.0 if layer.seam else 1.0)


def _cracks(layer: CracksLayer) -> float:
    if layer.pattern == "block":
        return 1.6
    return 2.3 + 1.2 * checks._random_shapes(layer)[1]


def _spots(layer: SpotsLayer) -> float:
    if layer.centers_m is None:
        overlap = checks._random_shapes(layer)[1]
        if layer.droplets:  # the check's overlap is of the whole splash: take the spots alone
            overlap /= (6.4 / 1.6) ** 2
        return 1.7 + 0.4 * overlap * (1 + 0.25 * layer.droplets)
    reach = 1.6 * layer.diameter_m[1]
    near = crowding([_around([p], reach / 2) for p in layer.centers_m])  # at most 5000
    listed = len(layer.centers_m) * (1 + 0.1 * layer.droplets)
    return 0.2 + 0.0001 * listed + 0.05 * near


def _paths(layer: PathsLayer) -> float:
    lines = layer.polylines_m
    covered = layer.width_m * (2 if layer.gauge_m else 1)
    covered *= sum(math.dist(a, b) for line in lines for a, b in itertools.pairwise(line))
    return 0.2 + 0.0012 * sum(map(len, lines)) + min(1.5, 0.0004 * covered)


def _ramp(layer: "RampBase | RampLayer") -> float:
    seconds = 0.13 * len(layer.scales_m) + PER_STOP * len(layer.stops)
    seconds += sum(_brightened(stop) for stop in layer.stops)
    if layer.follow is not None:
        seconds += PER_FOLLOW
    seconds += PER_WARP * bool(layer.warp)
    if layer.areas:
        tests = checks._edge_tests(checks._as_mask(layer.areas))
        seconds += PER_AREAS_MASK + PER_EDGE_TEST * tests
        stacked = (_stacked(layer.areas) - STACKED_FROM) / (STACKED_FULL - STACKED_FROM)
        over = max(tests - FREE_RAMP_EDGES, 0.0)
        seconds += (PER_RAMP_EDGE - PER_EDGE_TEST) * over * min(max(stacked, 0.0), 1.0)
    return seconds


@functools.lru_cache(maxsize=512)
def _stacked(areas: tuple[RampArea, ...]) -> int:
    """About the most area boxes over one place, read at each box's centre and south-west
    corner."""
    boxes = []
    for area in areas:
        xs, ys = zip(*area.outer_m, strict=True)
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    points = [(x0, y0) for x0, y0, _, _ in boxes]
    points += [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in boxes]
    return max(sum(a <= x <= c and b <= y <= d for a, b, c, d in boxes) for x, y in points)


def _markings(layer: MarkingsLayer) -> float:
    lines = sum(s.count + 2 if isinstance(s, BaysStroke) else 1 for s in layer.strokes)
    if layer.wear or layer.paint_left not in (None, 1.0):
        return 0.4 + 0.0007 * lines
    return 0.02 + 0.0002 * lines


LAYER_WORK: dict[type, Callable[[Any], float]] = {
    NoiseLayer: _noise,
    BlendLayer: _blend,
    PatchesLayer: _patches,
    CracksLayer: _cracks,
    SpotsLayer: _spots,
    PathsLayer: _paths,
    MarkingsLayer: _markings,
    RampLayer: _ramp,
}

ADVICE: dict[type, str] = {
    NoiseLayer: "use fewer of them or fewer 'scales_m'",
    BlendLayer: "blend fewer spectra",
    PatchesLayer: "lower their density or coverage, or drop 'seam'",
    CracksLayer: "widen 'spacing_m'",
    SpotsLayer: "lower their density or droplets",
    PathsLayer: "give them fewer points",
    MarkingsLayer: "paint fewer strokes",
    RampLayer: "use fewer stops, 'scales_m' or stops with 'brightness'",
}


def _brightened(part: object) -> float:
    return PER_BRIGHTNESS * (getattr(part, "brightness", None) is not None)


def base_charge(surface: LayeredMaterial) -> float:
    """What the base costs at every point."""
    if isinstance(surface.base, RampBase):
        return _ramp(surface.base) + _brightened(surface.base)
    parts = surface.base.blend or ()
    seconds = PER_SPECTRUM * len(parts) + _brightened(surface.base)
    return seconds + sum(_brightened(part) for part in parts)


def _mask_charge(mask: Mask) -> tuple[float, float]:
    """``(at every point, at the points near its outlines)``."""
    if isinstance(mask, InsideAreasMask):
        return 0.0, PER_AREAS_MASK + PER_EDGE_TEST * checks._edge_tests(mask)
    if isinstance(mask, InsidePolygonMask | NearEdgeMask):
        return PER_CORNER[type(mask)] * len(mask.polygon_m), PER_MASK
    if isinstance(mask, NearPolylineMask | NearFootprintsMask):
        return 0.0, PER_MASK + PER_ITEM[type(mask)] * _crowded(mask)
    return 0.0, PER_MASK


@functools.lru_cache(maxsize=128)
def _crowded(mask: NearPolylineMask | NearFootprintsMask) -> float:
    if (size := _size(mask)) > MOST_BOXES:
        return float(size)
    return crowding(mask_boxes(mask.model_copy(update={"invert": False})) or [])


def work(layer: Layer, surface: LayeredMaterial) -> tuple[float, float]:
    """What a layer costs, seconds per million points: ``(at every point, where it can be)``."""
    known = LAYER_WORK.get(type(layer))
    if known is None:
        return 0.0, checks._layer_seconds(layer, surface)
    seconds = known(layer) + _brightened(layer)
    seconds += sum(_brightened(part) for part in getattr(layer, "blend", ()))
    if isinstance(layer, PatchesLayer) and layer.seam:
        seconds += _brightened(layer.seam)
    everywhere = 0.0
    for mask in checks._own_masks(surface, layer.masks):
        always, near = _mask_charge(mask)  # type: ignore[arg-type]
        everywhere, seconds = everywhere + always, seconds + near
    return everywhere, seconds


# --------------------------------------------------------------------------- where a layer can be

Box = tuple[float, float, float, float]


def _around(points: Sequence[tuple[float, float]], grow: float) -> Box:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return (min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow)


def _along(line: Sequence[tuple[float, float]], grow: float) -> list[Box]:
    """Boxes along a line, its long straight pieces cut so that a slant covers little else."""
    boxes = []
    for (ax, ay), (bx, by) in itertools.pairwise(line):
        pieces = min(max(math.ceil(math.hypot(bx - ax, by - ay) / max(8.0, 4 * grow)), 1), 64)
        points = [
            (ax + (bx - ax) * n / pieces, ay + (by - ay) * n / pieces) for n in range(pieces + 1)
        ]
        boxes += [_around(points[n : n + 2], grow) for n in range(pieces)]
    return boxes


def crowding(boxes: Sequence[Box]) -> float:
    """How many of the boxes lie about a point, on average over the rectangle that holds all."""
    if not boxes:
        return 0.0
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    width = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    depth = max(b[3] for b in boxes) - min(b[1] for b in boxes)
    return area / max(width * depth, 1e-6)


def mask_boxes(mask: Mask) -> list[Box] | None:
    """Boxes that hold every place where ``mask`` is above 0; ``None`` for anywhere."""
    if mask.invert:
        return None
    if isinstance(mask, InsidePolygonMask):
        return [_around(mask.polygon_m, 0.0)]
    if isinstance(mask, NearEdgeMask):
        return [_around(mask.polygon_m, 0.0 if mask.inside_only else mask.distance_m)]
    if isinstance(mask, NearPolylineMask):
        return [box for line in mask.polylines_m for box in _along(line, mask.distance_m)]
    if isinstance(mask, NearFootprintsMask):
        return [
            _around([f.center_m], math.hypot(*f.size_m) / 2 + mask.distance_m)
            for f in mask.footprints
        ]
    if isinstance(mask, InsideAreasMask):
        boxes = [_around(area.outer_m, 0.0) for area in mask.areas]
        return boxes + [b for line in mask.lines for b in _along(line.points_m, line.width_m / 2)]
    return None  # near_objects: the objects are not known here


def _stroke_boxes(stroke: Stroke) -> list[Box]:
    if isinstance(stroke, ArcStroke):
        return [_around([stroke.center_m], stroke.radius_m + stroke.width_m)]
    if isinstance(stroke, BaysStroke):  # the whole row: not its every line
        far, start = stroke.count * stroke.bay_width_m, stroke.start_m
        corners = [
            checks._offset(start, x, y, stroke.rotation_deg)
            for x in (0.0, far)
            for y in (0.0, stroke.depth_m)
        ]
        return [_around(corners, stroke.width_m)]
    points = checks.stroke_points(stroke)
    if isinstance(stroke, SegmentStroke | PolylineStroke):
        return _along(points, stroke.width_m)
    return [_around(points, getattr(stroke, "head_width_m", 0.0) + 0.5)]


def _size(shaped: object) -> int:
    """About how many boxes the shapes of a mask or layer make, read without making them."""
    if isinstance(shaped, PathsLayer | NearPolylineMask):
        return sum(map(len, shaped.polylines_m))
    if isinstance(shaped, MarkingsLayer):
        return sum(len(getattr(stroke, "points_m", "1")) for stroke in shaped.strokes)
    if isinstance(shaped, SpotsLayer):
        return len(shaped.centers_m or ())
    if isinstance(shaped, NearFootprintsMask):
        return len(shaped.footprints)
    if isinstance(shaped, InsideAreasMask):
        return len(shaped.areas) + sum(len(line.points_m) for line in shaped.lines)
    return 1


def _own_boxes(layer: Layer) -> list[Box] | None:
    """Boxes of what a layer draws itself, where the document lists it."""
    if isinstance(layer, PathsLayer):
        grow = (layer.gauge_m + layer.width_m * (1 + 0.6 * layer.vary) + layer.softness_m) / 2
        grow += 1.4 * layer.ragged_m + layer.wander_m
        return [box for line in layer.polylines_m for box in _along(line, grow)]
    if isinstance(layer, MarkingsLayer):
        return [box for stroke in layer.strokes for box in _stroke_boxes(stroke)]
    if isinstance(layer, SpotsLayer) and layer.centers_m is not None:
        grow = 6.4 * layer.diameter_m[1] + layer.scatter_m
        return [_around([centre], grow) for centre in layer.centers_m]
    return None


def _layer_boxes(layer: Layer, surface: LayeredMaterial, budget: list[int]) -> list[list[Box]]:
    """What bounds a layer, its own shapes and each mask: it is inside all of these."""
    shaped: list[object] = [layer]
    for mask in layer.masks:
        if not isinstance(mask, OfLayerMask):
            shaped.append(mask)
        elif not mask.invert:
            shaped.extend(surface.layer_masks(mask.layer))
    found = []
    for item in shaped:
        if _size(item) > budget[0]:
            continue
        boxes = _own_boxes(layer) if item is layer else mask_boxes(item)  # type: ignore[arg-type]
        if boxes is not None:
            budget[0] -= _size(item)
            found.append(boxes)
    return found


def _covered(
    boxes: list[Box], low: "npt.NDArray[np.float64]", cell: "npt.NDArray[np.float64]"
) -> "npt.NDArray[np.bool_]":
    """Which cells of the grid any box touches."""
    import numpy as np

    found = np.array(boxes, dtype=np.float64).reshape(-1, 4)
    first = np.clip(((found[:, :2] - low) / cell).astype(np.int64), 0, GRID - 1)
    last = np.clip(((found[:, 2:] - low) / cell).astype(np.int64), 0, GRID - 1) + 1
    change = np.zeros((GRID + 1, GRID + 1), dtype=np.int64)
    for x, y, sign in ((first, first, 1), (last, first, -1), (first, last, -1), (last, last, 1)):
        np.add.at(change, (x[:, 0], y[:, 1]), sign)
    return np.asarray(change.cumsum(0).cumsum(1)[:GRID, :GRID] > 0)


@dataclass(frozen=True)
class Charge:
    """What a surface is charged: ``seconds`` per million points at its dearest place."""

    seconds: float
    dearest: tuple[tuple[Layer, float], ...]
    """The layers that can be at that place, with what each is charged there."""


def charge(surface: LayeredMaterial) -> Charge:
    """The charge of ``surface``, from its document alone."""
    import numpy as np

    everywhere: list[tuple[Layer, float]] = []
    placed: list[tuple[Layer, float, list[list[Box]]]] = []
    total = base_charge(surface) + PER_LAYER * len(surface.layers)
    budget = [MOST_BOXES]
    for layer in surface.layers:
        (always, seconds), bounds = work(layer, surface), _layer_boxes(layer, surface, budget)
        total += always
        if bounds:
            placed.append((layer, seconds, bounds))
        else:
            everywhere.append((layer, seconds))
    total += sum(seconds for _, seconds in everywhere)
    if placed:
        ends = np.array([box for *_, bounds in placed for boxes in bounds for box in boxes])
        low = ends[:, :2].min(axis=0)
        cell = np.maximum(ends[:, 2:].max(axis=0) - low, 1e-6) / GRID
        sums = np.zeros((GRID, GRID))
        covers = []
        for _, seconds, bounds in placed:
            cover = np.ones((GRID, GRID), dtype=bool)
            for boxes in bounds:
                cover &= _covered(boxes, low, cell)
            covers.append(cover)
            sums += seconds * cover
        at = np.unravel_index(int(np.argmax(sums)), sums.shape)
        total += float(sums[at])
        everywhere += [
            (layer, seconds)
            for (layer, seconds, _), cover in zip(placed, covers, strict=True)
            if cover[at]
        ]
    return Charge(total, tuple(everywhere))


def too_dear(found: Charge) -> str:
    """One or two sentences for a surface above the limit: what costs most and what to do."""
    by_kind: dict[type, list[float]] = {}
    for layer, seconds in found.dearest:
        by_kind.setdefault(type(layer), []).append(seconds + PER_LAYER)
    head = (
        f"estimated {found.seconds:.0f} s per million points where the ground is dearest "
        f"(at most {checks.MAX_SECONDS_PER_MILLION:.0f} s)"
    )
    if not by_kind:
        return f"{head}: blend fewer spectra in the base"
    kind, costs = max(by_kind.items(), key=lambda item: sum(item[1]))
    name = kind.model_fields["type"].annotation.__args__[0]  # type: ignore[attr-defined]
    advice = ADVICE.get(kind, "use fewer of them")
    return (
        f"{head}: {len(costs)} '{name}' layer(s) there cost the most ({sum(costs):.0f} s); "
        f"{advice}, or limit them with masks to separate places"
    )
