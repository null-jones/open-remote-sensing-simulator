"""``car_park``: bays, aisles, markings, kerbs, cars and wear, as an ordinary scene document.

Layout (metres, x east, y north, centred on the origin): rows of bays run east-west. One
aisle serves the row on each side of it, rows between aisles are back to back, a cross aisle
runs at each end, a pedestrian walkway crosses the middle to a footway and a building along the
north side, and vehicles enter from the south-west. Grass surrounds the paved area.

Sizes (docs/research/surface-variation.md, section 3): bays 2.4 x 4.8 m with 6 m aisles (UK)
or 2.74 x 5.49 m with 7.3 m aisles (US), lines 0.1 m. UK traffic keeps left, US right.
Accessible bays: the number is US 2010 ADA Standards table 208.2
(access-board.gov/ada/guides/chapter-5-parking), used for both standards (chosen); each pair
shares a hatched transfer zone 1.2 m (UK, chosen) or 1.52 m (US, table 502) wide.

Cars keep inside the painted lines of their bay (no part beyond the line's centre). Which
bays are used and stained favours those near the walkway (chosen), so stains are where cars
have stood and an engine's end of the bay.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
from pydantic import Field

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes import _grass
from orss.scene.recipes._common import (
    Document,
    Materials,
    Point,
    RecipeParams,
    curve,
    description,
    mm,
    parse,
    pick,
    stream,
    xy,
)
from orss.scene.recipes._place import matching, mesh_object, metadata, shapes_note, stretch_note
from orss.scene.recipes.assets import Asset, AssetLibrary
from orss.scene.spec.surfaces import MAX_STROKES

LINE_M = 0.1
MARGIN_M = 0.3
WALKWAY_M = 2.0
FOOTWAY_M = 2.4
THROAT_M = 6.0
KERB_M = 0.15
KERB_HEIGHT_M = 0.12
BROKEN = 0.25
_CRACK_AREA = 0.71
"""Area of a crack field over width times its nominal length: its cracks taper to their ends,
and their widths vary. Measured on the field (0.66 to 0.72 for spacings of 0.8 to 6 m)."""
"""Share of a crack's length that is missing (the field's default)."""
MAX_BAYS = 400
_SURROUND_M = 8.0
_TALLEST_M = 30.0
_BUILDING_DEPTH_M = 6.0


@dataclass(frozen=True)
class _Standard:
    bay_width_m: float
    bay_depth_m: float
    aisle_m: float
    hatch_m: float
    keeps_left: bool


STANDARDS = {
    "uk": _Standard(2.4, 4.8, 6.0, 1.2, True),
    "us": _Standard(2.74, 5.49, 7.3, 1.52, False),
}


class CarParkParams(RecipeParams):
    """Parameters of :func:`car_park`. ``None`` overrides follow ``condition``."""

    bays: int = Field(default=60, ge=4, le=MAX_BAYS, description="Number of parking bays.")
    rows: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="Rows of bays. Default: whatever makes the lot about 1.4 times as wide "
        "as deep.",
    )
    standard: Literal["uk", "us"] = Field(default="uk", description="Bay and aisle sizes.")
    occupancy: float = Field(default=0.7, ge=0, le=1, description="Share of bays with a car.")
    building: str | None = Field(
        default=None,
        max_length=64,
        description="The building beside the car park: a library asset's id, or 'box'. "
        "Default: a library building that fits (by the seed), the box without a library.",
    )
    glazing: bool = Field(default=True, description="Draw windscreens and rear windows.")
    paint_left: float | None = Field(
        default=None, ge=0.17, le=1, description="Share of the line paint still there."
    )
    ageing: float | None = Field(
        default=None, ge=0, le=1, description="Share of the asphalt that has weathered pale."
    )
    crack_m_per_m2: float | None = Field(
        default=None, ge=0, le=2, description="Length of linear crack per square metre."
    )
    sealed_share: float | None = Field(
        default=None, ge=0, le=1, description="Share of the crack length that is sealed."
    )
    patch_share: float | None = Field(
        default=None, ge=0, le=0.6, description="Share of the area that is repair patches."
    )
    oil_bay_share: float | None = Field(
        default=None, ge=0, le=1, description="Share of bays with an oil stain."
    )
    tyre_tracks: float | None = Field(
        default=None, ge=0, le=1, description="Strength of the wheel tracks in the aisles."
    )
    kerb_dirt: float | None = Field(
        default=None, ge=0, le=1, description="Cover of dirt along the kerbs."
    )
    dirt: float | None = Field(
        default=None, ge=0, le=1, description="Cover of dirt away from kerbs and drains."
    )
    weeds: float | None = Field(
        default=None, ge=0, le=1, description="Cover of weeds and moss along the kerbs."
    )
    litter_per_100m2: float | None = Field(
        default=None, ge=0, le=20, description="Pieces of litter per 100 square metres."
    )
    car_dirt: float | None = Field(
        default=None, ge=0, le=1, description="Most dirt on a car (each has its own amount)."
    )


def accessible_bays(bays: int) -> int:
    """ADA 2010 table 208.2 up to 500 spaces."""
    for limit, count in (
        (25, 1),
        (50, 2),
        (75, 3),
        (100, 4),
        (150, 5),
        (200, 6),
        (300, 7),
        (400, 8),
    ):
        if bays <= limit:
            return count
    return 9


@dataclass(frozen=True)
class Bay:
    """One bay: its lines' centres at ``x0`` and ``x1``, from the aisle end to the back."""

    x0: float
    x1: float
    y_open: float
    y_back: float
    accessible: bool
    row: int


@dataclass(frozen=True)
class Layout:
    """Where everything is, in the document's coordinates."""

    standard: _Standard
    width_m: float
    depth_m: float
    bays: tuple[Bay, ...]
    hatches: tuple[tuple[float, float, float, float], ...]
    dividers: tuple[tuple[Point, Point], ...]
    aisles_y: tuple[float, ...]
    walkway_x: tuple[float, float]
    rows: tuple[tuple[float, float, float, float], ...]
    """Each row's ``(y low, y high, x of the leftmost line, x of the rightmost line)``."""
    paved: tuple[Point, ...]
    footway_y: tuple[float, float]


def _row_counts(bays: int, rows: int) -> list[int]:
    return [bays // rows + (1 if i < bays % rows else 0) for i in range(rows)]


def _side(count: int, accessible: int, std: _Standard) -> list[tuple[str, float]]:
    """The elements of one side of a row, from the walkway outwards."""
    out: list[tuple[str, float]] = []
    for n in range(count):
        out.append(("accessible" if n < accessible else "bay", std.bay_width_m))
        if n < accessible and n % 2 == 0:
            out.append(("hatch", std.hatch_m))
    return out


def _sides(
    bays: int, rows: int, std: _Standard
) -> list[tuple[list[tuple[str, float]], list[tuple[str, float]]]]:
    counts = _row_counts(bays, rows)
    left_counts = [math.ceil(c / 2) for c in counts]
    wanted = accessible_bays(bays)
    given: list[list[int]] = [[0, 0] for _ in counts]
    for row in reversed(range(rows)):  # nearest to the building first
        capacity = (left_counts[row], counts[row] - left_counts[row])
        side = 0
        while wanted and any(given[row][s] < capacity[s] for s in (0, 1)):
            if given[row][side] < capacity[side]:
                given[row][side] += 1
                wanted -= 1
            side = 1 - side
    return [
        (
            _side(left_counts[i], given[i][0], std),
            _side(counts[i] - left_counts[i], given[i][1], std),
        )
        for i in range(rows)
    ]


def _size(rows: int, bays: int, std: _Standard) -> tuple[float, float]:
    sides = _sides(bays, rows, std)
    half = [max(sum(w for _, w in s[k]) for s in sides) for k in (0, 1)]
    width = 2 * (MARGIN_M + std.aisle_m + std.bay_width_m) + half[0] + WALKWAY_M + half[1]
    depth = MARGIN_M + rows * std.bay_depth_m + math.ceil(rows / 2) * std.aisle_m + FOOTWAY_M
    return width, depth


def layout(params: CarParkParams) -> Layout:
    """The geometry of a car park (it depends on ``bays``, ``rows`` and ``standard`` only)."""
    std = STANDARDS[params.standard]
    rows = params.rows
    if rows is None:
        rows = min(
            range(1, 13),
            key=lambda r: (
                abs(math.log(_size(r, params.bays, std)[0] / _size(r, params.bays, std)[1] / 1.4))
                if r <= params.bays // 2
                else math.inf
            ),
        )
    if params.bays < 2 * rows:
        raise InvalidRecipeParameterError(
            "rows", f"needs at least 2 bays in each row: at most {params.bays // 2} rows"
        )
    width, depth = _size(rows, params.bays, std)
    sides = _sides(params.bays, rows, std)
    half_left = max(sum(w for _, w in s[0]) for s in sides)
    x_left = -width / 2
    y = -depth / 2 + MARGIN_M
    walk0 = x_left + MARGIN_M + std.aisle_m + std.bay_width_m + half_left
    walk1 = walk0 + WALKWAY_M

    bays: list[Bay] = []
    hatches: list[tuple[float, float, float, float]] = []
    spans: list[tuple[float, float, float, float]] = []
    aisles: list[float] = []
    lines: list[list[list[float]]] = []  # per row, per side: the x of its lines
    for row, (left, right) in enumerate(sides):
        low, high = y, y + std.bay_depth_m
        opens_north = row % 2 == 0
        y_open, y_back = (high, low) if opens_north else (low, high)
        row_lines = []
        for direction, start, side in ((-1.0, walk0, left), (1.0, walk1, right)):
            x = start
            xs = [x]
            for kind, size in side:
                x0, x1 = sorted((x, x + direction * size))
                if kind == "hatch":
                    hatches.append((x0, x1, y_open, y_back))
                else:
                    bays.append(Bay(x0, x1, y_open, y_back, kind == "accessible", row))
                x += direction * size
                xs.append(x)
            row_lines.append(sorted(xs))
        lines.append(row_lines)
        spans.append((low, high, row_lines[0][0], row_lines[1][-1]))
        y = high
        if opens_north:
            aisles.append(y + std.aisle_m / 2)
            y += std.aisle_m

    dividers: list[tuple[Point, Point]] = []
    for row, row_lines in enumerate(lines):
        low, high = spans[row][0], spans[row][1]
        # Rows 1-2, 3-4, ... are back to back and share a line along their backs.
        shared_above = row % 2 == 1 and row + 1 < rows
        shared_below = row % 2 == 0 and row > 0
        bottom = low + (LINE_M / 2 if shared_below else 0.0)
        top = high - (LINE_M / 2 if shared_above else 0.0)
        dividers += [((x, bottom), (x, top)) for side in row_lines for x in side]
        if shared_above:
            for k in (0, 1):
                xs = row_lines[k] + lines[row + 1][k]
                dividers.append(((min(xs) - LINE_M / 2, high), (max(xs) + LINE_M / 2, high)))

    y_foot = y
    y_top = y_foot + FOOTWAY_M
    x0, x1, y0 = x_left, -x_left, -depth / 2
    throat0, throat1 = x0 + MARGIN_M, x0 + MARGIN_M + std.aisle_m
    door = (walk0 + walk1) / 2
    paved = (
        (x0, y0),
        (throat0, y0),
        (throat0, y0 - THROAT_M),
        (throat1, y0 - THROAT_M),
        (throat1, y0),
        (x1, y0),
        (x1, y_top),
        (door + 1.5, y_top),
        (door + 1.5, y_top + 1.0),
        (door - 1.5, y_top + 1.0),
        (door - 1.5, y_top),
        (x0, y_top),
    )
    return Layout(
        std,
        width,
        depth,
        tuple(bays),
        tuple(hatches),
        tuple(dividers),
        tuple(aisles),
        (walk0, walk1),
        tuple(spans),
        paved,
        (y_foot, y_top),
    )


# --------------------------------------------------------------------------- strokes


def _segment(a: Point, b: Point, width: float = LINE_M) -> Document:
    return {"type": "segment", "start_m": xy(*a), "end_m": xy(*b), "width_m": mm(width)}


def _hatching(zone: tuple[float, float, float, float]) -> list[Document]:
    """Diagonal lines at 45 degrees inside a transfer zone, 0.6 m apart."""
    x0, x1, y_open, y_back = zone
    left, right = x0 + LINE_M, x1 - LINE_M
    low, high = sorted((y_open, y_back))
    low, high = low + LINE_M, high - LINE_M
    out = []
    offset = low - (right - left) + 0.3
    while offset < high:
        a = max(0.0, low - offset)
        b = min(right - left, high - offset)
        if b - a > 0.2:
            out.append(_segment((left + a, offset + a), (left + b, offset + b)))
        offset += 0.6
    return out


def _wheelchair(bay: Bay) -> list[Document]:
    """A simple accessibility symbol, read from the aisle."""
    cx = (bay.x0 + bay.x1) / 2
    up = 1.0 if bay.y_back > bay.y_open else -1.0
    cy = bay.y_open + up * 1.6

    def at(u: float, v: float) -> list[float]:
        return xy(cx + up * u, cy + up * v)

    return [
        {
            "type": "arc",
            "center_m": at(-0.05, -0.25),
            "radius_m": 0.36,
            "start_deg": 110.0 if up > 0 else 290.0,
            "sweep_deg": 290.0,
            "width_m": 0.1,
        },
        {"type": "arc", "center_m": at(-0.08, 0.6), "radius_m": 0.07, "width_m": 0.14},
        {
            "type": "polyline",
            "points_m": [at(-0.08, 0.44), at(-0.02, -0.1), at(0.28, -0.1), at(0.42, -0.45)],
            "width_m": 0.12,
        },
        {"type": "segment", "start_m": at(-0.04, 0.2), "end_m": at(0.28, 0.2), "width_m": 0.1},
    ]


def _arrow(x: float, y: float, heading: float) -> Document:
    """An arrow 2.4 m long centred on ``(x, y)``."""
    turn = math.radians(heading)
    tail = (x - 1.2 * math.cos(turn), y - 1.2 * math.sin(turn))
    return {"type": "arrow", "tail_m": xy(*tail), "rotation_deg": heading, "length_m": 2.4}


def _aisle_marks(plan: Layout) -> list[Document]:
    std = plan.standard
    walk0, walk1 = plan.walkway_x
    side = -1.0 if std.keeps_left else 1.0  # where the eastbound lane is, from the middle
    lane = std.aisle_m / 4
    left = -plan.width_m / 2 + MARGIN_M
    right = -left
    out: list[Document] = []
    for y in plan.aisles_y:
        for x in ((left + std.aisle_m + walk0) / 2, (walk1 + right - std.aisle_m) / 2):
            out.append(_arrow(x + 1.6, y - side * lane, 0.0))
            out.append(_arrow(x - 1.6, y + side * lane, 180.0))
        out.append(
            {
                "type": "crossing",
                "center_m": xy((walk0 + walk1) / 2, y),
                "rotation_deg": 90.0,
                "span_m": mm(std.aisle_m),
                "length_m": WALKWAY_M,
                "stripe_m": 0.5,
                "gap_m": 0.5,
            }
        )
    bottom = -plan.depth_m / 2
    west = left + std.aisle_m / 4
    east = left + 3 * std.aisle_m / 4
    inbound, outbound = (west, east) if std.keeps_left else (east, west)
    out.append(_arrow(inbound, bottom - 2.5, 90.0))
    out.append(_arrow(outbound, bottom - 3.5, 270.0))
    out.append(
        _segment(
            (outbound - std.aisle_m / 4 + 0.2, bottom - 0.5),
            (outbound + std.aisle_m / 4 - 0.2, bottom - 0.5),
            0.3,
        )
    )
    return out


def _repair_zones(params: CarParkParams, plan: Layout) -> list[Document]:
    """Where the surface has been repaired: repairs come in groups where the ground failed, in
    the driving lanes, not evenly over the lot (chosen)."""
    rng = stream(params.seed, "repair_zones")
    count = 2 + int(plan.width_m * plan.depth_m > 2000)
    half = plan.width_m / 2
    zones = []
    for n in range(count):
        x = -half + plan.width_m * (n + float(rng.uniform(0.2, 0.8))) / count
        y = plan.aisles_y[int(rng.integers(len(plan.aisles_y)))] + float(rng.uniform(-2.0, 2.0))
        zones.append({"center_m": xy(x, y), "size_m": xy(min(9.0, half), 5.0)})
    return zones


def _within_zones(share: float, plan: Layout, zones: list[Document]) -> float:
    """The coverage inside the repair zones that gives about ``share`` of the lot, at most 0.35."""
    inside = sum(z["size_m"][0] * z["size_m"][1] for z in zones)
    return round(min(0.35, share * plan.width_m * plan.depth_m / inside), 4)


def _lanes(plan: Layout) -> list[list[list[float]]]:
    """The middle of each driving lane."""
    std = plan.standard
    lane = std.aisle_m / 4
    left = -plan.width_m / 2 + MARGIN_M + std.aisle_m / 2
    bottom = -plan.depth_m / 2
    top = plan.aisles_y[-1]
    lines = []
    for y in plan.aisles_y:
        for offset in (-lane, lane):
            lines.append([xy(left, y + offset), xy(-left, y + offset)])
    for x in (left, -left):
        for offset in (-lane, lane):
            start = bottom - THROAT_M if x < 0 else bottom + std.aisle_m / 2
            lines.append([xy(x + offset, start), xy(x + offset, top)])
    return lines


# --------------------------------------------------------------------------- the document


def _closed(polygon: tuple[Point, ...]) -> list[list[float]]:
    return [xy(*p) for p in (*polygon, polygon[0])]


def _footprint(x0: float, y0: float, x1: float, y1: float) -> Document:
    return {"center_m": xy((x0 + x1) / 2, (y0 + y1) / 2), "size_m": xy(x1 - x0, y1 - y0)}


def _ageing(params: CarParkParams) -> float:
    """How far the asphalt has weathered from dark (0) towards pale (1)."""
    return pick(params.ageing, params.condition, 0.3, 0.7)


def _asphalt(use: Materials, ageing: float) -> str:
    if use.measured:
        return use("asphalt_aged" if ageing >= 0.5 else "asphalt_dark")
    return use.tone("asphalt", "asphalt_dark", "asphalt_aged", ageing)


def _paler(use: Materials, ageing: float) -> str:
    """Polished by wheels."""
    if use.measured:
        return use("asphalt_aged")
    return use.tone("asphalt_polished", "asphalt_dark", "asphalt_aged", ageing, 1.15)


def _patch(use: Materials, ageing: float) -> str:
    """Newer than what is round it."""
    if use.measured:
        return use("asphalt_dark")
    return use.tone("asphalt_patch", "asphalt_dark", "asphalt_aged", ageing, 0.90)


def _crack(use: Materials, ageing: float) -> str:
    """The shaded inside of a crack."""
    return use.tone("crack_shade", "asphalt_dark", "asphalt_aged", ageing, 0.55)


def _layers(params: CarParkParams, plan: Layout, use: Materials) -> list[Document]:
    c = params.condition
    std = plan.standard
    walk0 = plan.walkway_x[0]
    ageing = _ageing(params)
    layers: list[Document] = []

    def add(amount: float, layer: Document) -> None:
        if amount > 0:
            layers.append(layer)

    lanes = _lanes(plan)
    tracks = pick(params.tyre_tracks, c, 0.2, 0.3)
    add(
        tracks,
        {"type": "paths", "name": "tyre_tracks", "material": _paler(use, ageing),
         "polylines_m": lanes, "width_m": 0.6, "gauge_m": 1.6, "softness_m": 0.6,
         "strength": tracks, "patchiness": 0.5},
    )  # fmt: skip
    add(
        tracks,
        {"type": "paths", "name": "pale_aisles", "material": _paler(use, ageing),
         "polylines_m": [[xy(line[0][0], y), xy(-line[0][0], y)] for y in plan.aisles_y
                         for line in lanes[:1]],
         "width_m": mm(std.aisle_m * 0.6), "softness_m": 2.0, "strength": min(1.0, 2 * tracks),
         "patchiness": 0.6},
    )  # fmt: skip
    drips = round(curve(c, 0.08, 0.2), 4)
    add(
        drips,
        {"type": "paths", "name": "drip_line", "material": use("oil"), "polylines_m": lanes,
         "width_m": 0.3, "softness_m": 0.6, "strength": drips, "patchiness": 0.9},
    )  # fmt: skip
    patches = pick(params.patch_share, c, 0.03, 0.10)
    zones = _repair_zones(params, plan)
    add(
        patches,
        {"type": "patches", "name": "patches", "material": _patch(use, ageing),
         "coverage": _within_zones(patches, plan, zones), "size_m": [0.4, 4.5], "aspect_min": 0.18,
         "ragged_m": 0.12, "rotation_jitter_deg": 3.0,
         "brightness": {"cv": 0.06, "scales_m": [2.5, 0.8]},
         "seam": {"material": _crack(use, ageing), "width_m": 0.02},
         "masks": [{"type": "near_footprints", "footprints": zones,
                    "distance_m": 2.0, "fade_m": 2.0}]},
    )  # fmt: skip
    if c >= 0.4 and params.patch_share is None:  # a service trench dug across the lot (chosen)
        x = mm(walk0 - (walk0 + plan.width_m / 2) * 0.55)
        layers.append(
            {"type": "paths", "name": "trench", "material": _patch(use, ageing),
             "polylines_m": [[xy(x, -plan.depth_m / 2 - 1), xy(x + 0.6, plan.footway_y[0])]],
             "width_m": 0.5, "softness_m": 0.02, "strength": 1.0, "ragged_m": 0.04,
             "patchiness": 0.0}
        )  # fmt: skip

    # --- cracks
    length = pick(params.crack_m_per_m2, c, 0.25, 1.0)
    share = params.sealed_share
    if share is None:
        share = 0.5 if c <= 0.5 else round(0.5 - 0.6 * (c - 0.5), 4)
    for name, material, part, width in (
        ("cracks_sealed", use("sealant"), share, 0.03),
        ("cracks", _crack(use, ageing), 1.0 - share, curve(c, 0.006, 0.019, new=0.006)),
    ):
        wanted = length * part
        if wanted >= 0.002:
            layers.append(
                {"type": "cracks", "name": name, "material": material,
                 "spacing_m": mm(min(2 * (1 - BROKEN) * _CRACK_AREA / wanted, 1000.0)),
                 "width_m": mm(width),
                 "broken": BROKEN, "rotation_deg": 0.0, "jagged_m": 0.02}
            )  # fmt: skip
    fatigue = round(max(0.0, curve(c, 0.0, 0.3)), 4)
    if params.crack_m_per_m2 is None and fatigue > 0:
        layers.append(
            {"type": "cracks", "name": "fatigue", "material": _crack(use, ageing),
             "pattern": "block", "spacing_m": 0.3, "width_m": 0.012, "area_fraction": fatigue,
             "masks": [{"type": "near_polyline", "polylines_m": lanes[: 2 * len(plan.aisles_y)],
                        "distance_m": 1.2, "fade_m": 0.4}]}
        )  # fmt: skip
    return layers


def _oil_layers(
    params: CarParkParams, plan: Layout, use: Materials, stains: list[list[float]]
) -> list[Document]:
    if not stains:
        return []
    size = curve(params.condition, 0.35, 0.6, new=0.15)
    return [
        {"type": "spots", "name": "oil_drips", "material": use("oil"), "centers_m": stains,
         "diameter_m": [mm(size), mm(2 * size)], "strength": [0.12, 0.35], "softness": 1.0,
         "droplets": 16, "scatter_m": 0.25},
        {"type": "spots", "name": "oil_stains", "material": use("oil"), "centers_m": stains,
         "diameter_m": [mm(0.5 * size), mm(size)], "strength": [0.5, 0.95], "softness": 0.6,
         "droplets": 6, "scatter_m": 0.15},
    ]  # fmt: skip


def _concrete_layers(params: CarParkParams, plan: Layout, use: Materials) -> list[Document]:
    c = params.condition
    walk0, walk1 = plan.walkway_x
    y_foot, y_top = plan.footway_y
    half = plan.width_m / 2
    door = (walk0 + walk1) / 2
    slabs: list[tuple[float, float, float, float]] = []
    joints: list[Document] = []
    for low, high, _, _ in plan.rows:
        n = math.ceil((high - low) / 2.5)
        step = (high - low) / n
        slabs += [(walk0, low + i * step, walk1, low + (i + 1) * step) for i in range(n)]
        joints += [_segment((walk0, low + i * step), (walk1, low + i * step), 0.015)
                   for i in range(n + 1)]  # fmt: skip
    n = math.ceil(plan.width_m / 3.0)
    step = plan.width_m / n
    slabs += [(-half + i * step, y_foot, -half + (i + 1) * step, y_top) for i in range(n)]
    joints += [_segment((-half + i * step, y_foot), (-half + i * step, y_top), 0.015)
               for i in range(1, n)]  # fmt: skip
    apron = (door - 1.5, y_top, door + 1.5, y_top + 1.0)

    def on(rectangles: list[tuple[float, float, float, float]]) -> list[Document]:
        return [{"type": "near_footprints", "footprints": [_footprint(*r) for r in rectangles]}]

    layers = [
        _grass.noise("concrete", use("concrete"), 1.0, [1.0], masks=on([*slabs, apron]),
               brightness=curve(c, 0.08, 0.12, new=0.03))
    ]  # fmt: skip
    order = stream(params.seed, "slabs").permutation(len(slabs))
    replaced = round(curve(c, 0.08, 0.15) * len(slabs))
    if replaced:
        layers.append(
            _grass.noise("slabs_replaced", use("concrete_new"), 1.0, [1.0],
                   masks=on([slabs[i] for i in sorted(order[:replaced])]))
        )  # fmt: skip
    layers.append(
        {"type": "markings", "name": "slab_joints", "material": use("crack"), "strokes": joints,
         "wear": 0.0}
    )  # fmt: skip
    grime = round(curve(c, 0.2, 0.4), 4) if params.dirt is None else params.dirt
    if grime > 0:
        layers.append(
            {"type": "paths", "name": "foot_grime", "material": use("grime"),
             "polylines_m": [[xy(door, plan.rows[0][0]), xy(door, y_top + 1.0)],
                             [xy(-half + 2.0, (y_foot + y_top) / 2),
                              xy(half - 2.0, (y_foot + y_top) / 2)]],
             "width_m": 0.9, "softness_m": 0.8, "strength": grime, "patchiness": 0.6}
        )  # fmt: skip
    return layers


def _marking_layers(params: CarParkParams, plan: Layout, use: Materials) -> list[Document]:
    left = params.paint_left
    if left is None:
        left = round(1.0 - curve(params.condition, 0.40, 0.75), 4)
    fade = round(curve(params.condition, 0.30, 0.75), 4)
    # Paint fades towards the asphalt's tone as well as flaking off.
    white = use.tone("line_paint", "white_paint", "asphalt_aged", fade)
    traffic = round(max(0.17, 1.0 - 1.3 * (1.0 - left)), 4)
    lines = [_segment(a, b) for a, b in plan.dividers]
    accessible = [s for zone in plan.hatches for s in _hatching(zone)]
    accessible += [s for bay in plan.bays if bay.accessible for s in _wheelchair(bay)]
    drains = []
    for y in plan.aisles_y:
        for x in (-plan.width_m / 4, plan.width_m / 4):
            at = y - plan.standard.aisle_m / 2 + 0.45
            drains.append(_segment((x - 0.22, at), (x + 0.22, at), 0.3))
    # Where wheels roll over the crossing its stripes wear through first (chosen).
    walk0, walk1 = plan.walkway_x
    scuffed = round(min(1.0, 1.6 * (1.0 - left)), 4)
    scuffs: list[Document] = []
    if scuffed > 0:
        rolled = [
            _footprint(walk0, y - plan.standard.aisle_m / 2, walk1, y + plan.standard.aisle_m / 2)
            for y in plan.aisles_y
        ]
        scuffs.append(
            {"type": "paths", "name": "crossing_wear",
             "material": _asphalt(use, _ageing(params)), "polylines_m": _lanes(plan),
             "width_m": 0.55, "gauge_m": 1.6, "softness_m": 0.4, "strength": scuffed,
             "patchiness": 0.7,
             "masks": [{"type": "near_footprints", "footprints": rolled, "distance_m": 0.3}]}
        )  # fmt: skip
    return [
        {"type": "markings", "name": "bay_lines", "material": white,
         "strokes": lines, "paint_left": left},
        {"type": "markings", "name": "accessible_marks", "material": use("yellow_paint"),
         "strokes": accessible, "paint_left": left},
        {"type": "markings", "name": "aisle_marks", "material": white,
         "strokes": _aisle_marks(plan), "paint_left": traffic},
        *scuffs,
        {"type": "markings", "name": "drains", "material": use("metal"), "strokes": drains},
    ]  # fmt: skip


def _dirt_layers(params: CarParkParams, plan: Layout, use: Materials) -> list[Document]:
    c = params.condition
    kerb = [_closed(plan.paved)]
    layers: list[Document] = []

    def near_kerb(distance: float, fade: float) -> list[Document]:
        return [{"type": "near_polyline", "polylines_m": kerb, "distance_m": distance,
                 "fade_m": fade}]  # fmt: skip

    edge = pick(params.kerb_dirt, c, 0.30, 0.70)
    if edge > 0:
        layers.append(
            _grass.noise("kerb_dirt", use("dirt"), edge, [3.0, 0.8, 0.2, 0.05],
                   masks=near_kerb(0.6, 0.4))
        )  # fmt: skip
        drains = [
            _footprint(x - 0.3, y - plan.standard.aisle_m / 2, x + 0.3,
                       y - plan.standard.aisle_m / 2 + 0.6)
            for y in plan.aisles_y
            for x in (-plan.width_m / 4, plan.width_m / 4)
        ]  # fmt: skip
        layers.append(
            _grass.noise("silt", use("dirt"), edge, [1.2, 0.3, 0.08],
                   masks=[{"type": "near_footprints", "footprints": drains, "distance_m": 0.9}])
        )  # fmt: skip
    field = pick(params.dirt, c, 0.02, 0.08)
    if field > 0:
        layers.append(
            _grass.noise("dirt", use("grime"), field, [2.5, 0.6, 0.2, 0.07], softness=1.0,
                   warp=(0.3, 1.0))
        )  # fmt: skip
    weeds = pick(params.weeds, c, 0.08, 0.35)
    if weeds > 0:
        layers.append(
            _grass.noise("weeds", use("weeds"), weeds, [1.5, 0.3, 0.08], softness=0.3,
                   masks=near_kerb(0.3, 0.1))
        )  # fmt: skip
    litter = pick(params.litter_per_100m2, c, 0.2, 1.0)
    if litter > 0:
        layers.append(
            {"type": "spots", "name": "litter", "material": use("litter"),
             "density_per_m2": round(litter / 100.0, 6), "diameter_m": [0.06, 0.25],
             "strength": [0.7, 1.0], "softness": 0.1, "irregularity": 1.4, "core": 0.0}
        )  # fmt: skip
    return layers


def _verge_layers(params: CarParkParams, plan: Layout, use: Materials) -> list[Document]:
    """Grass outside the paved area, over everything above."""
    c = params.condition
    outside: list[Document] = [
        {"type": "inside_polygon", "polygon_m": [xy(*p) for p in plan.paved], "invert": True}
    ]
    turf = _grass.turf(
        use, curve(c, 0.5, 0.7, new=0.3), dry=curve(c, 0.2, 0.45), thatch=curve(c, 0.03, 0.08)
    )
    layers = [{"type": "blend", "name": "verge", "masks": outside, **turf}]
    soil = curve(c, 0.05, 0.2)
    if soil > 0:
        layers.append(
            _grass.noise("verge_soil", use("soil"), soil, [1.6, 0.6, 0.2, 0.07], softness=0.7,
                         masks=outside, warp=(0.25, 1.2))
        )  # fmt: skip
    if c > 0:
        half_x, half_y = plan.width_m / 2, plan.depth_m / 2
        layers.append(
            {"type": "paths", "name": "desire_path", "material": use("soil"),
             "polylines_m": [[xy(half_x + _SURROUND_M, -half_y - _SURROUND_M),
                              xy(half_x + 2.0, -half_y - 1.0),
                              xy(half_x - 0.5, plan.rows[0][1] + 1.0)]],
             "width_m": mm(curve(c, 0.6, 1.0, new=0.4)), "softness_m": 0.4,
             "strength": round(curve(c, 0.6, 0.9), 4), "masks": outside}
        )  # fmt: skip
    return layers


@dataclass(frozen=True)
class _CarType:
    name: str
    size: tuple[float, float, float]
    share: float


_CARS = (
    _CarType("hatchback", (4.15, 1.78, 1.5), 0.35),
    _CarType("saloon", (4.6, 1.82, 1.45), 0.25),
    _CarType("suv", (4.5, 1.9, 1.7), 0.3),
    _CarType("van", (4.7, 1.9, 1.95), 0.1),
)
_PAINTS = {
    "uk": (("car_grey", 0.26), ("car_white", 0.25), ("car_black", 0.22), ("car_blue", 0.10),
           ("car_silver", 0.09), ("car_red", 0.05), ("car_brown", 0.01), ("car_green", 0.01),
           ("car_yellow", 0.01)),
    "us": (("car_white", 0.31), ("car_grey", 0.21), ("car_black", 0.19), ("car_blue", 0.10),
           ("car_red", 0.07), ("car_silver", 0.08), ("car_brown", 0.015), ("car_green", 0.01),
           ("car_yellow", 0.015)),
}  # fmt: skip
"""Shares of paint colours for Europe (``uk``) and North America (``us``), from the Axalta
Global Automotive Color Popularity Report 2025 as reported by two trade sites. Europe: grey
26 %, white 25 %, black 22 % (pcimag.com/articles/114283). North America: white 31 %, grey 21 %,
black 19 %, blue 10 %, silver 8 %, red 7 % (autobodynews.com/news/
what-axaltas-2025-color-data-reveals-about-refinish-complexity). The other shares are chosen to
make up the rest. These are shares of new cars, not of parked ones."""

_MODELS = {
    "hatchback": ("hatchback_city", "hatchback_compact", "hatchback_supermini"),
    "saloon": ("saloon_compact", "saloon_midsize"),
    "estate": ("estate_midsize", "estate_large_1980s"),
    "suv": ("suv_compact", "suv_large", "offroad_short"),
    "mpv": ("mpv_large",),
    "van": ("van_full_size", "van_panel_large"),
    "pickup": ("pickup_extended_cab", "pickup_dual_rear_wheel"),
    "coupe": ("coupe_fastback", "sports_car_mid_engine"),
    "truck": ("truck_service_pickup", "truck_box_cabover", "truck_box_cabover_deflector"),
}
_MIX = {
    "uk": {"hatchback": 0.44, "saloon": 0.12, "estate": 0.11, "suv": 0.22, "mpv": 0.04,
           "van": 0.05, "coupe": 0.012, "pickup": 0.005, "truck": 0.003},
    "us": {"saloon": 0.21, "suv": 0.42, "pickup": 0.18, "hatchback": 0.07, "estate": 0.02,
           "mpv": 0.04, "van": 0.03, "coupe": 0.027, "truck": 0.003},
}  # fmt: skip
"""Shares of kinds of vehicle in a European and a North American car park, chosen."""
VEHICLE_KINDS: Mapping[str, tuple[str, ...]] = MappingProxyType(_MODELS)
"""The library's vehicle models the recipe parks, by kind."""
_OVERHANG_M = 0.7
"""How far a long vehicle may stick out of its bay into the aisle (chosen)."""
_CLEARANCE_M = 0.02
"""Least width of the bay a footprint leaves free, so that neighbours never touch."""


def _models(library: AssetLibrary | None, std: _Standard, pixel_m: float) -> dict[str, list[Asset]]:
    """The library's vehicles of each kind that fit a bay."""
    if library is None:
        return {}
    out = {}
    for kind, ids in _MODELS.items():
        fitting = [
            a
            for a in (library.get(i, pixel_m) for i in ids)
            if a is not None
            and a.length_m <= std.bay_depth_m + _OVERHANG_M
            and a.width_m <= std.bay_width_m - _CLEARANCE_M
        ]
        if fitting:
            out[kind] = fitting
    return out


def _popularity(plan: Layout, seed: int, effect: str) -> list[int]:
    """Bays in the order they would be taken: those near the walkway tend to come first."""
    walk = (plan.walkway_x[0] + plan.walkway_x[1]) / 2
    keys = stream(seed, effect).random(len(plan.bays))
    weighted = []
    for n, bay in enumerate(plan.bays):
        distance = abs((bay.x0 + bay.x1) / 2 - walk) + 0.7 * (plan.footway_y[0] - bay.y_back)
        weight = 0.25 + math.exp(-distance / 20.0)
        if bay.accessible:
            weight *= 0.3
        weighted.append((-(keys[n] ** (1.0 / weight)), n))
    return [n for _, n in sorted(weighted)]


def _engine_at_back(seed: int, bays: int) -> np.ndarray:
    """Whether each bay is usually parked in nose first (so the engine is at its back)."""
    return stream(seed, "nose").random(bays) < 0.7


def _stains(params: CarParkParams, plan: Layout) -> list[list[float]]:
    share = params.oil_bay_share
    if share is None:
        share = curve(params.condition, 0.40, 0.70)
    count = round(share * len(plan.bays))
    chosen = sorted(_popularity(plan, params.seed, "oil")[:count])
    at_back = _engine_at_back(params.seed, len(plan.bays))
    out = []
    for n in chosen:
        bay = plan.bays[n]
        end, other = (bay.y_back, bay.y_open) if at_back[n] else (bay.y_open, bay.y_back)
        out.append(xy((bay.x0 + bay.x1) / 2, end + math.copysign(1.0, other - end)))
    return out


_MODEL_CAP = 0.2
"""No one model is expected to make up more of the cars than this, when at least five qualify
(chosen)."""


def _model_shares(models: Mapping[str, list[Asset]], mix: Mapping[str, float]) -> list[float]:
    """The probability of each model, in the order of ``models``: its kind's share split among
    the models of that kind, then capped, the excess going to the others."""
    raw = np.array([mix[kind] / len(found) for kind, found in models.items() for _ in found])
    shares = raw / raw.sum()
    cap = max(_MODEL_CAP, 1.0 / len(shares))
    capped = np.zeros(len(shares), dtype=bool)
    while bool((shares > cap + 1e-12).any()):
        capped |= shares > cap
        rest = raw[~capped]
        shares = np.full(len(raw), cap)
        shares[~capped] = rest * (1.0 - cap * capped.sum()) / rest.sum()
    return [float(s) for s in shares]


def _mix_note(models: Mapping[str, list[Asset]], mix: Mapping[str, float]) -> list[str]:
    """A line for the description when the models that qualify cannot give the stated mix."""
    if not models:
        return []
    shares = iter(_model_shares(models, mix))
    got = {kind: sum(next(shares) for _ in found) for kind, found in models.items()}
    total = sum(mix.values())
    if max(abs(got.get(kind, 0.0) - share / total) for kind, share in mix.items()) <= 0.05:
        return []
    named = ", ".join(f"{kind} {share:.0%}" for kind, share in got.items())
    count = sum(len(found) for found in models.values())
    return [
        f"Note: the vehicle models that qualify at this pixel and bay size ({count}) cannot "
        f"give the stated mix of kinds; the mix here is {named}."
    ]


def _cars(
    params: CarParkParams, plan: Layout, use: Materials, library: AssetLibrary | None
) -> tuple[list[tuple[str, Document]], dict[str, Document]]:
    """``(objects, their layered surfaces)``. Every bay draws its car whether used or not, so
    that changing the occupancy does not change the cars."""
    n = len(plan.bays)
    rng = stream(params.seed, "cars")
    kind = rng.choice(len(_CARS), size=n, p=[t.share for t in _CARS])
    paints = _PAINTS[params.standard]
    paint = rng.choice(len(paints), size=n, p=[s for _, s in paints])
    models = _models(library, plan.standard, params.pixel_m)
    mix = _MIX[params.standard]
    drawn = stream(params.seed, "models").random(n)
    fleet = [a for found in models.values() for a in found]
    edges = np.cumsum(_model_shares(models, mix)) if fleet else np.zeros(0)
    offsets = np.clip(rng.normal(0.0, (0.08, 0.12), size=(n, 2)), -0.25, 0.25)
    yaw = np.clip(rng.normal(0.0, 1.5, size=n), -4.0, 4.0)
    soil = stream(params.seed, "car_dirt").random(n)
    swapped = rng.random(n) < 0.1  # this time the other way round
    at_back = _engine_at_back(params.seed, n) ^ swapped
    most = params.car_dirt
    if most is None:
        most = curve(params.condition, 0.12, 0.3)
    used = sorted(_popularity(plan, params.seed, "occupancy")[: round(params.occupancy * n)])

    objects: list[tuple[str, Document]] = []
    surfaces: dict[str, Document] = {}
    for number, index in enumerate(used, start=1):
        bay, car = plan.bays[index], _CARS[kind[index]]
        length, width, height = car.size
        asset = None
        if fleet:
            at = int(np.searchsorted(edges, drawn[index]))
            asset = fleet[min(at, len(fleet) - 1)]
            length, width, height = asset.length_m, asset.width_m, asset.height_m
        towards_back = 90.0 if bay.y_back > bay.y_open else 270.0
        heading = (towards_back if at_back[index] else towards_back + 180.0) % 360.0
        # a long, wide vehicle cannot stand as far out of line without crossing its bay
        spare = max(0.0, bay.x1 - bay.x0 - _CLEARANCE_M - width)
        limit = max(0.0, math.degrees(math.asin(min(1.0, spare / length))) - 0.005)
        heading = round(heading + float(np.clip(yaw[index], -limit, limit)), 2)
        turn = math.radians(heading)
        cos, sin = abs(math.cos(turn)), abs(math.sin(turn))
        reach_x = (length * cos + width * sin) / 2
        reach_y = (length * sin + width * cos) / 2
        slack_x = max(0.0, (bay.x1 - bay.x0) / 2 - reach_x - 0.001)
        slack_y = max(0.0, abs(bay.y_back - bay.y_open) / 2 - reach_y - 0.001)
        x = (bay.x0 + bay.x1) / 2 + float(np.clip(offsets[index, 0], -slack_x, slack_x))
        y = (bay.y_open + bay.y_back) / 2 + float(np.clip(offsets[index, 1], -slack_y, slack_y))
        if 2 * reach_y > abs(bay.y_back - bay.y_open):  # it sticks out into the aisle
            y = bay.y_back - math.copysign(reach_y, bay.y_back - bay.y_open)
        name = f"car_{number:03d}"
        role = paints[paint[index]][0]
        amount = round(float(most * soil[index]), 3)
        if asset is not None:
            entry = mesh_object(
                asset, params.pixel_m, use, (x, y, 0.0), heading, "vehicle", paint=role
            )
            if amount > 0:
                entry["dirt"] = {"material": use("car_dirt"), "amount": amount}
            objects.append((name, entry))
            continue
        material = use(role)
        if params.glazing:
            surface = f"surface_{name}"
            ahead = (math.cos(turn), math.sin(turn))
            aside = (-ahead[1], ahead[0])

            def pane(
                along: float,
                depth: float,
                x: float = x,
                y: float = y,
                ahead: Point = ahead,
                aside: Point = aside,
                width: float = width,
                length: float = length,
            ) -> Document:
                cx, cy = x + ahead[0] * along * length, y + ahead[1] * along * length
                half = width / 2 - 0.15
                return _segment(
                    (cx - aside[0] * half, cy - aside[1] * half),
                    (cx + aside[0] * half, cy + aside[1] * half),
                    depth,
                )

            glass = [pane(0.16, 0.17 * length)]
            glass.append(pane(-0.3 if car.name != "saloon" else -0.22, 0.1 * length))
            surfaces[surface] = {
                "type": "layered",
                "base": {"material": material},
                "layers": [
                    {"type": "markings", "name": "glazing", "material": use("glass"),
                     "strokes": glass}
                ],
            }  # fmt: skip
            material = surface
        entry = {
            "geometry": {"type": "box", "size_m": [length, width, height]},
            "transform": {
                "translation_m": [mm(x), mm(y), mm(height / 2)],
                "rotation_deg": [0.0, 0.0, heading],
            },
            "material": material,
            "semantic_class": "vehicle",
        }
        if amount > 0:
            entry["dirt"] = {"material": use("car_dirt"), "amount": amount}
        objects.append((name, entry))
    return objects, surfaces


def _box(
    x0: float, y0: float, x1: float, y1: float, height: float, material: str, label: str
) -> Document:
    return {
        "geometry": {"type": "box", "size_m": [mm(x1 - x0), mm(y1 - y0), height]},
        "transform": {"translation_m": [mm((x0 + x1) / 2), mm((y0 + y1) / 2), height / 2]},
        "material": material,
        "semantic_class": label,
    }


def _kerbs(plan: Layout, use: Materials) -> list[tuple[str, Document]]:
    """Kerbs just outside the paved outline; the entrance and the building's apron are open."""
    (x0, y0), (t0, _), (_, south), (t1, _) = plan.paved[:4]
    x1, top = plan.paved[5][0], plan.paved[6][1]
    door0, door1 = plan.paved[9][0], plan.paved[8][0]
    k = KERB_M
    boxes = (
        (x0 - k, y0 - k, t0, y0),
        (t1, y0 - k, x1 + k, y0),
        (t0 - k, south, t0, y0 - k),
        (t1, south, t1 + k, y0 - k),
        (x0 - k, y0, x0, top),
        (x1, y0, x1 + k, top),
        (x0 - k, top, door0, top + k),
        (door1, top, x1 + k, top + k),
    )
    material = use("concrete")
    return [
        (f"kerb_{n}", _box(*box, KERB_HEIGHT_M, material, "kerb"))
        for n, box in enumerate(boxes, start=1)
    ]


def _islands(
    params: CarParkParams, plan: Layout, use: Materials, library: AssetLibrary | None
) -> tuple[list[tuple[str, Document]], dict[str, Document]]:
    """Kerbed planting at the row ends, with trees and lamp poles, and the islands' surface."""
    std = plan.standard
    left = -plan.width_m / 2 + MARGIN_M + std.aisle_m
    y_top = plan.paved[6][1]
    door = (plan.walkway_x[0] + plan.walkway_x[1]) / 2
    objects: list[tuple[str, Document]] = []
    islands: list[tuple[float, float, float, float]] = []
    for low, high, first, last in plan.rows:
        inset = 0.15
        for x0, x1 in ((left, first - LINE_M), (last + LINE_M, -left)):
            islands.append((x0 + inset, low + inset, x1 - inset, high - inset))
    use("concrete")
    planting = stream(params.seed, "planting")
    trees = matching(library, params.pixel_m, "vegetation", "tree")
    shrubs = matching(library, params.pixel_m, "vegetation", "shrub")
    lamps = matching(library, params.pixel_m, "infrastructure", "street_lamp")
    for n, (x0, y0, x1, y1) in enumerate(islands, start=1):
        objects.append(
            (f"island_{n}", _box(x0, y0, x1, y1, KERB_HEIGHT_M, "island_surface", "island"))
        )
        centre = [mm((x0 + x1) / 2), mm((y0 + y1) / 2)]
        low_m = min(x1 - x0, y1 - y0)
        away = -1.0 if centre[0] < 0 else 1.0  # from the island's bays, toward the aisle
        lamp: Document | None = None
        taken: tuple[float, float, float] | None = None  # the lamp's x and half sizes
        if n % 3 == 1 and lamps:
            model = lamps[0]
            turned = model.width_m < model.length_m  # the short side toward the bays
            turn = (90.0 if turned else 0.0) + 180.0 * float(planting.integers(2))
            half_x = min(model.length_m, model.width_m) / 2
            half_y = max(model.length_m, model.width_m) / 2
            shift = max(0.0, half_x - (x1 - x0) / 2)
            if shift < (x1 - x0) / 2 - 0.2:  # the column still stands on the island
                at_x = mm(centre[0] + away * shift)
                lamp = mesh_object(
                    model, params.pixel_m, use, (at_x, centre[1], KERB_HEIGHT_M), turn, "pole"
                )
                taken = (at_x, half_x, half_y)
        if n % 3 == 1 and lamp is None:
            lamp = {
                "geometry": {"type": "cylinder", "radius_m": 0.12, "height_m": 6.0},
                "transform": {"translation_m": [*centre, KERB_HEIGHT_M + 3.0]},
                "material": use("metal"),
                "semantic_class": "pole",
            }
            taken = (centre[0], 0.12, 0.12)
        for k in range(int(planting.integers(1, 4)) if shrubs else 0):
            bush = shrubs[int(planting.integers(len(shrubs)))]
            size = max(bush.length_m, bush.width_m)
            grown = float(planting.uniform(0.55, 0.85)) * min(1.0, low_m / size)
            room = max(0.0, (x1 - x0 - grown * size) / 2)
            at = (centre[0] + float(planting.uniform(-room, room)),
                  y0 + (y1 - y0) * (0.2 + 0.6 * (k % 2)), KERB_HEIGHT_M)  # fmt: skip
            turn = float(planting.uniform(0, 360))
            reach = grown * math.hypot(bush.length_m, bush.width_m) / 2
            if taken is not None and (
                abs(at[0] - taken[0]) < taken[1] + reach
                and abs(at[1] - centre[1]) < taken[2] + reach
            ):
                continue  # it would grow into the lamp
            objects.append((f"shrub_{n}_{k + 1}", mesh_object(
                bush, params.pixel_m, use, at, turn, "shrub", scale=grown)))  # fmt: skip
        if lamp is not None:
            objects.append((f"lamp_{n}", lamp))
        elif trees:
            tree = trees[int(planting.integers(len(trees)))]
            across = math.hypot(tree.length_m, tree.width_m) / 2
            # the crown may not reach over the bays: it is set toward the aisle instead
            most = min(x1 - x0 - 0.2, (y1 - y0) / 2 + 0.1)
            grown = float(planting.uniform(0.8, 1.0)) * min(1.0, most / across)
            at_x = mm(centre[0] + away * max(0.0, grown * across - (x1 - x0) / 2))
            objects.append((f"tree_{n}", mesh_object(
                tree, params.pixel_m, use, (at_x, centre[1], KERB_HEIGHT_M),
                float(planting.uniform(0, 360)), "tree", scale=grown)))  # fmt: skip
        else:
            radius = mm(min((x1 - x0) / 2 - 0.02, (y1 - y0) / 2 - 0.02, 1.3))
            objects.append((f"tree_{n}", _tree(centre, radius, 3.0, use)))
    rng = stream(params.seed, "trees")
    half_x = plan.width_m / 2
    x = -half_x + 2.0
    number = len(islands)
    while x < half_x - 1.0:
        radius = round(float(rng.uniform(1.4, 2.6)), 2)
        number += 1
        tall = trees + matching(library, params.pixel_m, "vegetation", "conifer")
        verge: Asset | None = None
        if tall:  # spaced by the model's own crown, whatever way it is turned
            verge = tall[int(planting.integers(len(tall)))]
            grown = float(planting.uniform(0.75, 1.0))
            turn = float(planting.uniform(0, 360))
            radius = math.ceil(50 * grown * math.hypot(verge.length_m, verge.width_m)) / 100
        if abs(x - door) > plan.width_m * 0.3 + radius + 0.5:
            centre = [mm(x), mm(y_top + KERB_M + radius + 0.3)]
            if verge is not None:
                objects.append((f"tree_{number}", mesh_object(
                    verge, params.pixel_m, use, (centre[0], centre[1], 0.0), turn, "tree",
                    scale=grown)))  # fmt: skip
            else:
                objects.append((f"tree_{number}", _tree(centre, radius, radius + 1.8, use)))
        x += float(rng.uniform(6.0, 10.0))
    chosen = _building(params, plan, library)
    extra: dict[str, Document] = {}
    if chosen is not None:
        y = y_top + 1.0 + chosen.width_m / 2
        entry = mesh_object(
            chosen, params.pixel_m, use, (mm(door), mm(y), 0.0), 0.0, "building")  # fmt: skip
        for slot in chosen.slots:
            mapped = use.maps and slot.maps is not None  # a map wins over the layers
            if slot.material_class.startswith("roof.bitumen_membrane") and not mapped:
                entry["slots"][slot.name] = "membrane_surface"
                extra["membrane_surface"] = _membrane(
                    use, (door, y), (chosen.length_m, chosen.width_m)
                )
        objects.append(("building", entry))
    else:
        building = _box(
            door - plan.width_m * 0.3,
            y_top + 1.0 + 0.001,
            door + plan.width_m * 0.3,
            y_top + 1.0 + _BUILDING_DEPTH_M,
            3.5,
            "roof_surface",
            "building",
        )
        objects.append(("building", building))
    for unit in range(4 if chosen is None else 0):  # plant on the roof
        x = (
            door
            - plan.width_m * 0.3
            + (unit + 0.6) * plan.width_m * 0.14
            + float(rng.uniform(0, 1))
        )
        y = y_top + 2.0 + float(rng.uniform(0.0, 2.5))
        box = _box(x, y, x + 1.6, y + 1.2, 0.8, use("metal"), "building")
        box["transform"]["translation_m"][2] = 3.9
        objects.append((f"roof_unit_{unit + 1}", box))
    surface: Document = {
        "type": "layered",
        "base": _grass.turf(
            use, 0.7, dry=curve(params.condition, 0.25, 0.45, new=0.05),
            thatch=curve(params.condition, 0.05, 0.1),
        ),
        "layers": [
            _grass.noise("soil", use("soil"), curve(params.condition, 0.15, 0.4, new=0.05),
                         [1.5, 0.4, 0.1], softness=0.4),
        ],
    }  # fmt: skip
    roof: Document = {
        "type": "layered",
        "base": {"material": use("roof"), "brightness": {"cv": 0.08, "scales_m": [3.0, 0.4]}},
        "layers": [
            _grass.noise(
                "stains",
                use("grime"),
                curve(params.condition, 0.04, 0.15),
                [3.0, 0.8, 0.2],
                softness=1.0,
            )
        ],
    }
    return objects, {"island_surface": surface, "roof_surface": roof, **extra}


ROLL_M = 1.0
"""Width of a roll of bitumen membrane: a seam every metre (chosen)."""
ROLL_LENGTH_M = 8.0


def _membrane(use: Materials, centre: tuple[float, float], size: tuple[float, float]) -> Document:
    """A bitumen membrane roof over the footprint: seams where the rolls overlap, patched
    repairs and dirt where water stands around the drains. The source texture's streaks are
    not used: they are not what a membrane looks like."""
    (x, y), (length, width) = centre, size
    west, south = x - length / 2, y - width / 2
    strokes = []
    for row in range(int(width / ROLL_M)):
        low = south + row * ROLL_M
        if row:
            strokes.append(_segment((west, low), (west + length, low), 0.08))
        at = west + (row * 2.9) % ROLL_LENGTH_M + 1.0
        while at < west + length:
            strokes.append(_segment((at, low), (at, low + ROLL_M), 0.08))
            at += ROLL_LENGTH_M
    drains = [
        [[mm(x + i * 0.3 * length), mm(y + j * 0.3 * width)],
         [mm(x + i * 0.3 * length + 0.4), mm(y + j * 0.3 * width)]]
        for i in (-1, 1)
        for j in (-1, 1)
    ]  # fmt: skip
    return {
        "type": "layered",
        "base": {"material": use("membrane"), "brightness": {"cv": 0.08, "scales_m": [3.0, 0.4]}},
        "layers": [
            _grass.noise("patches", use.tone("roof_patch", "membrane", "concrete", 0.12), 0.03,
                         [2.0, 0.8], softness=0.1),
            {"type": "markings", "name": "seams",
             "material": use.tone("roof_seam", "membrane", "concrete", 0.2),
             "strokes": strokes[:MAX_STROKES], "wear": 0.2},
            _grass.noise("ponding", use("grime"), 0.7, [1.2, 0.3], softness=0.8,
                         masks=[{"type": "near_polyline", "polylines_m": drains,
                                 "distance_m": 1.5, "fade_m": 1.0}]),
        ],
    }  # fmt: skip


def _building(params: CarParkParams, plan: Layout, library: AssetLibrary | None) -> Asset | None:
    """The library building beside the car park; ``None`` for the plain box."""
    if library is None or params.building == "box":
        return None
    if params.building is not None:
        asset = library.assets.get(params.building)
        if asset is None or asset.category != "buildings" or not asset.suits(params.pixel_m):
            raise InvalidRecipeParameterError(
                "building",
                f"is not 'box' or a building of the library that suits {params.pixel_m:g} m pixels",
            )
        return asset
    fitting = [
        asset
        for _, asset in sorted(library.assets.items())
        if asset.category == "buildings"
        and asset.suits(params.pixel_m)
        and asset.length_m <= plan.width_m * 0.9
        and asset.height_m <= _TALLEST_M
    ]
    if not fitting:
        return None
    return fitting[int(stream(params.seed, "building").integers(len(fitting)))]


def _tree(centre: list[float], radius: float, height: float, use: Materials) -> Document:
    return {
        "geometry": {"type": "sphere", "radius_m": radius},
        "transform": {"translation_m": [*centre, mm(height)]},
        "material": use("leaves"),
        "semantic_class": "tree",
    }


def build_car_park(params: CarParkParams, library: AssetLibrary | None = None) -> Document:
    """The scene document of validated parameters, with the library's assets if one is given."""
    library = None if library is None else library.drawn(params.maps)
    plan = layout(params)
    use = Materials(params)
    base_role = _asphalt(use, _ageing(params))
    layers = _layers(params, plan, use)
    layers += _oil_layers(params, plan, use, _stains(params, plan))
    layers += _concrete_layers(params, plan, use)
    layers += _marking_layers(params, plan, use)
    layers += _dirt_layers(params, plan, use)
    layers += _verge_layers(params, plan, use)

    cars, car_surfaces = _cars(params, plan, use, library)
    islands, other_surfaces = _islands(params, plan, use, library)
    objects: dict[str, Document] = {}
    for number, (name, entry) in enumerate([*cars, *_kerbs(plan, use), *islands], start=1):
        entry["instance_id"] = number
        objects[name] = entry

    xs = [p[0] for p in plan.paved]
    ys = [p[1] for p in plan.paved]
    area_size = xy(max(xs) - min(xs) + 2 * _SURROUND_M, max(ys) - min(ys) + 2 * _SURROUND_M)
    pavement: Document = {
        "type": "layered",
        "base": {
            "material": base_role,
            # Broad, soft tone; see docs/recipes.md for the measurements behind cv.
            "brightness": {
                "cv": round(curve(params.condition, 0.06, 0.08, new=0.03), 4),
                "scales_m": [24.0, 6.0, 1.5, 0.3],
            },
        },
        "layers": layers,
        "area": {
            "type": "rectangle",
            "center_m": xy(0.0, (max(ys) + min(ys)) / 2),
            "size_m": area_size,
        },
    }
    materials = {
        **use.table,
        "pavement": pavement,
        **other_surfaces,
        **car_surfaces,
    }
    accessible = sum(bay.accessible for bay in plan.bays)
    text = description(
        [
            f"A {params.standard.upper()} car park of {len(plan.bays)} bays "
            f"({accessible} accessible), {len(cars)} occupied, condition {params.condition:g}, "
            f"seed {params.seed}.",
            f"Paved area about {plan.width_m:.1f} m by {plan.depth_m:.1f} m. "
            "Written by the car_park recipe; edit freely.",
            shapes_note(library),
            *stretch_note(objects, library, params.pixel_m),
            *_mix_note(_models(library, plan.standard, params.pixel_m), _MIX[params.standard]),
        ],
        use,
    )
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": metadata("Car park", text, objects, library),
        "seed": params.seed,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "pavement", "semantic_class": "ground"},
        **({"details": use.details} if use.details else {}),
        "materials": materials,
        "objects": objects,
    }


def car_park(library: AssetLibrary | None = None, **values: object) -> Document:
    """An ordinary scene document of a car park; see :class:`CarParkParams` and the module.

    Raises:
        InvalidRecipeParameterError: a parameter is unknown or out of range.
    """
    return build_car_park(parse(CarParkParams, values), library)
