"""What ``buildings: detailed`` adds to a house: a gabled or hipped roof, windows, a door,
chimneys, roof windows and wall colours. All of it is invented except what the map states.

Every draw is seeded by the scene seed and the element id (the form, tile and pitch of a roof by
the lowest id of its row), so a house does not change when the map gains a building that it does
not join. The numbers written are those of :mod:`orss.scene.building`.
"""

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from pydantic import ValidationError

from orss.scene.building import (
    MAX_OPENINGS,
    THICKNESS_M,
    cover_of,
    footprint_holds,
    frame_of,
)
from orss.scene.spec.models import ExtrudedPolygon
from orss.services.osm_scene import gables, geometry

FORMS = ("gabled", "hipped", "flat")
FORM_SHARES = (0.70, 0.25, 0.05)
"""Of houses whose roof shape is not mapped; half-hipped roofs are counted as gabled."""
EAVE_M, VERGE_M = 0.4, 0.2
_LOWEST_WALL_M = 2.0
_LOWEST_FACADE_M = 2.2
WALLS = ("brick_red", "brick_yellow", "brick_dark", "render", "timber")
WALL_SHARES = (0.22, 0.17, 0.11, 0.45, 0.05)
"""Guesses for Europe: brick half in three colours, painted render, a little timber."""
BRICKS = WALLS[:3]
DOORS = ("door_grey", "door_green", "timber")
CHIMNEY_SHARE, ROOF_WINDOW_SHARE = 0.5, 0.35
PARTS_PIXEL_M = 5.0
"""At a coarser ground pixel chimneys and roof windows show nothing and are left out."""
GARAGES = frozenset(["shed", "garage", "garages"])
NOT_A_RECTANGLE = "not close enough to a rectangle"
COURTYARD = "with a courtyard"
DEPTH = "too narrow or too deep"
SIZE = "too small or too large"
LOW = "too low"


@dataclass(frozen=True)
class Roof:
    form: str
    ridge_deg: float
    rise_m: float
    eave_m: float
    """Height of the eaves."""
    tile: str


def is_house(value: str, area_m2: float) -> bool:
    low, high = gables.AREA_M2
    return value in gables.HOUSE_VALUES or (value == "yes" and low <= area_m2 <= high)


def plan_roof(
    outline: Sequence[Sequence[float]],
    holes: Sequence[object],
    party: Sequence[tuple[geometry.Point, geometry.Point]],
    mapped: str | None,
    top_m: float,
    stated: bool,
    row: np.random.Generator,
    form_draw: np.random.Generator,
) -> Roof | str | None:
    """The roof of a house: the :class:`Roof`, ``None`` for a flat one drawn or mapped, or the
    reason why a pitched roof does not fit this house. A stated height is the ridge's."""
    form = mapped or str(form_draw.choice(FORMS, p=FORM_SHARES))
    if form == "flat":
        return None
    low, high = gables.AREA_M2
    if not low <= geometry.ring_area(outline) <= high:
        return SIZE
    if holes:
        return COURTYARD
    tile, pitch = gables.tile_and_pitch(row)
    gable = gables.fit(outline, party, pitch, tile)
    if gable is None:
        deg = gables.ridge_direction(outline, party)
        _, _, right, left = gables.extent(outline, deg)
        least, most = gables.HALF_M
        return NOT_A_RECTANGLE if least <= (left - right) / 2 <= most else DEPTH
    fitted = gables.heights(gable, top_m, stated)
    if fitted is None or fitted[0] < _LOWEST_WALL_M:
        return LOW
    eave, gable = fitted
    return Roof(form, round(gable.ridge_deg % 360.0, 3), geometry.mm(gable.rise_m), eave, tile)


def wall_role(value: str, rng: np.random.Generator) -> str | None:
    """The role of a house's walls from ``building:material``, or ``None`` if it says nothing
    known."""
    value = value.split(":")[0]
    if value in ("brick", "bricks"):
        return str(rng.choice(BRICKS))
    known = {"plaster": "render", "wood": "timber", "concrete": "concrete_wall",
             "metal": "metal_light"}  # fmt: skip
    return known.get(value)


def draw_wall(rng: np.random.Generator) -> str:
    return str(rng.choice(WALLS, p=WALL_SHARES))


def _distance(point: geometry.Point, roads: np.ndarray) -> float:
    """From a point to the nearest of the segments ``(n, 2, 2)``."""
    a, d = roads[:, 0], roads[:, 1] - roads[:, 0]
    t = np.clip(((point - a) * d).sum(axis=1) / np.maximum((d**2).sum(axis=1), 1e-12), 0.0, 1.0)
    return float(np.hypot(*(a + t[:, None] * d - point).T).min())


def road_segments(lines: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    found = [segment for line in lines for segment in pairwise(line)]
    return np.array(found, np.float64).reshape(-1, 2, 2)


def _door_edge(
    outline: Sequence[Sequence[float]], blank: Set[int], width: float, roads: np.ndarray
) -> int | None:
    """The open wall long enough for a door whose middle is nearest a road, else the longest."""
    best: tuple[float, int] | None = None
    for i, a in enumerate(outline):
        b = outline[(i + 1) % len(outline)]
        length = math.dist(a, b)
        if i in blank or length < width + 0.4:
            continue
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        score = _distance(middle, roads) if len(roads) else -length
        if best is None or score < best[0] - 1e-6:
            best = (score, i)
    return None if best is None else best[1]


def facade(
    outline: Sequence[Sequence[float]],
    holes: Sequence[Sequence[Sequence[float]]],
    blank: Set[int],
    height_m: float,
    levels: float | None,
    garage: bool,
    roads: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """The ``facade`` of a house or garage whose walls are ``height_m`` high, or ``None`` where
    they are too low or too long for one."""
    if height_m < _LOWEST_FACADE_M:
        return None
    across, up = rng.uniform(0.85, 1.15, 2)
    window = [geometry.mm(1.2 * float(across)), geometry.mm(1.3 * float(up))]
    spacing = geometry.mm(float(rng.uniform(2.4, 2.8)))
    place = float(rng.uniform(0.3, 0.7))
    found: dict[str, Any] = {}
    if blank:
        found["blank"] = sorted(blank)
    if garage:
        lengths = [math.dist(a, b) for a, b in zip(outline, [*outline[1:], outline[0]],
                                                    strict=True)]  # fmt: skip
        width = geometry.mm(min(2.4, max(lengths) - 0.5))
        door = [width, geometry.mm(min(2.1, height_m - 0.2))]
        place = 0.5
    else:
        stated = None if levels is None else round(levels)
        storeys = stated if stated and stated > 0 else round(height_m / 3.0)
        storeys = min(max(storeys, 1), 100)
        rings = (outline, *holes)
        bays = sum(
            max(int((math.dist(a, b) - 0.8) // spacing), 0)
            for ring in rings
            for a, b in zip(ring, [*ring[1:], ring[0]], strict=True)
        )
        if bays * storeys + 1 > MAX_OPENINGS:
            return None
        found.update(storeys=storeys, window_m=window, spacing_m=spacing)
        door = [1.0, 2.1]
    if door[0] < 0.6:
        return found or None
    edge = _door_edge(outline, blank, door[0], roads)
    if edge is not None:
        length = math.dist(outline[edge], outline[(edge + 1) % len(outline)])
        margin = door[0] / 2 + 0.15
        at = min(max(length * place, margin), length - margin)
        found["doors"] = [[edge, geometry.mm(at)]]
        found["door_m"] = door
    return found or None


_GRID = 17
"""Places tried each way where the drawn one of a part is not on the house."""
_CHIMNEY_M, _WINDOW_M = (0.6, 0.45), (0.8, 1.0)


def _place(
    shape: ExtrudedPolygon,
    ridge_deg: float,
    size: tuple[float, float],
    drawn: tuple[float, float],
    taken: Sequence[tuple[float, float, float, float]],
    cover: Any,
) -> tuple[list[float], tuple[float, float, float, float]] | None:
    """The place nearest ``drawn`` (in the roof's frame) where a part of ``size`` stands with
    its whole foot on the house, clear of the parts ``taken`` and, given the ``cover`` of a
    pitched roof, in one slope; its world coordinates and box, or ``None``."""
    frame = frame_of(shape.outer_m, ridge_deg)
    a, b = size[0] / 2 + 0.002, size[1] / 2 + 0.002  # at_m is rounded to a millimetre
    grid = [
        (frame.along * (2 * i / (_GRID - 1) - 1), frame.across * (2 * j / (_GRID - 1) - 1))
        for i in range(_GRID)
        for j in range(_GRID)
    ]
    grid.sort(key=lambda p: (round(math.dist(p, drawn), 6), p))
    for u, v in [drawn, *grid]:
        x, y = frame.world(u, v)
        at = [geometry.mm(x), geometry.mm(y)]
        u, v = frame.local(*at)
        box = (u - a, u + a, v - b, v + b)
        if not footprint_holds(shape, frame, u, v, a, b):
            continue
        if any(box[0] < o[1] and o[0] < box[1] and box[2] < o[3] and o[2] < box[3] for o in taken):
            continue
        if (
            cover is not None
            and len({cover.which(u + i * a, v + j * b) for i in (-1, 1) for j in (-1, 1)}) > 1
        ):
            continue
        return at, box
    return None


def parts(
    entry: Mapping[str, Any], roof: Roof | None, ridge_deg: float, rng: np.random.Generator
) -> list[dict[str, Any]]:
    """The chimney and roof window of the house ``entry`` (its geometry with its roof), each
    drawn whether or not the other is; none where no place fits."""
    shape = ExtrudedPolygon.model_validate(entry)
    frame = frame_of(shape.outer_m, ridge_deg)
    along, across = frame.along, frame.across
    chimney = rng.random(5)
    window = rng.random(3)
    found: list[dict[str, Any]] = []
    taken: list[tuple[float, float, float, float]] = []
    ridge = along if roof is None or roof.form != "hipped" else max(along - across, 0.0)
    if chimney[0] < CHIMNEY_SHARE:
        u = (0.4 + 0.35 * chimney[1]) * min(ridge, along - 0.6) * (1 if chimney[2] < 0.5 else -1)
        v = 0.4 * (1 if chimney[3] < 0.5 else -1) if roof else 0.5 * across
        place = _place(shape, ridge_deg, _CHIMNEY_M, (float(u), float(v)), taken, None)
        if place is not None:
            taken.append(place[1])
            found.append(
                {"type": "chimney", "at_m": place[0], "size_m": list(_CHIMNEY_M),
                 "height_m": geometry.mm(float(0.5 + 0.4 * chimney[4]))}
            )  # fmt: skip
    if roof is not None and window[0] < ROOF_WINDOW_SHARE:
        u = (window[1] - 0.5) * 0.5 * along
        v = 0.5 * across * (1 if window[2] < 0.5 else -1)
        cover = cover_of(shape)
        place = _place(shape, ridge_deg, _WINDOW_M, (float(u), float(v)), taken, cover)
        if place is not None:
            found.append({"type": "roof_window", "at_m": place[0], "size_m": list(_WINDOW_M)})
    return found


def checked(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """``entry`` as a geometry that passes the checks of a document: without the parts that do
    not fit, else ``None``."""
    found = dict(entry)
    for _ in range(3):
        try:
            ExtrudedPolygon.model_validate(found)
            return found
        except ValidationError:  # leave out the parts one at a time, the last first
            roof = found.get("roof")
            if not roof or not roof.get("parts"):
                return None
            found["roof"] = {**roof, "parts": roof["parts"][:-1]}
    return None


def wall_height(top_m: float, base_m: float, roof: Roof | None) -> float:
    return top_m - base_m - (THICKNESS_M if roof else 0.0)
