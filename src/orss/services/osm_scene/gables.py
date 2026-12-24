"""Gable roofs for houses whose roof shape the map does not give (``buildings: plain``), and
the rectangle fit, pitch and tile both kinds of building use. All of it is assumed.

A house is a building of a house value, or a plain ``yes`` of a house's size, whose outline is
close to a rectangle 4.5 to 14 m deep. The ridge of a house with party walls runs across them
(along the row), else along the long side. The pitch and the tile colour are drawn once for
each row. A gable is three objects over the walls: two sloped planes and the brick triangles
below them, a prism laid on its side.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from orss.services.osm_scene import geometry

HOUSE_VALUES = frozenset(["house", "detached", "semidetached_house", "terrace", "residential"])
_SHAPES = (None, "gabled")
PITCH_DEG = (35.0, 45.0)
HALF_M = (2.25, 7.0)
AREA_M2 = (40.0, 1000.0)
_RECTANGULAR = 0.95
_OVERHANG_M = 0.15
_LIFT_M = 0.04
_LOWEST_EAVE_M = 2.5
TILES = ("clay_tile_r002", "clay_tile_r010", "clay_tile_r012", "clay_tile_r007",
         "concrete_tile_r006")  # fmt: skip
_TILE_SHARES = (0.25, 0.25, 0.2, 0.15, 0.15)


@dataclass(frozen=True)
class Gable:
    centre: geometry.Point
    ridge_deg: float
    """Direction of the ridge, anticlockwise from east."""
    half_m: float
    """Half the depth, from the ridge to an eave."""
    length_m: float
    rise_m: float
    tile: str


def house_like(value: str, roof_shape: str | None, area_m2: float) -> bool:
    if roof_shape not in _SHAPES or not AREA_M2[0] <= area_m2 <= AREA_M2[1]:
        return False
    return value in HOUSE_VALUES or value == "yes"


def extent(ring: Sequence[Sequence[float]], deg: float) -> tuple[float, float, float, float]:
    """``(low, high)`` along the direction ``deg``, then across it (to its left)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    along = [x * c + y * s for x, y in ring]
    across = [y * c - x * s for x, y in ring]
    return min(along), max(along), min(across), max(across)


def ridge_direction(
    outline: Sequence[Sequence[float]], party: Sequence[tuple[geometry.Point, geometry.Point]]
) -> float:
    """Across the longest party wall, else along the long side of the smallest rectangle."""
    if party:
        a, b = max(party, key=lambda e: math.dist(*e))
        return (math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) + 90.0) % 180.0
    best, direction = math.inf, 0.0
    for a, b in geometry.edges(outline):
        deg = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0
        low, high, right, left = extent(outline, deg)
        area = (high - low) * (left - right)
        if area < best - 1e-6:
            best = area
            direction = deg if high - low >= left - right else (deg + 90.0) % 180.0
    return direction


def fit(
    outline: Sequence[Sequence[float]],
    party: Sequence[tuple[geometry.Point, geometry.Point]],
    pitch_deg: float,
    tile: str,
) -> Gable | None:
    """The gable over an outline, ``None`` where it is not close enough to a rectangle."""
    deg = ridge_direction(outline, party)
    low, high, right, left = extent(outline, deg)
    half, length = (left - right) / 2, high - low
    if not HALF_M[0] <= half <= HALF_M[1]:
        return None
    if geometry.ring_area(outline) < _RECTANGULAR * 2 * half * length:
        return None
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    u, v = (low + high) / 2, (right + left) / 2
    centre = (u * c - v * s, u * s + v * c)
    return Gable(centre, deg, half, length, half * math.tan(math.radians(pitch_deg)), tile)


def heights(gable: Gable, top_m: float, stated: bool) -> tuple[float, Gable] | None:
    """The eave height and the gable: a stated height is the ridge's, an assumed one is the
    eave's. ``None`` if a stated height leaves no room for a roof."""
    if not stated:
        return top_m, gable
    eave = max(top_m - gable.rise_m, 0.6 * top_m, _LOWEST_EAVE_M)
    if top_m - eave < 0.3:
        return None
    return eave, Gable(**{**gable.__dict__, "rise_m": top_m - eave})


def tile_and_pitch(draw: Any) -> tuple[str, float]:
    """For a row, from its generator."""
    tile = str(draw.choice(TILES, p=_TILE_SHARES))
    return tile, float(draw.uniform(*PITCH_DEG))


def objects(
    gable: Gable, eave_m: float, roof: str, wall: str, dirt: Mapping[str, Any] | None
) -> dict[str, dict[str, Any]]:
    """The three objects, by a suffix for their ids; ``roof`` and ``wall`` are materials."""
    phi = math.radians(gable.ridge_deg - 90.0)  # local y along the ridge
    u = (math.cos(phi), math.sin(phi))
    v = (-math.sin(phi), math.cos(phi))
    turn = round(math.degrees(phi), 3)
    pitch = math.atan2(gable.rise_m, gable.half_m)
    slope = gable.half_m / math.cos(pitch) + _OVERHANG_M
    out: dict[str, dict[str, Any]] = {}
    for name, side in (("east", 1.0), ("west", -1.0)):
        # the plane runs from the ridge out and down past the eave
        reach = slope / 2 * math.cos(pitch)
        out[name] = {
            "geometry": {
                "type": "plane",
                "size_m": [geometry.mm(slope), geometry.mm(gable.length_m + 2 * _OVERHANG_M)],
            },
            "transform": {
                "translation_m": [
                    geometry.mm(gable.centre[0] + side * u[0] * reach),
                    geometry.mm(gable.centre[1] + side * u[1] * reach),
                    geometry.mm(eave_m + gable.rise_m - slope / 2 * math.sin(pitch) + _LIFT_M),
                ],
                "rotation_deg": [0.0, round(side * math.degrees(pitch), 3), turn],
            },
            "material": roof,
        }
    half = geometry.mm(gable.half_m)
    out["ends"] = {
        "geometry": {
            "type": "extruded_polygon",
            "outer_m": [[-half, 0.0], [half, 0.0], [0.0, geometry.mm(gable.rise_m)]],
            "top_m": geometry.mm(gable.length_m),
        },
        "transform": {
            "translation_m": [
                geometry.mm(gable.centre[0] + v[0] * gable.length_m / 2),
                geometry.mm(gable.centre[1] + v[1] * gable.length_m / 2),
                geometry.mm(eave_m),
            ],
            "rotation_deg": [90.0, 0.0, turn],
        },
        "slots": {"walls": wall, "roof": wall},
    }
    if dirt:
        for entry in out.values():
            entry["dirt"] = dict(dirt)
    return out
