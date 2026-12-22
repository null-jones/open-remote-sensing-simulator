"""Oriented boxes and the small shapes the other modules of the document share."""

import itertools
import math
from dataclasses import dataclass

from orss.scene.recipes._common import (
    Document,
    Point,
    mm,
    xy,
)
from orss.scene.recipes.parking.geometry import (
    Polygon,
    left_of,
    unit,
)

MAX_STROKES = 1000


@dataclass(frozen=True)
class Box:
    """An oriented rectangle: centre, size along and across ``angle_deg``."""

    x: float
    y: float
    length_m: float
    width_m: float
    angle_deg: float

    def footprint(self) -> Document:
        return {
            "center_m": xy(self.x, self.y),
            "size_m": xy(self.length_m, self.width_m),
            "rotation_deg": round(self.angle_deg % 360.0, 3),
        }

    def solid(self, height: float, material: str, label: str, foot: float = 0.0) -> Document:
        return {
            "geometry": {
                "type": "box",
                "size_m": [mm(self.length_m), mm(self.width_m), mm(height)],
            },
            "transform": {
                "translation_m": [mm(self.x), mm(self.y), mm(foot + height / 2)],
                "rotation_deg": [0.0, 0.0, round(self.angle_deg % 360.0, 3)],
            },
            "material": material,
            "semantic_class": label,
        }


def polygon_of(footprint: Document) -> Polygon:
    """The corners of a footprint, as :meth:`Box.footprint` writes them."""
    (x, y), (length, width) = footprint["center_m"], footprint["size_m"]
    theta = math.radians(footprint["rotation_deg"])
    u = (math.cos(theta) * length / 2, math.sin(theta) * length / 2)
    n = (-math.sin(theta) * width / 2, math.cos(theta) * width / 2)
    return tuple(
        (x + i * u[0] + j * n[0], y + i * u[1] + j * n[1])
        for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    )


def box_along(a: Point, b: Point, width: float) -> Box:
    return Box(
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
        math.dist(a, b),
        width,
        math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])),
    )


def inscribed(polygon: Polygon) -> Box:
    """The rectangle along the longest edge that lies inside a rectangle, parallelogram or
    trapezoid."""
    edges = itertools.pairwise((*polygon, polygon[0]))
    u = unit(*max(edges, key=lambda e: math.dist(*e)))
    n = left_of(u)
    along = sorted(p[0] * u[0] + p[1] * u[1] for p in polygon)
    across = [p[0] * n[0] + p[1] * n[1] for p in polygon]
    s = (along[1] + along[-2]) / 2
    v = (min(across) + max(across)) / 2
    return Box(
        s * u[0] + v * n[0],
        s * u[1] + v * n[1],
        max(along[-2] - along[1], 0.2),
        max(max(across) - min(across), 0.2),
        math.degrees(math.atan2(u[1], u[0])),
    )


def polygon_area(polygon: Polygon) -> float:
    pairs = itertools.pairwise((*polygon, polygon[0]))
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in pairs)) / 2


def near_footprints(footprints: list[Document], **options: object) -> Document:
    return {"type": "near_footprints", "footprints": footprints, **options}


def markings_layers(
    name: str, material: str, strokes: list[Document], left: float
) -> list[Document]:
    """As many markings layers as the strokes need."""
    return [
        {
            "type": "markings",
            "name": name if start == 0 else f"{name}_{start // MAX_STROKES + 1}",
            "material": material,
            "strokes": strokes[start : start + MAX_STROKES],
            "paint_left": left,
        }
        for start in range(0, len(strokes), MAX_STROKES)
    ]


_CRACK_PIECES = 600_000
"""Most pieces of line cracks over one surface: a scene holds a million shapes in all (chosen
to leave room for the rest)."""


def _pieces_per_m2(spacing_m: float) -> float:
    """As the scene's cost check counts them (``scene.spec.surface_checks``)."""
    return 2.0 / spacing_m / min(spacing_m / 10, 0.4)


def within_budget(layers: list[Document], area_m2: float) -> list[Document]:
    """The layers, with all line cracks spaced wider where a surface of ``area_m2`` would
    otherwise hold more than it may."""
    cracks = [c for c in layers if c["type"] == "cracks" and c.get("pattern", "linear") == "linear"]
    wider = 1.0
    while sum(_pieces_per_m2(c["spacing_m"] * wider) for c in cracks) * area_m2 > _CRACK_PIECES:
        wider *= 1.1
    if wider > 1.0:
        for c in cracks:
            c["spacing_m"] = mm(c["spacing_m"] * wider)
    return layers
