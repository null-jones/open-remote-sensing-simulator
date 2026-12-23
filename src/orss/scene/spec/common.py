"""Types shared by the scene models: lengths and angles, material classes and ground regions."""

import re
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AllowInfNan,
    BeforeValidator,
    Field,
    Strict,
    WithJsonSchema,
    model_validator,
)

from orss.specs.base import Problem, SpecModel, custom_error, fixed_length, raise_problems
from orss.specs.codes import IssueCode

MAX_EXTENT_M = 1.0e6
"""Largest size or coordinate magnitude in metres (1000 km) in a local scene frame."""
ROW_ID_PATTERN = r"[a-z0-9_]+"
"""A table row's id: no ``-``, so that ``<entry>-<id>`` splits back into one entry and one row."""
MAX_POLYGON_VERTICES = 100
# Limits of extruded polygons, kept here because this module does not import numpy.
MAX_CORNERS = 2_000
"""Most points of one extruded polygon, outline and holes together."""
MAX_HOLES = 100
MAX_SCENE_CORNERS = 60_000
"""Most outline and hole points of all the objects of a scene."""
MIN_HEIGHT_M = 0.01
"""Least height of an extruded solid in a scene document."""
MAX_SEED = 2**63 - 1
CLASS_PATTERN = r"^[a-z][a-z0-9_]*((\.[a-z0-9_]+)+|(\.[a-z0-9_]+)*\.\*)$"
"""A material class (``roof.clay_tile``) or a pool of every class below a branch
(``paint.automotive.*``). The same syntax as the asset repository's manifests."""
_CLASS_RE = re.compile(CLASS_PATTERN)
MAX_CLASS_CHARS = 128
Length = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=MAX_EXTENT_M)]
Coordinate = Annotated[
    float, Strict(), AllowInfNan(False), Field(ge=-MAX_EXTENT_M, le=MAX_EXTENT_M)
]
Angle = Annotated[float, Strict(), AllowInfNan(False), Field(ge=-360, le=360)]
ScaleFactor = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=1e6)]
Fraction = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=1)]
WavelengthNm = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=100_000)]


def _check_class(value: str) -> str:
    if len(value) > MAX_CLASS_CHARS or _CLASS_RE.fullmatch(value) is None:
        raise custom_error(
            IssueCode.INVALID_ID,
            "must be a dotted material class such as 'roof.clay_tile' or 'paint.automotive.red' "
            "(lowercase letters, digits and '_', at least two parts), or a pool such as "
            f"'paint.automotive.*'; got {value[:80]!r}",
        )
    return value


ClassId = Annotated[
    str,
    Strict(),
    AfterValidator(_check_class),
    WithJsonSchema({"type": "string", "pattern": CLASS_PATTERN, "maxLength": MAX_CLASS_CHARS}),
]


Size3 = Annotated[tuple[Length, Length, Length], BeforeValidator(fixed_length(3, "[x, y, z]"))]
Size2 = Annotated[tuple[Length, Length], BeforeValidator(fixed_length(2, "[x, y]"))]
Point2 = Annotated[tuple[Coordinate, Coordinate], BeforeValidator(fixed_length(2, "[east, north]"))]


class RectangleRegion(SpecModel):
    """A rectangle on the ground."""

    type: Literal["rectangle"] = Field(description="Selects a rectangle.")
    center_m: Point2 = Field(default=(0.0, 0.0), description="Centre [east, north] in metres.")
    size_m: Size2 = Field(description="Side lengths [east-west, north-south] in metres.")
    rotation_deg: Angle = Field(
        default=0.0, description="Rotation in degrees, counter-clockwise seen from above."
    )


def _segments_cross(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    def side(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def polygon_area_m2(vertices: tuple[tuple[float, float], ...]) -> float:
    """Area of a simple polygon (shoelace), in m^2."""
    x0, y0 = vertices[0]
    total = 0.0
    for (ax, ay), (bx, by) in zip(vertices, (*vertices[1:], vertices[0]), strict=True):
        total += (ax - x0) * (by - y0) - (bx - x0) * (ay - y0)
    return abs(total) / 2


class PolygonRegion(SpecModel):
    """A simple polygon on the ground."""

    type: Literal["polygon"] = Field(description="Selects a polygon.")
    vertices_m: tuple[Point2, ...] = Field(
        min_length=3,
        max_length=MAX_POLYGON_VERTICES,
        description="Corners [east, north] in metres, in order; edges may not cross.",
    )

    @model_validator(mode="after")
    def _simple(self) -> Self:
        v = self.vertices_m
        n = len(v)
        edges = [(v[i], v[(i + 1) % n]) for i in range(n)]
        crossed = any(
            _segments_cross(*edges[i], *edges[j]) for i in range(n) for j in range(i + 2, n)
        )
        if crossed or not polygon_area_m2(v) > 0:
            raise_problems(
                [
                    Problem(
                        ("vertices_m",),
                        IssueCode.INVALID_VALUE,
                        "must outline a polygon with non-zero area whose edges do not cross; "
                        "list the corners in order around the boundary",
                    )
                ]
            )
        return self


Region = Annotated[RectangleRegion | PolygonRegion, Field(discriminator="type")]
"""Where copies are placed: ``rectangle`` or ``polygon``."""
