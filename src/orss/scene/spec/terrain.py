"""Ground from an elevation file (ADR-0003). Nothing here opens the file."""

from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, field_validator, model_validator

from orss.scene.spec.common import Coordinate, Length, Point2
from orss.specs.base import (
    Description,
    Id,
    Problem,
    RelativePath,
    SpecModel,
    StrictInt,
    custom_error,
    fixed_length,
    raise_problems,
    suffix_extension,
)
from orss.specs.codes import IssueCode
from orss.specs.hashing import NEW_FIELD, Added

__all__ = [
    "CREDIT_NOTICES",
    "ElevationFile",
    "GradedArea",
    "RigidSeat",
    "Seat",
    "TerrainGround",
]

RigidSeat = Literal["lowest", "centre", "tilt"]
"""How an object that keeps its shape is put on terrain (ADR-0003, decision 4)."""
Seat = Literal["lowest", "centre", "tilt", "drape", "plinth"]
"""As :data:`RigidSeat`, or following the ground (a long thin solid), or a building at the middle
height of its ground on a plinth."""

ELEVATION_EXTENSIONS = (".tif", ".tiff")

MAX_GRADED_AREAS = 100
MAX_GRADED_CORNERS = 200

#: the notices a well-known ``credit`` stands for, written beside what a run makes
CREDIT_NOTICES: dict[str, str] = {
    "copernicus-glo-30": (
        "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and "
        "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all "
        "rights reserved\n"
        "The organisations in charge of the Copernicus programme by law or by delegation do not "
        "incur any liability for any use of the Copernicus WorldDEM-30"
    ),
    "usgs-3dep": "Elevation data: U.S. Geological Survey, 3D Elevation Program (public domain).",
}

_Extent = Annotated[
    tuple[Coordinate, Coordinate, Coordinate, Coordinate],
    BeforeValidator(fixed_length(4, "[x_min, y_min, x_max, y_max]")),
]


class ElevationFile(SpecModel):
    """A local GeoTIFF of ground elevations and how to read it."""

    path: RelativePath = Field(
        description="Relative POSIX path to a GeoTIFF, resolved against the scene document's "
        "directory. Not read during validation."
    )
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the file, 64 lowercase hex digits (`shasum -a 256 <file>`). The "
        "file is checked against it before it is read.",
    )
    vertical_datum: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9 ._-]{1,32}$",
        description="What the elevations are measured from, required when the file does not "
        "say: 'NAVD88' for USGS 3DEP, 'EGM2008' for Copernicus GLO-30.",
    )
    unit: Literal["m"] | None = Field(
        default=None,
        description="Unit of the elevations, required when the file does not say. Only metres.",
    )
    nodata: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Value of missing posts, for a file that does not declare one.",
    )
    fill_holes_m: Length | None = Field(
        default=None,
        description="Fill holes up to this width from the posts around them; without it a "
        "missing post where ground is needed is refused.",
    )
    surface: Literal["smooth", "facets"] | None = Field(
        default=None,
        description="The ground between the posts where pixels are smaller than half their "
        "spacing: 'smooth' (default), a cubic surface through every post, which shades "
        "without facets and adds no real detail; or 'facets', flat triangles between posts.",
    )
    max_triangles: StrictInt | None = Field(
        default=None,
        ge=2,
        le=20_000_000,
        description="Thin the posts to at most this many triangles; default 4 million.",
    )
    extent_m: _Extent | None = Field(
        default=None,
        description="[x_min, y_min, x_max, y_max] in scene metres that the ground must cover at "
        "least. The ground under the camera and the objects is always covered.",
    )
    credit: Description | None = Field(
        default=None,
        description="Who made the elevation data: 'copernicus-glo-30' or 'usgs-3dep' for their "
        "notices, or the text to show beside what is made from it.",
    )

    @field_validator("path")
    @classmethod
    def _check_extension(cls, value: str) -> str:
        if suffix_extension(value) not in ELEVATION_EXTENSIONS:
            raise custom_error(
                IssueCode.UNSUPPORTED_FILE_TYPE,
                f"must end in one of {', '.join(ELEVATION_EXTENSIONS)}; got {value[:120]!r}",
            )
        return value

    @model_validator(mode="after")
    def _check_extent(self) -> Self:
        if self.extent_m is not None:
            x_min, y_min, x_max, y_max = self.extent_m
            if not (x_min < x_max and y_min < y_max and max(map(abs, self.extent_m)) <= 50_000):
                raise custom_error(
                    IssueCode.INVALID_RANGE,
                    "extent_m must be [x_min, y_min, x_max, y_max] with each minimum below its "
                    f"maximum and no value beyond 50000 m; got {list(self.extent_m)}",
                )
        return self


class GradedArea(SpecModel):
    """Ground levelled for something built on it, such as a car park or a yard: cut into the
    slope on one side and filled on the other. Inside the outline the ground is one plane, the
    one that fits the natural ground best, no steeper than ``max_slope_percent``; outside it a
    bank at ``batter_percent`` runs back to the natural ground. What is painted on it belongs in
    the layers of the ground's material."""

    outer_m: Annotated[
        tuple[Point2, ...], Field(min_length=3, max_length=MAX_GRADED_CORNERS + 1)
    ] = Field(
        description="Corners [x, y] of the outline in the scene's frame, metres, in order round "
        "the boundary (either way). Edges may not cross or touch.",
    )
    max_slope_percent: float = Field(
        default=5.0,
        ge=0,
        le=15,
        allow_inf_nan=False,
        description="Steepest the graded plane may be, percent (rise over run); 0 is level. "
        "Car parks are built at about 1 to 5.",
    )
    batter_percent: float = Field(
        default=50.0,
        ge=10,
        le=200,
        allow_inf_nan=False,
        description="Slope of the bank between the graded plane and the natural ground, "
        "percent: 50 is 1 up in 2 along. The shoulder and the toe are rounded, and the toe is "
        "uneven, which makes the bank up to 1.2 times as steep here and there.",
    )

    @model_validator(mode="after")
    def _outline(self) -> Self:
        from orss.scene.polygon import PolygonError, make_polygon

        try:
            make_polygon(self.outer_m)
        except PolygonError as error:
            where: tuple[str | int, ...] = ("outer_m",)
            if error.point is not None:
                where = (*where, error.point)
            raise_problems([Problem(where, IssueCode.INVALID_VALUE, str(error))])
        return self


class TerrainGround(SpecModel):
    """Ground that follows an elevation file. Object heights are above the ground under them.
    Needs ``origin``. Its instance id is 0."""

    type: Literal["terrain"] = Field(description="Selects ground from an elevation file.")
    material: Id = Field(description="Id of an entry in the scene's materials table.")
    semantic_class: Id = Field(
        default="ground", description="Label class written to the class mask for the ground."
    )
    elevation: ElevationFile = Field(description="The elevation file.")
    graded: Annotated[tuple[GradedArea, ...], Added(NEW_FIELD, neutral=())] = Field(
        default=(),
        max_length=MAX_GRADED_AREAS,
        description="Areas where the ground is levelled, applied in the order given.",
    )
