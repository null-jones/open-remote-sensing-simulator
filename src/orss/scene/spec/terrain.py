"""Ground from an elevation file (ADR-0003). Nothing here opens the file."""

from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, field_validator, model_validator

from orss.scene.spec.common import Coordinate, Length
from orss.specs.base import (
    Description,
    Id,
    RelativePath,
    SpecModel,
    StrictInt,
    custom_error,
    fixed_length,
    suffix_extension,
)
from orss.specs.codes import IssueCode

__all__ = ["CREDIT_NOTICES", "ElevationFile", "Seat", "TerrainGround"]

Seat = Literal["lowest", "centre", "tilt"]
"""How an object is put on terrain (ADR-0003, decision 4)."""

ELEVATION_EXTENSIONS = (".tif", ".tiff")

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


class TerrainGround(SpecModel):
    """Ground that follows an elevation file. Object heights are above the ground under them.
    Needs ``origin``. Its instance id is 0."""

    type: Literal["terrain"] = Field(description="Selects ground from an elevation file.")
    material: Id = Field(description="Id of an entry in the scene's materials table.")
    semantic_class: Id = Field(
        default="ground", description="Label class written to the class mask for the ground."
    )
    elevation: ElevationFile = Field(description="The elevation file.")
