"""From an elevation file the user has to a terrain scene (WP-2.9c).

The part of the file a place needs is cut out into a GeoTIFF of its own, written beside the
scene that names it, and the facts a user should know about that ground are said. Nothing is
downloaded. The command line reads any file the user names; over HTTP and MCP the file has to
be in the project's folder (:func:`import_project_terrain`).

Horizontal coordinates are the file's (degrees or UTM metres); the scene's are metres east
(x) and north (y) of its origin. Heights are metres in the file's vertical datum.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import tifffile
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, model_validator

from orss._fsutil import atomic_write, read_untrusted
from orss.errors import (
    ElevationFileError,
    GeoError,
    InvalidArgumentError,
    ProductAccessError,
    ProductNotFoundError,
    SpecValidationError,
    TargetExistsError,
    UnsafePathError,
)
from orss.geo import (
    ElevationGrid,
    LocalFrame,
    TerrainSurface,
    build_terrain,
    geographic_box,
    read_elevation,
)
from orss.scene.placement import objects_extent
from orss.scene.spec.models import SceneSpec, TerrainGround
from orss.scene.spec.terrain import CREDIT_NOTICES
from orss.scene.terrain import COVER_MARGIN_M
from orss.services.material_classes import class_catalog
from orss.services.projects import (
    IssueInfo,
    PatchResult,
    SaveResult,
    get_document,
    list_documents,
    patch_document,
    save_document,
)
from orss.services.projects._paths import check_document_name, resolve_input_file
from orss.services.projects.textpatch import patch_text
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES, dump_yaml

__all__ = [
    "MAX_SIZE_M",
    "MIN_SIZE_M",
    "ProjectTerrain",
    "ProjectTerrainRequest",
    "TerrainImport",
    "TerrainReport",
    "import_project_terrain",
    "write_terrain_scene",
]

MIN_SIZE_M = 10.0
MAX_SIZE_M = 50_000.0
MAX_MARGIN_M = 5_000.0
_SUFFIXES = (".yaml", ".yml", ".json")

_Latitude = Annotated[float, Field(ge=-89.0, le=89.0, allow_inf_nan=False)]
_Longitude = Annotated[float, Field(ge=-180.0, le=180.0, allow_inf_nan=False)]
_Side = Annotated[float, Field(ge=MIN_SIZE_M, le=MAX_SIZE_M, allow_inf_nan=False)]


_BOX_ALONE = "box: already says where and how large; drop centre and size_m"
_BOX_ORDER = "box: is [south, west, north, east] with south < north, west < east"
_NO_SIZE = "size_m: is needed (or give box)"
_IN_FLAGS = {
    _BOX_ALONE: "--box: already says where and how large; drop --centre and --size-m",
    _BOX_ORDER: "--box: is south,west,north,east with south < north, west < east",
    _NO_SIZE: "--size-m: is needed (or give --box)",
}


class TerrainImport(BaseModel):
    """Which ground to take from an elevation file, and what the file does not say itself."""

    model_config = ConfigDict(extra="forbid")

    centre: tuple[_Latitude, _Longitude] | None = Field(
        default=None,
        description="[latitude, longitude] in degrees (north and east positive) of the middle "
        "of the ground; give size_m with it. A new scene has its origin here.",
    )
    box: tuple[_Latitude, _Longitude, _Latitude, _Longitude] | None = Field(
        default=None,
        description="Instead of centre and size_m: [south, west, north, east] in degrees.",
    )
    size_m: tuple[_Side, _Side] | None = Field(
        default=None,
        description="[east to west, south to north] of the ground in metres, with centre.",
    )
    unit: Literal["m"] | None = Field(
        default=None, description="Unit of the heights, for a file that does not say."
    )
    vertical_datum: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9 ._-]{1,32}$",
        description="What the heights are measured from, for a file that does not say: "
        "'NAVD88' for USGS 3DEP, 'EGM2008' for Copernicus GLO-30.",
    )
    nodata: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Value of missing posts, for a file that does not declare one.",
    )
    fill_holes_m: float | None = Field(
        default=None,
        gt=0,
        le=10_000,
        allow_inf_nan=False,
        description="Fill holes of missing posts up to this width, metres.",
    )
    margin_m: float = Field(
        default=500.0,
        ge=0,
        le=MAX_MARGIN_M,
        allow_inf_nan=False,
        description="Ground kept in the terrain file beyond the area, metres, for what a camera "
        "sees past it and the shadows cast into it.",
    )
    credit: str | None = Field(
        default=None,
        min_length=1,
        max_length=2000,
        description="Who made the elevation data: 'copernicus-glo-30' or 'usgs-3dep' for their "
        "notices, or the words to show.",
    )

    @model_validator(mode="after")
    def _place(self) -> Self:
        if self.box is not None:
            if self.centre is not None or self.size_m is not None:
                raise ValueError(_BOX_ALONE)
            south, west, north, east = self.box
            if not (south < north and west < east):
                raise ValueError(_BOX_ORDER)
        elif self.size_m is None:
            raise ValueError(_NO_SIZE)
        return self


def request_from(values: Mapping[str, object], names: Names = "fields") -> TerrainImport:
    """:class:`TerrainImport` of ``values``.

    Raises:
        InvalidArgumentError: a value does not serve; names each one as the caller knows it.
    """
    try:
        return TerrainImport.model_validate(values)
    except ValidationError as exc:
        found = []
        for error in exc.errors():
            text = error["msg"].removeprefix("Value error, ")
            if names == "flags":
                text = _IN_FLAGS.get(text, text)
            where = _name(str(error["loc"][0]), names) if error["loc"] else ""
            found.append(f"{where}: {text}" if where else text)
        raise InvalidArgumentError("; ".join(dict.fromkeys(found))) from None


class TerrainReport(BaseModel):
    """What was written and what the ground is like.

    ``extent_m`` is ``[x_min, y_min, x_max, y_max]`` in scene metres; ``lowest_m`` and
    ``highest_m`` are heights in ``vertical_datum``; ``steepest_slope_deg`` is from
    horizontal, of the triangles of the ground inside the extent; ``post_spacing_m`` is
    ``(east-west, north-south)`` of the file's own posts.
    """

    model_config = ConfigDict(extra="forbid")

    scene: str
    elevation_file: str
    elevation_bytes: int
    source_name: str
    latitude_deg: float
    longitude_deg: float
    extent_m: tuple[float, float, float, float]
    lowest_m: float
    highest_m: float
    steepest_slope_deg: float
    post_spacing_m: tuple[float, float]
    vertical_datum: str
    credit: str | None
    filled_posts: int
    added_to: bool

    def lines(self) -> list[str]:
        """The report in words, the same on every interface."""
        x0, y0, x1, y1 = self.extent_m
        east, north = self.post_spacing_m
        found = [
            f"{'added terrain to' if self.added_to else 'wrote'} {self.scene}",
            f"terrain file: {self.elevation_file} ({self.elevation_bytes / 1e6:.2f} MB)",
            f"extent: east {x0:.0f} to {x1:.0f} m, north {y0:.0f} to {y1:.0f} m round latitude "
            f"{self.latitude_deg:.5f}, longitude {self.longitude_deg:.5f}",
            f"lowest {self.lowest_m:.1f} m, highest {self.highest_m:.1f} m above "
            f"{self.vertical_datum}; steepest slope {self.steepest_slope_deg:.0f} degrees",
            f"elevation source: {self.source_name}, posts {east:.3g} m apart east to west and "
            f"{north:.3g} m north to south",
        ]
        if self.filled_posts:
            found.append(f"{self.filled_posts} missing posts were filled in")
        if self.credit is None:
            found.append(
                "credit: none given. Read your provider's terms and give credit "
                "('copernicus-glo-30', 'usgs-3dep' or the words to show)"
            )
        else:
            notice = CREDIT_NOTICES.get(self.credit, self.credit)
            found.append(f"credit: {notice}")
        if self.credit == "copernicus-glo-30":
            found.append(
                "Copernicus GLO-30 is a surface model: buildings and trees are already in the "
                "heights"
            )
        return found


_PROJECTION = (
    "GeographicTypeGeoKey",
    "ProjectedCSTypeGeoKey",
    "GTModelTypeGeoKey",
    "GeogAngularUnitsGeoKey",
    "ProjLinearUnitsGeoKey",
    "ModelTiepoint",
    "ModelPixelScale",
    "ModelTransformation",
    "GTRasterTypeGeoKey",
)
_REPROJECT = "reproject to WGS 84 or UTM, for example `gdalwarp -t_srs EPSG:4326 in.tif out.tif`"
_AS_GEOTIFF = (
    "give a GeoTIFF with its georeferencing, for example "
    "`gdal_translate -of GTiff input output.tif`"
)
_METRES = (
    "heights must be metres: convert them, for example "
    "`gdal_calc.py -A in.tif --calc='A*0.3048' --outfile=out.tif` for feet"
)


#: what each field of a request is called on the command line
_FLAGS = {
    "source": "ELEVATION",
    "centre": "--centre",
    "size_m": "--size-m",
    "box": "--box",
    "unit": "--unit",
    "vertical_datum": "--vertical-datum",
    "nodata": "--nodata",
    "fill_holes_m": "--fill-holes-m",
    "margin_m": "--margin-m",
    "credit": "--credit",
    "ground_class": "--ground-class",
    "out": "-o",
    "into": "--into",
}
Names = Literal["fields", "flags"]
"""How a refusal names what to change: fields of a request, or flags of the command line."""


def _name(field: str, names: Names) -> str:
    return _FLAGS.get(field, field) if names == "flags" else field


def _given(field: str, value: str, names: Names) -> str:
    """``field`` set to ``value``, as the caller writes it."""
    return f"{_name(field, names)}{' ' if names == 'flags' else ': '}{value}"


def _explained(error: GeoError, names: Names, size: str) -> GeoError:
    """``error`` again, naming what to change as the caller knows it (``size`` is the field
    that said how large) and how, each thing once."""
    field, text = error.field, str(error)[len(error.field) + 1 :]
    cure: str | None = None
    if field == "unit":
        if text.startswith("is needed"):
            text = (
                "is needed: the file does not name the unit of its elevations. If they are in "
                f"metres give {_given('unit', 'm', names)}; feet must be converted first (USGS "
                "3DEP and Copernicus GLO-30 are metres)"
            )
        field = _name("unit", names)
    elif field == "vertical_datum":
        if text.startswith("is needed"):
            text = (
                "is needed: the file does not say what its heights are measured from. Give it "
                "as the provider states it (USGS 3DEP is NAVD88, Copernicus GLO-30 is EGM2008)"
            )
        else:
            cure = "Leave it out to take the file's"
        field = _name("vertical_datum", names)
    elif field == "crop":
        field, cure = "place", "Choose a place inside the file, or a file that covers it"
    elif field in ("GeoKeyDirectory", "file"):
        field, cure = _name("source", names), _AS_GEOTIFF
    elif field in _PROJECTION:
        field, cure = f"{_name('source', names)} projection ({field})", _REPROJECT
    elif field in ("VerticalUnitsGeoKey", "VerticalGeoKey", "VerticalCitationGeoKey"):
        field, cure = f"vertical unit ({field})", _METRES
    elif field == "fill_holes_m":
        fill = _name("fill_holes_m", names)
        if text.startswith("is not set"):
            text = text.replace(
                "set it to the widest hole to fill", f"give {fill} the widest hole to fill"
            )
        elif "does not fill" in text:
            cure = "Give a larger one, choose another place, or use a complete file"
        field = fill
    elif field in ("extent_m", "elevation_m") or error.code == "elevation_limit":
        field = _name(size, names)
        if "ask for" in text:
            text = text.replace("extent_m", field)
        else:
            cure = "Ask for a smaller area"
    elif field == "nodata":
        field, cure = _name("nodata", names), "Leave it out to take the file's"
    else:
        return error
    if cure is not None:
        text = f"{text.rstrip('. ')}. {cure}"
    return type(error)(field, text)


@contextmanager
def _refusals(names: Names = "fields", size: str = "size_m") -> Iterator[None]:
    try:
        yield
    except GeoError as exc:
        raise _explained(exc, names, size) from None
    except UnsafePathError as exc:
        raise UnsafePathError(
            f"{_name('source', names)}: {exc}. Give the elevation file itself: not a link, "
            "folder or device"
        ) from None
    except ProductNotFoundError as exc:
        raise ProductNotFoundError(f"{_name('source', names)}: {exc}") from None
    except ProductAccessError as exc:
        raise ProductAccessError(f"{_name('source', names)}: {exc}") from None


class ProjectTerrainRequest(TerrainImport):
    """:class:`TerrainImport` into a project: the elevation file and the scene."""

    name: str = Field(max_length=64, description="The scene to make, or to add terrain to.")
    source: str = Field(
        max_length=1024,
        description="The elevation GeoTIFF, as a path inside the project folder such as "
        "'elevation/dem.tif'. Copy the file there first; a path elsewhere on the server is "
        "refused.",
    )
    add_to_existing: StrictBool = Field(
        default=False, description="Add the terrain to the scene of this name."
    )
    ground_class: str | None = Field(
        default=None,
        max_length=64,
        description="Material class of a new scene's ground, such as surface.lawn (needs "
        "spectra); without it the ground is a flat 0.2 reflectance.",
    )


@dataclass(frozen=True)
class _Cut:
    """The terrain file's bytes and what was measured on the area."""

    data: bytes
    sha256: str
    block: dict[str, Any]
    origin: tuple[float, float]
    extent_m: tuple[float, float, float, float]
    lowest_m: float
    highest_m: float
    slope_deg: float
    spacing_m: tuple[float, float]
    vertical_datum: str
    filled_posts: int


def _area(
    request: TerrainImport, origin: tuple[float, float] | None, names: Names
) -> tuple[LocalFrame, tuple[float, float, float, float]]:
    """The frame and the area ``[x_min, y_min, x_max, y_max]`` in it."""
    if request.box is not None:
        south, west, north, east = request.box
        middle = (0.5 * (south + north), 0.5 * (west + east))
    else:
        middle = request.centre or origin  # type: ignore[assignment]
        if middle is None:
            raise InvalidArgumentError(
                f"{_name('centre', names)}: is needed, or give {_name('box', names)}; "
                "the scene has no origin"
            )
    frame = LocalFrame(*(origin or middle))
    if request.box is not None:
        lat = np.linspace(south, north, 33)
        lon = np.linspace(west, east, 33)
        x, y = frame.to_local(
            np.concatenate([np.full(33, south), np.full(33, north), lat, lat]),
            np.concatenate([lon, lon, np.full(33, west), np.full(33, east)]),
        )
        extent = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    else:
        assert request.size_m is not None  # noqa: S101 - validated
        x, y = frame.to_local(*middle)
        wide, deep = request.size_m
        extent = (
            float(x) - wide / 2,
            float(y) - deep / 2,
            float(x) + wide / 2,
            float(y) + deep / 2,
        )
    x0, y0, x1, y1 = (round(v, 1) for v in extent)
    for side, length in (("east to west", x1 - x0), ("south to north", y1 - y0)):
        if not MIN_SIZE_M <= length <= MAX_SIZE_M:
            size = _name("box" if request.box is not None else "size_m", names)
            raise InvalidArgumentError(
                f"{size}: is {length:.0f} m {side}; it must be {MIN_SIZE_M:g} to {MAX_SIZE_M:g} m"
            )
    if max(map(abs, (x0, y0, x1, y1))) > MAX_SIZE_M:
        raise InvalidArgumentError(
            f"{_name('centre', names)}: the area reaches more than {MAX_SIZE_M / 1000:g} km "
            "from the scene's origin; a scene has one place: choose an area round its origin"
        )
    if origin is not None and not (x0 <= 0 <= x1 and y0 <= 0 <= y1):
        raise InvalidArgumentError(
            f"{_name('centre', names)}: the area does not hold the scene's origin "
            f"({origin[0]:g}, {origin[1]:g}); "
            f"leave {_name('centre', names)} out, or choose an area round it"
        )
    return frame, (x0, y0, x1, y1)


def _read(
    source: Path,
    request: TerrainImport,
    frame: LocalFrame,
    box: tuple[float, float, float, float],
    *,
    cover: bool,
    sha256: str | None = None,
) -> ElevationGrid:
    return read_elevation(
        source,
        crop=geographic_box(frame, *box),
        require_cover=cover,
        expected_sha256=sha256,
        elevation_unit=request.unit,
        vertical_datum=request.vertical_datum,
        nodata=request.nodata,
    )


def _grow(box: tuple[float, float, float, float], by: float) -> tuple[float, float, float, float]:
    return box[0] - by, box[1] - by, box[2] + by, box[3] + by


def _measure(
    surface: TerrainSurface, extent: tuple[float, float, float, float]
) -> tuple[float, float, float]:
    """Lowest and highest height and steepest slope of the ground inside ``extent``."""
    x0, y0, x1, y1 = extent
    vertices = surface.vertices()
    inside = (
        (vertices[:, 0] >= x0)
        & (vertices[:, 0] <= x1)
        & (vertices[:, 1] >= y0)
        & (vertices[:, 1] <= y1)
    )
    triangles = surface.triangles()
    middle = vertices[triangles].mean(axis=1)
    held = (middle[:, 0] >= x0) & (middle[:, 0] <= x1) & (middle[:, 1] >= y0) & (middle[:, 1] <= y1)
    if not held.any():  # an area smaller than a cell: the triangle under its middle
        _, _, up = surface.normal((x0 + x1) / 2, (y0 + y1) / 2)
        height = float(surface.height((x0 + x1) / 2, (y0 + y1) / 2))
        level = height + surface.reference_m
        return level, level, math.degrees(math.acos(min(float(up), 1.0)))
    corners = vertices[triangles[held]]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    across = np.hypot(normal[:, 0], normal[:, 1])
    slope = float(np.degrees(np.arctan2(across, normal[:, 2])).max())
    heights = (vertices[inside, 2] if inside.any() else corners[..., 2]) + surface.reference_m
    return float(heights.min()), float(heights.max()), slope


def _geotiff(grid: ElevationGrid) -> bytes:
    """``grid`` as a deflated float GeoTIFF with point registration, NaN where missing."""
    geographic = grid.crs.zone is None
    keys = [
        (1024, 2 if geographic else 1),
        (1025, 2),  # values are at the tie points
        (2048 if geographic else 3072, grid.crs.epsg),
        (4099, 9001),  # heights in metres
    ]
    directory = [1, 1, 0, len(keys)]
    for key, value in keys:
        directory += [key, 0, 1, value]
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer,
        np.asarray(grid.elevation_m),
        photometric="minisblack",
        compression="zlib",
        metadata=None,
        software=False,
        extratags=[
            (33550, "d", 3, (grid.x_step, grid.y_step, 0.0), True),
            (33922, "d", 6, (0.0, 0.0, 0.0, grid.x_first, grid.y_first, 0.0), True),
            (34735, "H", len(directory), tuple(directory), True),
            (42113, "s", 0, "nan", True),
        ],
    )
    return buffer.getvalue()


def _spacing(grid: ElevationGrid, frame: LocalFrame) -> tuple[float, float]:
    """Metres between the file's posts, east to west and north to south, at the origin."""
    if grid.crs.zone is not None:
        return grid.x_step, grid.y_step
    latitude, longitude = frame.origin_latitude_deg, frame.origin_longitude_deg
    east, _ = frame.to_local(latitude, longitude + grid.x_step)
    _, north = frame.to_local(latitude + grid.y_step, longitude)
    return float(east), float(north)


def _cut(
    source: Path,
    request: TerrainImport,
    scene: SceneSpec | None,
    names: Names = "fields",
) -> _Cut:
    origin = None
    if scene is not None and scene.origin is not None:
        origin = (scene.origin.latitude_deg, scene.origin.longitude_deg)
    with _refusals(names, "box" if request.box is not None else "size_m"):
        frame, extent = _area(request, origin, names)
        # the area itself must be on the file; more round it is taken as far as the file goes
        inner = _read(source, request, frame, extent, cover=True)
        wanted = [extent]
        if scene is not None and (objects := objects_extent(scene, None)) is not None:
            wanted.append(objects)
        box = (
            min(b[0] for b in wanted),
            min(b[1] for b in wanted),
            max(b[2] for b in wanted),
            max(b[3] for b in wanted),
        )
        near = _read(
            source, request, frame, _grow(box, COVER_MARGIN_M), cover=False, sha256=inner.sha256
        )
        if near.vertical_datum is None:
            raise ElevationFileError("vertical_datum", "is needed")
        surface = build_terrain(near, frame, fill_holes_m=request.fill_holes_m)
        lowest, highest, slope = _measure(surface, extent)
        wide = _read(
            source,
            request,
            frame,
            _grow(box, max(request.margin_m, COVER_MARGIN_M)),
            cover=False,
            sha256=inner.sha256,
        )
    data = _geotiff(wide)
    block: dict[str, Any] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "vertical_datum": near.vertical_datum,
        "unit": "m",
        "extent_m": list(extent),
    }
    if request.fill_holes_m is not None:
        block["fill_holes_m"] = request.fill_holes_m
    if request.credit is not None:
        block["credit"] = request.credit
    return _Cut(
        data,
        block["sha256"],
        block,
        (frame.origin_latitude_deg, frame.origin_longitude_deg),
        extent,
        lowest,
        highest,
        slope,
        _spacing(wide, frame),
        near.vertical_datum,
        surface.filled_posts,
    )


def _elevation_name(stem: str, sha256: str) -> str:
    # the hash in the name: a new cut never changes what an older scene or revision reads
    return f"{stem}-elevation-{sha256[:8]}.tif"


def _new_scene(cut: _Cut, file_name: str, source_name: str, ground_class: str | None) -> Any:
    reflectance: Any = 0.2 if ground_class is None else {"type": "class", "class": ground_class}
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": {
            "description": f"Ground cut from {source_name}. The sun and the ground's "
            "material are placeholders: change them to suit."
        },
        "origin": {"latitude_deg": cut.origin[0], "longitude_deg": cut.origin[1]},
        "sun": {"type": "angles", "solar_zenith_deg": 45.0, "solar_azimuth_deg": 225.0},
        "ground": {
            "type": "terrain",
            "material": "ground",
            "elevation": {"path": file_name, **cut.block},
        },
        "materials": {"ground": {"reflectance": reflectance}},
    }


def _parsed(text: str, text_format: Literal["yaml", "json"]) -> SceneSpec:
    result = check_text(text, kind="scene", text_format=text_format, catalog=class_catalog())
    if not isinstance(result.spec, SceneSpec):
        raise SpecValidationError(result.errors)
    return result.spec


def _patch(scene: SceneSpec, cut: _Cut, file_name: str) -> list[dict[str, Any]]:
    """The JSON Patch that puts ``scene`` on the cut ground, keeping the ground's material,
    class and graded areas."""
    ground = scene.ground
    block: dict[str, Any] = {
        "type": "terrain",
        "material": ground.material,
        "semantic_class": ground.semantic_class,
        "elevation": {"path": file_name, **cut.block},
    }
    if isinstance(ground, TerrainGround) and ground.graded:
        block["graded"] = [g.model_dump(mode="json") for g in ground.graded]
    patch: list[dict[str, Any]] = [{"op": "replace", "path": "/ground", "value": block}]
    if scene.origin is None:
        origin = {"latitude_deg": cut.origin[0], "longitude_deg": cut.origin[1]}
        patch.insert(0, {"op": "replace", "path": "/origin", "value": origin})
    return patch


def _report(
    cut: _Cut,
    request: TerrainImport,
    scene: str,
    elevation_file: str,
    source_name: str,
    added_to: bool,
) -> TerrainReport:
    return TerrainReport(
        scene=scene,
        elevation_file=elevation_file,
        elevation_bytes=len(cut.data),
        source_name=source_name,
        latitude_deg=round(cut.origin[0], 6),
        longitude_deg=round(cut.origin[1], 6),
        extent_m=cut.extent_m,
        lowest_m=round(cut.lowest_m, 2),
        highest_m=round(cut.highest_m, 2),
        steepest_slope_deg=round(cut.slope_deg, 1),
        post_spacing_m=(float(f"{cut.spacing_m[0]:.4g}"), float(f"{cut.spacing_m[1]:.4g}")),
        vertical_datum=cut.vertical_datum,
        credit=request.credit,
        filled_posts=cut.filled_posts,
        added_to=added_to,
    )


def write_terrain_scene(
    source: str | os.PathLike[str],
    request: TerrainImport,
    *,
    out: str | os.PathLike[str] | None = None,
    into: str | os.PathLike[str] | None = None,
    ground_class: str | None = None,
    overwrite: bool = False,
    names: Names = "fields",
) -> TerrainReport:
    """Cut ``source`` for ``request`` and write the terrain file beside a scene that uses it:
    a new one at ``out``, or the existing scene ``into``, changed in place (its comments and
    everything but the ground and a missing origin are kept). Exactly one of the two.

    Raises:
        InvalidArgumentError: neither or both of ``out`` and ``into``, or a wrong suffix.
        TargetExistsError: ``out`` exists and ``overwrite`` is false.
        GeoError, ElevationError: the elevation file or the place does not serve; the message
            names the field and what to do.
        SpecValidationError: ``into`` is not a valid scene, or would not be with the terrain.
        ProductError: ``source`` is missing, a link or not a regular file.
        OSError: a file cannot be written.
    """
    new, old = _name("out", names), _name("into", names)
    if (out is None) == (into is None):
        raise InvalidArgumentError(
            f"{new}: give {new} for a new scene or {old} for an existing one, one of the two"
        )
    target = Path(into if out is None else out)  # type: ignore[arg-type]
    if target.suffix.lower() not in _SUFFIXES:
        raise InvalidArgumentError(f"{new}: must end in {', '.join(_SUFFIXES)}")
    if into is None and target.exists() and not overwrite:
        raise TargetExistsError(
            f"{new}: {target} exists; give {'--overwrite' if names == 'flags' else 'overwrite'} "
            f"to replace it, another name, or {old} to add terrain to it"
        )
    text_format: Literal["yaml", "json"] = "json" if target.suffix.lower() == ".json" else "yaml"
    text, scene = "", None
    if into is not None:
        if ground_class is not None:
            raise InvalidArgumentError(
                f"{_name('ground_class', names)}: an existing scene keeps its own material"
            )
        with _refusals(names):
            text = read_untrusted(target, "scene", MAX_DOCUMENT_BYTES).decode("utf-8-sig")
        scene = _parsed(text, text_format)
    source = Path(source)
    cut = _cut(source, request, scene, names)
    name = _elevation_name(target.stem, cut.sha256)
    if scene is None:
        document = _new_scene(cut, name, source.name, ground_class)
        written = _written(document, text_format)
    else:
        patch = _patch(scene, cut, name)
        filled = scene.model_dump(mode="json", by_alias=True)
        data = dict(filled)
        for operation in patch:
            data[operation["path"][1:]] = operation["value"]
        patched = (
            None if text_format == "json" else patch_text(text.replace("\r\n", "\n"), patch, filled)
        )
        if patched is None:
            original = json.loads(text) if text_format == "json" else None
            if original is None:
                import yaml

                original = yaml.safe_load(text)
            for operation in patch:
                original[operation["path"][1:]] = operation["value"]
            patched = _written(original, text_format)
        written = patched
    _parsed(written, text_format)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target.parent, name, cut.data, overwrite=True)
    atomic_write(
        target.parent, target.name, written.encode("utf-8"), overwrite=overwrite or bool(into)
    )
    return _report(
        cut, request, str(target), str(target.parent / name), source.name, into is not None
    )


def _written(document: Any, text_format: Literal["yaml", "json"]) -> str:
    if text_format == "json":
        return json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return dump_yaml(document)


class ProjectTerrain(BaseModel):
    """A scene of a project put on terrain."""

    model_config = ConfigDict(extra="forbid")

    valid: bool = Field(description="The scene passes validation with the terrain.")
    revision: int | None = Field(description="The scene's revision; null if nothing was saved.")
    issues: tuple[IssueInfo, ...] = ()
    report: TerrainReport
    summary: tuple[str, ...] = Field(
        description="The report in words, as the command line says it."
    )


def import_project_terrain(
    root: str | os.PathLike[str],
    request: ProjectTerrainRequest,
    *,
    author: str = "anonymous",
    message: str = "",
) -> ProjectTerrain:
    """As :func:`write_terrain_scene`, into a project: ``request.source`` is a path inside the
    project folder, the scene is saved as the document ``request.name`` (a new revision of it
    with ``add_to_existing``) and the terrain file is written beside it, under
    ``documents/scenes``.

    Raises:
        As :func:`write_terrain_scene`, and InvalidArgumentError when the name is taken (without
        ``add_to_existing``) or missing (with it).
    """
    name, source = request.name, request.source
    add_to_existing, ground_class = request.add_to_existing, request.ground_class
    check_document_name(name)
    path = resolve_input_file(root, source)
    exists = any(d.name == name for d in _scenes(root))
    if exists and not add_to_existing:
        raise InvalidArgumentError(
            f"name: the project already has a scene {name!r}; set add_to_existing to add "
            "terrain to it, or choose another name"
        )
    if add_to_existing and not exists:
        raise InvalidArgumentError(
            f"name: the project has no scene {name!r} to add terrain to; leave "
            "add_to_existing out to make it"
        )
    if add_to_existing and ground_class is not None:
        raise InvalidArgumentError("ground_class: an existing scene keeps its own material")
    scene, current = None, None
    if add_to_existing:
        content = get_document(root, "scene", name)
        scene, current = _parsed(content.text, "yaml"), content.revision.number
    cut = _cut(path, request, scene)
    file_name = _elevation_name(name, cut.sha256)
    folder = Path(root) / "documents" / "scenes"
    atomic_write(folder, file_name, cut.data, overwrite=True)
    saved: SaveResult | PatchResult
    if scene is None:
        saved = save_document(
            root,
            "scene",
            name,
            dump_yaml(_new_scene(cut, file_name, path.name, ground_class)),
            author=author,
            message=message,
        )
    else:
        saved = patch_document(
            root,
            "scene",
            name,
            _patch(scene, cut, file_name),
            base_revision=current,
            author=author,
            message=message,
        )
    report = _report(
        cut,
        request,
        f"scene {name}",
        f"documents/scenes/{file_name}",
        path.name,
        add_to_existing,
    )
    return ProjectTerrain(
        valid=saved.valid,
        revision=None if saved.revision is None else saved.revision.number,
        issues=saved.issues,
        report=report,
        summary=tuple(report.lines()),
    )


def _scenes(root: str | os.PathLike[str]) -> Iterator[Any]:
    cursor = None
    while True:
        page = list_documents(root, "scene", cursor=cursor)
        yield from page.documents
        cursor = page.next_cursor
        if cursor is None:
            return
