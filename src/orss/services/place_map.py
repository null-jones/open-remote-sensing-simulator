"""A place on a map (WP-2.10c): the box, the map file a project keeps, and what a box holds.

The map file is one the user already has (OSM XML, PBF or JSON). :func:`keep_map`
copies it into the project as ``documents/scenes/maps/<sha256>.<ext>``, beside the scenes built
from it. That kept file, with its box and hash, is what :mod:`orss.services.place_job` builds a
scene from, and what :func:`summarise_place` counts without building one.

A map file is other people's data: it is read by :mod:`orss.osm` within its limits, and none of
its text is put into a file name or a summary.
"""

import contextlib
import hashlib
import itertools
import math
import os
import re
import stat
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from orss import _os
from orss._fsutil import atomic_write
from orss.errors import (
    PlaceMapError,
    SceneTooLargeError,
    TargetExistsError,
    UnsafePathError,
)
from orss.geo.frames import LocalFrame
from orss.osm import OsmExtract, parse_osm
from orss.osm import limits as osm_limits
from orss.osm._pbf import looks_like_pbf
from orss.osm.model import ATTRIBUTION, LICENCE, LICENCE_URL
from orss.scene.spec.models import MAX_OBJECTS
from orss.services.osm_scene.builder import Selection, select_features
from orss.services.osm_scene.buildings import prepare_buildings, rows_of, terraces_of
from orss.services.osm_scene.ground import FOOT
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.report import BuildReport
from orss.services.projects import open_project

__all__ = [
    "DEFAULT_SIDE_M",
    "MAPS_FOLDER",
    "MAX_SIDE_M",
    "MIN_SIDE_M",
    "KeptMap",
    "Outline",
    "PlaceBox",
    "PlaceSummary",
    "extension_of",
    "keep_data",
    "keep_map",
    "kept_maps",
    "length_km",
    "lines_of",
    "load_map",
    "summarise_place",
]

MIN_SIDE_M = 100.0
"""Smallest side of a box, metres."""
DEFAULT_SIDE_M = 300.0
"""The side of a box whose size is not given; about 3 s to build in the design's measurement."""
MAX_SIDE_M = 600.0
"""Largest side, metres. In the design's measurement a 600 m box of a town builds in full in
about 13 s; above it the builder gives up detail and takes minutes."""
SHRINK = 0.7
"""Each side of a shrunk box, as a share: half the area."""
_SLACK_M = 0.5
"""A box given by its corners may miss a limit by this much, from rounding degrees."""

MAX_BOX_FEATURES = 20_000
"""Most mapped things that may touch one box; a 600 m box of a town holds a few thousand."""
MAX_BOX_POSITIONS = 200_000
"""Most corners and line points of those things together."""
MAX_OUTLINE_POINTS = 50_000
"""Most points of the outlines of a summary; further outlines are left out of it."""

MAPS_FOLDER = "maps"
"""Below ``documents/scenes``."""
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_HASHED = re.compile(r"([0-9a-f]{64})\.(osm|osm\.pbf|json)")
_CREDIT_FILE = "ATTRIBUTION.md"
_CREDIT = (
    f"The map files in this folder are {ATTRIBUTION}, under {LICENCE}\n({LICENCE_URL}).\n"
    "Credit them wherever you show or share what is made from them.\n"
)

_Latitude = Annotated[float, Field(ge=-84, le=84, allow_inf_nan=False)]
_Longitude = Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)]
_Side = Annotated[float, Field(gt=0, allow_inf_nan=False)]

_CENTRE = ("latitude_deg", "longitude_deg")
_CORNERS = ("south_deg", "west_deg", "north_deg", "east_deg")


class PlaceBox(BaseModel):
    """The box of a place, given by its corners (``south_deg``, ``west_deg``, ``north_deg``,
    ``east_deg``) or by its centre (``latitude_deg``, ``longitude_deg``) with a size
    (``width_m`` east to west and ``height_m`` north to south, 300 m each if not given).

    Each side is from 100 to 600 m.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    south_deg: _Latitude | None = None
    west_deg: _Longitude | None = None
    north_deg: _Latitude | None = None
    east_deg: _Longitude | None = None
    latitude_deg: _Latitude | None = Field(default=None, description="Latitude of the centre.")
    longitude_deg: _Longitude | None = Field(default=None, description="Longitude of the centre.")
    width_m: _Side | None = Field(default=None, description="East to west, with a centre.")
    height_m: _Side | None = Field(default=None, description="North to south, with a centre.")

    @model_validator(mode="after")
    def _one_form(self) -> "PlaceBox":
        corners = [getattr(self, n) is not None for n in _CORNERS]
        centre = [getattr(self, n) is not None for n in _CENTRE]
        sized = self.width_m is not None or self.height_m is not None
        if all(corners) and not any(centre) and not sized:
            if not (self.south_deg < self.north_deg and self.west_deg < self.east_deg):  # type: ignore[operator]
                raise ValueError(
                    "box: south_deg must be below north_deg and west_deg below east_deg (a box "
                    "across the 180th meridian is not supported)"
                )
        elif not (all(centre) and not any(corners)):
            raise ValueError(
                "box: give either the four corners (south_deg, west_deg, north_deg, east_deg) "
                "or the centre (latitude_deg, longitude_deg), with width_m and height_m if "
                f"not {DEFAULT_SIDE_M:g} m"
            )
        _, west, _, east = self.bbox()
        if not west < east:
            raise ValueError("box: across the 180th meridian is not supported: move it")
        width, height = self.size_m()
        if max(width, height) > MAX_SIDE_M + _SLACK_M:
            raise ValueError(
                f"box: {width:.0f} x {height:.0f} m is above the limit of {MAX_SIDE_M:g} m a "
                "side (above it a town loses detail and takes minutes to build): use a smaller "
                f"box, for example width_m={MAX_SIDE_M:g} and height_m={MAX_SIDE_M:g}"
            )
        if min(width, height) < MIN_SIDE_M - _SLACK_M:
            raise ValueError(
                f"box: {width:.0f} x {height:.0f} m is below the smallest box of "
                f"{MIN_SIDE_M:g} m a side: use a larger box"
            )
        return self

    def bbox(self) -> tuple[float, float, float, float]:
        """``(south, west, north, east)``, degrees, to 7 decimals (about a centimetre)."""
        if self.south_deg is not None:
            corners = (self.south_deg, self.west_deg, self.north_deg, self.east_deg)
        else:
            assert self.latitude_deg is not None  # noqa: S101
            assert self.longitude_deg is not None  # noqa: S101
            frame = LocalFrame(self.latitude_deg, self.longitude_deg)
            half_x = (self.width_m or DEFAULT_SIDE_M) / 2
            half_y = (self.height_m or DEFAULT_SIDE_M) / 2
            # a side of kilometres would leave the frame: it is refused for its size anyway
            lat, lon = frame.from_local(
                [0, -min(half_x, 1e4), 0, min(half_x, 1e4)],
                [-min(half_y, 1e4), 0, min(half_y, 1e4), 0],
            )
            corners = (float(lat[0]), float(lon[1]), float(lat[2]), float(lon[3]))
        south, west, north, east = (round(float(v), 7) for v in corners)  # type: ignore[arg-type]
        return south, west, north, east

    def centre(self) -> tuple[float, float]:
        south, west, north, east = self.bbox()
        return (south + north) / 2, (west + east) / 2

    def size_m(self) -> tuple[float, float]:
        """``(width, height)`` through the centre, metres."""
        south, west, north, east = self.bbox()
        latitude, longitude = (south + north) / 2, (west + east) / 2
        frame = LocalFrame(min(max(latitude, -84.0), 84.0), longitude)
        if east - west > 10 or north - south > 10:  # thousands of km: beyond any projection
            return (east - west) * 111_000.0, (north - south) * 111_000.0
        x, y = frame.to_local(
            [latitude, latitude, south, north], [west, east, longitude, longitude]
        )
        return float(x[1] - x[0]), float(y[3] - y[2])

    def shrunk(self) -> "PlaceBox":
        """A box of 0.7 of each side round the same middle (half the area), no smaller than
        100 m a side."""
        latitude, longitude = self.centre()
        width, height = self.size_m()
        return PlaceBox(
            latitude_deg=round(latitude, 7),
            longitude_deg=round(longitude, 7),
            width_m=round(max(width * SHRINK, MIN_SIDE_M), 1),
            height_m=round(max(height * SHRINK, MIN_SIDE_M), 1),
        )


class KeptMap(BaseModel):
    """A map file a project keeps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(description="File name under documents/scenes/maps.")
    sha256: str
    size_bytes: int
    south_deg: float | None = Field(description="The data's extent; null for a file with none.")
    west_deg: float | None
    north_deg: float | None
    east_deg: float | None
    map_time: str | None = Field(description="Time of the data, ISO 8601, if the file says.")


@dataclass(frozen=True)
class LoadedMap:
    kept: KeptMap
    data: bytes
    extract: OsmExtract


def _file_bytes(path: Path, shown: str) -> bytes:
    """The whole of a regular file of at most the reader's largest size."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(path, flags)
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "strerror", None) or "not a usable file name"
        raise PlaceMapError(f"{shown}: cannot be read: {reason}") from None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise PlaceMapError(f"{shown}: not a regular file")
        if info.st_size > osm_limits.MAX_FILE_BYTES:
            raise PlaceMapError(
                f"{shown}: larger than {osm_limits.MAX_FILE_BYTES // 2**20} MiB, the largest "
                "map file ORSS reads: cut out a smaller area first"
            )
        with open(descriptor, "rb", closefd=False) as stream:
            # sized by the file: a read sized by the limit would allocate all of it
            data = stream.read(info.st_size + 1)
    except OSError as exc:
        raise PlaceMapError(f"{shown}: cannot be read: {exc.strerror}") from None
    finally:
        os.close(descriptor)
    if len(data) > info.st_size:
        raise PlaceMapError(f"{shown}: grew while it was read")
    return data


def extension_of(data: bytes) -> str:
    """``osm``, ``osm.pbf`` or ``json``, by how the file starts."""
    if looks_like_pbf(data[:4096]):
        return "osm.pbf"
    return "json" if data.removeprefix(b"\xef\xbb\xbf").lstrip()[:1] == b"{" else "osm"


def _described(name: str, data: bytes, extract: OsmExtract) -> KeptMap:
    bounds = extract.bounds()
    return KeptMap(
        name=name,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        south_deg=None if bounds is None else bounds.min_lat_deg,
        west_deg=None if bounds is None else bounds.min_lon_deg,
        north_deg=None if bounds is None else bounds.max_lat_deg,
        east_deg=None if bounds is None else bounds.max_lon_deg,
        map_time=None if extract.timestamp is None else extract.timestamp.isoformat(),
    )


def maps_directory(root: str | os.PathLike[str], *, create: bool = False) -> Path:
    """``documents/scenes/maps`` of a project, none of it a link."""
    open_project(root)
    folder = Path(root)
    for part in ("documents", "scenes", MAPS_FOLDER):
        folder = folder / part
        if _os.is_link_path(folder):
            raise UnsafePathError(f"documents/scenes: {part!r} is a link; nothing is used")
        if create:
            with contextlib.suppress(FileExistsError):
                folder.mkdir()
    return folder


def write_credit(folder: Path) -> Path | None:
    """Put the credit beside the map files; the path if it was not there before."""
    with contextlib.suppress(TargetExistsError):
        atomic_write(folder, _CREDIT_FILE, _CREDIT.encode("utf-8"), overwrite=False)
        return folder / _CREDIT_FILE
    return None


def keep_bytes(folder: Path, name: str, data: bytes) -> bool:
    """Keep ``data`` as ``folder / name``, a name made of its hash; whether it was written. A
    file of that name that no longer holds those bytes is put right."""
    try:
        atomic_write(folder, name, data, overwrite=False)
    except TargetExistsError:
        path = folder / name
        if _os.is_link_path(path) or not path.is_file():
            raise UnsafePathError(f"documents/scenes: {name!r} is not a plain file") from None
        if path.stat().st_size == len(data) and _file_bytes(path, repr(name)) == data:
            return False
        atomic_write(folder, name, data, overwrite=True)
    return True


def keep_map(root: str | os.PathLike[str], path: str | os.PathLike[str]) -> KeptMap:
    """Read the map file at ``path`` and keep a copy in the project, named by its hash.

    A copy that is there already is left as it is, or put right if it was changed. This is the
    only function here that takes a path of the computer: it is for the command line and
    libraries, never for a client of a server.

    Raises:
        PlaceMapError: the file cannot be read or is too large.
        OsmError: it is not a map file ORSS reads.
        ProjectError, UnsafePathError: the project.
    """
    source = Path(path)
    shown = repr(source.name[:120])
    return keep_data(root, _file_bytes(source, shown), shown)


def keep_data(
    root: str | os.PathLike[str],
    data: bytes,
    shown: str,
    on_read: Callable[[OsmExtract], None] | None = None,
) -> KeptMap:
    """:func:`keep_map` of bytes already in memory, named ``shown`` in a refusal. A file that
    holds no position is refused, and nothing is written.

    Raises:
        PlaceMapError: nothing is mapped in it.
        OsmError: it is not a map file ORSS reads.
    """
    extract = parse_osm(data, name=shown)
    if extract.bounds() is None:
        raise PlaceMapError(f"{shown}: nothing is mapped in it")
    name = f"{hashlib.sha256(data).hexdigest()}.{extension_of(data)}"
    folder = maps_directory(root, create=True)
    keep_bytes(folder, name, data)
    write_credit(folder)
    if on_read is not None:
        on_read(extract)  # so that a large file is not parsed a second time
    return _described(name, data, extract)


def map_path(root: str | os.PathLike[str], name: str) -> Path:
    """The kept or user-placed map ``name``, which is a plain file name.

    Raises:
        PlaceMapError: not a plain name, or no such file.
    """
    folder = maps_directory(root)
    if not _NAME.fullmatch(name):
        raise PlaceMapError(
            f"map: {name[:60]!r} is not a file name; give the name of a file in the project's "
            "documents/scenes/maps folder (letters, digits, '.', '_' and '-')"
        )
    path = folder / name
    if _os.is_link_path(path) or not path.is_file():
        raise PlaceMapError(
            f"map: the project has no map file {name!r} in documents/scenes/maps; keep one "
            "first (orss.services.place_map.keep_map)"
        )
    return path


def load_map(root: str | os.PathLike[str], name: str) -> LoadedMap:
    """Read a map of the project. A file named by its hash is checked against it.

    Raises:
        PlaceMapError: no such file, or a kept file that was changed.
        OsmError: it is not a map file ORSS reads.
    """
    data = _file_bytes(map_path(root, name), repr(name))
    digest = hashlib.sha256(data).hexdigest()
    hashed = _HASHED.fullmatch(name)
    if hashed and hashed[1] != digest:
        raise PlaceMapError(
            f"map: {name!r} no longer holds the file it was named for; keep the map again"
        )
    extract = parse_osm(data, name=repr(name))
    return LoadedMap(_described(name, data, extract), data, extract)


def kept_maps(root: str | os.PathLike[str]) -> tuple[str, ...]:
    """The names of the map files the project keeps under their hash."""
    folder = maps_directory(root)
    if not folder.is_dir():
        return ()
    return tuple(sorted(p.name for p in folder.iterdir() if _HASHED.fullmatch(p.name)))


# ------------------------------------------------------------------------ a box of a map


def lines_of(selection: Selection) -> Iterator[tuple[str, Sequence[Any]]]:
    """``(kind, points)`` of everything that touches the box."""
    f = selection.features
    for b in f.buildings:
        for polygon in b.polygons:
            yield "building", polygon.outer
    for r in f.roads:
        yield "path" if r.value in FOOT else "road", r.line
    for a in f.areas:
        for polygon in a.polygons:
            yield "parking" if a.category == "parking" else "ground", polygon.outer
    for w in f.water_areas:
        for polygon in w.polygons:
            yield "water", polygon.outer
    for line in f.water_lines:
        yield "water", line.line
    for row in f.tree_rows:
        yield "tree_row", row.line
    for barrier in f.barriers:
        yield "hedge" if barrier.kind == "hedge" else "wall", barrier.line
    for tree in f.trees:
        yield "tree", (tree.position,)
    for standing in f.standing:
        yield "standing", (standing.position,)


def check_box_load(selection: Selection) -> None:
    """Refuse a box with more in it than any scene could hold, before the costly work.

    Raises:
        SceneTooLargeError: above :data:`MAX_BOX_FEATURES` or :data:`MAX_BOX_POSITIONS`.
    """
    things = positions = 0
    for _, points in lines_of(selection):
        things += 1
        positions += len(points)
    if things > MAX_BOX_FEATURES or positions > MAX_BOX_POSITIONS:
        raise SceneTooLargeError(
            f"too much is mapped in this box for one scene ({things} things with {positions} "
            f"points; the limits are {MAX_BOX_FEATURES} and {MAX_BOX_POSITIONS}): use a smaller "
            "box"
        )


class Outline(BaseModel):
    """One mapped shape, for drawing over a map: ``points_m`` east and north of the box's
    centre, metres. A tree or other thing that stands has one point."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    points_m: tuple[tuple[float, float], ...]


# Time of the job from what a box holds, fitted on three boxes of one town on one computer:
# 300 m, 3.6 work, 5.5 s; 600 m, 6.4 work, 9 to 15 s; 600 m, 14.8 work, 34 s.
_TIME_S, _TIME_POWER, _LEAST_S = 1.05, 1.3, 2.0
_LOW, _HIGH, _HIGH_ADD_S = 0.4, 2.0, 5.0
_READ_HIGH = 3.0
"""The range round the fit: a busy computer took up to 1.8 times the time of a quiet one."""
WARN_ABOVE_S = 60.0
ADVISE_BELOW_S = 30.0


class BoxTime(BaseModel):
    """How long building the scene of a box may take."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    low_s: float
    high_s: float
    warning: str | None = Field(
        description="Said when it may pass a minute, with a box that would be quick."
    )


def box_work(selection: Selection) -> float:
    """What the time grows with: thousands of outline points, plus hundreds of outlines of
    buildings, ground, water and car parks, plus hundreds of mapped trees."""
    points = things = 0
    for kind, line in lines_of(selection):
        points += len(line)
        things += kind in ("building", "parking", "ground", "water", "tree")
    return points / 1000 + things / 100


def box_time(work: float, area_m2: float, read_s: float = 0.0) -> BoxTime:
    """The range of the time of a box of ``area_m2`` holding ``work`` (:func:`box_work`), of a
    map that took ``read_s`` to read: the build reads it again, on a busier machine perhaps.
    The advice assumes the same things per square metre in a smaller box."""
    middle = max(_TIME_S * work**_TIME_POWER, _LEAST_S)
    low = round(_LOW * middle + read_s)
    high = round(_HIGH * middle + _HIGH_ADD_S + _READ_HIGH * read_s)
    warning = None
    if high > WARN_ABOVE_S:
        spare = max(ADVISE_BELOW_S - _HIGH_ADD_S - _READ_HIGH * read_s, 1.0)
        quick = (spare / _HIGH / _TIME_S) ** (1 / _TIME_POWER)
        side = max(int(math.sqrt(area_m2 * quick / work) / 10) * 10, int(MIN_SIDE_M))
        warning = (
            f"Building this box may take up to {high} s. A box of about {side} x {side} m "
            f"would take under {ADVISE_BELOW_S:.0f} s."
        )
    return BoxTime(low_s=low, high_s=high, warning=warning)


class PlaceSummary(BaseModel):
    """What a box of a map holds, before any scene is built from it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bbox_deg: tuple[float, float, float, float] = Field(description="South, west, north, east.")
    width_m: float
    height_m: float
    map_time: str | None
    buildings: int
    heights_guessed: int = Field(description="Buildings with neither a height nor levels mapped.")
    heights_from_levels: int = Field(description="Buildings whose height is levels times 3 m.")
    counts: dict[str, int] = Field(description="Mapped things in the box, by kind.")
    road_km: float
    path_km: float
    outlines: tuple[Outline, ...]
    outlines_cut: bool = Field(description="Whether further outlines were left out.")
    notes: tuple[str, ...]
    too_much: str | None = Field(
        description="Why this box cannot be built; null if nothing says so yet."
    )
    time: BoxTime = Field(description="How long building it may take.")
    credit: str


def length_km(lines: Sequence[Sequence[Any]], rect: tuple[float, float, float, float]) -> float:
    total = 0.0
    for line in lines:
        for a, b in itertools.pairwise(line):
            x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            if rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]:
                total += math.dist(a, b)
    return round(total / 1000, 3)


def summarise_extract(
    extract: OsmExtract,
    box: PlaceBox,
    options: BuilderOptions | None = None,
    map_time: str | None = None,
) -> PlaceSummary:
    """:func:`summarise_place` of an extract already read."""
    options = options or BuilderOptions()
    selection = select_features(
        extract, box.bbox(), options.model_copy(update={"allow_empty": True})
    )
    features = selection.features
    too_much = None
    solids: list[Any] = []
    try:
        check_box_load(selection)
        solids = prepare_buildings(
            features, 0, options, BuildReport(), terraces_of(extract), rows_of(extract)
        )
        if len(solids) > MAX_OBJECTS:
            too_much = f"{len(solids)} buildings are above the {MAX_OBJECTS} objects of a scene"
    except SceneTooLargeError as exc:
        too_much = str(exc)
    guessed = {s.key for s in solids if s.assumed == "height"}
    levels = {s.key for s in solids if s.assumed == "level height"}
    outlines: list[Outline] = []
    points = 0
    cut = False
    for kind, line in lines_of(selection):
        if points + len(line) > MAX_OUTLINE_POINTS:
            cut = True
            break
        points += len(line)
        outlines.append(
            Outline(kind=kind, points_m=tuple((round(p[0], 2), round(p[1], 2)) for p in line))
        )
    hedges = sum(b.kind == "hedge" for b in features.barriers)
    counts = {
        "buildings": len({s.key for s in solids})
        or len({(b.source.kind, b.source.id) for b in features.buildings}),
        "parking areas": sum(a.category == "parking" for a in features.areas),
        "water areas": len(features.water_areas),
        "mapped trees": len(features.trees),
        "tree rows": len(features.tree_rows),
        "hedges": hedges,
        "walls and fences": len(features.barriers) - hedges,
        "street lamps": sum(s.value == "street_lamp" for s in features.standing),
        "other standing things": sum(s.value != "street_lamp" for s in features.standing),
    }
    south, west, north, east = box.bbox()
    width, height = box.size_m()
    return PlaceSummary(
        bbox_deg=(south, west, north, east),
        width_m=round(width, 1),
        height_m=round(height, 1),
        map_time=map_time,
        buildings=counts["buildings"],
        heights_guessed=len(guessed),
        heights_from_levels=len(levels),
        counts=counts,
        road_km=length_km(
            [r.line for r in features.roads if r.value not in FOOT], selection.rect_m
        ),
        path_km=length_km([r.line for r in features.roads if r.value in FOOT], selection.rect_m),
        outlines=tuple(outlines),
        outlines_cut=cut,
        notes=selection.notes,
        too_much=too_much,
        time=box_time(box_work(selection), math.prod(box.size_m())),
        credit=f"{ATTRIBUTION} ({LICENCE}, {LICENCE_URL})",
    )


def summarise_place(
    root: str | os.PathLike[str],
    map_name: str,
    box: PlaceBox,
    options: BuilderOptions | None = None,
) -> PlaceSummary:
    """Counts, guessed heights and outlines of a box of a kept map, without building a scene.

    It reads the map, takes what touches the box and works out the buildings' heights; it
    paints no ground, places no plant or car and checks no scene. A box with more in it than a
    scene can hold is described, with the reason in ``too_much``.

    Raises:
        PlaceMapError, OsmError: the map file.
    """
    loaded = load_map(root, map_name)
    return summarise_extract(loaded.extract, box, options, loaded.kept.map_time)
