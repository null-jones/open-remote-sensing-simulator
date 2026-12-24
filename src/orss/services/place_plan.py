"""The plan of a map file and a box on it, for a person to choose a place by (WP-2.10c7a).

Positions are metres east and north of the middle of the map's data (``LocalFrame`` there), so
that an interface draws and moves a box without projections of its own. The box it chooses comes
back as a :class:`~orss.services.place_map.PlaceBox`, which ``scene.from_map`` takes as it is:
that box's scene has its origin at the box's middle.

A map is read once: its features in the metres of the plan, and what each building's height
rests on, are kept in memory (:class:`MapReader`, the last map only), so that a moved box is
answered quickly. Which features touch a box is asked of the importer's own test.
"""

import contextlib
import dataclasses
import math
import os
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orss.errors import OrssError, PlaceMapError, SceneTooLargeError
from orss.geo.frames import LocalFrame
from orss.osm import features_from_extract
from orss.osm.features import Features, _touches
from orss.osm.model import ATTRIBUTION, LICENCE, LICENCE_URL, OsmExtract
from orss.scene.spec.models import MAX_OBJECTS
from orss.services.osm_scene.builder import Selection
from orss.services.osm_scene.buildings import ElementKey, prepare_buildings
from orss.services.osm_scene.ground import FOOT
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.report import BuildReport
from orss.services.place_map import (
    DEFAULT_SIDE_M,
    MAX_SIDE_M,
    MIN_SIDE_M,
    BoxTime,
    KeptMap,
    Outline,
    PlaceBox,
    box_time,
    box_work,
    check_box_load,
    keep_data,
    length_km,
    lines_of,
    load_map,
    map_path,
)

__all__ = [
    "MAX_PLAN_OUTLINES",
    "PLAN_SIDE_M",
    "BoxRequest",
    "BoxSummary",
    "MapPlan",
    "MapReader",
    "MapStreets",
    "PlanOutline",
    "Street",
]

PLAN_SIDE_M = 1500.0
"""Most that a plan shows across; a larger map is seen a window at a time."""
_EDGE_M = 30.0
"""Room round the data on a plan of a whole map."""
MAX_PLAN_OUTLINES = 5_000
MAX_PLAN_POINTS = 50_000
_SMALL_STREETS_SIDE_M = 7_000.0
"""An overview wider than this leaves out residential streets too."""
_MAIN_ROADS = (
    *("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"),
    *("secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified"),
)
MAX_STREETS = 5_000


class PlanOutline(Outline):
    """An outline of a plan; a street that the map names has its name."""

    name: str | None = None


class Street(BaseModel):
    """A named road or path and a point on it, to go to."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    east_m: float
    north_m: float


class MapStreets(BaseModel):
    """The names of the roads and paths of a map, in order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    streets: tuple[Street, ...]


class MapPlan(BaseModel):
    """What a window of a map holds, drawn from above. Positions are metres east and north of
    the middle of the map's data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_m: tuple[float, float, float, float] = Field(description="West, south, east, north.")
    data_m: tuple[float, float, float, float] = Field(
        description="West, south, east, north of the data; a box's middle stays within it."
    )
    outlines: tuple[PlanOutline, ...]
    overview: bool = Field(
        default=False, description="Only water and the larger streets are drawn."
    )
    outlines_cut: bool
    start_east_m: float = Field(
        default=0.0, description="Middle of the box a map starts with: where most buildings are."
    )
    start_north_m: float = 0.0
    min_side_m: float = MIN_SIDE_M
    max_side_m: float = MAX_SIDE_M
    start_side_m: float = Field(
        default=DEFAULT_SIDE_M, description="Side of the box a map starts with."
    )


class BoxRequest(BaseModel):
    """A box on the plan: its middle and size, metres."""

    model_config = ConfigDict(extra="forbid")

    east_m: float = Field(default=0.0, ge=-1e6, le=1e6, allow_inf_nan=False)
    north_m: float = Field(default=0.0, ge=-1e6, le=1e6, allow_inf_nan=False)
    width_m: float = Field(default=DEFAULT_SIDE_M, gt=0, le=1e6, allow_inf_nan=False)
    height_m: float = Field(default=DEFAULT_SIDE_M, gt=0, le=1e6, allow_inf_nan=False)


class BoxSummary(BaseModel):
    """What a box of the plan holds, and the box to give ``scene.from_map``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    box: PlaceBox
    buildings: int
    heights_guessed: int
    road_km: float
    trees: int = Field(description="Mapped trees.")
    empty: bool = Field(description="Nothing that can be built is mapped in the box.")
    too_much: str | None
    smaller: tuple[float, float] | None = Field(
        description="Width and height to try when there is too much in the box."
    )
    time: BoxTime
    credit: str


_CATEGORIES = (
    "buildings",
    "roads",
    "areas",
    "water_areas",
    "water_lines",
    "tree_rows",
    "barriers",
    "trees",
    "standing",
)


@dataclass(frozen=True)
class _Read:
    key: tuple[str, int, int]
    frame: LocalFrame
    data_m: tuple[float, float, float, float]
    features: Features
    heights: dict[ElementKey, bool | None]
    """Of each building that a box has asked about: whether its height is guessed; ``None``
    for one that is not built."""
    start_m: tuple[float, float]
    """Middle of the box to start with."""
    read_s: float
    """How long reading the file took."""


def _within(features: Features, rect: tuple[float, float, float, float]) -> Selection:
    """The features that touch ``rect``, metres of the plan."""
    chosen = {
        name: tuple(f for f in getattr(features, name) if _touches(f, rect)) for name in _CATEGORIES
    }
    return Selection(dataclasses.replace(features, **chosen), rect, ())  # type: ignore[arg-type]


def _most_buildings(
    features: Features, data_m: tuple[float, float, float, float]
) -> tuple[float, float]:
    """Where a box of the default size holds the most building centres, on a grid of a third of
    its side; the middle (0, 0) unless a place on the grid holds more."""
    cell = DEFAULT_SIDE_M / 3
    count: Counter[tuple[int, int]] = Counter()
    in_middle = 0
    for building in features.buildings:
        ring = building.polygons[0].outer
        x = sum(p[0] for p in ring) / len(ring)
        y = sum(p[1] for p in ring) / len(ring)
        count[math.floor(x / cell), math.floor(y / cell)] += 1
        in_middle += max(abs(x), abs(y)) <= DEFAULT_SIDE_M / 2
    best, start = in_middle, (0.0, 0.0)
    for i, j in sorted(count, key=lambda c: (abs(c[0]) + abs(c[1]), c)):
        held = sum(count.get((i + a, j + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1))
        if held > best:
            best, start = held, ((i + 0.5) * cell, (j + 0.5) * cell)
    east, north = (
        round(min(max(v, data_m[axis]), data_m[axis + 2])) for axis, v in enumerate(start)
    )
    return float(east), float(north)


def _heights(features: Features, cache: dict[ElementKey, bool | None]) -> None:
    """Note in ``cache``, for each building of ``features`` not yet there, whether the importer
    builds it and guesses its height. Its refusal of too many buildings for one scene is of a
    box, so a great many are given in parts, west to east."""
    buildings = sorted(
        (b for b in features.buildings if (b.source.kind, b.source.id) not in cache),
        key=lambda b: b.polygons[0].outer[0],
    )
    part = MAX_OBJECTS // 2
    for at in range(0, len(buildings), part):
        some = buildings[at : at + part]
        cache.update({(b.source.kind, b.source.id): None for b in some})
        given = dataclasses.replace(features, buildings=tuple(some), areas=())
        for solid in prepare_buildings(given, 0, BuilderOptions(), BuildReport()):
            cache[solid.key] = solid.assumed == "height"


def _thin(line: list[tuple[float, float]], gap_m: float) -> list[tuple[float, float]]:
    """``line`` without points nearer than ``gap_m`` to the one kept before; its ends stay."""
    kept = [line[0]]
    for point in line[1:-1]:
        if abs(point[0] - kept[-1][0]) + abs(point[1] - kept[-1][1]) >= gap_m:
            kept.append(point)
    return kept + line[-1:] if len(line) > 1 else kept


class MapReader:
    """Reads maps of projects and keeps the last one. Safe to call from several threads."""

    def __init__(self) -> None:
        self._last: _Read | None = None
        self._refused: dict[tuple[str, int, int], OrssError] = {}
        self._lock = threading.Lock()

    def keep(self, root: str | os.PathLike[str], data: bytes, shown: str) -> KeptMap:
        """:func:`~orss.services.place_map.keep_data`, and read the map for its plan at once,
        from the same parsing."""
        found: list[OsmExtract] = []
        begun = perf_counter()
        kept = keep_data(root, data, shown, on_read=found.append)
        read_s = perf_counter() - begun
        # What a plan would refuse, the plan says.
        with contextlib.suppress(OrssError):
            self.read(root, kept.name, found.pop(), read_s)
        return kept

    def read(
        self,
        root: str | os.PathLike[str],
        name: str,
        extract: OsmExtract | None = None,
        read_s: float = 0.0,
    ) -> _Read:
        path = map_path(root, name)
        info = path.stat()
        key = (os.path.realpath(path), info.st_mtime_ns, info.st_size)
        with self._lock:  # one reading at a time, which bounds the memory
            if self._last is not None and self._last.key == key:
                return self._last
            if (refusal := self._refused.get(key)) is not None:
                raise refusal.with_traceback(None)
            self._last = None
            given = [extract] if extract is not None else []
            del extract  # so that the parsed file is let go as soon as its features are made
            try:
                self._last = self._load(root, name, key, given, read_s)
            except OrssError as exc:
                # A map that was refused is not read again to be refused again.
                if len(self._refused) >= 16:
                    del self._refused[next(iter(self._refused))]
                exc.__context__ = exc.__cause__ = None  # their frames hold the parsed file
                self._refused[key] = exc.with_traceback(None)
                raise
            return self._last

    def _load(
        self,
        root: str | os.PathLike[str],
        name: str,
        key: tuple[str, int, int],
        given: list[OsmExtract],
        read_s: float,
    ) -> _Read:
        if given:
            extract = given.pop()
        else:
            begun = perf_counter()
            extract = load_map(root, name).extract
            read_s = perf_counter() - begun
        bounds = extract.bounds()
        if bounds is None:
            raise PlaceMapError(f"map: nothing is mapped in {name!r}")
        latitude = (bounds.min_lat_deg + bounds.max_lat_deg) / 2
        longitude = (bounds.min_lon_deg + bounds.max_lon_deg) / 2
        if not -83.0 <= latitude <= 83.0:
            raise PlaceMapError("map: a scene of a place cannot be made this near a pole")
        if (
            bounds.max_lat_deg - bounds.min_lat_deg > 5
            or bounds.max_lon_deg - bounds.min_lon_deg > 5
        ):
            raise PlaceMapError(
                "map: it spans hundreds of kilometres: cut out a smaller area first"
            )
        frame = LocalFrame(latitude, longitude)
        x, y = frame.to_local(
            [bounds.min_lat_deg, bounds.max_lat_deg], [bounds.min_lon_deg, bounds.max_lon_deg]
        )
        features = features_from_extract(extract, frame)
        del extract
        data_m = (float(x[0]), float(y[0]), float(x[1]), float(y[1]))
        return _Read(key, frame, data_m, features, {}, _most_buildings(features, data_m), read_s)

    def plan(
        self,
        root: str | os.PathLike[str],
        name: str,
        east_m: float = 0.0,
        north_m: float = 0.0,
        span_m: float = PLAN_SIDE_M,
    ) -> MapPlan:
        """The plan of a window of the map: all of it if it is small, else ``span_m`` across
        round ``(east_m, north_m)``. A window wider than :data:`PLAN_SIDE_M` is an overview:
        water and the larger streets only, their lines thinned to the scale."""
        read = self.read(root, name)
        window = [0.0, 0.0, 0.0, 0.0]
        for axis, centre in enumerate((east_m, north_m)):
            low, high = read.data_m[axis] - _EDGE_M, read.data_m[axis + 2] + _EDGE_M
            span = max(high - low, DEFAULT_SIDE_M + 2 * _EDGE_M)
            middle = (low + high) / 2
            across = max(span_m, PLAN_SIDE_M)
            if span > across:
                half = across / 2
                middle = min(max(centre, low + half), high - half)
                span = across
            window[axis], window[axis + 2] = middle - span / 2, middle + span / 2
        west, south, east, north = window
        across = max(east - west, north - south)
        overview = across > PLAN_SIDE_M
        selection = _within(read.features, (west, south, east, north))
        if overview:
            small = ("residential",) if across <= _SMALL_STREETS_SIDE_M else ()
            selection = dataclasses.replace(
                selection,
                features=dataclasses.replace(
                    selection.features,
                    **{n: () for n in _CATEGORIES if n not in ("water_areas", "water_lines")}
                    | {
                        "roads": tuple(
                            r for r in selection.features.roads if r.value in _MAIN_ROADS + small
                        )
                    },  # type: ignore[arg-type]
                ),
            )
        names = {id(r.line): r.source.name for r in selection.features.roads}
        outlines: list[PlanOutline] = []
        points = 0
        cut = False
        for kind, line in lines_of(selection):
            called = names.get(id(line))
            if overview:
                line = _thin(list(line), across / 800)
            if len(outlines) >= MAX_PLAN_OUTLINES or points + len(line) > MAX_PLAN_POINTS:
                cut = True
                break
            points += len(line)
            outlines.append(
                PlanOutline(
                    kind=kind,
                    name=called[:120] if called else None,
                    points_m=tuple((round(p[0], 1), round(p[1], 1)) for p in line),
                )
            )
        return MapPlan(
            window_m=(round(west, 1), round(south, 1), round(east, 1), round(north, 1)),
            data_m=(
                round(read.data_m[0], 1),
                round(read.data_m[1], 1),
                round(read.data_m[2], 1),
                round(read.data_m[3], 1),
            ),
            outlines=tuple(outlines),
            outlines_cut=cut,
            start_east_m=read.start_m[0],
            start_north_m=read.start_m[1],
            overview=overview,
        )

    def streets(self, root: str | os.PathLike[str], name: str) -> MapStreets:
        """The named roads and paths of the map, each with the middle point of its longest
        stretch (by points)."""
        read = self.read(root, name)
        longest: dict[str, Sequence[tuple[float, float]]] = {}
        for road in read.features.roads:
            called = road.source.name
            if called and len(road.line) > len(longest.get(called[:120], ())):
                longest[called[:120]] = road.line
        found = []
        for called in sorted(longest, key=str.casefold)[:MAX_STREETS]:
            east, north = longest[called][len(longest[called]) // 2]
            found.append(Street(name=called, east_m=round(east, 1), north_m=round(north, 1)))
        return MapStreets(streets=tuple(found))

    def box(self, root: str | os.PathLike[str], name: str, request: BoxRequest) -> BoxSummary:
        """What a box of the plan holds.

        Raises:
            PlaceMapError: the box is not of an allowed size or place, or the map.
        """
        read = self.read(root, name)
        latitude, longitude = read.frame.from_local(request.east_m, request.north_m)
        try:
            box = PlaceBox(
                latitude_deg=round(float(latitude), 7),
                longitude_deg=round(float(longitude), 7),
                width_m=request.width_m,
                height_m=request.height_m,
            )
        except ValidationError as exc:
            said = str(exc.errors()[0]["msg"]).removeprefix("Value error, ")
            raise PlaceMapError(said) from None
        half_x, half_y = request.width_m / 2, request.height_m / 2
        east, north = request.east_m, request.north_m
        selection = _within(
            read.features, (east - half_x, north - half_y, east + half_x, north + half_y)
        )
        features = selection.features
        with self._lock:
            _heights(features, read.heights)
            guessed = [read.heights[(b.source.kind, b.source.id)] for b in features.buildings]
        built = [g for g in guessed if g is not None]
        too_much = None
        try:
            check_box_load(selection)
            if len(built) > MAX_OBJECTS:
                too_much = f"{len(built)} buildings are above the {MAX_OBJECTS} objects of a scene"
        except SceneTooLargeError as exc:
            too_much = str(exc)
        smaller = None
        if too_much is not None:
            width, height = box.shrunk().size_m()
            smaller = (round(width), round(height))
        return BoxSummary(
            box=box,
            buildings=len(built),
            heights_guessed=sum(built),
            road_km=length_km(
                [r.line for r in features.roads if r.value not in FOOT], selection.rect_m
            ),
            trees=len(features.trees),
            empty=next(lines_of(selection), None) is None,
            too_much=too_much,
            smaller=smaller,
            time=box_time(box_work(selection), request.width_m * request.height_m, read.read_s),
            credit=f"{ATTRIBUTION} ({LICENCE}, {LICENCE_URL})",
        )
