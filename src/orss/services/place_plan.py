"""The plan of a map file and a box on it, for a person to choose a place by (WP-2.10c7a).

Positions are metres east and north of the middle of the map's data (``LocalFrame`` there), so
that an interface draws and moves a box without projections of its own. The box it chooses comes
back as a :class:`~orss.services.place_map.PlaceBox`, which ``scene.from_map`` takes as it is:
that box's scene has its origin at the box's middle.

A map is read once: its features in the metres of the plan, and what each building's height
rests on, are kept in memory (:class:`MapReader`, the last map only), so that a moved box is
answered quickly. Which features touch a box is asked of the importer's own test.
"""

import dataclasses
import os
import threading
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orss.errors import PlaceMapError, SceneTooLargeError
from orss.geo.frames import LocalFrame
from orss.osm import features_from_extract
from orss.osm.features import Features, _touches
from orss.osm.model import ATTRIBUTION, LICENCE, LICENCE_URL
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
    Outline,
    PlaceBox,
    box_time,
    box_work,
    check_box_load,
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
]

PLAN_SIDE_M = 1500.0
"""Most that a plan shows across; a larger map is seen a window at a time."""
_EDGE_M = 30.0
"""Room round the data on a plan of a whole map."""
MAX_PLAN_OUTLINES = 5_000
MAX_PLAN_POINTS = 50_000


class MapPlan(BaseModel):
    """What a window of a map holds, drawn from above. Positions are metres east and north of
    the middle of the map's data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_m: tuple[float, float, float, float] = Field(description="West, south, east, north.")
    data_m: tuple[float, float, float, float] = Field(
        description="West, south, east, north of the data; a box's middle stays within it."
    )
    outlines: tuple[Outline, ...]
    outlines_cut: bool
    min_side_m: float = MIN_SIDE_M
    max_side_m: float = MAX_SIDE_M
    start_side_m: float = Field(
        default=DEFAULT_SIDE_M, description="The box a map starts with, at the middle (0, 0)."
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
    heights: dict[ElementKey, bool]
    """Of each building that is built: whether its height is guessed."""


def _within(features: Features, rect: tuple[float, float, float, float]) -> Selection:
    """The features that touch ``rect``, metres of the plan."""
    chosen = {
        name: tuple(f for f in getattr(features, name) if _touches(f, rect)) for name in _CATEGORIES
    }
    return Selection(dataclasses.replace(features, **chosen), rect, ())  # type: ignore[arg-type]


def _heights(features: Features) -> dict[ElementKey, bool]:
    """Of each building of the map that the importer builds: whether it guesses the height. Its
    refusal of too many buildings for one scene is of a box, so a large map is given in parts,
    west to east."""
    buildings = sorted(features.buildings, key=lambda b: b.polygons[0].outer[0])
    found: dict[ElementKey, bool] = {}
    part = MAX_OBJECTS // 2
    for at in range(0, len(buildings), part):
        some = dataclasses.replace(features, buildings=tuple(buildings[at : at + part]), areas=())
        for solid in prepare_buildings(some, 0, BuilderOptions(), BuildReport()):
            found[solid.key] = solid.assumed == "height"
    return found


class MapReader:
    """Reads maps of projects and keeps the last one. Safe to call from several threads."""

    def __init__(self) -> None:
        self._last: _Read | None = None
        self._lock = threading.Lock()

    def read(self, root: str | os.PathLike[str], name: str) -> _Read:
        path = map_path(root, name)
        info = path.stat()
        key = (os.path.realpath(path), info.st_mtime_ns, info.st_size)
        with self._lock:  # one reading at a time, which bounds the memory
            if self._last is not None and self._last.key == key:
                return self._last
            self._last = None
            self._last = self._load(root, name, key)
            return self._last

    def _load(self, root: str | os.PathLike[str], name: str, key: tuple[str, int, int]) -> _Read:
        extract = load_map(root, name).extract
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
        return _Read(
            key,
            frame,
            (float(x[0]), float(y[0]), float(x[1]), float(y[1])),
            features,
            _heights(features),
        )

    def plan(
        self,
        root: str | os.PathLike[str],
        name: str,
        east_m: float = 0.0,
        north_m: float = 0.0,
    ) -> MapPlan:
        """The plan of a window of the map: all of it if it is small, else
        :data:`PLAN_SIDE_M` across round ``(east_m, north_m)``."""
        read = self.read(root, name)
        window = [0.0, 0.0, 0.0, 0.0]
        for axis, centre in enumerate((east_m, north_m)):
            low, high = read.data_m[axis] - _EDGE_M, read.data_m[axis + 2] + _EDGE_M
            span = max(high - low, DEFAULT_SIDE_M + 2 * _EDGE_M)
            middle = (low + high) / 2
            if span > PLAN_SIDE_M:
                half = PLAN_SIDE_M / 2
                middle = min(max(centre, low + half), high - half)
                span = PLAN_SIDE_M
            window[axis], window[axis + 2] = middle - span / 2, middle + span / 2
        west, south, east, north = window
        selection = _within(read.features, (west, south, east, north))
        outlines: list[Outline] = []
        points = 0
        cut = False
        for kind, line in lines_of(selection):
            if len(outlines) >= MAX_PLAN_OUTLINES or points + len(line) > MAX_PLAN_POINTS:
                cut = True
                break
            points += len(line)
            outlines.append(
                Outline(
                    kind=kind,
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
        )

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
        built = {(b.source.kind, b.source.id) for b in features.buildings} & read.heights.keys()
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
            heights_guessed=sum(read.heights[key] for key in built),
            road_km=length_km(
                [r.line for r in features.roads if r.value not in FOOT], selection.rect_m
            ),
            trees=len(features.trees),
            empty=next(lines_of(selection), None) is None,
            too_much=too_much,
            smaller=smaller,
            time=box_time(box_work(selection), request.width_m * request.height_m),
            credit=f"{ATTRIBUTION} ({LICENCE}, {LICENCE_URL})",
        )
