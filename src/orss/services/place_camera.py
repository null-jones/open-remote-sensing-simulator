"""The run of a scene of a place: its sun and its camera.

**The first picture.** Of all the places the camera could look at, it looks at the one whose
picture holds the most mapped content: first the most mapped buildings, then the most other
mapped things (trees, tree rows, hedges, street lamps, car parks), then the most road and
water; the nearest to the middle of the box where several are equal. Grass and trees that are
assumed count for nothing. A picture of which one building covers more than a quarter loses to
any that holds at least half as many mapped things and has no such building. The picture is at
least 150 m across, or half the box's longer side if that is more.
"""

import contextlib
import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from orss.atmosphere.sun import solar_position
from orss.errors import PlaceMapError
from orss.osm.features import Features
from orss.services.catalog import get_example
from orss.services.place_request import SENSOR, head
from orss.services.projects import get_document

__all__ = ["Camera", "camera_for", "run_document", "summer_sun"]

MIN_ACROSS_M = 150.0
"""The least ground the first picture shows along its shorter side."""
ACROSS_OF_BOX = 0.5
"""Its share of the box's longer side, where that is more."""
_CLEARANCE_M = 60.0
_STEP_M = 10.0
"""Spacing of the places looked at, and of the points a line is counted by."""
FILLS = 1 / 4
"""A building that covers more of the picture than this fills it."""
_OUTPUTS = (
    "radiance", "toa_reflectance", "surface_reflectance", "abundance", "shadow_fraction",
    "height", "instance_id", "material_id", "class_mask",
)  # fmt: skip

type _Points = NDArray[np.float64]


class Camera(BaseModel):
    """What the run's camera was given."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sensor_altitude_m: float = Field(description="Height above the ground.")
    scene_centre_offset_m: tuple[float, float] = Field(
        description="Where it looks, east and north of the middle of the box."
    )
    image_width_m: float = Field(description="Ground across the picture.")
    image_height_m: float = Field(description="Ground from its top to its bottom.")
    note: str = Field(description="The same in one sentence.")


def summer_sun(latitude: float, longitude: float) -> tuple[datetime, dict[str, object]]:
    """10:30 local mean solar time on 21 June, in the south 21 December, in UTC."""
    month = 6 if latitude >= 0 else 12
    local = datetime(2024, month, 21, 10, 30, tzinfo=timezone.utc)  # noqa: UP017
    moment = (local - timedelta(hours=longitude / 15)).replace(microsecond=0)
    position = solar_position(moment, latitude, longitude, 0.0)
    return moment, {
        "type": "angles",
        "solar_zenith_deg": round(float(position.solar_zenith_deg), 2),
        "solar_azimuth_deg": round(float(position.solar_azimuth_deg), 2),
    }


def run_document(
    name: str, moment: datetime, latitude: float, longitude: float, camera: Camera, seed: int
) -> dict[str, object]:
    """The run of the scene ``scenes/<name>.yaml``."""
    return {
        "kind": "run",
        "schema_version": 0,
        "metadata": {"name": "Scene of a place, drone view"},
        "scene": {"path": f"scenes/{name}.yaml"},
        "sensor": {"path": f"sensors/{SENSOR}.yaml"},
        "atmosphere": {"preset": "midlatitude_summer_clear"},
        "acquisition": {
            "time_utc": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "place": {
                "latitude_deg": round(latitude, 7),
                "longitude_deg": round(longitude, 7),
            },
            "view_zenith_deg": 0,
            "view_azimuth_deg": 0,
            "sensor_altitude_m": camera.sensor_altitude_m,
            "scene_centre_offset_m": list(camera.scene_centre_offset_m),
        },
        "seed": seed,
        "outputs": list(_OUTPUTS),
    }


def _framing(root: str) -> tuple[float, float]:
    """Ground width and height of the picture per metre of altitude, looking straight down,
    with the project's drone camera, or the example's if the project has none that says."""
    texts = [get_example("sensor", SENSOR).text]
    if head(root, "sensor", SENSOR) is not None:
        texts.insert(0, get_document(root, "sensor", SENSOR).text)
    for text in texts:
        with contextlib.suppress(yaml.YAMLError, KeyError, TypeError, ValueError):
            camera = yaml.safe_load(text)["camera"]
            pitch_mm = float(camera["pixel_pitch_um"]) / 1000
            focal_mm = float(camera["focal_length_mm"])
            width = int(camera["columns"]) * pitch_mm / focal_mm
            height = int(camera["rows"]) * pitch_mm / focal_mm
            if width > 0 and height > 0:
                return width, height
    raise PlaceMapError(f"the sensor {SENSOR} of the project is not a frame camera")


def _along(line: Sequence[Sequence[float]]) -> Iterable[tuple[float, float]]:
    """Points of a line, about :data:`_STEP_M` apart."""
    for a, b in itertools.pairwise(line):
        count = max(math.ceil(math.dist(a, b) / _STEP_M), 1)
        for k in range(count):
            t = (k + 0.5) / count
            yield a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])


def _middle(ring: Sequence[Sequence[float]]) -> tuple[float, float]:
    return sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring)


def _mapped(features: Features) -> tuple[list[tuple[float, float]], ...]:
    """Points that stand for what is mapped: buildings, other things, roads and water."""
    buildings = {(b.source.kind, b.source.id): _middle(b.polygons[0].outer)
                 for b in features.buildings}  # fmt: skip
    other = [p for group in _things(features) for p in group]
    ways: list[tuple[float, float]] = []
    for road in features.roads:
        ways += _along(road.line)
    for water in features.water_lines:
        ways += _along(water.line)
    for body in features.water_areas:
        for polygon in body.polygons:
            ways += _along([*polygon.outer, polygon.outer[0]])
    return list(buildings.values()), other, ways


def _things(features: Features) -> list[list[tuple[float, float]]]:
    """The points of each mapped thing that is neither a building, a road nor water: a tree or
    lamp is one point, a tree row or hedge several, a car park the middle of each part."""
    found = [[(t.position[0], t.position[1])] for t in features.trees]
    found += [
        [(s.position[0], s.position[1])] for s in features.standing if s.value == "street_lamp"
    ]
    found += [list(_along(row.line)) for row in features.tree_rows]
    found += [list(_along(b.line)) for b in features.barriers if b.kind == "hedge"]
    for area in features.areas:
        if area.category == "parking":
            found += [[_middle(p.outer)] for p in area.polygons]
    return found


def _clipped_m2(
    ring: Sequence[Sequence[float]], west: float, south: float, east: float, north: float
) -> float:
    """The area of a ring inside a rectangle (Sutherland-Hodgman, then the shoelace formula)."""
    points = [(p[0], p[1]) for p in ring]
    for axis, limit, sign in ((0, west, 1), (0, east, -1), (1, south, 1), (1, north, -1)):
        kept: list[tuple[float, float]] = []
        for a, b in zip(points, points[1:] + points[:1], strict=True):
            da, db = sign * (a[axis] - limit), sign * (b[axis] - limit)
            if da >= 0:
                kept.append(a)
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                kept.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        points = kept
        if not points:
            return 0.0
    pairs = zip(points, points[1:] + points[:1], strict=True)
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in pairs)) / 2


def _filled(
    features: Features, xs: _Points, ys: _Points, width_m: float, height_m: float
) -> NDArray[np.bool_]:
    """For each place ``(xs[i], ys[j])``, whether one building fills its picture."""
    most = FILLS * width_m * height_m
    rings: dict[tuple[object, int], list[tuple[Sequence[Sequence[float]], Any]]] = {}
    for b in features.buildings:
        for polygon in b.polygons:
            rings.setdefault((b.source.kind, b.source.id), []).append(
                (polygon.outer, polygon.holes)
            )
    found = np.zeros((len(xs), len(ys)), dtype=bool)
    for polygons in rings.values():
        corners = np.array([p[:2] for outer, _ in polygons for p in outer], dtype=float)
        low, high = corners.min(axis=0), corners.max(axis=0)
        if np.prod(high - low) <= most:
            continue
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                sides = (x - width_m / 2, y - height_m / 2, x + width_m / 2, y + height_m / 2)
                covered = sum(
                    _clipped_m2(outer, *sides) - sum(_clipped_m2(h, *sides) for h in holes)
                    for outer, holes in polygons
                )
                found[i, j] |= covered > most
    return found


def _aim(
    features: Features,
    rect_m: tuple[float, float, float, float],
    width_m: float,
    height_m: float,
) -> tuple[float, float] | None:
    """Where the picture of ``width_m`` by ``height_m`` holds the most (see the module
    docstring), or ``None`` if nothing is mapped. The picture stays inside the box where it is
    smaller than the box."""
    west, south, east, north = rect_m

    def places(box: float, picture: float) -> _Points:
        reach = max(box - picture, 0.0) / 2
        return np.linspace(-reach, reach, 2 * math.ceil(reach / _STEP_M) + 1)

    xs, ys = places(east - west, width_m), places(north - south, height_m)

    def held(points: Sequence[tuple[float, float]]) -> NDArray[np.int64]:
        """How many of ``points`` each place's picture holds."""
        p = np.array(
            [q for q in points if west <= q[0] <= east and south <= q[1] <= north], dtype=float
        ).reshape(-1, 2)
        in_x = np.abs(p[None, :, 0] - xs[:, None]) <= width_m / 2
        in_y = np.abs(p[None, :, 1] - ys[:, None]) <= height_m / 2
        found: NDArray[np.int64] = in_x.astype(np.int64) @ in_y.astype(np.int64).T
        return found

    counts = [held(points) for points in _mapped(features)]
    if not any(c.any() for c in counts):
        return None
    # each thing once, however many points stand for it
    things = counts[0].copy()
    for group in _things(features):
        things += held(group) > 0
    filled = _filled(features, xs, ys, width_m, height_m)
    most_clear = things[~filled].max(initial=0)
    x, y = np.meshgrid(xs, ys, indexing="ij")
    # the last key is compared first; then the nearest to the middle, then west, then south
    order = np.lexsort(
        (y.ravel(), x.ravel(), np.hypot(x, y).ravel(), *(-c.ravel() for c in counts[::-1]))
    )
    allowed = ~filled.ravel() | (things.ravel() > 2 * most_clear)
    best = order[allowed[order]][0]
    return round(float(x.ravel()[best]), 1) + 0.0, round(float(y.ravel()[best]), 1) + 0.0


def _where(offset: tuple[float, float]) -> str:
    x, y = offset
    parts = []
    if x:
        parts.append(f"{abs(x):g} m {'east' if x > 0 else 'west'}")
    if y:
        parts.append(f"{abs(y):g} m {'north' if y > 0 else 'south'}")
    if not parts:
        return "at the middle of the box"
    return f"{' and '.join(parts)} of the middle of the box"


def camera_for(
    root: str,
    features: Features,
    rect_m: tuple[float, float, float, float],
    document: Mapping[str, Any],
    altitude_m: float | None,
) -> Camera:
    """The camera of the run: ``altitude_m`` if the user set it, else high enough for the
    picture to be wide enough and to clear the tallest building."""
    width, height = _framing(root)
    if altitude_m is None:
        side = max(rect_m[2] - rect_m[0], rect_m[3] - rect_m[1])
        across = max(MIN_ACROSS_M, ACROSS_OF_BOX * side)
        tops = [
            o["geometry"]["top_m"]
            + o["geometry"].get("roof", {}).get("rise_m", 0.0)
            + max(
                (p.get("height_m", 0.0) for p in o["geometry"].get("roof", {}).get("parts", ())),
                default=0.0,
            )
            for o in document["objects"].values()
            if o["geometry"]["type"] == "extruded_polygon"
        ]
        needed = max(across / min(width, height), max(tops, default=0.0) + _CLEARANCE_M)
        altitude_m = float(math.ceil(needed / 10) * 10)
    aim = _aim(features, rect_m, width * altitude_m, height * altitude_m)
    offset = aim or (0.0, 0.0)
    looks = (
        "at the middle of the box, where nothing is mapped"
        if aim is None
        else f"{_where(offset)}, where the picture holds the most of what is mapped"
    )
    return Camera(
        sensor_altitude_m=altitude_m,
        scene_centre_offset_m=offset,
        image_width_m=round(width * altitude_m, 1),
        image_height_m=round(height * altitude_m, 1),
        note=(
            f"The camera is {altitude_m:g} m up and looks {looks}; the picture covers "
            f"{width * altitude_m:.0f} x {height * altitude_m:.0f} m."
        ),
    )
