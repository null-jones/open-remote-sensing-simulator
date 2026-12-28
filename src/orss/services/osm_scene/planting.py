"""Trees, hedges and lamp posts: mapped ones at their places, and assumed planting.

Mapped: ``natural=tree``, ``tree_row``, ``barrier=hedge`` and ``highway=street_lamp``. Assumed:
trees in wooded areas and orchards, trees along streets, hedges, shrubs and small trees in
gardens (see :mod:`~orss.services.osm_scene.greenery`) and, when asked for, a strip between two
rows of bays that touch back to back. Nothing stands on a car, in water, in a building or on
another stem. What is invented in rows is objects; what is strewn (woods, orchards, gardens) is
scatter entries that stand only where their ground shows.
"""

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from orss.osm.features import Features, Road, Source
from orss.scene.polygon import PolygonError, make_polygon
from orss.scene.recipes._common import Materials as RecipeMaterials
from orss.scene.recipes._place import matching, mesh_object
from orss.scene.recipes.assets import Asset, AssetLibrary
from orss.scene.spec.models import MAX_OBJECTS
from orss.services.osm_scene import geometry, greenery, hedges, unmapped
from orss.services.osm_scene.buildings import element_key, element_rng
from orss.services.osm_scene.footprints import HEDGE_RAGGED_M, Footprints
from orss.services.osm_scene.ground import road_width
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.parking import CarPark
from orss.services.osm_scene.report import BuildReport
from orss.services.specs import serialization

Point = tuple[float, float]
Rectangle = tuple[float, float, float, float]
ROW_SPACING_M = 7.0
_TRUNK_M = 0.35
_CELL_M = 10.0
_AISLE = frozenset(["aisle"])
"""A car in its bay may stand on the drawn strip of the aisle, which the bays have narrowed."""
_ON_PAVEMENTS = frozenset(["pavement"])
"""Mapped trees and posts stand on pavements by nature."""


def footprint(entry: Mapping[str, Any], assets: Mapping[str, Asset]) -> list[Point]:
    """The ground rectangle of a box or library mesh object."""
    geometry_ = entry["geometry"]
    if geometry_["type"] == "mesh":
        asset = assets[geometry_["path"]]
        length, width = asset.length_m, asset.width_m
    else:
        length, width = geometry_["size_m"][:2]
    scale = entry["transform"].get("scale", [1.0])[0]
    x, y = entry["transform"]["translation_m"][:2]
    turn = math.radians(entry["transform"].get("rotation_deg", [0, 0, 0])[2])
    c, s = math.cos(turn), math.sin(turn)
    a, b = length * scale / 2, width * scale / 2
    return [(x + c * u - s * v, y + s * u + c * v) for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))]


def meshes(library: AssetLibrary | None) -> dict[str, Asset]:
    """The library's assets by the mesh paths a document names them by."""
    if library is None:
        return {}
    return {a.mesh_path(level): a for a in library.assets.values() for level in a.levels}


class _Near:
    """Points, to ask quickly whether any is within a distance."""

    def __init__(self, points: Sequence[Point], reach_m: float) -> None:
        self.reach_m = reach_m
        self._cells: dict[tuple[int, int], list[Point]] = {}
        for p in points:
            self._cells.setdefault(self._key(p), []).append(p)

    def _key(self, at: Point) -> tuple[int, int]:
        return math.floor(at[0] / self.reach_m), math.floor(at[1] / self.reach_m)

    def any(self, at: Point) -> bool:
        """Whether a point is nearer than ``reach_m``."""
        i, j = self._key(at)
        return any(
            math.dist(at, p) < self.reach_m
            for di, dj in itertools.product((-1, 0, 1), repeat=2)
            for p in self._cells.get((i + di, j + dj), ())
        )


class Taken:
    """What already stands: what is drawn, and stems."""

    def __init__(self, drawn: Footprints) -> None:
        self.drawn = drawn.copy()
        self._stems: dict[tuple[int, int], list[tuple[float, float, float]]] = {}

    def stem(self, at: Point, radius: float) -> None:
        key = (math.floor(at[0] / _CELL_M), math.floor(at[1] / _CELL_M))
        self._stems.setdefault(key, []).append((at[0], at[1], radius))

    def clear(self, at: Point, radius: float, ignore: Set[str] = frozenset()) -> bool:
        """Whether a disc of ``radius`` (at most 8 m) at ``at`` is free."""
        if not self.drawn.clear(at, radius, ignore):
            return False
        i, j = math.floor(at[0] / _CELL_M), math.floor(at[1] / _CELL_M)
        for di, dj in itertools.product((-1, 0, 1), repeat=2):
            for x, y, r in self._stems.get((i + di, j + dj), ()):
                if math.hypot(at[0] - x, at[1] - y) < radius + r:
                    return False
        return True


@dataclass
class Planted:
    objects: dict[str, dict[str, Any]] = field(default_factory=dict)
    sources: dict[str, Source] = field(default_factory=dict)
    """The mapped element of each object that has one."""
    assumed: dict[str, set[str]] = field(default_factory=dict)
    given_up: tuple[str, ...] = ()
    """What was left out to fit the limits of a scene."""
    scatter: dict[str, dict[str, Any]] = field(default_factory=dict)
    copies: dict[str, int] = field(default_factory=dict)
    """About how many copies each scatter entry places."""

    def add(
        self, name: str, entry: dict[str, Any], source: Source | None, assumed: set[str]
    ) -> None:
        self.objects[name] = entry
        if source is not None:
            self.sources[name] = source
        self.assumed[name] = assumed


class _Models:
    def __init__(
        self,
        library: AssetLibrary | None,
        pixel_m: float,
        recipe: RecipeMaterials,
        bare: bool = False,
    ) -> None:
        self.pixel_m, self.recipe, self.bare = pixel_m, recipe, bare
        self.shrub = matching(library, pixel_m, "vegetation", "shrub")
        self.broadleaf = matching(library, pixel_m, "vegetation", "tree")
        self.conifer = matching(library, pixel_m, "vegetation", "conifer")
        lamps = matching(library, pixel_m, "infrastructure", "street_lamp")
        self.lamp = lamps[0] if lamps else None

    def mesh(
        self, asset: Asset, at: Point, turn_deg: float, label: str, scale: float
    ) -> dict[str, Any]:
        return mesh_object(
            asset, self.pixel_m, self.recipe, (at[0], at[1], 0.0), turn_deg, label, scale=scale
        )

    def tree(
        self,
        at: Point,
        rng: np.random.Generator,
        needles: bool,
        height_m: float | None,
        crown_m: float | None,
        small: bool = False,
    ) -> tuple[dict[str, Any], set[str]]:
        drawn, turn = float(rng.uniform(0.75, 1.15)), float(rng.uniform(0, 360))
        # a mapped size that no tree has is taken for a mistake
        height_m = None if height_m is None or not 0.5 <= height_m <= 80 else height_m
        crown_m = None if crown_m is None or not 0.5 <= crown_m <= 40 else crown_m
        found = (self.conifer if needles else self.broadleaf) or self.broadleaf
        if self.bare and not needles:
            trunk = height_m or drawn * (4.0 if small else 8.0)
            radius = geometry.mm(min(max(trunk / 60, 0.05), 0.6))
            return (
                {
                    "geometry": {
                        "type": "cylinder",
                        "radius_m": radius,
                        "height_m": geometry.mm(trunk),
                    },
                    "transform": {
                        "translation_m": [
                            geometry.mm(at[0]),
                            geometry.mm(at[1]),
                            geometry.mm(trunk / 2),
                        ]
                    },
                    "material": self.recipe("bark"),
                    "semantic_class": "tree",
                },
                {"species", "size"} if height_m is None else {"species"},
            )
        assumed = {"species"}
        if height_m is None and crown_m is None:
            assumed.add("size")
            drawn *= 0.65 if small else 1.0
        if found:
            asset = found[int(rng.integers(len(found)))]
            if height_m is not None:
                drawn = height_m / asset.height_m
            elif crown_m is not None:
                drawn = crown_m / max(asset.length_m, asset.width_m)
            return self.mesh(asset, at, turn, "tree", min(max(drawn, 0.3), 2.5)), assumed
        radius = (crown_m or drawn * (2.5 if small else 4.0)) / 2
        # with no library there is no trunk: the ball stands on the ground
        top = height_m or radius * 2
        return (
            {
                "geometry": {"type": "sphere", "radius_m": geometry.mm(radius)},
                "transform": {
                    "translation_m": [
                        geometry.mm(at[0]),
                        geometry.mm(at[1]),
                        geometry.mm(max(top - radius, radius)),
                    ]
                },
                "material": self.recipe("leaves"),
                "semantic_class": "tree",
            },
            assumed,
        )

    def lamp_post(
        self, at: Point, rng: np.random.Generator, height_m: float | None
    ) -> dict[str, Any]:
        turn = float(rng.uniform(0, 360))
        if self.lamp is not None:
            scale = 1.0 if height_m is None else min(max(height_m / self.lamp.height_m, 0.4), 2.0)
            return self.mesh(self.lamp, at, turn, "pole", scale)
        height = height_m if height_m is not None and 1.0 <= height_m <= 30.0 else 6.0
        return {
            "geometry": {"type": "cylinder", "radius_m": 0.1, "height_m": height},
            "transform": {
                "translation_m": [geometry.mm(at[0]), geometry.mm(at[1]), geometry.mm(height / 2)]
            },
            "material": self.recipe("metal"),
            "semantic_class": "pole",
        }


def _within(at: Sequence[float], rect_m: Rectangle) -> bool:
    return rect_m[0] <= at[0] <= rect_m[2] and rect_m[1] <= at[1] <= rect_m[3]


def _along(line: Sequence[Point], spacing_m: float) -> list[tuple[Point, float]]:
    """Places every ``spacing_m`` (or a little less) along a line, with its heading there."""
    out: list[tuple[Point, float]] = []
    for a, b in itertools.pairwise(line):
        length = math.dist(a, b)
        count = math.ceil(length / spacing_m - 1e-9) if length > 0.3 else 0
        heading = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        for k in range(count):
            t = (k + 0.5) / count
            out.append(((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), heading))
    return out


def _seed(seed: int, name: str) -> int:
    words = [seed, *name.encode()]
    return int(np.random.SeedSequence(words).generate_state(1)[0])


@dataclass(frozen=True)
class _Kind:
    """One choice of a scatter: a model, how often, its scale, and what a copy of it covers."""

    asset: Asset | None
    weight: float
    scale: tuple[float, float]
    label: str
    radius_m: float
    """Of the ball drawn without a library, at scale 1."""
    bare: bool = False

    def cover_m2(self) -> float:
        """Mean cover from above of one copy, over the range of scales."""
        low, high = self.scale
        square = (high**3 - low**3) / (3 * (high - low))
        if self.asset is None:
            return math.pi * self.radius_m**2 * square
        return greenery.cover_m2(self.asset) * square


def _trees(
    models: _Models, needles: bool, scale: tuple[float, float], weight: float = 1.0
) -> list[_Kind]:
    found = (models.conifer if needles else models.broadleaf) or models.broadleaf
    bare = models.bare and not needles
    if not found:
        return [_Kind(None, weight, scale, "tree", 2.0, bare)]
    return [_Kind(a, weight / len(found), scale, "tree", 0.0, bare) for a in found]


def _shrubs(models: _Models, scale: tuple[float, float], weight: float = 1.0) -> list[_Kind]:
    if not models.shrub:
        return [_Kind(None, weight, scale, "shrub", 0.8)]
    return [_Kind(a, weight / len(models.shrub), scale, "shrub", 0.0) for a in models.shrub]


def _choice(kind: _Kind, models: _Models) -> dict[str, Any]:
    if kind.bare:  # a trunk for a bare crown: branches are not modelled
        return {
            "geometry": {"type": "cylinder", "radius_m": 0.12, "height_m": 6.0},
            "material": models.recipe("bark"),
            "semantic_class": "tree",
            "weight": kind.weight,
        }
    if kind.asset is None:
        return {
            "geometry": {"type": "sphere", "radius_m": kind.radius_m},
            "material": models.recipe("leaves"),
            "semantic_class": kind.label,
            "weight": kind.weight,
        }
    entry = models.mesh(kind.asset, (0.0, 0.0), 0.0, kind.label, 1.0)
    del entry["transform"]
    return {**entry, "weight": kind.weight}


def _mean_cover(kinds: Sequence[_Kind]) -> float:
    return sum(k.weight * k.cover_m2() for k in kinds) / sum(k.weight for k in kinds)


def _reach_m(kinds: Sequence[_Kind]) -> float:
    """How far from a wall the largest copy's centre has to be."""
    return max(
        (
            math.hypot(k.asset.length_m, k.asset.width_m) / 2 * k.scale[1]
            if k.asset
            else k.radius_m * k.scale[1]
        )
        for k in kinds
    )


class _Ground:
    """Which painted layer shows in each cell of the box, and how far the walls are."""

    def __init__(
        self, layers: Sequence[Mapping[str, Any]], rect_m: Rectangle, solids: Sequence[Any]
    ) -> None:
        self.rect_m = rect_m
        self.raster = unmapped.Raster.over(rect_m, 1.0)
        shape = (self.raster.rows, self.raster.columns)
        self.top = np.full(shape, -1, np.int32)
        self.names = [str(layer.get("name", "")) for layer in layers]
        for number, layer in enumerate(layers):
            if layer.get("type") in ("cracks", "markings", "spots", "patches"):
                continue
            for mask in layer.get("masks", []):
                found = [
                    self.raster.polygon([area["outer_m"], *area.get("holes_m", [])])
                    for area in mask.get("areas", [])
                ]
                for line in mask.get("lines", []):
                    found += self.raster.line(line["points_m"], line["width_m"])
                for i, j, cells in found:
                    self.top[i, j][cells] = number
        built = np.zeros(shape, bool)
        for ring in solids:
            i, j, cells = self.raster.polygon([ring])
            built[i, j][cells] = True
        self.to_wall = (
            ndimage.distance_transform_edt(~built, sampling=self.raster.cell_m)
            if built.any()
            else np.full(shape, np.inf)
        )

    def layers(self, *prefixes: str) -> list[str]:
        """The layers whose name is one of ``prefixes``, alone or numbered."""
        return [
            n
            for n in self.names
            if any(
                n == p or (n.startswith(p + "_") and n[len(p) + 1 :].isdigit()) for p in prefixes
            )
        ]

    def cells(self, names: Sequence[str]) -> npt.NDArray[np.bool_]:
        numbers = [i for i, n in enumerate(self.names) if n in names]
        return np.asarray(np.isin(self.top, numbers), bool)

    def area_m2(self, names: Sequence[str], clearance_m: float = 0.0) -> float:
        """Ground where the layers show, at least ``clearance_m`` from every wall."""
        cells = self.cells(names) & (self.to_wall >= clearance_m)
        return float(cells.sum()) * self.raster.cell_m**2

    def region(self, names: Sequence[str]) -> dict[str, Any]:
        """The smallest rectangle of the box holding every cell where the layers show."""
        rows, columns = np.nonzero(self.cells(names))
        west, south, east, north = self.rect_m
        cell = self.raster.cell_m
        x0, y0 = west + float(columns.min()) * cell, south + float(rows.min()) * cell
        x1 = min(west + float(columns.max() + 1) * cell, east)
        y1 = min(south + float(rows.max() + 1) * cell, north)
        return {
            "type": "rectangle",
            "center_m": [geometry.mm((x0 + x1) / 2), geometry.mm((y0 + y1) / 2)],
            "size_m": [geometry.mm(x1 - x0), geometry.mm(y1 - y0)],
        }


_MOST_PACKED = 0.3
"""Of the free ground, what discs of the spacing may fill: random placement jams near 0.55."""
_LEAST_M2 = 40.0


def _density(
    ground: _Ground, on: Sequence[str], kinds: Sequence[_Kind], cover: float, spacing_m: float
) -> tuple[float, float]:
    """Plants a square metre of the layers ``on`` so that crowns strewn at random, which
    overlap, cover ``cover`` of them, and their area in m2. ``(0, 0)`` where there is no room."""
    if not on or cover <= 0:
        return 0.0, 0.0
    allowed = ground.area_m2(on)
    free = ground.area_m2(on, _reach_m(kinds))
    if allowed < _LEAST_M2 or free < _LEAST_M2:
        return 0.0, 0.0
    density = -math.log(1 - min(cover, 0.95)) / _mean_cover(kinds)
    disc = math.pi * (spacing_m / 2) ** 2
    return min(density, _MOST_PACKED * free / (disc * allowed)), allowed


_CLEAR_OF_DRAWN_M = 1.0
_Invented = tuple[str, dict[str, Any], "Source | None", set[str]]


def _dot(
    ground: _Ground,
    name: str,
    on: Sequence[str],
    kinds: Sequence[_Kind],
    cover: float,
    spacing_m: float,
    seed: int,
    models: _Models,
    taken: Taken,
    rows: bool = False,
    limit: int | None = None,
    radii: dict[str, float] | None = None,
) -> tuple[list[_Invented], float]:
    """Like :func:`_strew`, but each plant an object of its own, at a place the builder picks
    (in rows ``spacing_m`` apart with ``rows``): looking for ground is slow among many layers.
    At most ``limit`` of them, spread evenly; their crown radii go into ``radii``. Returns the
    plants and the cover expected."""
    density, allowed = _density(ground, on, kinds, cover, spacing_m)
    wanted = round(1.5 * density * allowed)
    if rows:
        allowed = ground.area_m2(on)
        wanted = 0 if allowed < _LEAST_M2 else round(2 * allowed / spacing_m**2) + 1
    if limit is not None:
        wanted = min(wanted, limit)
    if wanted <= 0:
        return [], 0.0
    rng = np.random.default_rng(np.random.SeedSequence([seed, 13, _seed(seed, name)]))
    free = ground.cells(on) & (ground.to_wall >= _reach_m(kinds))
    x0, y0 = ground.rect_m[0], ground.rect_m[1]
    cell = ground.raster.cell_m
    total = sum(k.weight for k in kinds)
    weights = [k.weight / total for k in kinds]
    near: dict[tuple[int, int], list[Point]] = {}
    found: list[_Invented] = []
    under = _Crowns(ground, on)
    # crowns that keep apart overlap less than strewn ones: stop at the cover, not the number
    goal = 1 - math.exp(-density * _mean_cover(kinds))
    places = _places(free, x0, y0, cell, spacing_m if rows else None, rng)
    if rows and limit is not None:  # a part of the rows, from all of them
        listed = list(places)
        places = iter([listed[i] for i in rng.permutation(len(listed))])
    for x, y in places:
        if len(found) >= wanted or (not rows and under.share() >= goal):
            break
        key = (math.floor(x / spacing_m), math.floor(y / spacing_m))
        if not rows and any(
            math.dist((x, y), other) < spacing_m
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for other in near.get((key[0] + i, key[1] + j), ())
        ):
            continue
        if not (
            _within((x, y), ground.rect_m)
            and taken.clear((x, y), _TRUNK_M, _ON_PAVEMENTS)
            and taken.drawn.clear((x, y), _CLEAR_OF_DRAWN_M)
        ):
            continue
        near.setdefault(key, []).append((x, y))
        kind = kinds[int(rng.choice(len(kinds), p=weights))]
        entry, radius = _plant_at(kind, models, (x, y), rng)
        under.add((x, y), radius)
        taken.stem((x, y), _TRUNK_M)
        assumed = {"planting", "species", "size", "position"}
        found.append((f"{name}_{len(found)}", entry, None, assumed))
        if radii is not None:
            radii[found[-1][0]] = radius
    return found, under.share()


def _places(
    free: npt.NDArray[np.bool_],
    x0: float,
    y0: float,
    cell_m: float,
    rows_m: float | None,
    rng: np.random.Generator,
) -> Iterator[Point]:
    """Places on the free cells: at random, or on a grid ``rows_m`` apart."""
    if rows_m is None:
        rows, columns = np.nonzero(free)
        for index in rng.permutation(len(rows)):
            yield (
                x0 + (float(columns[index]) + float(rng.random())) * cell_m,
                y0 + (float(rows[index]) + float(rng.random())) * cell_m,
            )
        return
    height, width = free.shape
    for i in range(int(height * cell_m / rows_m)):
        for j in range(int(width * cell_m / rows_m)):
            x, y = (j + 0.5) * rows_m, (i + 0.5) * rows_m
            if free[int(y / cell_m), int(x / cell_m)]:
                yield x0 + x, y0 + y


class _Crowns:
    """How much of the layers ``on`` lies under the crowns placed, on 0.5 m cells."""

    def __init__(self, ground: _Ground, on: Sequence[str]) -> None:
        self.raster = unmapped.Raster.over(ground.rect_m, 0.5)
        cells = ground.cells(on)
        i = np.minimum(np.arange(self.raster.rows) // 2, cells.shape[0] - 1)
        j = np.minimum(np.arange(self.raster.columns) // 2, cells.shape[1] - 1)
        self.open = cells[np.ix_(i, j)]
        self.total = max(int(self.open.sum()), 1)
        self.covered = 0

    def add(self, at: Point, radius_m: float) -> None:
        x, y = at
        i, j, gx, gy = self.raster.window((x - radius_m, y - radius_m, x + radius_m, y + radius_m))
        new = self.open[i, j] & (np.hypot(gx - x, gy - y) <= radius_m)
        self.covered += int(new.sum())
        self.open[i, j] &= ~new

    def share(self) -> float:
        return self.covered / self.total


def _plant_at(
    kind: _Kind, models: _Models, at: Point, rng: np.random.Generator
) -> tuple[dict[str, Any], float]:
    """One plant, and the radius of a disc as large as its crown seen from above."""
    where = (geometry.mm(at[0]), geometry.mm(at[1]))
    scale = round(float(rng.uniform(*kind.scale)), 3)
    heading = round(float(rng.uniform(0.0, 360.0)), 1)
    unit = math.pi * kind.radius_m**2 if kind.asset is None else greenery.cover_m2(kind.asset)
    radius = math.sqrt(unit / math.pi) * scale
    if kind.bare:  # before the model: a bare crown is a trunk
        trunk = _choice(kind, models)
        del trunk["weight"]
        trunk["transform"] = {"translation_m": [*where, trunk["geometry"]["height_m"] / 2]}
        return trunk, radius
    if kind.asset is not None:
        return models.mesh(kind.asset, where, heading, kind.label, scale), radius
    entry = _choice(kind, models)
    del entry["weight"]
    ball = geometry.mm(kind.radius_m * scale)
    entry["geometry"] = {"type": "sphere", "radius_m": ball}
    entry["transform"] = {"translation_m": [*where, ball]}
    return entry, ball


def _strew(
    out: Planted,
    name: str,
    ground: _Ground,
    on: Sequence[str],
    kinds: Sequence[_Kind],
    cover: float,
    spacing_m: float,
    seed: int,
    models: _Models,
    assumed: str,
) -> float:
    """A scatter entry of ``kinds`` over the layers ``on``, so dense that their crowns cover
    ``cover`` of it, seen from above. Returns the cover expected."""
    density, allowed = _density(ground, on, kinds, cover, spacing_m)
    if not round(density * allowed):
        return 0.0
    scales = sorted({k.scale for k in kinds})
    low, high = min(s[0] for s in scales), max(s[1] for s in scales)
    if len(scales) > 1:  # one scale range an entry: the middle of the choices'
        low = sum(k.weight * k.scale[0] for k in kinds) / sum(k.weight for k in kinds)
        high = sum(k.weight * k.scale[1] for k in kinds) / sum(k.weight for k in kinds)
    out.scatter[name] = {
        "choices": [_choice(k, models) for k in kinds],
        "region": ground.region(on),
        "density_per_ha": round(density * 10_000, 3),
        "min_spacing_m": spacing_m,
        "scale": [round(low, 3), round(high, 3)],
        "seed": _seed(seed, name),
        "on": list(on),
    }
    out.copies[name] = round(density * allowed)
    out.assumed[name] = {assumed, "species", "size", "position"}
    return 1 - math.exp(-density * _mean_cover(kinds))


_WOODED = frozenset(["wood", "forest", "scrub", "heath", "orchard"])
_WOOD_SCALE = (1.6, 2.4)
_SHRUB_M2 = {"scrub": 0.60, "heath": 0.20}
_UNDERSTOREY = 0.15


class _Stand(NamedTuple):
    """One kind of planting over some ground layers: a wood, its shrubs, an orchard."""

    name: str
    on: list[str]
    kinds: list[_Kind]
    cover: float
    spacing_m: float
    assumed: str
    rows: bool = False


def _wood_stands(ground: _Ground, models: _Models, understorey: bool) -> list[_Stand]:
    found = []
    for kind in ("closed", "open", "scrub", "heath"):
        cover = greenery.WOOD_COVER[kind]
        for leaf in ("broad", "needle", "mixed"):
            on = ground.layers(f"wood_{kind}_{leaf}")
            if not on:
                continue
            dormant = models.bare and leaf == "broad"
            if kind in _SHRUB_M2:
                if not dormant:
                    shrubs = _shrubs(models, (0.8, 1.4))
                    found.append(_Stand(f"{kind}_{leaf}", on, shrubs, cover, 1.0, "shrubs"))
                continue
            trees: list[_Kind] = []
            for needles, share in ((False, 1.0), (True, 0.0)) if leaf == "broad" else (
                ((True, 1.0),) if leaf == "needle" else ((False, 0.5), (True, 0.5))
            ):  # fmt: skip
                if share:
                    trees += _trees(models, needles, _WOOD_SCALE, share)
            shrubbed = understorey and not dormant
            # the shrubs under them are part of the stated cover
            over = 1 - (1 - cover) / (1 - _UNDERSTOREY) if shrubbed else cover
            found.append(_Stand(f"wood_{kind}_{leaf}", on, trees, over, 2.2, "trees"))
            if shrubbed:
                shrubs = _shrubs(models, (0.8, 1.3))
                name = f"understorey_{kind}_{leaf}"
                found.append(_Stand(name, on, shrubs, _UNDERSTOREY, 1.2, "shrubs"))
    on = ground.layers("orchard")
    if on:
        kinds = _trees(models, False, (0.9, 1.1))
        spacing = geometry.mm(math.sqrt(_mean_cover(kinds) / greenery.ORCHARD_COVER))
        cover = greenery.ORCHARD_COVER
        found.append(_Stand("orchard", on, kinds, cover, spacing, "trees", rows=True))
    return found


def _wanted(ground: _Ground, stand: _Stand) -> int:
    """About how many plants the stand is."""
    if stand.rows:
        area = ground.area_m2(stand.on)
        return 0 if area < _LEAST_M2 else round(area / stand.spacing_m**2)
    density, allowed = _density(ground, stand.on, stand.kinds, stand.cover, stand.spacing_m)
    return round(density * allowed)


def _shares(wanted: Sequence[int], room: int) -> list[int | None]:
    """A limit for each of several plantings, in proportion, when all do not fit in ``room``."""
    total = sum(wanted)
    if total <= room:
        return [None] * len(wanted)
    return [max(room, 0) * n // total for n in wanted]


class _Woods(NamedTuple):
    """Who the plants of woods and orchards stand in."""

    areas: list[tuple[Source, list[tuple[Any, list[Any]]]]]

    @classmethod
    def of(cls, features: Features) -> "_Woods":
        found = []
        for area in features.areas:
            if area.value in _WOODED:
                rings = [
                    (
                        geometry.clean_ring(p.outer),
                        [geometry.clean_ring(h) for h in p.holes],
                    )
                    for p in area.polygons
                ]
                found.append((area.source, [r for r in rings if len(r[0]) >= 3]))
        return cls(found)

    def source(self, at: Point) -> Source | None:
        for source, rings in self.areas:
            for outer, holes in rings:
                if geometry.inside(at, outer) and not any(
                    len(h) >= 3 and geometry.inside(at, h) for h in holes
                ):
                    return source
        return None


def _plant_stands(
    ground: _Ground,
    stands: Sequence[_Stand],
    models: _Models,
    seed: int,
    taken: Taken,
    room: int,
    woods: _Woods,
) -> list[_Invented]:
    """The plants of ``stands``, each an object, at most ``room`` of them: thinned evenly where
    all do not fit."""
    wanted = [_wanted(ground, s) for s in stands]
    found: list[_Invented] = []
    for stand, limit in zip(stands, _shares(wanted, room), strict=True):
        plants, _ = _dot(
            ground, stand.name, stand.on, stand.kinds, stand.cover, stand.spacing_m, seed,
            models, taken, rows=stand.rows, limit=limit,
        )  # fmt: skip
        found += [
            (name, entry, woods.source((entry["transform"]["translation_m"][0],
                                        entry["transform"]["translation_m"][1])),
             {stand.assumed, "species", "size", "position"})
            for name, entry, _, _ in plants
        ]  # fmt: skip
    return found


def _strew_stands(
    out: Planted, ground: _Ground, stands: Sequence[_Stand], models: _Models, seed: int
) -> None:
    """Woods and orchards as scatter entries: many copies, but slow to place among many
    layers."""
    for stand in stands:
        if stand.rows:
            _strew_rows(out, ground, stand, models, seed)
        else:
            _strew(out, stand.name, ground, stand.on, stand.kinds, stand.cover, stand.spacing_m,
                   seed, models, stand.assumed)  # fmt: skip


def _strew_rows(out: Planted, ground: _Ground, stand: _Stand, models: _Models, seed: int) -> None:
    if not _wanted(ground, stand):
        return
    spacing = stand.spacing_m
    out.scatter[stand.name] = {
        "choices": [_choice(k, models) for k in stand.kinds],
        "region": ground.region(stand.on),
        "layout": {"type": "rows", "spacing_along_m": spacing, "spacing_between_m": spacing},
        "scale": [0.9, 1.1],
        "seed": _seed(seed, stand.name),
        "on": stand.on,
    }
    out.copies[stand.name] = _wanted(ground, stand)
    out.assumed[stand.name] = {stand.assumed, "species", "size", "position"}


_GARDEN_TREE_SCALE = (0.7, 1.1)


def _garden_kinds(models: _Models) -> list[_Kind]:
    return _trees(models, False, _GARDEN_TREE_SCALE, 1.0) + _shrubs(models, (0.7, 1.2), 2.0)


def _gardens(
    ground: _Ground,
    plan: greenery.Plan,
    models: _Models,
    seed: int,
    taken: Taken,
    room: int,
    radii: dict[str, float],
) -> tuple[list[_Invented], int]:
    """Shrubs and small trees in mapped gardens and in the gardens of each zone, to the cover
    still lacking there; at most ``room`` of them, thinned evenly. Returns them and about how
    many did not fit."""
    kinds = _garden_kinds(models)
    wants: list[tuple[str, list[str], float]] = []
    mapped = ground.layers("leisure_garden")
    if mapped:
        wants.append(("garden_plant_mapped", mapped, 0.25))  # some of it under shrubs
    for kind in plan.lawn:
        on = ground.layers(f"garden_ground_{kind}")
        allowed = ground.area_m2(on)
        lacking = plan.missing_m2(kind)
        cover = 0.0
        if allowed and lacking:
            # over lawn a crown adds less than over paving
            cover = min(lacking / (allowed * (1 - plan.lawn[kind] * 0.9)), 0.6)
        wants.append((f"garden_plant_{kind}", on, cover))
    wanted = []
    for _, on, cover in wants:
        density, allowed = _density(ground, on, kinds, cover, 1.5)
        wanted.append(round(density * allowed))
    found: list[_Invented] = []
    for (name, on, cover), limit in zip(wants, _shares(wanted, room), strict=True):
        plants, _ = _dot(
            ground, name, on, kinds, cover, 1.5, seed, models, taken, limit=limit, radii=radii
        )
        found += plants
    return found, max(sum(wanted) - max(room, 0), 0)


_STREETS = frozenset(
    ["residential", "living_street", "tertiary", "secondary", "primary", "unclassified",
     "pedestrian"]
)  # fmt: skip
_STREET_SHARE = 0.5
"""Of the cover a zone lacks, what rows along its streets may make (chosen)."""
_KERB_TO_TRUNK_M = 0.7
_FROM_DOOR_M = 3.0
_STREET_SCALE = (1.0, 1.4)
_NOT_BUILDINGS = frozenset(["road", "path", "pavement", "water", "aisle", "hedge", "car"])


def _streets(features: Features) -> list[Road]:
    return [
        r
        for r in features.roads
        if r.value.removesuffix("_link") in _STREETS
        and not (r.source.bridge or r.source.tunnel or r.source.underground)
    ]


def _sides(road: Road, offset_m: float) -> Iterator[tuple[int, list[Point]]]:
    line = [(float(x), float(y)) for x, y in geometry.clean_line(road.line)]
    if len(line) < 2:
        return
    for side in (-1, 1):
        yield side, [(x, y) for x, y in geometry.offset_line(line, side * offset_m)]


def _street_trees(
    features: Features,
    plan: greenery.Plan,
    options: BuilderOptions,
    rect_m: Rectangle,
    seed: int,
    taken: Taken,
    models: _Models,
    doors: Sequence[Point],
    radii: dict[str, float],
) -> list[tuple[str, dict[str, Any], Source | None, set[str]]]:
    """Rows of trees beside streets, where verge or pavement leaves room, added row by row in a
    seeded order until each zone has its share."""
    keep_out = [
        [geometry.clean_ring(p.outer) for p in area.polygons]
        for area in features.areas
        if area.category in ("parking", "paved")
        or area.value in ("pitch", "playground", "track", "swimming_pool")
    ]
    closed = [ring for rings in keep_out for ring in rings if len(ring) >= 3]
    mapped = [t.position for t in features.trees]
    mapped += [at for row in features.tree_rows for at, _ in _along(row.line, ROW_SPACING_M)]
    crown = math.sqrt(_mean_cover(_trees(models, False, _STREET_SCALE)) / math.pi)
    clearance = max(2.0, crown)

    near_door = _Near(doors, _FROM_DOOR_M)
    near_mapped = _Near(mapped, ROW_SPACING_M)

    def free(at: Point) -> bool:
        return (
            _within(at, rect_m)
            and taken.clear(at, _TRUNK_M, _ON_PAVEMENTS)
            and taken.drawn.clear(at, clearance, _NOT_BUILDINGS)
            and not near_door.any(at)
            and not near_mapped.any(at)
            and not any(geometry.inside(at, ring) for ring in closed)
        )

    rows: list[tuple[float, Road, int, list[Point], np.random.Generator]] = []
    for road in _streets(features):
        width = road_width(road, options)[0]
        for side, line in _sides(road, width / 2 + _KERB_TO_TRUNK_M):
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, 11, element_key_number(road.source), side + 1])
            )
            rows.append((float(rng.random()), road, side, line, rng))
    rows.sort(key=lambda r: (r[0], r[1].source.id, r[2]))
    goal = {k: _STREET_SHARE * plan.missing_m2(k) for k in plan.lawn}
    gained = dict.fromkeys(goal, 0.0)
    found: list[tuple[str, dict[str, Any], Source | None, set[str]]] = []
    for _, road, side, line, rng in rows:
        if all(gained[k] >= goal[k] for k in goal):
            break
        spacing = float(rng.uniform(9.0, 13.0))
        number = 0
        for at, _ in _along(line, spacing):
            zone = plan.raster.code_of(plan.zone, at)
            kind = greenery.ZONE_KINDS[zone - 1] if zone else ""
            if kind not in goal or gained[kind] >= goal[kind] or not free(at):
                continue
            scale = float(rng.uniform(*_STREET_SCALE))
            entry, assumed = models.tree(at, rng, False, None, None)
            if entry["geometry"]["type"] == "mesh":
                entry["transform"]["scale"] = [round(scale, 3)] * 3
                asset_cover = _mean_cover(_trees(models, False, (scale, scale + 1e-3)))
            else:
                asset_cover = math.pi * crown**2
            taken.stem(at, _TRUNK_M)
            for name, area in plan.paint_disc(*at, math.sqrt(asset_cover / math.pi)).items():
                if name in gained:
                    gained[name] += area
            name = f"street_tree_{element_key(road.source)}_{side + 1}_{number}"
            name = name.replace("-", "m")
            radii[name] = math.sqrt(asset_cover / math.pi)
            found.append((name, entry, road.source, assumed | {"planting", "position"}))
            number += 1
    return found


def element_key_number(source: Source) -> int:
    return 2 * (source.id % 2**62) + (source.kind == "relation")


_HEDGED = 0.35
"""The share of the sides of residential streets with a front hedge (chosen)."""
_FRONT_HEDGE_M = (0.6, 1.0)
"""Width and height of a front hedge (chosen)."""


def _front_hedges(
    features: Features,
    plan: greenery.Plan,
    options: BuilderOptions,
    rect_m: Rectangle,
    seed: int,
    taken: Taken,
    doors: Sequence[Point],
    use: Materials,
) -> list[tuple[str, dict[str, Any], Source | None, set[str]]]:
    """Low hedges where front gardens meet the street, with gaps at the doors."""
    width, height = _FRONT_HEDGE_M
    own = frozenset(["hedge", "car", "pavement"])
    found: list[tuple[str, dict[str, Any], Source | None, set[str]]] = []

    near_door = _Near(doors, _FROM_DOOR_M / 2)

    def free(at: Point) -> bool:
        i = math.floor((at[1] - plan.raster.y0) / plan.raster.cell_m)
        j = math.floor((at[0] - plan.raster.x0) / plan.raster.cell_m)
        return (
            _within(at, rect_m)
            and 0 <= i < plan.raster.rows
            and 0 <= j < plan.raster.columns
            and bool(plan.garden[i, j])
            and taken.clear(at, width / 2 + HEDGE_RAGGED_M, own)
            and not near_door.any(at)
        )

    for road in _streets(features):
        drawn = road_width(road, options)[0]
        offset = drawn / 2 + options.pavement_width_m + 0.3
        for side, line in _sides(road, offset):
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, 13, element_key_number(road.source), side + 1])
            )
            if rng.random() >= _HEDGED:
                continue
            group = ""
            pieces = (
                v
                for run in hedges.runs(line, free)
                for v in hedges.volumes(run, width, height, rng)
            )
            for k, (ring, top) in enumerate(pieces):
                name = f"front_hedge_{element_key(road.source)}_{side + 1}_{k}".replace("-", "m")
                group = group or name
                entry = _hedge(ring, [], top, use, group)
                assumed = {"planting", "hedge", "species", "height"}
                found.append((name, entry, road.source, assumed))
                taken.drawn.area("hedge", ring)
                x = sum(p[0] for p in ring) / len(ring)
                y = sum(p[1] for p in ring) / len(ring)
                plan.paint_disc(x, y, 0.6)
    return found


def _strips_between_rows(parks: Sequence[CarPark]) -> list[tuple[Point, float, float]]:
    """``(middle, heading, length)`` of the far end of each bay that a bay of another row
    touches back to back; once for each pair of rows."""
    out = []
    for park in parks:
        ends = [(b.polygon[2], b.polygon[3], b.run) for b in park.bays if b.kind != "parallel"]
        grid = geometry.Grid()
        for n, (a, b, _) in enumerate(ends):
            box = geometry.bounds((a, b))
            grid.add(n, (box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1))
        for a, b, run in ends:
            middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if any(
                ends[m][2] > run
                and geometry.distance_to_segment(middle, ends[m][0], ends[m][1]) < 0.6
                for m in grid.at(middle)
            ):
                heading = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                out.append((middle, heading, math.dist(a, b)))
    return out


def plant(
    features: Features,
    rect_m: Rectangle,
    seed: int,
    library: AssetLibrary | None,
    pixel_m: float,
    recipe: RecipeMaterials,
    parks: Sequence[CarPark],
    plan: greenery.Plan | None,
    layers: Sequence[Mapping[str, Any]],
    objects: Mapping[str, Mapping[str, Any]],
    options: BuilderOptions,
    cars: Mapping[str, Mapping[str, Any]],
    built: int,
    scatter: bool,
    understorey: bool,
    assumed_share: float,
    scattered_woods: bool,
    assume_planting: bool,
    report: BuildReport,
    drawn: Footprints,
    use: Materials,
) -> tuple[Planted, list[str]]:
    """What grows and stands in the scene, and the cars that had to go for it.

    ``plan`` is of the greenery to invent in built-up ground, ``layers`` those of the ground and
    ``objects`` the buildings.

    ``built`` is how many objects the scene has without this and the cars; ``scatter`` false
    leaves the assumed trees out, and ``assumed_share`` below 1 places that part of them.
    Woods too many for objects are strewn by scatter entries if ``scattered_woods``, else
    thinned."""
    bare = greenery.leaf_off(options.month, features.origin_latitude_deg)
    models = _Models(library, pixel_m, recipe, bare)
    assets = meshes(library)
    taken = Taken(drawn)

    # a car that would stand on anything drawn is left out: its bay reaches no such thing, but
    # the car may stick out of its bay
    footprints = {name: footprint(entry, assets) for name, entry in cars.items()}
    dropped = [name for name, shape in footprints.items() if not drawn.free(shape, _AISLE)]
    for name, shape in footprints.items():
        if name not in dropped:
            taken.drawn.area("car", shape)

    out = Planted()
    missed: dict[str, int] = {}

    def refuse(what: str) -> None:
        missed[what] = missed.get(what, 0) + 1
        report.lost("trees" if "tree" in what else "street lamps")

    for tree in features.trees:
        source = tree.source
        if not _within(tree.position, rect_m):
            continue
        if not taken.clear(tree.position, _TRUNK_M, _ON_PAVEMENTS):
            refuse("mapped tree(s)")
            continue
        rng = element_rng(seed, source, "tree")
        needles = source.tags.get("leaf_type") == "needleleaved"
        entry, assumed = models.tree(
            tree.position, rng, needles, tree.height_m, tree.crown_diameter_m
        )
        taken.stem(tree.position, _TRUNK_M)
        out.add(f"tree_{element_key(source)}", entry, source, assumed)
    for row in features.tree_rows:
        rng = element_rng(seed, row.source, "row")
        for k, (at, _) in enumerate(_along(row.line, ROW_SPACING_M)):
            if _within(at, rect_m) and taken.clear(at, _TRUNK_M, _ON_PAVEMENTS):
                needles = row.source.tags.get("leaf_type") == "needleleaved"
                entry, assumed = models.tree(at, rng, needles, None, None)
                taken.stem(at, _TRUNK_M)
                name = f"tree_row_{element_key(row.source)}_{k}"
                out.add(name, entry, row.source, assumed | {"spacing"})
    for thing in features.standing:
        if thing.value != "street_lamp" or not _within(thing.position, rect_m):
            continue
        if thing.on_road:
            refuse("street lamp(s) mapped on the road itself")
        elif not taken.clear(thing.position, 0.15, _ON_PAVEMENTS):
            refuse("street lamp(s)")
        else:
            rng = element_rng(seed, thing.source, "lamp")
            assumed = {"model"} | (set() if thing.height_m else {"height"})
            taken.stem(thing.position, 0.15)
            out.add(
                f"lamp_{element_key(thing.source)}",
                models.lamp_post(thing.position, rng, thing.height_m),
                thing.source,
                assumed,
            )
    _hedges(features, rect_m, seed, taken, out, use, report)
    if assume_planting:
        strips = [s for s in _strips_between_rows(parks) if _within(s[0], rect_m)]
        _planters(strips, taken, models, out)

    if missed:
        listed = ", ".join(f"{n} {what}" for what, n in missed.items())
        report.note(f"not built, as they would stand on something else: {listed}")
    if not scatter:
        _note_assumed(out, report)
        return out, dropped
    walls = [
        [(float(x), float(y)) for x, y in ring]
        for ring in (o["geometry"].get("outer_m") for o in objects.values() if "geometry" in o)
        if ring
    ]
    doors = [d for d, _ in door_points(objects)]
    radii: dict[str, float] = {}
    before = None if plan is None else plan.green.copy()
    if plan is not None:  # the paths from the doors are painted: nothing is planted on them
        for (x, y), (u, v) in door_points(objects):
            end = (x + 4.0 * u, y + 4.0 * v)
            corners = [
                (x - 0.6 * v, y + 0.6 * u),
                (end[0] - 0.6 * v, end[1] + 0.6 * u),
                (end[0] + 0.6 * v, end[1] - 0.6 * u),
                (x + 0.6 * v, y - 0.6 * u),
            ]
            taken.drawn.area("path", corners)
    ground = _Ground(layers, rect_m, walls)
    room = _Room(
        MAX_OBJECTS - built - len(cars) - len(out.objects),
        serialization.MAX_NODES
        - min(_SPARE_VALUES, serialization.MAX_NODES // 20)
        - sum(map(_values, (layers, objects, cars, out.objects, use.table, recipe.table)))
        - _values(recipe.details)
        - 10 * (len(objects) + len(cars) + len(out.objects) + len(layers)),
    )
    stands = _wood_stands(ground, models, understorey)
    under = [s for s in stands if s.name.startswith("understorey")]
    canopy = [s for s in stands if s not in under]
    woods = _Woods.of(features)
    wanted_wood = sum(_wanted(ground, s) for s in canopy)
    streets: list[_Invented] = []
    hedged: list[_Invented] = []
    crowded = False  # no room for hedges, which come after all the rest
    if plan is not None:
        streets = _street_trees(features, plan, options, rect_m, seed, taken, models, doors, radii)
        crowded = wanted_wood + len(streets) >= room.plants()
        if options.greenery != 0 and not crowded:
            hedged = _front_hedges(features, plan, options, rect_m, seed, taken, doors, use)
    # in this order: woods, street trees, gardens, whole hedges, then what grows under woods
    strewn = scattered_woods and wanted_wood > room.plants()
    # whether any of the woods, rows and hedges did not fit
    short = assumed_share < 1.0 or wanted_wood > room.plants()
    found: list[_Invented] = []
    wanted = wanted_wood + len(streets) + len(hedged)
    if strewn:
        _strew_stands(out, ground, stands, models, seed)
    else:
        found += room.take(
            _plant_stands(ground, canopy, models, seed, taken, room.plants(), woods),
            assumed_share,
        )
    found += (kept := room.take(streets, assumed_share))
    short |= len(kept) < len(streets)
    gardens: list[_Invented] = []
    crowded_out = 0
    if plan is not None:
        limit = int(room.plants() * assumed_share)
        gardens, crowded_out = _gardens(ground, plan, models, seed, taken, limit, radii)
    found += room.take(gardens)
    found += (kept := room.take(hedged, assumed_share))
    short |= len(kept) < len(hedged)
    if not strewn:
        found += room.take(
            _plant_stands(ground, under, models, seed, taken, room.plants(), woods),
            assumed_share,
        )
    for name, entry, source_, assumed in found:
        out.add(name, entry, source_, assumed)
    _note_left_out(out, report, wanted, found, short, assumed_share, crowded, crowded_out)
    said: list[str] = []
    if plan is not None and before is not None:
        said = _built_shares(plan, before, found, radii)
    if said:
        report.note(f"vegetation seen from above, mapped and invented: {'; '.join(said)}")
    _note_assumed(out, report)
    return out, dropped


_PLANT_VALUES = 36
"""About the values of one planted object and its provenance in a document."""
_SPARE_VALUES = 10_000
"""Kept back for what is added after the planting."""


def _values(value: object) -> int:
    """The values of a document as its limit counts them: scalars, lists and mappings."""
    if isinstance(value, Mapping):
        return 1 + sum(_values(v) for v in value.values())
    if isinstance(value, list | tuple):
        return 1 + sum(_values(v) for v in value)
    return 1


class _Room:
    """What a scene still has room for, in objects and in the values of its document."""

    def __init__(self, objects: int, values: int) -> None:
        self.objects, self.values = max(objects, 0), max(values, 0)

    def plants(self) -> int:
        return min(self.objects, self.values // _PLANT_VALUES)

    def take(self, plants: list[_Invented], share: float = 1.0) -> list[_Invented]:
        """All of ``plants`` that fit, else an even choice of them. Pieces of one hedge stay
        or go together."""
        units: dict[str, list[_Invented]] = {}
        for plant_ in plants:
            units.setdefault(plant_[1].get("group", plant_[0]), []).append(plant_)
        listed = list(units.values())
        costs = [sum(_values(p[1]) + 10 for p in unit) for unit in listed]
        number = sum(map(len, listed))
        fit = min(
            1.0,
            self.objects / max(number, 1),
            self.values / max(sum(costs), 1),
        )
        keep = int(len(listed) * min(fit, share))
        chosen = [i * len(listed) // keep for i in range(keep)]
        found = []
        for i in chosen:
            if len(listed[i]) <= self.objects and costs[i] <= self.values:
                found += listed[i]
                self.objects -= len(listed[i])
                self.values -= costs[i]
        return found


def door_points(objects: Mapping[str, Mapping[str, Any]]) -> list[tuple[Point, Point]]:
    """``(middle of the door, unit vector out of the wall)`` of every door."""
    found = []
    for entry in objects.values():
        shape = entry.get("geometry", {})
        ring = shape.get("outer_m")
        if not ring:
            continue
        for edge, at in shape.get("facade", {}).get("doors", []):
            a, b = ring[edge], ring[(edge + 1) % len(ring)]
            length = math.dist(a, b)
            if not length:
                continue
            ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
            middle = (a[0] + ux * at, a[1] + uy * at)
            # out of the outline: the side a point just off the wall is not inside it
            out = (uy, -ux)
            if geometry.inside((middle[0] + out[0] * 0.05, middle[1] + out[1] * 0.05), ring):
                out = (-uy, ux)
            found.append((middle, out))
    return found


def _note_left_out(
    out: Planted,
    report: BuildReport,
    wanted: int,
    found: Sequence[_Invented],
    short: bool,
    assumed_share: float,
    hedges_dropped: bool,
    gardens: int,
) -> None:
    """Say how much of the woods, rows and hedges did not fit."""
    kept = sum(not name.startswith(("garden_plant", "understorey")) for name, *_ in found)
    # wood estimates are about: fewer than estimated is a thinning only where room ran out
    thinned = (
        short and not out.scatter and wanted > 0 and (assumed_share < 1.0 or kept <= 0.9 * wanted)
    )
    if not (thinned or hedges_dropped or gardens):
        return
    lost = max(wanted - kept, 0) if short else 0
    line = (
        f"about {lost} of {wanted} assumed tree(s) and shrub(s) left out of woods, "
        "rows and hedges, evenly: a scene holds only so many objects and values"
    )
    if hedges_dropped:
        line += "; no front hedges are planted"
    if gardens:
        line += f"; about {gardens} garden plant(s) are left out too"
    report.note(line)
    out.given_up = (line,)


def _built_shares(
    plan: greenery.Plan,
    before: npt.NDArray[np.float64],
    found: Sequence[_Invented],
    radii: Mapping[str, float],
) -> list[str]:
    """The share of vegetation of each zone with what really stands in it."""
    plan.green[:] = before
    for name, entry, _, _ in found:
        if ring := entry["geometry"].get("outer_m"):
            x = sum(p[0] for p in ring) / len(ring)
            y = sum(p[1] for p in ring) / len(ring)
            plan.paint_disc(x, y, 0.6)
        elif name in radii:
            x, y = entry["transform"]["translation_m"][:2]
            plan.paint_disc(x, y, radii[name])
    return [
        f"{kind} ground ({greenery.ZONES[plan.kinds[kind]].label}) aimed at "
        f"{plan.target[kind]:.0%}, about {plan.share(kind):.0%} built"
        for kind in plan.lawn
    ]


def _note_assumed(out: Planted, report: BuildReport) -> None:
    """Say what of the trees and posts is not from the map."""
    if out.copies:
        report.note(
            f"about {sum(out.copies.values())} more tree(s) and shrub(s) strewn in woods "
            "and orchards: their number, places, species and sizes are assumed"
        )
    kinds = [e["semantic_class"] for e in out.objects.values()]
    if trees := kinds.count("tree"):
        report.note(
            f"{trees} tree(s): species and size assumed (a mapped height or crown is used), and "
            "for those not mapped one by one, their number and places"
        )
    if shrubs := sum(
        name.startswith("garden_plant") and entry["semantic_class"] == "shrub"
        for name, entry in out.objects.items()
    ):
        report.note(f"{shrubs} garden shrub(s): planting, species, size and place assumed")
    if poles := kinds.count("pole"):
        report.note(f"{poles} lamp post(s): model assumed, and height where not mapped")


def _hedge_material(use: Materials) -> str:
    """Leaves with dry twigs showing, in light and shadow at the scale of twigs and clumps."""
    even = {"cv": 0.25, "scales_m": [0.35, 0.1]}
    use.table.setdefault(
        "hedge_surface",
        {
            "type": "layered",
            "base": {
                "scales_m": [1.2, 0.4, 0.12],
                "sharpness": 0.2,
                "blend": [
                    {"material": use("leaves"), "share": 0.6, "brightness": even},
                    {"material": use("dry_grass"), "share": 0.4, "brightness": even},
                ],
            },
            "layers": [],
        },
    )
    return "hedge_surface"


def _hedge(
    ring: Sequence[geometry.Point],
    holes: Sequence[Sequence[geometry.Point]],
    height_m: float,
    use: Materials,
    group: str,
) -> dict[str, Any]:
    return {
        "geometry": {
            "type": "extruded_polygon",
            "outer_m": [[geometry.mm(x), geometry.mm(y)] for x, y in ring],
            "holes_m": [[[geometry.mm(x), geometry.mm(y)] for x, y in h] for h in holes],
            "top_m": geometry.mm(height_m),
        },
        # walls cannot be layered yet; the clipped top can
        "slots": {"walls": use("leaves"), "roof": _hedge_material(use)},
        "semantic_class": "shrub",
        "group": group,
    }


def _hedges(
    features: Features,
    rect_m: Rectangle,
    seed: int,
    taken: Taken,
    out: Planted,
    use: Materials,
    report: BuildReport,
) -> None:
    """Mapped hedges, before the invented things: cars make way for them, and they for
    buildings, water and ways. Pavements, mostly assumed, are painted under them."""
    own = frozenset(["hedge", "car", "pavement"])
    built, narrow, low = 0, 0, 0
    lost: list[tuple[float, str]] = []
    for barrier in features.barriers:
        if barrier.kind != "hedge":
            continue
        source = barrier.source
        rng = element_rng(seed, source, "hedge")
        width, width_assumed = hedges.width_of(barrier)
        height, height_assumed = hedges.height_of(barrier)
        assumed = {"species"} | ({"width"} if width_assumed else set())
        assumed |= {"height"} if height_assumed else set()

        def inside(at: Point) -> bool:
            return _within(at, rect_m)

        def free(at: Point, reach: float = width / 2 + HEDGE_RAGGED_M) -> bool:
            return _within(at, rect_m) and taken.drawn.clear(at, reach, own)

        runs = hedges.runs(barrier.line, free)
        mapped = sum(map(hedges.length, hedges.runs(barrier.line, inside)))
        missing = mapped - sum(map(hedges.length, runs))
        if missing > 1.0:
            lost.append((missing, f"{source.kind} {source.id}"))
        group = ""
        pieces = (v for run in runs for v in hedges.volumes(run, width, height, rng))
        for k, (ring, top) in enumerate(pieces):
            name = f"hedge_{element_key(source)}_{k}"
            group = group or name
            out.add(name, _hedge(ring, [], top, use, group), source, assumed)
        if group:
            built += 1
            narrow += width_assumed
            low += height_assumed
    for area in features.areas:
        if area.category != "hedge" or area.source.underground:
            continue
        for k, polygon in enumerate(area.polygons):
            corners = [(x, y) for x, y in geometry.clean_ring(polygon.outer)]
            holes = [[(x, y) for x, y in geometry.clean_ring(h)] for h in polygon.holes]
            try:
                make_polygon(corners, holes)
            except PolygonError:
                continue
            if not _within(geometry.interior_point(corners), rect_m):
                continue
            if not taken.drawn.free(corners, own):
                report.group(
                    "hedge area(s) left out: they reach into a building, water or a way",
                    f"{area.source.kind} {area.source.id}",
                )
                continue
            name = f"hedge_area_{element_key(area.source)}_{k}"
            entry = _hedge(corners, holes, hedges.HEIGHT_M, use, name)
            out.add(name, entry, area.source, {"species", "width", "height"})
            built += 1
            low += 1
    if built:
        report.note(
            f"{built} hedge(s): species assumed; width assumed for {narrow}, height for {low}"
        )
    if lost:
        total = sum(n for n, _ in lost)
        listed = ", ".join(f"{who} {n:.0f} m" for n, who in sorted(lost, reverse=True)[:3])
        report.note(
            f"{total:.0f} m of mapped hedge left out, where a building, water or a way is "
            f"drawn ({listed})"
        )


def _planters(
    strips: Sequence[tuple[Point, float, float]], taken: Taken, models: _Models, out: Planted
) -> None:
    for k, (at, heading, length) in enumerate(strips):
        turn = math.radians(heading)
        half = length / 2 - 0.05
        along = (math.cos(turn) * half, math.sin(turn) * half)
        across = (-math.sin(turn) * 0.15, math.cos(turn) * 0.15)
        shape = [
            (at[0] + i * along[0] + j * across[0], at[1] + i * along[1] + j * across[1])
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        if not taken.drawn.free(shape):
            continue
        entry = {
            "geometry": {"type": "box", "size_m": [geometry.mm(length), 0.3, 0.5]},
            "transform": {
                "translation_m": [geometry.mm(at[0]), geometry.mm(at[1]), 0.25],
                "rotation_deg": [0.0, 0.0, round(heading % 360.0, 2)],
            },
            "material": models.recipe("leaves"),
            "semantic_class": "shrub",
        }
        out.add(f"planter_{k}", entry, None, {"planting"})
