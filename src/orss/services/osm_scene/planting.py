"""Trees, hedges and lamp posts: mapped ones at their places, and assumed planting.

Mapped: ``natural=tree``, ``tree_row``, ``barrier=hedge`` and ``highway=street_lamp``. Assumed:
trees in wooded areas and gardens and, when asked for, a strip between two rows of bays that
touch back to back. Nothing stands on a car, in water, in a building or on another stem.
"""

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import yaml

from orss.osm.features import Features, Source
from orss.scene.polygon import PolygonError, make_polygon
from orss.scene.recipes._common import Materials as RecipeMaterials
from orss.scene.recipes._place import matching, mesh_object
from orss.scene.recipes.assets import Asset, AssetLibrary
from orss.scene.spec.models import MAX_OBJECTS
from orss.services.osm_scene import geometry, hedges
from orss.services.osm_scene.buildings import element_key, element_rng
from orss.services.osm_scene.parking import CarPark
from orss.services.osm_scene.report import BuildReport
from orss.services.osm_scene.unmapped import Shape

Point = tuple[float, float]
Rectangle = tuple[float, float, float, float]
WOOD_SPACING_M = 6.0
GARDEN_SPACING_M = 14.0
ROW_SPACING_M = 7.0
_MOST_PLACES = 20_000
MOST_TRIANGLES = 18_000_000
"""Of the plants, lamps and cars together: the renderer holds 20 million triangles.

Once shared meshes (WP-1.18) lift that limit, this budget can go up, and the heavier tree
level (see ``_Models``) can be used again."""
_LIGHT_PIXEL_M = 0.1
_TRUNK_M = 0.35
_CELL_M = 10.0
_REACH_M = 8.0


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


def triangles(library: AssetLibrary | None) -> dict[str, int]:
    """The triangles of each mesh path, as the manifests give them."""
    out: dict[str, int] = {}
    if library is not None:
        for asset in library.assets.values():
            levels = yaml.safe_load(asset.manifest)["levels"]
            for level in asset.levels:
                out[asset.mesh_path(level)] = int(levels[level].get("triangle_count", 0))
    return out


def meshes(library: AssetLibrary | None) -> dict[str, Asset]:
    """The library's assets by the mesh paths a document names them by."""
    if library is None:
        return {}
    return {a.mesh_path(level): a for a in library.assets.values() for level in a.levels}


class Taken:
    """What already stands: areas nothing may be in, and stems."""

    def __init__(self) -> None:
        self._grid = geometry.Grid(_CELL_M)
        self._areas: list[Sequence[Sequence[float]]] = []
        self._stems: dict[tuple[int, int], list[tuple[float, float, float]]] = {}

    def area(self, ring: Sequence[Sequence[float]]) -> None:
        x0, y0, x1, y1 = geometry.bounds(ring)
        box = (x0 - _REACH_M, y0 - _REACH_M, x1 + _REACH_M, y1 + _REACH_M)
        self._grid.add(len(self._areas), box)
        self._areas.append(ring)

    def stem(self, at: Point, radius: float) -> None:
        key = (math.floor(at[0] / _CELL_M), math.floor(at[1] / _CELL_M))
        self._stems.setdefault(key, []).append((at[0], at[1], radius))

    def clear(self, at: Point, radius: float, stems: bool = True) -> bool:
        """Whether a disc of ``radius`` (at most 8 m) at ``at`` is free."""
        for n in self._grid.at(at):
            ring = self._areas[n]
            if geometry.inside(at, ring) or any(
                geometry.distance_to_segment(at, a, b) < radius for a, b in geometry.edges(ring)
            ):
                return False
        if stems:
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

    def add(
        self, name: str, entry: dict[str, Any], source: Source | None, assumed: set[str]
    ) -> None:
        self.objects[name] = entry
        if source is not None:
            self.sources[name] = source
        self.assumed[name] = assumed


class _Models:
    def __init__(
        self, library: AssetLibrary | None, pixel_m: float, recipe: RecipeMaterials
    ) -> None:
        self.pixel_m, self.recipe = pixel_m, recipe
        self.counts = triangles(library)
        self.broadleaf = matching(library, pixel_m, "vegetation", "tree")
        self.conifer = matching(library, pixel_m, "vegetation", "conifer")
        shrubs = matching(library, pixel_m, "vegetation", "shrub")
        self.shrub = min(
            shrubs,
            key=lambda a: (a.levels[a.level_for(pixel_m)].path.stat().st_size, a.id),
            default=None,
        )
        lamps = matching(library, pixel_m, "infrastructure", "street_lamp")
        self.lamp = lamps[0] if lamps else None

    def weight(self, asset: Asset) -> int:
        light = self.pixel_m >= _LIGHT_PIXEL_M and "L0" in asset.levels
        level = "L0" if light else asset.level_for(self.pixel_m)
        return self.counts.get(asset.mesh_path(level), 0)

    def mesh(
        self, asset: Asset, at: Point, turn_deg: float, label: str, scale: float
    ) -> dict[str, Any]:
        entry = mesh_object(
            asset, self.pixel_m, self.recipe, (at[0], at[1], 0.0), turn_deg, label, scale=scale
        )
        if self.pixel_m >= _LIGHT_PIXEL_M and "L0" in asset.levels:  # the lighter level
            entry["geometry"]["path"] = asset.mesh_path("L0")
        return entry

    def tree(
        self,
        at: Point,
        rng: np.random.Generator,
        needles: bool,
        height_m: float | None,
        crown_m: float | None,
        small: bool = False,
        light: bool = False,
    ) -> tuple[dict[str, Any], set[str]]:
        drawn, turn = float(rng.uniform(0.75, 1.15)), float(rng.uniform(0, 360))
        found = (self.conifer if needles else self.broadleaf) or self.broadleaf
        if light and found:  # there are many of these: the model with the fewest triangles
            found = [min(found, key=self.weight)]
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
        top = height_m or radius * 2 + 1.5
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
        height = height_m or 6.0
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


def _lattice(box: Rectangle, spacing_m: float) -> Iterator[tuple[int, int]]:
    """Cells of a lattice fixed to the ground that cover ``box``, coarser if there are many."""
    cells = (box[2] - box[0]) * (box[3] - box[1]) / spacing_m**2
    step = max(1, math.ceil(math.sqrt(cells / _MOST_PLACES)))
    return itertools.product(
        range(math.floor(box[0] / spacing_m), math.ceil(box[2] / spacing_m), step),
        range(math.floor(box[1] / spacing_m), math.ceil(box[3] / spacing_m), step),
    )


def _scatter_rng(seed: int, what: int, i: int, j: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, what, i % 2**32, j % 2**32]))


def _overlap(a: Rectangle, b: Rectangle) -> Rectangle | None:
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return box if box[0] < box[2] and box[1] < box[3] else None


def _wood_trees(
    features: Features, rect_m: Rectangle, seed: int, taken: Taken, models: _Models
) -> list[tuple[str, dict[str, Any], Source, set[str]]]:
    found = []
    for area in features.areas:
        source = area.source
        if area.category != "wood" or source.underground or source.tunnel:
            continue
        leaf = source.tags.get("leaf_type", "")
        for number, polygon in enumerate(area.polygons):
            box = _overlap(geometry.bounds(polygon.outer), rect_m)
            if box is None:
                continue
            what = 2 * (source.id % 2**62) + (source.kind == "relation")
            for i, j in _lattice(box, WOOD_SPACING_M):
                rng = _scatter_rng(seed, what, i, j)
                at = (
                    (i + float(rng.uniform(0.15, 0.85))) * WOOD_SPACING_M,
                    (j + float(rng.uniform(0.15, 0.85))) * WOOD_SPACING_M,
                )
                if not (
                    _within(at, rect_m)
                    and geometry.inside(at, polygon.outer)
                    and not any(geometry.inside(at, hole) for hole in polygon.holes)
                    and taken.clear(at, 1.5)
                ):
                    continue
                needles = leaf == "needleleaved" or (leaf == "mixed" and rng.random() < 0.5)
                entry, assumed = models.tree(at, rng, needles, None, None, light=True)
                taken.stem(at, _TRUNK_M)
                name = f"wood_{element_key(source)}_{number}_{i}_{j}".replace("-", "m")
                found.append((name, entry, source, assumed | {"position"}))
    return found


def _garden_trees(
    gardens: Sequence[Shape],
    features: Features,
    rect_m: Rectangle,
    seed: int,
    taken: Taken,
    models: _Models,
) -> list[tuple[str, dict[str, Any], Source | None, set[str]]]:
    places: list[tuple[list[Point], list[list[Point]], Source | None]] = [
        (list(polygon.outer), [list(h) for h in polygon.holes], area.source)
        for area in features.areas
        if area.value == "garden" and not area.source.underground
        for polygon in area.polygons
    ]
    places += [(outer, holes, None) for outer, holes in gardens]
    grid = geometry.Grid(GARDEN_SPACING_M)
    boxes = []
    for number, (ring, _, _) in enumerate(places):
        boxes.append(geometry.bounds(ring))
        grid.add(number, boxes[number])
    found = []
    seen: set[tuple[int, int]] = set()
    for box in boxes:
        window = _overlap(box, rect_m)
        if window is None:
            continue
        for i, j in _lattice(window, GARDEN_SPACING_M):
            if (i, j) in seen:
                continue
            rng = _scatter_rng(seed, 2**63 + 1, i, j)
            # a few tries for a place that is garden
            for _ in range(6):
                at = (
                    (i + float(rng.uniform(0, 1))) * GARDEN_SPACING_M,
                    (j + float(rng.uniform(0, 1))) * GARDEN_SPACING_M,
                )
                here = [
                    n
                    for n in grid.at(at)
                    if geometry.inside(at, places[n][0])
                    and not any(geometry.inside(at, hole) for hole in places[n][1])
                ]
                if here and _within(at, rect_m) and taken.clear(at, 1.2):
                    break
            else:
                continue
            seen.add((i, j))
            entry, assumed = models.tree(at, rng, False, None, None, small=True, light=True)
            taken.stem(at, _TRUNK_M)
            name = f"garden_tree_{i}_{j}".replace("-", "m")
            found.append((name, entry, places[here[0]][2], assumed | {"position"}))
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
    gardens: Sequence[Shape],
    cars: Mapping[str, Mapping[str, Any]],
    built: int,
    scatter: bool,
    assume_planting: bool,
    report: BuildReport,
) -> tuple[Planted, list[str]]:
    """What grows and stands in the scene, and the cars that had to go for it.

    ``built`` is how many objects the scene has without this and the cars; ``scatter`` false
    leaves the assumed trees out."""
    models = _Models(library, pixel_m, recipe)
    assets = meshes(library)
    taken = Taken()
    hard = [p.outer for b in features.buildings if not b.source.underground for p in b.polygons]
    hard += [p.outer for w in features.water_areas if not w.source.tunnel for p in w.polygons]
    for water in features.water_lines:
        if not water.source.tunnel:
            half = (water.width_m or 1.5) / 2
            for a, b in itertools.pairwise(water.line):
                length = math.dist(a, b)
                if length:
                    nx, ny = -(b[1] - a[1]) / length * half, (b[0] - a[0]) / length * half
                    hard.append(((a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                                 (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)))  # fmt: skip
    for ring in hard:
        if len(ring) >= 3:
            taken.area(ring)

    # a car that would stand in water or a building (its bay reaches no such thing, the car
    # itself may stick out of its bay) is left out
    dropped = []
    footprints = {name: footprint(entry, assets) for name, entry in cars.items()}
    for name, shape in footprints.items():
        if not all(taken.clear(p, 0.0, stems=False) for p in shape):
            dropped.append(name)
    for name, shape in footprints.items():
        if name not in dropped:
            taken.area(shape)

    out = Planted()
    missed: dict[str, int] = {}

    def refuse(what: str) -> None:
        missed[what] = missed.get(what, 0) + 1

    for tree in features.trees:
        source = tree.source
        if not _within(tree.position, rect_m):
            continue
        if not taken.clear(tree.position, _TRUNK_M):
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
            if _within(at, rect_m) and taken.clear(at, _TRUNK_M):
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
        elif not taken.clear(thing.position, 0.15):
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
    _hedges(features, rect_m, seed, taken, models, out)
    if assume_planting:
        _planters(_strips_between_rows(parks), taken, models, out)

    if missed:
        listed = ", ".join(f"{n} {what}" for what, n in missed.items())
        report.note(f"not built, as they would stand on something else: {listed}")
    if not scatter:
        return out, dropped
    scattered: list[tuple[str, dict[str, Any], Source | None, set[str]]] = []
    scattered += _wood_trees(features, rect_m, seed, taken, models)
    scattered += _garden_trees(gardens, features, rect_m, seed, taken, models)
    room = max(MAX_OBJECTS - built - len(cars) - len(out.objects), 0)
    used = sum(models.counts.get(e["geometry"].get("path"), 0) for e in cars.values())
    used += sum(models.counts.get(e["geometry"].get("path"), 0) for e in out.objects.values())
    heaviest = max(
        (models.counts.get(e["geometry"].get("path"), 0) for _, e, _, _ in scattered), default=0
    )
    if heaviest:
        room = min(room, max(MOST_TRIANGLES - used, 0) // heaviest)
    if len(scattered) > room:
        report.note(
            f"{len(scattered) - room} of {len(scattered)} assumed tree(s) left out, evenly: a "
            "scene and the renderer hold only so many"
        )
        scattered = [scattered[i * len(scattered) // room] for i in range(room)]
    for name, entry, source_, assumed in scattered:
        out.add(name, entry, source_, assumed)
    return out, dropped


def _hedge_material(recipe: RecipeMaterials) -> str:
    """Leaves with light and shadow at the scale of twigs and clumps."""
    leaves = recipe("leaves")
    recipe.table.setdefault(
        "hedge_surface",
        {
            "type": "layered",
            "base": {"material": leaves, "brightness": {"cv": 0.3, "scales_m": [0.35, 0.1]}},
            "layers": [],
        },
    )
    return "hedge_surface"


def _hedge(
    ring: Sequence[geometry.Point],
    holes: Sequence[Sequence[geometry.Point]],
    height_m: float,
    material: str,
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
        "slots": {"walls": "leaves", "roof": material},
        "semantic_class": "shrub",
        "group": group,
    }


def _hedges(
    features: Features,
    rect_m: Rectangle,
    seed: int,
    taken: Taken,
    models: _Models,
    out: Planted,
) -> None:
    def free(at: Point) -> bool:
        return _within(at, rect_m) and taken.clear(at, 0.15, stems=False)

    volumes: list[list[Point]] = []
    for barrier in features.barriers:
        if barrier.kind != "hedge":
            continue
        source = barrier.source
        rng = element_rng(seed, source, "hedge")
        height = barrier.height_m or hedges.HEIGHT_M
        width = barrier.width_m or hedges.WIDTH_M
        assumed = {"species"} | (set() if barrier.width_m else {"width"})
        assumed |= set() if barrier.height_m else {"height"}
        group = ""
        cut = (p for run in hedges.runs(barrier.line, free) for p in hedges.pieces(run))
        for k, piece in enumerate(cut):
            top, wide = float(rng.uniform(0.93, 1.07)), float(rng.uniform(0.92, 1.08))
            ring = hedges.outline(piece, width * wide)
            if ring is None:
                continue
            name = f"hedge_{element_key(source)}_{k}"
            group = group or name
            volumes.append(ring)
            material = _hedge_material(models.recipe)
            out.add(name, _hedge(ring, [], height * top, material, group), source, assumed)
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
            if not free(geometry.interior_point(corners)):
                continue
            name = f"hedge_area_{element_key(area.source)}_{k}"
            material = _hedge_material(models.recipe)
            volumes.append(corners)
            entry = _hedge(corners, holes, hedges.HEIGHT_M, material, name)
            out.add(name, entry, area.source, {"species", "height"})
    for ring in volumes:  # nothing is planted in a hedge
        taken.area(ring)


def _planters(
    strips: Sequence[tuple[Point, float, float]], taken: Taken, models: _Models, out: Planted
) -> None:
    for k, (at, heading, length) in enumerate(strips):
        turn = math.radians(heading)
        half = length / 2 - 0.05
        ends = [
            (at[0] + math.cos(turn) * s, at[1] + math.sin(turn) * s) for s in (-half, 0.0, half)
        ]
        if not all(taken.clear(p, 0.15, stems=False) for p in ends):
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
