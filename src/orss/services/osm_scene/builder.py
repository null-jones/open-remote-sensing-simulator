"""Features of an OpenStreetMap extract to a scene document (WP-2.10b).

A pure function of its arguments: no file, network or clock is read, and the same features,
rectangle, seed and options give the same document.

A scene must pass the same checks as any other. When it does not for its size or cost, the
builder gives up detail and reports each step. Too costly to evaluate: corners of outlines and
lines (within 0.1 m, then 0.3 m; corners that two shapes share stay), then the roads' wear.
Too large: the assumed trees, then the element ids of the provenance, then the corners. If it
still does not pass, the request is refused. Any other failed check is not a matter of size:
it raises :class:`~orss.errors.SceneBuildError` naming the element.
"""

import copy
import dataclasses
import itertools
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from orss.errors import InvalidGeoValueError, SceneBuildError, SceneEmptyError, SceneTooLargeError
from orss.geo.frames import LocalFrame
from orss.osm.features import Features, Source, features_from_extract
from orss.osm.model import OsmExtract
from orss.scene import paving
from orss.scene.recipes._common import Materials as RecipeMaterials
from orss.scene.recipes._common import RecipeParams
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.spec.common import MAX_SEED
from orss.scene.spec.models import MAX_OBJECTS
from orss.scene.spec.surfaces import MAX_LAYERS, MAX_WIDTH_LINES
from orss.services.osm_scene import assumptions, geometry, houses
from orss.services.osm_scene.buildings import (
    ElementKey,
    Solid,
    Style,
    build_objects,
    prepare_buildings,
    rows_of,
    terraces_of,
)
from orss.services.osm_scene.footprints import Footprints
from orss.services.osm_scene.ground import (
    build_ground,
    drawn_footprints,
    road_width,
    shared_corners,
)
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.parking import CarPark, bays_in, car_parks, furnish
from orss.services.osm_scene.planting import door_points, plant
from orss.services.osm_scene.report import BuildReport
from orss.services.specs.documents import check_data
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

_TOLERANCES_M = (0.1, 0.3)
_SIZE_CODES = frozenset([IssueCode.TOO_LARGE, IssueCode.TOO_MANY, IssueCode.TOO_DEEP])
_ASSUMED_SHARES = (0.5, 0.25)
"""Steps down in assumed planting before any of it is dropped altogether: a document holds
only so many values, and 5 000 planted objects with their provenance already fill them."""
_MARGIN_M = assumptions.MAX_LINE_M / 2
"""Half the widest line: a road whose centre is this far outside can reach in."""
_MOST_METRES = 50_000.0
"""ADR-0003: a scene is at most 50 km across."""


def _costly(issue: Issue) -> bool:
    """Whether the scene is too costly to evaluate, rather than too large."""
    return issue.code == IssueCode.TOO_MANY and issue.path.startswith("/materials/")


type Step = Callable[[str], None]


@dataclass(frozen=True)
class _Detail:
    """How much detail a scene is built with."""

    tolerance_m: float = 0.0
    ids: bool = True
    wear: bool = True
    underlay: bool = True
    patches: bool = True
    kerbs: bool = True
    scatter: bool = True
    understorey: bool = True
    scattered_woods: bool = True
    assumed_share: float = 1.0
    """Part of the assumed trees and shrubs that are placed."""
    pitched: bool = True
    parts: bool = True
    openings: bool = True

    def less(
        self, costly: bool, worn: bool, strewing: bool = False
    ) -> "tuple[_Detail, str] | None":
        """The next step down, with what it gives up; ``None`` at the end."""
        finer = [t for t in _TOLERANCES_M if t > self.tolerance_m]
        if strewing and self.scattered_woods:  # placing strewn woods is what costs too much
            return dataclasses.replace(
                self, scattered_woods=False
            ), "woods are planted as thinned objects"
        if costly:  # plants and ids cost the ground nothing; simpler edges are hardly seen
            if finer:
                return self._simpler(finer[0])
            if self.underlay:
                return (
                    dataclasses.replace(self, underlay=False),
                    "built land uses under the assumed ground are not painted",
                )
            if self.patches and worn:
                return dataclasses.replace(self, patches=False), "the roads' patches are left out"
            if self.kerbs:
                return dataclasses.replace(self, kerbs=False), "kerbs by grass are left out"
            if self.wear and worn:
                return dataclasses.replace(self, wear=False), "the roads' wear is left out"
            return None
        fewer = next((s for s in _ASSUMED_SHARES if s < self.assumed_share), None)
        if self.scatter and fewer is not None:
            return dataclasses.replace(
                self, assumed_share=fewer
            ), f"only {fewer:.0%} of the assumed trees and shrubs are placed"
        if self.scatter and self.understorey:
            return dataclasses.replace(
                self, understorey=False
            ), "the shrubs under the trees of woods are left out"
        if self.scatter:
            return dataclasses.replace(self, scatter=False), "the assumed trees are left out"
        if self.parts:
            return dataclasses.replace(self, parts=False), "chimneys and roof windows are left out"
        if self.openings:
            return dataclasses.replace(self, openings=False), "windows and doors are left out"
        if self.pitched:
            return dataclasses.replace(self, pitched=False), "pitched roofs are built flat"
        if self.ids:
            return dataclasses.replace(
                self, ids=False
            ), "element ids are left out of the provenance"
        return self._simpler(finer[0]) if finer else None

    def _simpler(self, tolerance_m: float) -> "tuple[_Detail, str]":
        text = f"outlines and lines are simplified by up to {tolerance_m:g} m"
        return dataclasses.replace(self, tolerance_m=tolerance_m), text


@dataclass(frozen=True)
class BuiltScene:
    document: dict[str, Any]
    report: tuple[str, ...]
    summary: tuple[str, ...]
    """``report`` in a few lines."""
    object_sources: Mapping[str, Source]
    layer_sources: Mapping[str, list[Source]]
    given_up: tuple[str, ...] = ()
    """What was left out or simplified so that the scene is within its limits, a line each;
    empty for a scene built in full."""
    strewn: Mapping[str, int] = dataclasses.field(default_factory=dict)
    """About how many copies the scatter entries place, by semantic class: they are not among
    the document's objects."""


def element_id(source: Source) -> str:
    """``w123``, ``r45`` or ``n6``."""
    return f"{source.kind[0]}{source.id}"


def _provenance(
    features: Features,
    report: BuildReport,
    objects: Mapping[str, Source],
    layers: Mapping[str, list[Source]],
    layer_assumed: Mapping[str, set[str]],
    ids: bool,
    object_assumed: Mapping[str, set[str]],
) -> dict[str, Any]:
    def entry(sources: list[Source], assumed: set[str]) -> dict[str, Any]:
        found: dict[str, Any] = {"assumed": sorted(assumed)}
        if ids:
            found["elements"] = list(dict.fromkeys(element_id(s) for s in sources))[:10_000]
        return found

    timestamp = features.timestamp
    return {
        "source": "OpenStreetMap",
        "attribution": features.attribution,
        "licence": features.licence,
        "licence_url": features.licence_url,
        "extract_time": None if timestamp is None else timestamp.isoformat(),
        "origin": {
            "latitude_deg": features.origin_latitude_deg,
            "longitude_deg": features.origin_longitude_deg,
        },
        "objects": {
            name: entry(
                [objects[name]] if name in objects else [],
                object_assumed[name]
                if name in object_assumed
                else report.assumed_of.get((objects[name].kind, objects[name].id), set()),
            )
            for name in dict.fromkeys([*objects, *object_assumed])
        },
        "layers": {
            name: entry(layers.get(name, []), layer_assumed.get(name, set()))
            for name in dict.fromkeys([*layers, *layer_assumed])
        },
    }


def _counted(values: Sequence[str]) -> str:
    counts: dict[str, int] = {}
    for value in values:
        counts[value[:40]] = counts.get(value[:40], 0) + 1
    listed = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{n} {v!r}" for v, n in listed[:10])


def _not_built(features: Features, report: BuildReport) -> None:
    """What is mapped and not built yet, counted by kind."""
    walls = [b.value for b in features.barriers if b.kind != "hedge"]
    if walls:
        report.lost("walls and fences", len(walls))
        report.note(f"{len(walls)} wall(s) and fence(s) not built yet: {_counted(walls)}")
    standing = [s.value for s in features.standing if s.value != "street_lamp"]
    if standing:
        report.lost("standing things", len(standing))
        report.note(f"{len(standing)} standing thing(s) not built yet: {_counted(standing)}")


def _build(
    features: Features,
    solids: Sequence[Solid],
    prepared: BuildReport,
    rect_m: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions,
    detail: _Detail,
    parks: Sequence[CarPark],
    library: AssetLibrary | None,
    drawn: Footprints,
    step: Step,
    merged: Mapping[str, str],
) -> BuiltScene:
    step("ground and roads")
    report = copy.deepcopy(prepared)
    use = Materials(options.materials, merged)
    shared = shared_corners(features) if detail.tolerance_m else frozenset()
    ground, layer_sources, layer_assumed, plan = build_ground(
        features, rect_m, options, use, report, detail.tolerance_m, shared,
        underlay=detail.underlay, kerbs=detail.kerbs, patches=detail.patches, seed=seed,
    )  # fmt: skip
    if not detail.pitched:
        solids = [
            dataclasses.replace(s, gable=None, roof=None, top_m=s.flat_top_m)
            if s.gable or s.roof
            else s
            for s in solids
        ]
    style = None
    if options.buildings == "detailed":
        style = Style(
            houses.road_segments([road.line for road in features.roads]),
            detail.parts,
            detail.openings,
            options.pixel_m,
            options.glass_windows,
        )
    objects, object_sources = build_objects(
        solids, seed, use, report, detail.tolerance_m, shared, style
    )
    recipe = RecipeMaterials(
        RecipeParams(seed=seed, condition=options.wear, pixel_m=options.pixel_m)
    )
    step("parked cars")
    added = furnish(
        parks, seed, options.occupancy, options.wear, options.pixel_m, library, use, recipe,
        report, rect_m,
    )  # fmt: skip
    step("trees, hedges and lamps")
    if plan is not None:
        _door_paths(ground["layers"], objects, use, layer_assumed, seed)
    planted, dropped = plant(
        features, rect_m, seed, library, options.pixel_m, recipe, parks, plan, ground["layers"],
        objects, options, added.objects, len(objects), detail.scatter, detail.understorey,
        detail.assumed_share,
        detail.scattered_woods,
        options.assume_planting, report, drawn, use,
    )  # fmt: skip
    if dropped:
        where = "a building, water, a way or a hedge"
        report.note(f"{len(dropped)} car(s) left out: they would reach into {where}")
    for key, value in recipe.table.items():  # ours win where a role has one id in both
        use.table.setdefault(key, value)
    standing = {n: e for n, e in added.objects.items() if n not in dropped}
    last = max((e["instance_id"] for e in objects.values()), default=0)
    labels: dict[str, int] = {}
    for name, entry in [*standing.items(), *planted.objects.items()]:
        group = entry.get("group", name)
        if group not in labels:
            last += 1
            labels[group] = last
        objects[name] = {**entry, "instance_id": labels[group]}
    object_sources = {
        **object_sources,
        **{name: added.sources[name] for name in standing},
        **planted.sources,
    }
    ground["layers"] += added.layers
    for layer in added.layers:
        name = layer["name"]
        layer_sources[name] = [park.source for park in parks]
        stains = name == "oil_stains" or name.startswith("drip_lines")
        layer_assumed[name] = {"cars"} if stains else {"bay positions"}
    _not_built(features, report)
    latitude = features.origin_latitude_deg
    month = options.month
    if month and _lowest_zenith_deg(latitude, month) > _SUN_ZENITH_DEG:
        report.note(
            f"the scene's sun, {_SUN_ZENITH_DEG:g} deg from overhead, is never that high "
            f"here in month {month}: give the run its own sun or time"
        )
    report.extend(features.report())
    report.lost("with unusable geometry", len(features.skipped))
    report.lost("with tags ORSS does not draw", sum(u.count for u in features.unused))
    lines = [
        "A scene built from OpenStreetMap data.",
        f"{features.attribution}, {features.licence} ({features.licence_url}).",
    ]
    lines += [
        f"{line[0].upper()}{line[1:]}."
        for line in report.lines_left_out
        if line.startswith(("grass is assumed", "all grass is assumed"))
    ]
    if parks:
        lines.append("Parking bays, their lines and the cars are invented, not mapped.")
    if planted.objects or planted.scatter:
        lines.append(
            "Species and sizes of plants are assumed, as are trees in woods and gardens that "
            "are not mapped one by one."
        )
    if any("facade" in e["geometry"] or "roof" in e["geometry"] for e in objects.values()):
        lines.append("Windows, doors, chimneys and roof windows are invented, not mapped.")
    else:
        lines.append("Rooflights and roof plant are not mapped: none are drawn.")
    if use.illustrative:
        lines.append(
            "Spectra of materials whose id starts with 'illustrative_' were drawn by hand: they "
            "are not measurements."
        )
    document = {
        "kind": "scene",
        "schema_version": 0,
        "metadata": {"name": "openstreetmap-scene", "description": "\n".join(lines)},
        "provenance": _provenance(
            features,
            report,
            object_sources,
            layer_sources,
            layer_assumed,
            detail.ids,
            planted.assumed,
        ),
        "origin": {
            "latitude_deg": features.origin_latitude_deg,
            "longitude_deg": features.origin_longitude_deg,
        },
        "sun": {"type": "angles", "solar_zenith_deg": _SUN_ZENITH_DEG, "solar_azimuth_deg": 160.0},
        "seed": seed,
        "ground": {"material": "ground_surface", "semantic_class": "ground"},
        **_details(recipe, objects, planted.scatter),
        "objects": objects,
        **({"scatter": planted.scatter} if planted.scatter else {}),
        "materials": {**use.table, "ground_surface": ground},
    }
    return BuiltScene(
        document,
        report.lines(),
        report.summary(),
        object_sources,
        layer_sources,
        given_up=planted.given_up,
        strewn=_by_class(planted.copies, planted.scatter),
    )


def _by_class(
    copies: Mapping[str, int], scatter: Mapping[str, Mapping[str, Any]]
) -> dict[str, int]:
    found: dict[str, float] = {}
    for name, count in copies.items():
        choices = scatter[name]["choices"]
        total = sum(c["weight"] for c in choices)
        for choice in choices:
            label = choice["semantic_class"]
            found[label] = found.get(label, 0.0) + count * choice["weight"] / total
    return {label: round(n) for label, n in sorted(found.items()) if round(n)}


_SUN_ZENITH_DEG = 40.0
"""The sun of a built scene; a run brings its own."""


def _lowest_zenith_deg(latitude_deg: float, month: int) -> float:
    """The smallest solar zenith angle of any noon in ``month``: ``|latitude - declination|``,
    with Cooper's declination, 23.45 deg x sin(360 (284 + day) / 365) (Cooper 1969, Solar
    Energy 12, 333; good to about a degree)."""
    first = sum((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[: month - 1]) + 1
    declinations = [
        23.45 * math.sin(math.radians(360.0 * (284 + day) / 365.0))
        for day in range(first, first + 31)
    ]
    return min(abs(latitude_deg - d) for d in declinations)


_DOOR_PATH_M = (1.2, 4.0)
"""Width and length of the path from a door (chosen)."""


def _door_paths(
    layers: list[dict[str, Any]],
    objects: Mapping[str, Any],
    use: Materials,
    assumed: dict[str, set[str]],
    seed: int,
) -> None:
    """A paved path out of each door, over the garden ground and under what is mapped: nothing
    is planted on it."""
    gardens = [i for i, x in enumerate(layers) if x["name"].startswith("garden_ground")]
    width, length = _DOOR_PATH_M
    lines = [
        {
            "points_m": [
                [geometry.mm(x), geometry.mm(y)],
                [geometry.mm(x + u * length), geometry.mm(y + v * length)],
            ],
            "width_m": width,
        }
        for (x, y), (u, v) in door_points(objects)
    ]
    if not gardens or not lines:
        return
    for n in range(0, len(lines), MAX_WIDTH_LINES):
        name = f"door_paths_{n // MAX_WIDTH_LINES + 1}"
        layer = {
            "type": "noise",
            "material": use(use.variant(seed, "concrete_paver", "door paths")),
            "coverage": 1,
            "scales_m": [1.0],
            "name": name,
            "masks": [{"type": "inside_areas", "lines": lines[n : n + MAX_WIDTH_LINES]}],
        }
        layers.insert(max(gardens) + 1, layer)
        assumed[name] = {"ground cover"}


def _details(
    recipe: RecipeMaterials, objects: Mapping[str, Any], scatter: Mapping[str, Any]
) -> dict[str, Any]:
    """The sets of surface maps the placed models name, as the recipes write them; a set whose
    only car was left out is not written."""
    named = {entry.get("detail") for entry in objects.values()}
    named |= {c.get("detail") for entry in scatter.values() for c in entry["choices"]}
    found = {key: value for key, value in recipe.details.items() if key in named}
    return {"details": found} if found else {}


def _culprit(issue: Issue, built: BuiltScene) -> str:
    """The element or layer a failed check is about."""
    path = issue.path.split("/")
    if len(path) > 2 and path[1] == "objects" and path[2] in built.object_sources:
        source = built.object_sources[path[2]]
        return f" (from {source.kind} {source.id})"
    if len(path) > 4 and path[2] == "ground_surface" and path[3] == "layers":
        layers = built.document["materials"]["ground_surface"]["layers"]
        name = layers[int(path[4])]["name"] if path[4].isdigit() else ""
        found = built.layer_sources.get(name, [])
        listed = ", ".join(f"{s.kind} {s.id}" for s in found[:3])
        return f" (layer {name!r}" + (f", from {listed})" if listed else ")")
    return ""


def _check_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise InvalidGeoValueError("seed", f"must be a whole number from 0 to {MAX_SEED}")


def build_scene(
    features: Features,
    rect_m: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions | None = None,
    library: AssetLibrary | None = None,
    terraces: Mapping[ElementKey, ElementKey] | None = None,
    rows: Mapping[ElementKey, ElementKey] | None = None,
    step: Step | None = None,
) -> BuiltScene:
    """The scene of ``features`` over ``rect_m`` ``(min_x, min_y, max_x, max_y)``, metres.

    ``terraces`` is :func:`~orss.services.osm_scene.buildings.terraces_of` the whole extract,
    so that a larger rectangle changes no height. ``step`` is called with a few words before
    each stage of the work; what it raises ends the build.

    Raises:
        InvalidGeoValueError: a seed or rectangle that is not one.
        SceneTooLargeError: the scene exceeds a limit even with the least detail.
        SceneBuildError: the scene fails a check that is not about its size.
    """
    _check_seed(seed)
    if not (all(map(math.isfinite, rect_m)) and rect_m[0] < rect_m[2] and rect_m[1] < rect_m[3]):
        raise InvalidGeoValueError("rect_m", "must be (min_x, min_y, max_x, max_y), not empty")
    options = options or BuilderOptions()
    step = step or (lambda stage: None)
    step("buildings")
    prepared = BuildReport()
    solids = prepare_buildings(features, seed, options, prepared, terraces, rows)
    drawn = drawn_footprints(features, options)
    for solid in solids:
        drawn.area("building", solid.outline, solid.holes)
    step("car parks")
    parks = car_parks(features, drawn, prepared) if options.car_parks else []
    cars = round(options.occupancy * bays_in(parks, rect_m))
    if len(solids) + cars > MAX_OBJECTS:
        raise SceneTooLargeError(
            f"{len(solids)} buildings and {cars} cars are above the limit of {MAX_OBJECTS} "
            "objects a scene: use a smaller bbox"
        )
    detailed = options.buildings == "detailed"
    detail = _Detail(parts=detailed, openings=detailed)
    given_up: list[str] = []
    merged: dict[str, str] = {}
    """Surface variants painted as another because the ground's layers would not fit."""
    if len(solids) + cars + 3 * sum(s.gable is not None for s in solids) > MAX_OBJECTS:
        detail = dataclasses.replace(detail, pitched=False)
        given_up.append("pitched roofs are built flat to fit the limits")
    while True:
        chosen = options if detail.wear else options.model_copy(update={"wear": 0.0})
        built = _build(
            features, solids, prepared, rect_m, seed, chosen, detail, parks, library, drawn,
            step, merged,
        )  # fmt: skip
        layers = built.document["materials"]["ground_surface"]["layers"]
        over = len(layers) - MAX_LAYERS
        if over > 0 and (more := paving.fewer(_variants_used(built.document), over)):
            merged = {k: more.get(v, v) for k, v in merged.items()} | more
            continue
        step("checking it against the limits of a scene")
        issues = check_data(built.document, "scene").issues
        errors = [i for i in issues if i.severity == "error"]
        if not errors:
            if merged:
                note = (
                    f"surfaces: {len(merged)} of the less used measured spectra are painted as "
                    f"others of their family, to keep within {MAX_LAYERS} ground layers"
                )
                built = dataclasses.replace(built, report=(*built.report, note))
            left_out = ("; ".join(given_up),) if given_up else ()
            return dataclasses.replace(
                built,
                report=(*built.report, *given_up),
                summary=(*built.summary, *built.given_up, *left_out),
                given_up=(*built.given_up, *given_up),
            )
        other = next((i for i in errors if i.code not in _SIZE_CODES), None)
        if other is not None:
            raise SceneBuildError(
                f"the built scene has an error at {other.path}: {other.message[:300]}"
                f"{_culprit(other, built)}"
            )
        coarser = detail.less(
            _costly(errors[0]), options.wear > 0, errors[0].path.startswith("/scatter/")
        )
        if coarser is None:
            raise SceneTooLargeError(
                "the scene of this rectangle is beyond the limits even without detail: use a "
                f"smaller bbox ({errors[0].path}: {errors[0].message[:300]})"
            )
        detail = coarser[0]
        given_up.append(f"{coarser[1]} to fit the limits")


def _variants_used(document: Mapping[str, Any]) -> dict[str, tuple[int, float]]:
    """``{variant: (ground layers painted with it, m2 painted)}`` of a built document."""
    found: dict[str, tuple[int, float]] = {}
    for layer in document["materials"]["ground_surface"]["layers"]:
        names = [layer.get("material"), *(p["material"] for p in layer.get("blend", ()))]
        name = next((n for n in names if n in paving.SPECTRA), None)
        if name is None or "coverage" not in layer or layer["type"] == "patches":
            continue
        if layer["type"] == "blend" and paving.family_of(name) != paving.JOINTED:
            continue  # a mix of several materials is one layer whatever their variants
        painted = 0.0
        for mask in layer["masks"]:
            painted += sum(geometry.ring_area(a["outer_m"]) for a in mask.get("areas", []))
            for line in mask.get("lines", []):
                length = sum(math.dist(a, b) for a, b in itertools.pairwise(line["points_m"]))
                painted += length * line["width_m"]
        layers, area = found.get(name, (0, 0.0))
        found[name] = (layers + 1, area + painted)
    return found


def _check_bbox(bbox: tuple[float, float, float, float]) -> None:
    given: object = bbox  # a caller may pass anything
    if not (
        isinstance(given, tuple | list)
        and len(given) == 4
        and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in given)
    ):
        raise InvalidGeoValueError(
            "bbox", "must be four numbers (south, west, north, east), in degrees"
        )
    south, west, north, east = bbox
    if not all(map(math.isfinite, bbox)):
        raise InvalidGeoValueError("bbox", "must be four finite numbers, south west north east")
    if not (-90 <= south < north <= 90):
        raise InvalidGeoValueError("bbox", "south must be below north, both from -90 to 90")
    if not (-180 <= west < east <= 180):
        raise InvalidGeoValueError(
            "bbox",
            "west must be below east, both from -180 to 180: a box across the antimeridian is "
            "not supported",
        )


def _data_bounds(extract: OsmExtract) -> tuple[float, float, float, float] | None:
    """``(south, west, north, east)`` the extract says it covers, else that of its nodes."""
    boxes: Sequence[Any] = extract.declared_bounds
    if boxes:
        return (
            min(b.min_lat_deg for b in boxes),
            min(b.min_lon_deg for b in boxes),
            max(b.max_lat_deg for b in boxes),
            max(b.max_lon_deg for b in boxes),
        )
    nodes = extract.nodes.values()
    if not nodes:
        return None
    lats = [n.lat_deg for n in nodes]
    lons = [n.lon_deg for n in nodes]
    return (min(lats), min(lons), max(lats), max(lons))


def _reaching(
    features: Features, rect_m: tuple[float, float, float, float], options: BuilderOptions
) -> tuple[Any, Any]:
    """Roads and waterways of ``features`` whose painted width reaches into the rectangle."""

    def touches(line: Sequence[geometry.Point], half: float) -> bool:
        x0, y0, x1, y1 = geometry.bounds(line)
        a, b, c, d = rect_m
        return x0 - half <= c and x1 + half >= a and y0 - half <= d and y1 + half >= b

    roads = tuple(r for r in features.roads if touches(r.line, road_width(r, options)[0] / 2))
    water = tuple(
        w
        for w in features.water_lines
        if touches(w.line, (w.width_m or options.water_width(_kind(w.value))) / 2)
    )
    return roads, water


def _kind(value: str) -> str:
    return value if value in assumptions.WATER_WIDTHS_M else "other"


_CATEGORIES = (
    "buildings", "roads", "areas", "water_areas", "water_lines", "trees", "tree_rows",
    "barriers", "standing",
)  # fmt: skip


@dataclass(frozen=True)
class Selection:
    """The part of an extract that a box takes, in the metres of the box's centre."""

    features: Features
    rect_m: tuple[float, float, float, float]
    notes: tuple[str, ...]
    """What the box asks for that the extract does not give."""


def select_features(
    extract: OsmExtract,
    bbox: tuple[float, float, float, float],
    options: BuilderOptions | None = None,
    *,
    max_area_edges: int | None = None,
) -> Selection:
    """What :func:`scene_from_extract` builds from: every feature that touches ``bbox``, whole.

    Raises:
        InvalidGeoValueError: a box that is not one, or a box over 50 km.
        SceneEmptyError: nothing is mapped in the box (``allow_empty`` gives bare ground).
    """
    _check_bbox(bbox)
    options = options or BuilderOptions()
    south, west, north, east = bbox
    frame = LocalFrame((south + north) / 2, (west + east) / 2)
    x, y = frame.to_local([south, south, north, north], [west, east, west, east])
    rect = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    if max(rect[2] - rect[0], rect[3] - rect[1]) > _MOST_METRES:
        raise InvalidGeoValueError("bbox", "a scene is at most 50 km across")
    features = features_from_extract(extract, frame, select_m=rect, max_area_edges=max_area_edges)
    wide = (rect[0] - _MARGIN_M, rect[1] - _MARGIN_M, rect[2] + _MARGIN_M, rect[3] + _MARGIN_M)
    roads, water = _reaching(
        features_from_extract(extract, frame, select_m=wide, max_area_edges=max_area_edges),
        rect,
        options,
    )
    features = dataclasses.replace(features, roads=roads, water_lines=water)
    notes = []
    if not any(getattr(features, name) for name in _CATEGORIES):
        if not options.allow_empty:
            left_out = features.report()[:3]
            if left_out:
                raise SceneEmptyError(
                    "nothing in the bbox can be built (or set allow_empty); left out: "
                    + "; ".join(left_out)
                )
            raise SceneEmptyError(
                "nothing in the extract touches the bbox: check the box, or set allow_empty"
            )
        notes.append("nothing in the extract touches the bbox: bare ground only")
    data = _data_bounds(extract)
    if data is not None and (
        south < data[0] or west < data[1] or north > data[2] or east > data[3]
    ):  # fmt: skip
        notes.append(
            "the bbox reaches past the extract's data, "
            f"{data[0]:.5f} {data[1]:.5f} {data[2]:.5f} {data[3]:.5f} (south west north east)"
        )
    return Selection(features, rect, tuple(notes))


def scene_from_extract(
    extract: OsmExtract,
    bbox: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions | None = None,
    library: AssetLibrary | None = None,
    *,
    step: Step | None = None,
    max_area_edges: int | None = None,
) -> BuiltScene:
    """The scene of the part of ``extract`` in ``bbox`` ``(south, west, north, east)``, degrees.

    The origin is the centre of the box; every feature that touches it is kept, whole.

    Raises:
        InvalidGeoValueError: a box or seed that is not one, or a box over 50 km.
        SceneEmptyError: nothing is mapped in the box (``allow_empty`` gives bare ground).
        SceneTooLargeError, SceneBuildError: as :func:`build_scene`.
    """
    _check_bbox(bbox)
    _check_seed(seed)
    options = options or BuilderOptions()
    chosen = select_features(extract, bbox, options, max_area_edges=max_area_edges)
    built = build_scene(
        chosen.features, chosen.rect_m, seed, options, library, terraces_of(extract),
        rows_of(extract), step,
    )  # fmt: skip
    return dataclasses.replace(
        built, report=(*chosen.notes, *built.report), summary=(*chosen.notes, *built.summary)
    )
