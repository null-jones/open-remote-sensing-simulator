"""Features of an OpenStreetMap extract to a scene document (WP-2.10b).

A pure function of its arguments: no file, network or clock is read, and the same features,
rectangle, seed and options give the same document.

A scene must pass the same checks as any other. When it does not for its size or cost, the
builder gives up detail and reports each step. Too costly to evaluate: the roads' wear first.
Too large: the element ids of the provenance first. Then, either way, corners of outlines and
lines (within 0.1 m, then 0.3 m; corners that two shapes share stay). If it still does not
pass, the request is refused.
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from orss.errors import SceneTooLargeError
from orss.geo.frames import LocalFrame
from orss.osm.features import Features, Source, features_from_extract
from orss.osm.model import OsmExtract
from orss.scene.recipes.assets import AssetLibrary
from orss.services.osm_scene.buildings import build_objects
from orss.services.osm_scene.ground import build_ground
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.parking import car_parks, furnish
from orss.services.osm_scene.report import BuildReport
from orss.services.specs.documents import check_data

_TOLERANCES_M = (0.1, 0.3)
_COST_WORDS = ("seconds per million", "s per million", "tested against", "shapes")
"""What the checks' messages say when a scene is too costly to evaluate, not too large."""


@dataclass(frozen=True)
class _Detail:
    """How much detail a scene is built with."""

    tolerance_m: float = 0.0
    ids: bool = True
    wear: bool = True

    def less(self, problem: str) -> "tuple[_Detail, str] | None":
        """The next step down for this problem, with what it gives up; ``None`` at the end."""
        costly = any(word in problem for word in _COST_WORDS)
        if costly and self.wear:
            return dataclasses.replace(self, wear=False), "the roads' wear is left out"
        if not costly and self.ids:
            return dataclasses.replace(
                self, ids=False
            ), "element ids are left out of the provenance"
        finer = [t for t in _TOLERANCES_M if t > self.tolerance_m]
        if finer:
            text = f"outlines and lines are simplified by up to {finer[0]:g} m"
            return dataclasses.replace(self, tolerance_m=finer[0]), text
        return None


@dataclass(frozen=True)
class BuiltScene:
    document: dict[str, Any]
    report: tuple[str, ...]
    object_sources: Mapping[str, Source]
    layer_sources: Mapping[str, list[Source]]


def element_id(source: Source) -> str:
    """``w123``, ``r45`` or ``n6``."""
    return f"{source.kind[0]}{source.id}"


def _provenance(
    features: Features,
    report: BuildReport,
    objects: Mapping[str, Source],
    layers: Mapping[str, list[Source]],
    ids: bool,
) -> dict[str, Any]:
    def entry(sources: list[Source]) -> dict[str, Any]:
        assumed: set[str] = set()
        for source in sources:
            assumed |= report.assumed_of.get((source.kind, source.id), set())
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
        "objects": {name: entry([source]) for name, source in objects.items()},
        "layers": {name: entry(sources) for name, sources in layers.items()},
    }


def _build(
    features: Features,
    rect_m: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions,
    tolerance_m: float,
    ids: bool,
    library: AssetLibrary | None,
) -> BuiltScene:
    report = BuildReport()
    use = Materials()
    ground, layer_sources = build_ground(features, rect_m, options, use, report, tolerance_m)
    objects, object_sources = build_objects(features, seed, options, use, report)
    parks = car_parks(features, report) if options.car_parks else []
    added = furnish(
        parks, seed, options.occupancy, options.wear, options.pixel_m, library, use, report
    )
    for number, (name, entry) in enumerate(added.objects.items(), start=len(objects) + 1):
        objects[name] = {**entry, "instance_id": number}
        object_sources[name] = added.sources[name]
    ground["layers"] += added.layers
    for layer in added.layers:
        layer_sources[layer["name"]] = [park.source for park in parks]
    report.extend(features.report())
    lines = [
        "A scene built from OpenStreetMap data.",
        f"{features.attribution}, {features.licence} ({features.licence_url}).",
    ]
    if parks:
        lines.append("Parking bays, their lines and the cars are invented, not mapped.")
    if use.illustrative:
        lines.append(
            "Spectra of materials whose id starts with 'illustrative_' were drawn by hand: they "
            "are not measurements."
        )
    document = {
        "kind": "scene",
        "schema_version": 0,
        "metadata": {"name": "openstreetmap-scene", "description": "\n".join(lines)},
        "provenance": _provenance(features, report, object_sources, layer_sources, ids),
        "origin": {
            "latitude_deg": features.origin_latitude_deg,
            "longitude_deg": features.origin_longitude_deg,
        },
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 160.0},
        "seed": seed,
        "ground": {"material": "ground_surface", "semantic_class": "ground"},
        "objects": objects,
        "materials": {**use.table, "ground_surface": ground},
    }
    return BuiltScene(document, report.lines(), object_sources, layer_sources)


def build_scene(
    features: Features,
    rect_m: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions | None = None,
    library: AssetLibrary | None = None,
) -> BuiltScene:
    """The scene of ``features`` over ``rect_m`` ``(min_x, min_y, max_x, max_y)``, metres.

    Raises:
        SceneTooLargeError: the scene exceeds a limit even with the least detail.
    """
    options = options or BuilderOptions()
    detail = _Detail()
    given_up: list[str] = []
    while True:
        chosen = options if detail.wear else options.model_copy(update={"wear": 0.0})
        built = _build(features, rect_m, seed, chosen, detail.tolerance_m, detail.ids, library)
        issues = check_data(built.document, "scene").issues
        problems = [f"{i.path}: {i.message}" for i in issues if i.severity == "error"]
        if not problems:
            return dataclasses.replace(built, report=(*built.report, *given_up))
        step = detail.less(problems[0])
        if step is None:
            raise SceneTooLargeError(
                "the scene of this rectangle is beyond the limits even without detail: use a "
                f"smaller bbox ({problems[0][:300]})"
            )
        detail = step[0]
        given_up.append(f"{step[1]} to fit the limits")


def scene_from_extract(
    extract: OsmExtract,
    bbox: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions | None = None,
    library: AssetLibrary | None = None,
) -> BuiltScene:
    """The scene of the part of ``extract`` in ``bbox`` ``(south, west, north, east)``, degrees.

    The origin is the centre of the box; every feature that touches it is kept, whole.

    Raises:
        SceneTooLargeError: as :func:`build_scene`.
    """
    south, west, north, east = bbox
    frame = LocalFrame((south + north) / 2, (west + east) / 2)
    x, y = frame.to_local([south, south, north, north], [west, east, west, east])
    rect = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    features = features_from_extract(extract, frame, select_m=rect)
    return build_scene(features, rect, seed, options, library)
