"""Features of an OpenStreetMap extract to a scene document (WP-2.10b).

A pure function of its arguments: no file, network or clock is read, and the same features,
rectangle, seed and options give the same document.

A scene must pass the same checks as any other. When it does not for its size or cost, the
builder gives up detail in a fixed order and reports each step: the element ids of the
provenance, then corners of outlines and lines (within 0.1 m, then 0.3 m; corners that two
shapes share stay), then the roads' wear. If it still does not pass, the request is refused.
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from orss.errors import SceneTooLargeError
from orss.geo.frames import LocalFrame
from orss.osm.features import Features, Source, features_from_extract
from orss.osm.model import OsmExtract
from orss.services.osm_scene.buildings import build_objects
from orss.services.osm_scene.ground import build_ground
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.report import BuildReport
from orss.services.specs.documents import check_data

_STEPS: tuple[tuple[float, bool, bool, str], ...] = (
    (0.0, True, True, ""),
    (0.0, False, True, "element ids are left out of the provenance to fit the limits"),
    (0.1, False, True, "outlines and lines are simplified by up to 0.1 m to fit the limits"),
    (0.3, False, True, "outlines and lines are simplified by up to 0.3 m to fit the limits"),
    (0.3, False, False, "the roads' wear is left out to fit the limits"),
)
"""(tolerance_m, element ids, wear, what the step gives up)."""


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
) -> BuiltScene:
    report = BuildReport()
    use = Materials()
    ground, layer_sources = build_ground(features, rect_m, options, use, report, tolerance_m)
    objects, object_sources = build_objects(features, seed, options, use, report)
    report.extend(features.report())
    lines = [
        "A scene built from OpenStreetMap data.",
        f"{features.attribution}, {features.licence} ({features.licence_url}).",
    ]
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
) -> BuiltScene:
    """The scene of ``features`` over ``rect_m`` ``(min_x, min_y, max_x, max_y)``, metres.

    Raises:
        SceneTooLargeError: the scene exceeds a limit even with the least detail.
    """
    options = options or BuilderOptions()
    given_up: list[str] = []
    problems: list[str] = []
    for tolerance_m, ids, wear, what in _STEPS:
        if what:
            given_up.append(what)
        chosen = options if wear else options.model_copy(update={"wear": 0.0})
        built = _build(features, rect_m, seed, chosen, tolerance_m, ids)
        issues = check_data(built.document, "scene").issues
        problems = [f"{i.path}: {i.message}" for i in issues if i.severity == "error"]
        if not problems:
            return dataclasses.replace(built, report=(*built.report, *given_up))
    raise SceneTooLargeError(
        "the scene of this rectangle is beyond the limits even without detail: use a smaller "
        f"bbox ({problems[0][:300]})"
    )


def scene_from_extract(
    extract: OsmExtract,
    bbox: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions | None = None,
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
    return build_scene(features_from_extract(extract, frame, select_m=rect), rect, seed, options)
