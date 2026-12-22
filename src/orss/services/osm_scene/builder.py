"""Features of an OpenStreetMap extract to a scene document (WP-2.10b).

A pure function of its arguments: no file, network or clock is read, and the same features,
rectangle, seed and options give the same document.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from orss.geo.frames import LocalFrame
from orss.osm.features import Features, Source, features_from_extract
from orss.osm.model import OsmExtract
from orss.services.osm_scene.buildings import build_objects
from orss.services.osm_scene.ground import build_ground
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.report import BuildReport


@dataclass(frozen=True)
class BuiltScene:
    document: dict[str, Any]
    report: tuple[str, ...]
    object_sources: Mapping[str, Source]
    layer_sources: Mapping[str, list[Source]]


def build_scene(
    features: Features,
    rect_m: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions | None = None,
) -> BuiltScene:
    """The scene of ``features`` over ``rect_m`` ``(min_x, min_y, max_x, max_y)``, metres."""
    options = options or BuilderOptions()
    report = BuildReport()
    use = Materials()
    ground, layer_sources = build_ground(features, rect_m, options, use, report)
    objects, object_sources = build_objects(features, seed, options, use, report)
    report.extend(features.report())
    materials = {**use.table, "ground_surface": ground}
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
        "origin": {
            "latitude_deg": features.origin_latitude_deg,
            "longitude_deg": features.origin_longitude_deg,
        },
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 160.0},
        "seed": seed,
        "ground": {"material": "ground_surface", "semantic_class": "ground"},
        "objects": objects,
        "materials": materials,
    }
    return BuiltScene(document, report.lines(), object_sources, layer_sources)


def scene_from_extract(
    extract: OsmExtract,
    bbox: tuple[float, float, float, float],
    seed: int,
    options: BuilderOptions | None = None,
) -> BuiltScene:
    """The scene of the part of ``extract`` in ``bbox`` ``(south, west, north, east)``, degrees.

    The origin is the centre of the box; every feature that touches it is kept, whole.
    """
    south, west, north, east = bbox
    frame = LocalFrame((south + north) / 2, (west + east) / 2)
    x, y = frame.to_local([south, south, north, north], [west, east, west, east])
    rect = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    return build_scene(features_from_extract(extract, frame, select_m=rect), rect, seed, options)
