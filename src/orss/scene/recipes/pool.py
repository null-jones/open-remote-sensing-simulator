"""``pool``: water over sand at three depths, with a deck and a few things on and beside
it (WP-8.3).

Layout (metres, x east, y north, centred on the origin): a 12 m square of water over a bottom of
sand in three strips from west to east, 1 m, 3 m and ``deep_m`` deep (a middle strip no deeper
than ``deep_m``); round it a paved deck
``deck_m`` wide, then lawn. On the water a float and a ball; on the deck two loungers
and a parasol. Every material is a class of the starter pack. The amounts are chosen, not taken
from a study.
"""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.scene.recipes._common import Document, mm, parse, stream, xy
from orss.scene.recipes._place import metadata

HALF_M = 6.0
"""Half the side of the water."""
_STRIP_M = 4.0
_DECK_TOP_M = 0.15
_CLASSES = {
    "lawn": "surface.lawn",
    "deck": "pavement.concrete",
    "sand": "sand.wet",
    "float": "polymer.grp_white",
    "ball": "metal.painted",
    "lounger": "timber.weathered",
    "parasol": "polymer.pvc",
    "pole": "metal.black_iron",
}


_WATERS = {
    "pure_water": "The water is pure: it absorbs light and scatters it a little, with no particles",
    "clear_sea": "The water is that of a clear sea",
    "coastal": "The water is coastal, with a little sediment and algae",
    "river_mouth": "The water is yellow-brown with sediment, as at a river mouth",
    "green_lake": "The water is that of a lake rich in algae",
    "cyanobacteria_bloom": "The water has a bloom of cyanobacteria",
    "bog_lake": "The water is brown with dissolved matter, as in a bog lake",
}


class PoolParams(BaseModel):
    """Parameters of :func:`pool`."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    seed: int = Field(default=0, ge=0, le=2**53, description="Same seed, same document.")
    deep_m: float = Field(
        default=10.0, ge=2, le=40, description="Depth of the deepest third, m; the others are 1 m "
        "and 3 m, the middle one no deeper than this."
    )  # fmt: skip
    deck_m: float = Field(default=2.0, ge=1, le=20, description="Width of the deck round it, m.")
    water: Literal[
        "pure_water",
        "clear_sea",
        "coastal",
        "river_mouth",
        "green_lake",
        "cyanobacteria_bloom",
        "bog_lake",
    ] = Field(default="pure_water", description="What is in the water (a preset of water.preset).")


def _square(half: float) -> list[list[float]]:
    return [xy(-half, -half), xy(half, -half), xy(half, half), xy(-half, half)]


def _strip(west: float) -> list[dict[str, object]]:
    east = west + _STRIP_M
    corners = [xy(west, -HALF_M), xy(east, -HALF_M), xy(east, HALF_M), xy(west, HALF_M)]
    return [{"outer_m": corners}]


def pool(library: object = None, **parameters: object) -> Document:
    """A scene document of a pool over sand (``library`` is not used).

    Raises:
        InvalidRecipeParameterError: an unknown parameter or a value out of range.
    """
    p = parse(PoolParams, parameters)
    middle_m = min(3.0, p.deep_m)
    outer = HALF_M + p.deck_m
    numbers = stream(p.seed, "pool")
    turn = [mm(v) for v in numbers.uniform(-25.0, 25.0, 4)]
    objects: dict[str, Mapping[str, object]] = {}

    def add(
        name: str,
        geometry: Mapping[str, object],
        at: tuple[float, float, float],
        material: str,
        semantic_class: str,
        turned: float = 0.0,
    ) -> None:
        transform: dict[str, object] = {"translation_m": [mm(v) for v in at]}
        if turned:
            transform["rotation_deg"] = [0.0, 0.0, turned]
        objects[name] = {
            "geometry": geometry,
            "transform": transform,
            "material": material,
            "semantic_class": semantic_class,
            "instance_id": len(objects) + 1,
        }

    add(
        "deck",
        {
            "type": "extruded_polygon",
            "outer_m": _square(outer),
            "holes_m": [_square(HALF_M)],
            "base_m": 0.0,
            "top_m": _DECK_TOP_M,
        },
        (0.0, 0.0, 0.0),
        "deck",
        "pavement",
    )
    add(
        "float",
        {"type": "box", "size_m": [1.9, 0.8, 0.2]},
        (-1.0, -2.5, 0.1),
        "float",
        "float",
        turn[0],
    )
    add("ball", {"type": "sphere", "radius_m": 0.3}, (3.5, 2.5, 0.3), "ball", "float")
    edge = HALF_M + p.deck_m / 2
    for number, x in enumerate((-2.5, 0.5)):
        add(
            f"lounger_{number + 1}",
            {"type": "box", "size_m": [0.7, 1.7, 0.35]},
            (x, -edge, _DECK_TOP_M + 0.175),
            "lounger",
            "furniture",
            turn[1 + number],
        )
    add(
        "pole",
        {"type": "cylinder", "radius_m": 0.04, "height_m": 2.0},
        (edge, 2.0, _DECK_TOP_M + 1.0),
        "pole",
        "furniture",
    )
    add(
        "parasol",
        {"type": "cylinder", "radius_m": 1.1, "height_m": 0.08},
        (edge, 2.0, _DECK_TOP_M + 2.04),
        "parasol",
        "furniture",
        turn[3],
    )
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": metadata(
            "Pool over sand",
            f"{'Clear water' if p.water == 'pure_water' else 'Water'} over sand, 1 m, "
            f"{middle_m:g} m and {p.deep_m:g} m deep from west to east, "
            "in a 12 m square with a deck round it. "
            f"{_WATERS[p.water]}, "
            f"{'waves or walls' if p.water == 'pure_water' else 'with no waves or walls'}.",
            objects,
            None,
        ),
        "sun": {"type": "angles", "solar_zenith_deg": 35.0, "solar_azimuth_deg": 160.0},
        "ground": {"material": "lawn", "semantic_class": "ground"},
        "water": {
            "preset": p.water,
            "outline": {"areas": [{"outer_m": _square(HALF_M)}]},
            "bottom": {
                "depth": {"type": "constant", "depth_m": mm(p.deep_m)},
                "material": "sand",
                "zones": [
                    {"depth_m": 1.0, "areas": _strip(-HALF_M)},
                    {"depth_m": mm(middle_m), "areas": _strip(-HALF_M + _STRIP_M)},
                ],
            },
        },
        "objects": objects,
        "materials": {
            name: {"reflectance": {"type": "class", "class": class_id, "draw": "per_scene"}}
            for name, class_id in _CLASSES.items()
        },
    }
