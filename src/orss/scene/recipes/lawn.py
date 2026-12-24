"""``lawn``: turf with paved walks, the lines people wear across it, and damage.

Layout (metres, x east, y north, centred on the origin): a ``width_m`` by ``depth_m`` lawn
with a paved walk along its south and east sides, a building with a door in the middle of the
north side, a gate at the south-west corner, a bench near the east walk and a few trees in the
northern half. Desire lines run from the gate to the door and from the east walk to the door.

Condition: up to about 0.3 a kept lawn, 0.5 (the default) a tired one, 0.8 and more visibly
damaged. Dry grass is 0.09 of the turf at 0.5 and 0.45 at 1, thatch 0.03 and 0.10, both zero at
0: less than the "lawn" table of docs/science/research/surface-variation.md (section 4) gives, to
match aerial photographs of lawns. Desire lines follow that table: 0.6 m and 1.0 m wide with 0.5
and 0.9 bare. The rest is the author's choice. The turf itself is
:func:`~orss.scene.recipes.ground.open_ground`. Broad trampled ground at the door fades over
several metres and the edge of a desire line over less than one, as in the airborne
images of docs/guides/recipes.md.
"""

import math
from typing import Any

import numpy as np
from pydantic import Field

from orss.scene.recipes import _grass
from orss.scene.recipes._common import (
    Document,
    Materials,
    Point,
    RecipeParams,
    curve,
    description,
    mm,
    parse,
    pick,
    stream,
    xy,
)
from orss.scene.recipes._place import matching, mesh_object, metadata, shapes_note, stretch_note
from orss.scene.recipes.assets import Asset, AssetLibrary
from orss.scene.recipes.ground import OpenGround, Season, open_ground

PATH_M = 1.8
_STRIPE_M = 1.5
_LINE_CORNERS = 12_000  # most corners of the mowing lines together
_ROW_M = 0.6  # between the fine lines of clippings and wheel tracks a mower leaves
"""Width of one pass of the mower (chosen); each differs by up to a fifth."""
_SOIL_STRENGTH = 0.6
"""Most bare soil shows through turf this far; only a neglected lawn or a path is barer."""


class LawnParams(RecipeParams):
    """Parameters of :func:`lawn`. ``None`` overrides follow ``condition``."""

    width_m: float = Field(default=40.0, ge=12, le=200, description="East to west.")
    depth_m: float = Field(default=30.0, ge=12, le=200, description="South to north.")
    trees: int = Field(default=3, ge=0, le=30, description="Trees in the northern half.")
    season: Season = Field(
        default="summer",
        description="'spring', 'summer', 'drought' or 'autumn': which measured spectra and how "
        "much of the grass is dry.",
    )
    wetness: float = Field(
        default=0.5, ge=0, le=1, description="0 dry to 1 wet ground: more green or more dry."
    )
    thin_grass: float | None = Field(
        default=None, ge=0, le=1, description="Share of thin grass in the green turf."
    )
    dry_grass: float | None = Field(
        default=None, ge=0, le=0.9, description="Share of the turf that is dry."
    )
    thatch: float | None = Field(
        default=None,
        ge=0,
        le=0.6,
        description="Share that is dead thatch and litter, a second dry.",
    )
    bare_soil: float | None = Field(
        default=None,
        ge=0,
        le=0.6,
        description="Share of the turf worn to bare soil, in its driest places.",
    )
    desire_cover: float | None = Field(
        default=None, ge=0, le=1, description="Bare share in the middle of a desire line."
    )
    desire_width_m: float | None = Field(
        default=None, ge=0.2, le=3, description="Width of the desire lines."
    )
    weeds_per_m2: float | None = Field(
        default=None, ge=0, le=2, description="Weed rosettes per square metre."
    )
    stripes: float | None = Field(
        default=None, ge=0, le=1, description="Strength of the mowing stripes."
    )
    mowing_direction_deg: float | None = Field(
        default=None,
        ge=0,
        lt=180,
        description="The way the mower runs, counter-clockwise from east. By default along "
        "the longer side.",
    )
    litter_per_100m2: float | None = Field(
        default=None, ge=0, le=20, description="Pieces of litter per 100 square metres."
    )


def _near(rectangles: list[tuple[float, float, float, float]], distance: float = 0.0,
          fade: float | None = None) -> list[Document]:  # fmt: skip
    mask: Document = {
        "type": "near_footprints",
        "footprints": [
            {"center_m": xy((a + c) / 2, (b + d) / 2), "size_m": xy(c - a, d - b)}
            for a, b, c, d in rectangles
        ],
    }
    if distance:
        mask["distance_m"] = distance
    if fade is not None:
        mask["fade_m"] = fade
    return [mask]


def _mowing(params: LawnParams) -> tuple[float, float, float, float, float]:
    """The mowing direction ``(ux, uy)``, the lawn's half extent along and across it, and how
    far the passes bow sideways in the middle."""
    angle = params.mowing_direction_deg
    if angle is None:
        angle = 0.0 if params.width_m >= params.depth_m else 90.0
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    half_x, half_y = params.width_m / 2, params.depth_m / 2
    along = abs(ux) * half_x + abs(uy) * half_y
    across = abs(uy) * half_x + abs(ux) * half_y
    bow = float(stream(params.seed, "mowing_bow").uniform(0.01, 0.025)) * along
    return ux, uy, along, across, bow


def _bowed(params: LawnParams, along: float, across: float) -> list[float]:
    """The place ``along`` and ``across`` the mowing, with the bow of the passes."""
    ux, uy, half, _, bow = _mowing(params)
    across += bow * (1.0 - min((along / half) ** 2, 1.0))
    return xy(along * ux - across * uy, along * uy + across * ux)


def _mown(params: LawnParams, start: float, end: float, first: float, last: float) -> list[Any]:
    """The line from ``(start, first)`` to ``(end, last)``, along and across the mowing."""
    count = max(math.ceil((end - start) / 12.0), 1) + 1
    return [
        _bowed(params, along, across)
        for along, across in zip(
            np.linspace(start, end, count), np.linspace(first, last, count), strict=True
        )
    ]


def _passes(params: LawnParams) -> list[tuple[list[Any], float]]:
    """The fine lines a mower leaves, each with its width in metres: wider in every second pass,
    where the blades lie away from the sensor. They wander a little, differ in width and stop
    in places."""
    _, _, half, across, _ = _mowing(params)
    rng = stream(params.seed, "mowing")
    rows = []
    edge = -across - float(rng.uniform(0.0, _STRIPE_M))
    stripe_end, toned = edge, False
    while edge < across:
        if edge >= stripe_end:  # the next pass of the mower, the other way round
            stripe_end, toned = edge + _STRIPE_M * float(rng.uniform(0.8, 1.2)), not toned
        gap = _ROW_M * float(rng.uniform(0.6, 1.4))
        rows.append((edge + gap / 2, (0.6 if toned else 0.3) * gap))
        edge += gap
    start, end = -half - 1.0, half + 1.0
    most = max(_LINE_CORNERS // len(rows), 4)  # the corners a mask may hold are limited
    step = max(3.0, (end - start) / most)
    out = []
    for middle, wide in rows:
        swing, length, phase = rng.uniform((0.04, 7.0, 0.0), (0.14, 19.0, 2 * math.pi), (2, 3)).T

        def wandering(along: float, middle: float = middle, swing: Any = swing,
                      length: Any = length, phase: Any = phase) -> float:  # fmt: skip
            return float(middle + np.sum(swing * np.sin(2 * math.pi * along / length + phase)))

        at = start - float(rng.uniform(0.0, 20.0))
        while at < end:
            stop = at + float(rng.uniform(8.0, 35.0))
            first, last = max(at, start), min(stop, end)
            if last - first > 1.0:
                stations = [first, *np.arange(first + step, last, step).tolist(), last]
                points = [_bowed(params, a, wandering(a)) for a in stations]
                out.append((points, round(wide * float(rng.uniform(0.5, 1.5)), 3)))
            at = stop + float(rng.uniform(0.3, 2.5))
    return out


def _wear(params: LawnParams, use: Materials) -> list[Document]:
    """One broad pale area where people play or turn: its outline is ragged and it fades over
    a third of its radius. Nothing on a new lawn."""
    c = params.condition
    cover = round(curve(c, 0.75, 0.95), 4)
    if cover <= 0:
        return []
    rng = stream(params.seed, "wear")
    half_x, half_y = params.width_m / 2, params.depth_m / 2
    radius = min(half_x, half_y) * float(rng.uniform(0.35, 0.55))
    east = float(rng.uniform(-half_x + radius, half_x - radius))
    north = float(rng.uniform(-half_y + radius, half_y - radius))
    # a bent line: everything within reach of it, fading to nothing, has a ragged oblong shape
    heading = float(rng.uniform(0.0, 2 * math.pi))
    spine = []
    for step in (-0.8, -0.25, 0.3, 0.8):
        aside = float(rng.uniform(-0.45, 0.45))
        spine.append(
            xy(
                east + radius * (step * math.cos(heading) - aside * math.sin(heading)),
                north + radius * (step * math.sin(heading) + aside * math.cos(heading)),
            )
        )

    def near(reach_m: float) -> list[Document]:
        reach_m = round(reach_m, 2)
        return [
            {
                "type": "near_polyline",
                "polylines_m": [spine],
                "distance_m": reach_m,
                "fade_m": reach_m,
            }
        ]

    # continuous cover (a wide spread) with little between the broad and the finest: no grain
    # of a metre or two, which reads as worms in a picture of 1 m pixels
    layer = _grass.noise("wear", use("thatch"), cover, [14.0, 0.7, 0.22], masks=near(radius))
    found = [layer | {"spread": 4.0, "strength": round(curve(c, 0.85, 0.95), 4)}]
    earth = round(curve(c, 0.3, 0.7), 4)  # trodden to the earth in its middle
    if earth > 0:
        layer = _grass.noise(
            "wear_soil", use("soil"), earth, [9.0, 0.6, 0.2], masks=near(0.5 * radius)
        )
        # some green stays in it: the bare earth alone looks pink beside trodden turf
        found.append(layer | {"spread": 4.0, "strength": 0.45, "semantic_class": "soil"})
    return found


def _layers(
    params: LawnParams,
    use: Materials,
    ground: OpenGround,
    walks: list[tuple[float, float, float, float]],
    lines: list[list[Point]],
    door: Point,
    crowns: list[tuple[float, float, float]],
) -> list[Document]:
    c = params.condition
    half_x, half_y = params.width_m / 2, params.depth_m / 2
    layers: list[Document] = []

    stripes = params.stripes
    if stripes is None:
        stripes = round(curve(c, 0.25, 0.0, new=0.45), 4)  # a neglected lawn is not mown
    # single green leaves over the ramp, then the passes of the mower, lighter where the blades
    # lie away from the sensor
    layers.append(ground.grain("leaves"))
    # short blades of last week's cut, pale
    pale = round(curve(c, 0.04, 0.08), 4)
    if pale > 0:
        layers.append(_grass.noise("speckle", use("thatch"), pale, [0.17], softness=0.5))
    if stripes > 0:
        passes = [{"points_m": p, "width_m": w} for p, w in _passes(params)]
        layers.append(
            _grass.noise("mowing", use("grass_thin"), round(min(0.2 + stripes, 1.0), 4), [5.0, 0.8],
                         masks=[{"type": "inside_areas", "lines": passes}])
            | {"spread": 3.0}
        )  # fmt: skip
    layers += _wear(params, use)  # over the mower's lines: there is no grass left to lie
    weeds = pick(params.weeds_per_m2, c, 0.05, 0.2)
    if weeds > 0:
        layers.append(
            {"type": "spots", "name": "weeds", "material": use("weeds"), "density_per_m2": weeds,
             "diameter_m": [0.1, 0.5], "strength": [0.5, 0.9], "softness": 0.6}
        )  # fmt: skip
    bare = pick(params.bare_soil, c, 0.025, 0.20)
    through = round(_SOIL_STRENGTH + 0.6 * max(0.0, c - 0.6), 4)
    trample = round(curve(c, 0.35, 0.8), 4) if params.bare_soil is None else min(1.0, 4 * bare)
    if trample > 0:
        at_door = (door[0] - 1.0, door[1] - 0.6, door[0] + 1.0, door[1])
        layers.append(
            {**_grass.noise("trampled", use("soil"), trample, [2.0, 0.6, 0.2, 0.06],
                            masks=_near([at_door], 5.0)),
             "spread": 1.0, "strength": through}
        )  # fmt: skip
    if crowns and c > 0:
        under = [(x - r / 2, y - r / 2, x + r / 2, y + r / 2) for x, y, r in crowns]
        layers.append(
            _grass.noise("under_trees", use("thatch"), round(curve(c, 0.4, 0.8), 4),
                         [1.0, 0.3, 0.1], softness=0.9, masks=_near(under, 1.6))
        )  # fmt: skip

    desire = [[xy(*p) for p in line] for line in lines]
    cover = pick(params.desire_cover, c, 0.5, 0.9)
    if cover > 0:
        width = params.desire_width_m
        if width is None:
            width = curve(c, 0.6, 1.0, new=0.4)
        layers.append(
            {"type": "paths", "name": "desire_lines", "material": use("soil"),
             "polylines_m": desire, "width_m": mm(width), "softness_m": 0.6,
             "strength": cover, "patchiness": 0.2}
        )  # fmt: skip
    edges = round(curve(c, 0.35, 0.7), 4)
    kerbs = [
        [xy(-half_x, -half_y + PATH_M), xy(half_x - PATH_M, -half_y + PATH_M),
         xy(half_x - PATH_M, half_y)]
    ]  # fmt: skip
    near_edge = [{"type": "near_polyline", "polylines_m": kerbs, "distance_m": 0.5, "fade_m": 0.35}]
    if edges > 0:
        layers.append(
            {**_grass.noise("edge_wear", use("soil"), edges, [2.0, 0.5, 0.15, 0.05],
                            masks=near_edge),
             "spread": 1.0, "strength": through}
        )  # fmt: skip

    walk_masks = _near(walks)
    layers.append(
        _grass.noise("walks", use("concrete"), 1.0, [1.0], masks=walk_masks,
                     brightness=round(curve(c, 0.08, 0.12, new=0.03), 4))
    )  # fmt: skip
    joints: list[Document] = []
    x = -half_x + 2.0
    while x < half_x - PATH_M:
        joints.append({"type": "segment", "start_m": xy(x, -half_y),
                       "end_m": xy(x, -half_y + PATH_M), "width_m": 0.012})  # fmt: skip
        x += 2.0
    y = -half_y + PATH_M
    while y < half_y:
        joints.append({"type": "segment", "start_m": xy(half_x - PATH_M, y),
                       "end_m": xy(half_x, y), "width_m": 0.012})  # fmt: skip
        y += 2.0
    layers.append(
        {"type": "markings", "name": "walk_joints", "material": use("crack"), "strokes": joints}
    )
    if c > 0:
        layers.append(
            _grass.noise("overgrowth", use("grass_thin"), round(curve(c, 0.2, 0.6), 4),
                         [0.8, 0.2, 0.06], softness=0.4,
                         masks=[{"type": "near_polyline", "polylines_m": kerbs,
                                 "distance_m": 0.2, "fade_m": 0.05}])
        )  # fmt: skip
    litter = pick(params.litter_per_100m2, c, 0.2, 1.0)
    if litter > 0:
        layers.append(
            {"type": "spots", "name": "litter", "material": use("litter"),
             "density_per_m2": round(litter / 100.0, 6), "diameter_m": [0.06, 0.2],
             "strength": [0.7, 1.0], "softness": 0.1, "irregularity": 1.4, "core": 0.0}
        )  # fmt: skip
    return layers


def _bend(start: Point, end: Point, sideways: float) -> list[Point]:
    """A line from ``start`` to ``end`` that bows, as walked lines do."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    across = (-dy / length, dx / length)
    out = []
    for n in range(7):
        t = n / 6
        off = sideways * math.sin(math.pi * t)
        out.append((start[0] + t * dx + off * across[0], start[1] + t * dy + off * across[1]))
    return out


def build_lawn(params: LawnParams, library: AssetLibrary | None = None) -> Document:
    """The scene document of validated parameters, with the library's assets if one is given."""
    library = None if library is None else library.drawn(params.maps, params.map_max_side)
    use = Materials(params)
    half_x, half_y = params.width_m / 2, params.depth_m / 2
    door = (0.0, half_y)
    walks = [
        (-half_x, -half_y, half_x, -half_y + PATH_M),
        (half_x - PATH_M, -half_y + PATH_M, half_x, half_y),
    ]
    rng = stream(params.seed, "lawn_layout")
    bow = rng.uniform(-0.06, 0.06, size=2) * params.width_m
    lines = [
        _bend((-half_x + 0.5, -half_y + PATH_M), door, float(bow[0])),
        _bend((half_x - PATH_M, -0.2 * half_y), door, float(bow[1])),
    ]

    crowns: list[tuple[float, float, float]] = []
    species = matching(library, params.pixel_m, "vegetation", "tree", "conifer")
    planting = stream(params.seed, "planting")
    trees = stream(params.seed, "trees")
    planted: list[tuple[Asset, float, float]] = []  # species, scale and turn of each crown
    for _ in range(200):
        radius = float(trees.uniform(1.2, min(2.8, params.depth_m / 8)))
        if species:  # the crown is the model's own
            tree = species[int(planting.integers(len(species)))]
            grown = float(planting.uniform(0.75, 1.0))
            turn = float(planting.uniform(0, 360))
            radius = math.ceil(50 * grown * math.hypot(tree.length_m, tree.width_m)) / 100
        x = float(trees.uniform(-half_x + radius, max(-half_x + radius, half_x - PATH_M - radius)))
        y = float(trees.uniform(radius * 0.5, max(radius * 0.5, half_y - radius)))
        clear = all(math.hypot(x - a, y - b) > radius + r + 0.5 for a, b, r in crowns)
        walked = any(math.hypot(x - a, y - b) < radius + 1.0 for line in lines for a, b in line)
        inside = y + radius <= half_y and x + radius <= half_x
        if len(crowns) < params.trees and clear and not walked and (inside or not species):
            crowns.append((round(x, 2), round(y, 2), round(radius, 2)))
            if species:
                planted.append((tree, grown, turn))

    angle = math.degrees(math.atan2(*_mowing(params)[1::-1]))
    ground = open_ground(
        use,
        "lawn",
        params.condition,
        params.wetness,
        season=params.season,
        seed=params.seed,
        direction_deg=round(angle, 2) % 180.0,
        size_m=min(params.width_m, params.depth_m),
        thin_share=params.thin_grass,
        dry=params.dry_grass,
        thatch=params.thatch,
        soil=params.bare_soil,
        soil_class="soil",
    )
    lawn: Document = {
        "type": "layered",
        "base": ground.ramp,
        "layers": _layers(params, use, ground, walks, lines, door, crowns),
        "area": {
            "type": "rectangle",
            "center_m": [0.0, 0.0],
            "size_m": xy(params.width_m + 8.0, params.depth_m + 8.0),
        },
    }

    objects: dict[str, Document] = {}

    def add(name: str, geometry: Document, position: list[float], material: str,
            label: str) -> None:  # fmt: skip
        objects[name] = {
            "geometry": geometry,
            "transform": {"translation_m": position},
            "material": material,
            "semantic_class": label,
            "instance_id": len(objects) + 1,
        }

    benches = matching(library, params.pixel_m, "infrastructure", "bench")
    wall = min(params.width_m * 0.5, 30.0)
    add("building", {"type": "box", "size_m": [mm(wall), 5.0, 3.5]},
        [0.0, mm(half_y + 2.501), 1.75], use("roof"), "building")  # fmt: skip
    # on terrain: a floor at the middle height of its ground, on a concrete plinth
    objects["building"] |= {"seat": "plinth", "plinth_material": use("concrete")}
    seat = (half_x - PATH_M - 0.8, 0.2 * half_y)
    if benches:
        objects["bench"] = mesh_object(
            benches[0], params.pixel_m, use, (seat[0], seat[1], 0.0), 90.0, "bench"
        )
    else:
        add("bench", {"type": "box", "size_m": [0.6, 1.8, 0.45]},
            [mm(seat[0]), mm(seat[1]), 0.225], use("metal"), "bench")  # fmt: skip
    for n, (x, y, radius) in enumerate(crowns, start=1):
        if planted:
            tree, grown, turn = planted[n - 1]
            objects[f"tree_{n}"] = mesh_object(
                tree, params.pixel_m, use, (x, y, 0.0), turn, "tree", scale=grown
            )
        else:
            add(f"tree_{n}", {"type": "sphere", "radius_m": radius},
                [mm(x), mm(y), mm(radius + 1.6)], use("leaves"), "tree")  # fmt: skip
    for number, entry in enumerate(objects.values(), start=1):
        entry["instance_id"] = number

    text = description(
        [
            f"A {params.width_m:g} m by {params.depth_m:g} m lawn, condition "
            f"{params.condition:g}, seed {params.seed}. Written by the lawn recipe; edit freely.",
            shapes_note(library),
            *stretch_note(objects, library, params.pixel_m),
        ],
        use,
    )
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": metadata("Lawn", text, objects, library),
        "seed": params.seed,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "lawn", "semantic_class": "vegetation"},
        **({"details": use.details} if use.details else {}),
        "materials": {**use.table, "lawn": lawn},
        "objects": objects,
    }


def lawn(library: AssetLibrary | None = None, **values: object) -> Document:
    """An ordinary scene document of a lawn; see :class:`LawnParams` and the module.

    Raises:
        InvalidRecipeParameterError: a parameter is unknown or out of range.
    """
    return build_lawn(parse(LawnParams, values), library)
