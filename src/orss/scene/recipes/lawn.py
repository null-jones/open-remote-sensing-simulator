"""``lawn``: turf with paved walks, the lines people wear across it, and damage.

Layout (metres, x east, y north, centred on the origin): a ``width_m`` by ``depth_m`` lawn
with a paved walk along its south and east sides, a building with a door in the middle of the
north side, a gate at the south-west corner, a bench near the east walk and a few trees in the
northern half. Desire lines run from the gate to the door and from the east walk to the door.

Amounts follow the "lawn" table of docs/science/research/surface-variation.md (section 4) at
condition 0.5 and 1, and are zero at 0: dry grass 0.20 and 0.45, thatch 0.05 and 0.10, bare
soil 0.05 and 0.20, desire line 0.6 m and 1.0 m wide with 0.5 and 0.9 bare. The rest is the
author's choice. Broad trampled ground at the door fades over several metres and the edge of
a desire line over less than one, as in the airborne images of docs/guides/recipes.md.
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
from orss.scene.spec.surfaces import MAX_LINES

PATH_M = 1.8
_STRIPE_M = 1.5
"""Width of one pass of the mower (chosen); each differs by up to a fifth."""
_SOIL_STRENGTH = 0.6
"""Most bare soil shows through turf this far; only a neglected lawn or a path is barer."""
_SOIL_SCALES_M = [4.0, 1.4, 0.45, 0.15]
_TONE_DRY = (0.4, 0.7)
"""Share of the dry spectrum in the tones of the mower's passes and the streaks, on a new lawn
and from condition 0.5: the drier the turf, the drier its tones."""
_MOST_COVER = 0.98
"""A layer over the whole lawn stops short of covering it: a scene may not hold a layer that
hides those below it completely."""


class LawnParams(RecipeParams):
    """Parameters of :func:`lawn`. ``None`` overrides follow ``condition``."""

    width_m: float = Field(default=40.0, ge=12, le=200, description="East to west.")
    depth_m: float = Field(default=30.0, ge=12, le=200, description="South to north.")
    trees: int = Field(default=3, ge=0, le=30, description="Trees in the northern half.")
    thin_grass: float | None = Field(
        default=None, ge=0, le=1, description="Share of thin grass in the green turf."
    )
    dry_grass: float | None = Field(
        default=None, ge=0, le=0.9, description="Share of the turf that is dry."
    )
    thatch: float | None = Field(
        default=None, ge=0, le=0.6, description="Share that is dead thatch and litter."
    )
    bare_soil: float | None = Field(
        default=None,
        ge=0,
        le=0.6,
        description="Share of the turf worn to bare soil, with dry straw "
        "round it that adds to the dry share.",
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


def _dry_share(params: LawnParams) -> float:
    return pick(params.dry_grass, params.condition, 0.20, 0.45)


def _dry_areas(params: LawnParams) -> float:
    """The part of the dry share that lies in areas of its own: up to half of it. The turf's
    blend holds the rest. Areas lie over blend's dry grass too, so the share of the lawn that
    is dry is less than the parameter: about 0.47 of 0.6 and 0.71 of 0.9 asked for."""
    dry = _dry_share(params)
    return round(dry / 2 * min(1.0, dry / 0.2), 4)


def _turf(params: LawnParams, use: Materials) -> Document:
    """The base: thin, dry and dead grass among the green, less what lies above it."""
    areas = _dry_areas(params)
    thatch = pick(params.thatch, params.condition, 0.05, 0.10)
    return _grass.turf(
        use,
        pick(params.thin_grass, params.condition, 0.5, 0.7, new=0.3),
        dry=round((_dry_share(params) - areas) / (1.0 - areas), 4),
        thatch=round(min(thatch / (1.0 - areas), 1.0), 4),
    )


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


def _mown(params: LawnParams, start: float, end: float, first: float, last: float) -> list[Any]:
    """The line from ``(start, first)`` to ``(end, last)``, along and across the mowing."""
    ux, uy, half, _, bow = _mowing(params)
    count = max(math.ceil((end - start) / 12.0), 1) + 1
    points = []
    for along, across in zip(
        np.linspace(start, end, count), np.linspace(first, last, count), strict=True
    ):
        across += bow * (1.0 - min((along / half) ** 2, 1.0))
        points.append(xy(along * ux - across * uy, along * uy + across * ux))
    return points


def _passes(params: LawnParams) -> list[list[Any]]:
    """Every second pass of the mower, of uneven width: a wide one is two lines side by side."""
    _, _, half, across, _ = _mowing(params)
    rng = stream(params.seed, "mowing")
    out = []
    edge, toned = -across - float(rng.uniform(0.0, _STRIPE_M)), True
    while edge < across:
        wide = _STRIPE_M * float(rng.uniform(0.8, 1.2))
        if toned:
            spare = (wide - 0.8 * _STRIPE_M) / 2
            for side in (-spare, spare) if spare > 0.05 else (0.0,):
                middle = edge + wide / 2 + side
                out.append(_mown(params, -half - 1.0, half + 1.0, middle, middle))
        edge, toned = edge + wide, not toned
    return out


def _streaks(params: LawnParams, name: str, width_m: float) -> list[list[Any]]:
    """Lines the way the mowing runs, five to ten times as long as wide, scattered over the
    lawn: they cover about a third of it."""
    rng = stream(params.seed, name)
    _, _, half, across, _ = _mowing(params)
    count = min(int(params.width_m * params.depth_m * 0.3 / (7.5 * width_m**2)), MAX_LINES)
    x = rng.uniform(-half, half, count)
    y = rng.uniform(-across, across, count)
    reach = rng.uniform(2.5, 5.0, count) * width_m
    lean = reach * np.tan(np.radians(rng.normal(0.0, 3.0, count)))
    return [
        _mown(params, a - h, a + h, b - d, b + d)
        for a, b, h, d in zip(x, y, reach, lean, strict=True)
    ]


def _layers(
    params: LawnParams,
    use: Materials,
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
    # Passes and streaks differ from the turf in brightness, so their hand-drawn tones have
    # about the colour of the whole mixture, dry blades included: green ones over dry turf show
    # as a red-over-green contrast far above the photographed lawns'.
    if use.measured:
        pale, dark = use("grass_thin"), use("grass_lush")
    else:
        dried = round(curve(c, _TONE_DRY[1], _TONE_DRY[1], new=_TONE_DRY[0]), 4)
        pale = use.tone("turf_pale", "grass_lush", "grass_dry", dried, 1.2)
        dark = use.tone("turf_dark", "grass_lush", "grass_dry", dried, 0.8)
    if stripes > 0:
        layers.append(
            {"type": "paths", "name": "mowing", "material": pale,
             "polylines_m": _passes(params), "width_m": round(0.8 * _STRIPE_M, 3),
             "softness_m": 0.4, "strength": stripes, "patchiness": 0.3, "ragged_m": 0.08}
        )  # fmt: skip
    # Turf lies and grows in streaks along the way it is cut, mown or not: narrow ones, and
    # broad ones a few passes wide. They differ in brightness and not in hue.
    for name, material, wide in (
        ("streaks_pale", pale, 0.6),
        ("streaks_dark", dark, 0.6),
        ("swathes_pale", pale, 2.2),
        ("swathes_dark", dark, 2.2),
    ):
        layers.append(
            {"type": "paths", "name": name, "material": material,
             "polylines_m": _streaks(params, name, wide), "width_m": wide,
             "softness_m": round(0.8 * wide, 2), "strength": 0.5, "ragged_m": 0.0,
             "patchiness": 0.0, "fade_m": round(1.5 * wide, 2)}
        )  # fmt: skip
    # Where the soil is thin the grass dries first, in areas of all sizes with no clear edge.
    areas = _dry_areas(params)
    if areas > 0:
        layers.append(
            {**_grass.noise("dry_areas", use("grass_dry"), areas, [5.0, 1.6, 0.5]),
             "spread": 1.2}
        )  # fmt: skip
    weeds = pick(params.weeds_per_m2, c, 0.05, 0.2)
    if weeds > 0:
        layers.append(
            {"type": "spots", "name": "weeds", "material": use("weeds"), "density_per_m2": weeds,
             "diameter_m": [0.1, 0.5], "strength": [0.5, 0.9], "softness": 0.6}
        )  # fmt: skip
    # Bare ground shows through between the blades, never as a cut-out: the turf thins, first
    # to straw and then to soil. The straw shares the soil's pattern, so it lies around it.
    bare = pick(params.bare_soil, c, 0.025, 0.20)
    through = round(_SOIL_STRENGTH + 0.6 * max(0.0, c - 0.6), 4)
    if bare > 0:
        seed = int(stream(params.seed, "bare_pattern").integers(2**31))
        for name, material, cover, strength in (
            ("bare_straw", use("grass_dry"), min(1.8 * bare / through, _MOST_COVER), 0.6),
            ("bare_patches", use("soil"), min(bare / through, _MOST_COVER), through),
        ):
            layers.append(
                {**_grass.noise(name, material, cover, _SOIL_SCALES_M), "seed": seed,
                 "spread": 1.0, "strength": strength}
            )  # fmt: skip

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
            {"type": "paths", "name": "desire_margin", "material": use("thatch"),
             "polylines_m": desire, "width_m": mm(2.2 * width), "softness_m": 0.8,
             "strength": round(0.5 * cover, 4), "patchiness": 0.5}
        )  # fmt: skip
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

    lawn: Document = {
        "type": "layered",
        "base": _turf(params, use),
        "layers": _layers(params, use, walks, lines, door, crowns),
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
