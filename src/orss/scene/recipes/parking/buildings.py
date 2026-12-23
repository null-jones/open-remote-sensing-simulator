"""Flat-roofed buildings and library houses."""

import functools
import math
from collections.abc import Callable

import numpy as np

from orss.scene.recipes import _grass
from orss.scene.recipes._common import (
    Document,
    Materials,
    Point,
    curve,
    mm,
    stream,
    xy,
)
from orss.scene.recipes._parking import (
    CarParkParams,
    paint_segment,
)
from orss.scene.recipes._place import matching, mesh_object
from orss.scene.recipes.assets import Asset, AssetLibrary
from orss.scene.recipes.parking.boxes import Box, inscribed, markings_layers, near_footprints
from orss.scene.recipes.parking.geometry import (
    Occupied,
    add,
    left_of,
    segment_box,
    unit,
)
from orss.scene.recipes.parking.ground import road_side_first
from orss.scene.recipes.parking.site import Site

ROOFS = (
    ("roof_gravel", 0.3),
    ("roof_membrane", 0.2),
    ("roof_bitumen", 0.35),
    ("roof_metal", 0.15),
)
"""The kinds of flat roof and how often each is drawn (chosen)."""


UNITS = ((1.0, 0.8, 0.6), (2.2, 1.4, 1.0), (3.4, 2.2, 1.6))
"""Length, width and height of roof units (chosen)."""


HOUSES = (
    "farmhouse_american",
    "mobile_home_gable",
    "rural_bungalow",
    "rural_two_storey_house",
    "rural_stilt_house",
)
"""The library's dwellings (its other buildings are halls and towers, or need their maps)."""


def house_slots(
    entry: Document, asset: Asset, use: Materials, roof: Callable[[], str],
    paint: tuple[float, float],
) -> None:  # fmt: skip
    """The materials of a house: its roof drawn per house (``roof`` names its material unless
    the model's is metal), its walls by their class. A mobile
    home draws its roof and wall paint (``paint``, two numbers in [0, 1))."""
    if asset.id == "mobile_home_gable":
        parts = {"roof": ("roof", paint[0]), "siding": ("wall", paint[1]),
                 "facade": ("wall", paint[1])}  # fmt: skip
        painted = {
            name: use.home_paint(part, draw)
            for name, (part, draw) in parts.items()
            if name in entry["slots"]
        }
        entry["slots"].update({k: v for k, v in painted.items() if v is not None})
    for slot in asset.slots:
        if asset.id == "mobile_home_gable" and entry["slots"][slot.name].startswith("home_"):
            continue
        kind = slot.material_class
        if kind.startswith("roof."):
            entry["slots"][slot.name] = use("roof_metal") if "metal" in kind else roof()
            continue
        elif kind.startswith("wall."):
            role = {"wall.brick": "wall_brick", "wall.timber_cladding": "wall_timber"}.get(
                kind, "wall_render"
            )
        elif kind.startswith("pavement."):
            role = "concrete"
        else:
            continue
        entry["slots"][slot.name] = use(role)


_LIBRARY_SHARE = 0.45
"""How many houses are library models where the library has them: it has few dwellings."""
_HOUSE_ROOFS = ("roof_shingle", "roof_tile", "roof_slab", "roof_metal", "roof_bitumen")
_HOUSE_WALLS = ("wall_brick", "wall_render", "wall_timber")
_TILED = ("roof_tile", "roof_slab")
_COURSE_M = 0.34
"""Exposed length of one course of tiles, down the slope (chosen)."""


def _gable_house(
    centre_at: Point, heading_deg: float, along_m: float, across_m: float,
    use: Materials, rng: np.random.Generator, name: str,
    covering: Callable[[str], str], wear: float,
) -> tuple[list[Document], dict[str, Document]]:  # fmt: skip
    """A house of simple shapes: walls, two roof planes and a chimney. ``along_m`` is along the
    front, which faces ``heading_deg``. ``covering`` names the material of a roof of the role
    drawn; a tiled roof has a surface of its own, ``name``, weathered by ``wear``."""
    wall = use(_HOUSE_WALLS[int(rng.integers(len(_HOUSE_WALLS)))])
    role = _HOUSE_ROOFS[int(rng.choice(len(_HOUSE_ROOFS), p=(0.3, 0.3, 0.2, 0.08, 0.12)))]
    covered = covering(role)
    tiles = name if role in _TILED else covered
    eaves = round(float(rng.uniform(2.6, 5.4)), 2)
    pitch = float(rng.uniform(22.0, 45.0))
    ridge_along_front = rng.random() < 0.7
    long, span = (along_m, across_m) if ridge_along_front else (across_m, along_m)
    turn = heading_deg + (90.0 if ridge_along_front else 0.0)  # the ridge's direction
    theta = math.radians(turn)
    u = (math.cos(theta), math.sin(theta))
    n = left_of(u)
    walls = Box(centre_at[0], centre_at[1], long, span, turn).solid(eaves, wall, "building")
    parts = [walls]
    tan, cos = math.tan(math.radians(pitch)), math.cos(math.radians(pitch))
    reach = span / 2 + 0.35  # over the eaves
    courses: list[Document] = []
    for side in (1.0, -1.0):
        middle = add(centre_at, n, side * reach / 2)
        height = eaves + (span / 2 - reach / 2) * tan
        parts.append(
            {
                "geometry": {
                    "type": "box",
                    "size_m": [mm(long + 0.5), mm(reach / cos), 0.08],
                },
                "transform": {
                    "translation_m": [mm(middle[0]), mm(middle[1]), mm(height + 0.05)],
                    "rotation_deg": [round(-side * pitch, 2), 0.0, round(turn % 360.0, 3)],
                },
                "material": tiles,
                "semantic_class": "building",
            }
        )
    if role in _TILED:
        # courses run along the ridge, seen from above closer together on a steeper roof
        for side in (1.0, -1.0):
            for v in np.arange(_COURSE_M * cos / 2, reach, _COURSE_M * cos):
                at = add(centre_at, n, side * float(v))
                half = (long + 0.5) / 2
                courses.append(paint_segment(add(at, u, -half), add(at, u, half), 0.05))
    if rng.random() < 0.7:
        at = add(centre_at, u, float(rng.uniform(-0.35, 0.35)) * long)
        chimney = Box(at[0], at[1], 0.5, 0.7, turn)
        parts.append(chimney.solid(span / 2 * tan + 0.5, use("wall_brick"), "building", eaves))
    surfaces = {name: _tiled(use, covered, courses, wear)} if role in _TILED else {}
    return parts, surfaces


def _tiled(use: Materials, tile: str, courses: list[Document], wear: float) -> Document:
    """A weathered tiled roof: soot, pale patches and the shadow lines between the courses."""

    def growth(name: str, material: str, coverage: float, scales: list[float]) -> Document:
        layer = _grass.noise(name, material, coverage, scales, softness=1.0)
        layer["strength"] = 0.45
        return layer

    base = {"material": tile, "brightness": {"cv": 0.08, "scales_m": [1.5, 0.3]}}
    layers = [
        growth("soot", use("grime"), curve(wear, 0.3, 0.5), [2.0, 0.6, 0.2]),
        growth("pale_patches", use("concrete"), curve(wear, 0.08, 0.2), [0.6, 0.25, 0.1]),
        *markings_layers("courses", use("grime"), courses, 0.6),
    ]
    return {"type": "layered", "base": base, "layers": layers}


def library_houses(
    params: CarParkParams, site: Site, use: Materials, library: AssetLibrary | None
) -> tuple[list[tuple[str, Document]], dict[str, Document]]:
    """``(houses, the surfaces of their roofs)``: a house on each plot, facing the road, a
    library model or one of simple shapes, each near the side of the plot that its drive runs
    up."""
    models = matching(library, params.pixel_m, "buildings", *HOUSES, "house")
    rng = stream(params.seed, "houses")
    paints = stream(params.seed, "home_paints")
    # mostly houses: a street of mobile homes is rare
    share = np.array([1.0 if "mobile" in m.id else 3.0 for m in models])
    out = []
    surfaces: dict[str, Document] = {}
    ages = stream(params.seed, "roofs")
    last: str | None = None

    def covering(role: str) -> str:
        """The material of the next roof of this role: a tile unlike the neighbour's."""
        nonlocal last
        if role not in _TILED:
            return use(role)
        last = use.tile_roof(role, float(ages.random()), avoid=last)
        return last

    for number, plot in enumerate(site.buildings, start=1):
        a, b, _, d = road_side_first(site, plot)
        deep, wide = math.dist(a, b), math.dist(a, d)
        front = unit(b, a)  # towards the road
        side = unit(a, d)
        heading = math.degrees(math.atan2(front[1], front[0]))
        start = add(a, front, -0.5)  # the front wall, half a metre behind the plot's edge
        if models and rng.random() < _LIBRARY_SHARE:
            model = models[int(rng.choice(len(models), p=share / share.sum()))]
            roof_role = ("roof_shingle", "roof_tile", "roof_slab")[int(rng.integers(3))]
            turn = heading
            if model.id == "mobile_home_gable":  # its long side with the door to the road
                turn -= 90.0
                across, along = model.length_m, model.width_m
            else:
                across, along = model.width_m, model.length_m
            grown = min(1.0, (wide + 1.0) / across, (deep + 2.0) / along)
            x, y = add(add(start, side, grown * across / 2), front, -grown * along / 2)
            entry = mesh_object(
                model, params.pixel_m, use, (x, y, 0.0), turn, "building", scale=grown
            )
            house_slots(
                entry, model, use, functools.cache(functools.partial(covering, roof_role)),
                (float(paints.random()), float(paints.random())),
            )  # fmt: skip
            out.append(("house", entry))
            continue
        across = float(rng.uniform(8.0, min(wide, 12.0)))
        along = float(rng.uniform(7.0, min(deep - 0.5, 10.0)))
        middle = add(add(start, side, across / 2), front, -along / 2)
        # roofs differ in age around the site's own condition
        wear = float(np.clip(params.condition + ages.uniform(-0.35, 0.35), 0.0, 1.0))
        parts, made = _gable_house(
            middle, heading, across, along, use, rng, f"house_roof_{number}", covering, wear
        )
        surfaces.update(made)
        for part in parts:
            part["group"] = f"building_h{number}"
            out.append((f"building_h{number}", part))
    return out, surfaces


def roof(
    params: CarParkParams,
    use: Materials,
    box: Box,
    kind: str,
    units: list[Box],
    rng: np.random.Generator,
) -> Document:
    """The surface of one flat roof: even, with drains, what collects at them, seams and the
    patches on them."""
    c = params.condition
    cv, scales = {
        "roof_gravel": (0.025, [0.3, 0.1]),
        "roof_membrane": (0.01, [2.0, 0.5]),
        "roof_bitumen": (0.02, [1.0, 0.3]),
        "roof_metal": (0.01, [3.0, 1.0]),
    }[kind]
    theta = math.radians(box.angle_deg)
    u = (math.cos(theta), math.sin(theta))
    n = left_of(u)
    centre_at = (box.x, box.y)

    def place(s: float, v: float) -> Point:
        return add(add(centre_at, u, s), n, v)

    # the roof falls to outlets just inside the two long parapets
    half_l, half_w = box.length_m / 2 - 0.3, box.width_m / 2 - 0.55
    half_w = max(half_w, 0.0)
    count = max(1, int(box.length_m // 10))
    drains = []
    for side in (-1.0, 1.0):
        for i in range(count):
            s = -half_l + (i + 0.5 + float(rng.uniform(-0.2, 0.2))) * 2 * half_l / count
            drains.append((s, side * half_w, side))
    outlets = [Box(*place(s, v), 0.25, 0.25, box.angle_deg) for s, v, _ in drains]
    runs = [
        [xy(*place(s, v)), xy(*place(s + float(rng.uniform(-0.8, 0.8)), v - side * run))]
        for s, v, side in drains
        for run in [min(float(rng.uniform(1.5, 4.0)), 2 * half_w)]
    ]
    edges = [[xy(*place(-half_l, v)), xy(*place(half_l, v))] for v in (-half_w, half_w)]

    def stain(name: str, coverage: float, strength: float, mask: Document) -> Document:
        layer = _grass.noise(
            name, use("grime"), coverage, [1.2, 0.4, 0.15], softness=1.0, masks=[mask]
        )
        layer["strength"] = round(strength, 4)
        return layer

    worn = curve(c, 0.6, 1.0)
    layers = [
        stain("ponding", worn, curve(c, 0.3, 0.6),
              near_footprints([o.footprint() for o in outlets], distance_m=1.1, fade_m=0.9)),
        stain("edge_dirt", 0.5, curve(c, 0.15, 0.35),
              {"type": "near_polyline", "polylines_m": edges, "distance_m": 0.5}),
        stain("drain_streaks", worn, curve(c, 0.25, 0.55),
              {"type": "near_polyline", "polylines_m": runs, "distance_m": 0.3}),
    ]  # fmt: skip
    if units:
        layers.append(
            stain("unit_stains", worn, curve(c, 0.2, 0.5),
                  near_footprints([o.footprint() for o in units], distance_m=0.45, fade_m=0.35))
        )  # fmt: skip
    seam = {
        "roof_membrane": (2.0, "grime", 0.35),
        "roof_bitumen": (1.0, "sealant", 0.5),
        "roof_metal": (0.6, "galvanised", 1.0),
    }.get(kind)
    if seam is not None:
        spacing, material, left = seam
        lines, patches = [], []
        for s in np.arange(-box.length_m / 2 + spacing, box.length_m / 2 - 0.2, spacing):
            at = float(s)
            lines.append(
                paint_segment(place(at, -box.width_m / 2), place(at, box.width_m / 2), 0.05)
            )
            if kind != "roof_metal" and rng.random() < curve(c, 0.04, 0.25):
                v = float(rng.uniform(-half_w, half_w))
                long = float(rng.uniform(0.4, 1.2))
                wide = float(rng.uniform(0.3, 0.6))
                patches.append(
                    paint_segment(place(at, v - long / 2), place(at, v + long / 2), wide)
                )
        layers += markings_layers("seams", use(material), lines, left)
        if patches:
            tone = use.tone(f"{kind}patch_asphalt", kind, "grime", 0.2)
            layers += markings_layers("seam_patches", tone, patches, 0.9)
    grates = [paint_segment(place(s - 0.12, v), place(s + 0.12, v), 0.24) for s, v, _ in drains]
    layers += markings_layers("outlets", use("sealant"), grates, 1.0)
    base = {"material": use(kind), "brightness": {"cv": cv, "scales_m": scales}}
    return {"type": "layered", "base": base, "layers": layers}


def flat_buildings(
    params: CarParkParams, site: Site, use: Materials
) -> tuple[list[tuple[str, Document]], dict[str, Document]]:
    """``(flat-roofed buildings with parapet and units, their roof surfaces)``."""
    rng = stream(params.seed, "buildings")
    out: list[tuple[str, Document]] = []
    surfaces: dict[str, Document] = {}
    for number, building in enumerate(site.buildings, start=1):
        box = inscribed(building)
        height = round(float(rng.uniform(3.5, 8.0)), 2)
        kind = ROOFS[int(rng.choice(len(ROOFS), p=[s for _, s in ROOFS]))][0]
        name = f"roof_surface_{number}"
        parts = [box.solid(height, name, "building")]
        theta = math.radians(box.angle_deg)
        u = (math.cos(theta), math.sin(theta))
        n = left_of(u)
        rise = round(float(rng.uniform(0.25, 0.7)), 2)
        rim = use("concrete" if rng.random() < 0.5 else "roof_metal")
        for side in (-1.0, 1.0):  # parapet
            mid = add((box.x, box.y), n, side * (box.width_m - 0.3) / 2)
            edge = Box(mid[0], mid[1], box.length_m, 0.3, box.angle_deg)
            parts.append(edge.solid(rise, rim, "building", height))
            mid = add((box.x, box.y), u, side * (box.length_m - 0.3) / 2)
            edge = Box(mid[0], mid[1], 0.3, box.width_m - 0.6, box.angle_deg)
            parts.append(edge.solid(rise, rim, "building", height))
        taken = Occupied()
        units: list[Box] = []
        for _ in range(int(box.length_m * box.width_m // 90)):
            long, wide, tall = UNITS[int(rng.integers(len(UNITS)))]
            reach_u = max(box.length_m / 2 - 1.0 - long / 2, 0.0)
            reach_v = max(box.width_m / 2 - 1.0 - wide / 2, 0.0)
            at = add((box.x, box.y), u, float(rng.uniform(-reach_u, reach_u)))
            at = add(at, n, float(rng.uniform(-reach_v, reach_v)))
            square = segment_box(add(at, u, -long / 2), add(at, u, long / 2), wide)
            if taken.hits(square):
                continue
            taken.add(square)
            unit_box = Box(at[0], at[1], long, wide, box.angle_deg)
            units.append(unit_box)
            metal = use("metal" if rng.random() < 0.6 else "galvanised")
            parts.append(unit_box.solid(tall, metal, "building", height))
        drains = stream(params.seed, f"drains_{number}")
        surfaces[name] = roof(params, use, box, kind, units, drains)
        for part in parts:
            part["group"] = f"building_{number}"
            out.append((f"building_{number}", part))
    return out, surfaces
