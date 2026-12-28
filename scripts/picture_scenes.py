"""The scenes made for the documentation pictures (``scripts/pictures.py``).

Three scenes that no recipe writes: a village as an OpenStreetMap extract (made up, not a place),
a marina with boats over sand, and wooded foothills on a real elevation file. They use the
published 3D models only, and the same numbers give the same files.
"""

from __future__ import annotations

import hashlib
import shutil
from itertools import pairwise
from math import atan2, cos, hypot, radians, sin
from pathlib import Path
from typing import Any

import numpy as np
import yaml

#: where the made-up village stands: open ocean, so that nobody takes it for a place
VILLAGE_ORIGIN = (45.0, -30.0)
#: the extract's box, south, west, north, east
VILLAGE_BBOX = "44.999100,-30.001906,45.000900,-29.998094"

Point = tuple[float, float]


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


# ------------------------------------------------------------------------------- the village


class _Osm:
    def __init__(self) -> None:
        self.nodes: list[tuple[int, float, float, list[tuple[str, str]]]] = []
        self.ways: list[tuple[list[int], dict[str, str]]] = []

    def node(self, x: float, y: float, tags: list[tuple[str, str]] | None = None) -> int:
        number = len(self.nodes) + 1
        latitude, longitude = VILLAGE_ORIGIN
        self.nodes.append(
            (
                number,
                latitude + y / 111_132.0,
                longitude + x / (111_320.0 * cos(radians(latitude))),
                tags or [],
            )
        )
        return number

    def way(self, points: list[Point], closed: bool = False, **tags: str) -> None:
        ids = [self.node(x, y) for x, y in points]
        if closed:
            ids.append(ids[0])
        self.ways.append((ids, {k.replace("__", ":"): v for k, v in tags.items()}))

    def text(self) -> str:
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6">']
        for number, latitude, longitude, tags in self.nodes:
            body = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags)
            lines.append(
                f'<node id="{number}" lat="{latitude:.7f}" lon="{longitude:.7f}">{body}</node>'
            )
        for number, (ids, tags) in enumerate(self.ways, 1):
            body = "".join(f'<nd ref="{i}"/>' for i in ids)
            body += "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
            lines.append(f'<way id="{number}">{body}</way>')
        return "\n".join([*lines, "</osm>", ""])


def _box(cx: float, cy: float, width: float, depth: float, turn: float) -> list[Point]:
    c, s = cos(turn), sin(turn)
    half = ((-width / 2, -depth / 2), (width / 2, -depth / 2), (width / 2, depth / 2))
    half = (*half, (-width / 2, depth / 2))
    return [(cx + c * u - s * v, cy + s * u + c * v) for u, v in half]


def _tree(rng: np.random.Generator) -> list[tuple[str, str]]:
    crown = float(rng.uniform(4.5, 8.5))
    return [
        ("natural", "tree"),
        ("diameter_crown", f"{crown:.1f}"),
        ("height", f"{crown * 1.25:.1f}"),
        ("leaf_type", "broadleaved"),
    ]


def village_extract(seed: int = 4) -> str:
    """A village of about 300 x 200 m as OpenStreetMap XML."""
    rng = np.random.default_rng(seed)
    osm = _Osm()

    def main(x: float) -> float:
        return 9.0 * sin(x / 60.0)

    xs = [float(x) for x in np.linspace(-150, 150, 31)]
    main_street = [(x, main(x)) for x in xs]
    osm.way(main_street, highway="residential", name="Long Street")
    lanes = [
        [(-55.0, main(-55)), (-62.0, 30.0), (-58.0, 62.0), (-30.0, 80.0), (10.0, 82.0)],
        [(45.0, main(45)), (52.0, -30.0), (44.0, -62.0), (12.0, -74.0), (-30.0, -70.0)],
    ]
    for lane in lanes:
        osm.way(lane, highway="residential")

    built: list[tuple[float, float, float]] = []

    def free(x: float, y: float, radius: float) -> bool:
        """Take the ground if no building stands there yet."""
        if any(hypot(x - a, y - b) < radius + r for a, b, r in built):
            return False
        built.append((x, y, radius))
        return True

    def house(x: float, y: float, turn: float, side: int) -> None:
        width, depth = float(rng.uniform(7.5, 11)), float(rng.uniform(6, 8.5))
        if not free(x, y, 0.45 * hypot(width, depth)):
            return
        osm.way(
            _box(x, y, width, depth, turn),
            True,
            building="house",
            building__levels=str(int(rng.choice([1, 2, 2]))),
            roof__shape=str(rng.choice(["gabled", "gabled", "hipped"])),
            roof__material=str(rng.choice(["roof_tiles", "slate", "metal"], p=[0.62, 0.3, 0.08])),
        )
        c, s = cos(turn), sin(turn)
        u, v = float(rng.uniform(-5, 5)), side * float(rng.uniform(9, 12))
        shed = (x + c * u - s * v, y + s * u + c * v)
        if rng.random() < 0.7 and free(*shed, 2.4):  # a shed or a garage behind
            osm.way(
                _box(*shed, 3.6, 4.2, turn),
                True,
                building="garage",
                building__levels="1",
                roof__shape="flat",
            )

    green = (-40.0, 4.0, 14.0, 52.0)  # west, east, south, north: open, with trees
    park = (-134.0, -78.0, 18.0, 60.0)
    clear = [
        (0, 30, 30, 22),
        (95, -35, 30, 25),
        (-105, 35, 28, 25),
        (-55, 0, 9, 20),
        (45, 0, 9, 20),
    ]

    def street(points: list[Point], start: float, step: float, setback: float) -> None:
        parts = list(pairwise(points))
        lengths = [hypot(b[0] - a[0], b[1] - a[1]) for a, b in parts]
        t = start
        while t < sum(lengths) - 6:
            rest = t
            for (p, q), length in zip(parts, lengths, strict=True):  # noqa: B007
                if rest <= length:
                    break
                rest -= length
            x = p[0] + (q[0] - p[0]) * rest / length
            y = p[1] + (q[1] - p[1]) * rest / length
            turn = atan2(q[1] - p[1], q[0] - p[0])
            c, s = cos(turn), sin(turn)
            for side in (1, -1):
                hx, hy = x - side * s * setback, y + side * c * setback
                if any(abs(hx - cx) < w and abs(hy - cy) < h for cx, cy, w, h in clear):
                    continue
                house(hx, hy, turn, side)
                v = side * (setback + 9.5)
                osm.way(_box(x - s * v, y + c * v, step - 3.5, 11, turn), True, leisure="garden")
                for _ in range(int(rng.integers(0, 3))):
                    u = float(rng.uniform(-6, 6))
                    w = side * float(rng.uniform(setback + 5, setback + 14))
                    osm.node(x + c * u - s * w, y + s * u + c * w, _tree(rng))
            t += step

    street(main_street, 8, 17.5, 14)
    for lane in lanes:
        street(lane, 16, 17, 13)

    for x0, x1, side in (
        (-146, -72, -1),
        (-44, -4, -1),
        (8, 36, -1),
        (58, 118, 1),
        (-40, -8, 1),
    ):
        near = [(float(x), main(x) + side * 3.4) for x in np.linspace(x0, x1, 8)]
        far = [(float(x), main(x) + side * 9.2) for x in np.linspace(x1, x0, 8)]
        osm.way(
            near + far,
            True,
            amenity="parking",
            parking="surface",
            surface="asphalt",
            orientation="perpendicular",
        )
    whole = [(-150.0, -100.0), (150.0, -100.0), (150.0, 100.0), (-150.0, 100.0)]
    osm.way(whole, True, landuse="grass")
    for _ in range(150):
        x, y = float(rng.uniform(-146, 146)), float(rng.uniform(-96, 96))
        in_green = green[0] < x < green[1] and green[2] < y < green[3]
        in_park = park[0] < x < park[1] and park[2] < y < park[3]
        if abs(y - main(x)) < 13 or in_green or in_park or (x > 55 and y < -55):
            continue
        osm.node(x, y, _tree(rng))
    square = [(8.0, 18.0), (30.0, 18.0), (30.0, 44.0), (8.0, 44.0)]
    osm.way(square, True, amenity="parking", parking="surface", surface="asphalt")
    yard = [(80.0, -26.0), (122.0, -26.0), (122.0, -10.0), (80.0, -10.0)]
    osm.way(yard, True, amenity="parking", parking="surface", surface="asphalt")
    for x in range(-140, 150, 24):
        osm.node(float(x), main(x) + 3.9, [("highway", "street_lamp")])
    for x, y in [(-33, 20), (-26, 47), (-12, 44), (-3, 19), (-20, 32)]:
        osm.node(float(x), float(y), _tree(rng))
    osm.way([(-132, 20), (-80, 22), (-78, 56), (-128, 58)], True, leisure="park")
    pond = [
        (-112 + 14 * cos(t), 39 + 9 * sin(t) * (1 + 0.2 * sin(2 * t)))
        for t in np.linspace(0, 2 * np.pi, 14)[:-1]
    ]
    osm.way(pond, True, natural="water", water="pond")
    for _ in range(16):
        x = float(rng.uniform(-132, -80))
        y = float(rng.choice([rng.uniform(22, 28), rng.uniform(52, 58)]))
        osm.node(x, y, _tree(rng))
    osm.way([(62, 38), (100, 30), (150, 44), (150, 100), (70, 100)], True, natural="wood")
    osm.way([(-150, -35), (-88, -30), (-84, -100), (-150, -100)], True, landuse="farmland")
    osm.way([(62, -62), (150, -58), (150, -100), (60, -100)], True, landuse="meadow")
    osm.way([(-150, 68), (-84, 72), (-80, 100), (-150, 100)], True, landuse="orchard")
    osm.way([(-150, -28), (-90, -24), (-82, -100)], barrier="hedge")
    osm.way([(58, -56), (150, -52)], barrier="hedge")
    osm.way([(float(x), main(x) - 4.6) for x in np.linspace(62, 150, 8)], natural="tree_row")
    return osm.text()


# ------------------------------------------------------------------------------- models placed


class _Placing:
    """Objects of published models, with the materials and surface maps they need."""

    def __init__(self, pixel_m: float) -> None:
        from orss.scene.recipes._common import Materials, RecipeParams, parse
        from orss.services.models import published_assets

        library = published_assets()
        assert library is not None, "no data folder for the published models"  # noqa: S101
        self.library = library
        self.pixel_m = pixel_m
        self.use = Materials(parse(RecipeParams, {"pixel_m": pixel_m}))
        self.objects: dict[str, Any] = {}

    def entry(
        self,
        asset_id: str,
        position: tuple[float, float, float],
        heading_deg: float,
        label: str,
        paint: str | None = None,
        scale: float = 1.0,
    ) -> dict[str, Any]:
        from orss.scene.recipes._place import mesh_object

        asset = self.library.get(asset_id, self.pixel_m)
        assert asset is not None, f"{asset_id} is not a published model"  # noqa: S101
        return mesh_object(
            asset,
            self.pixel_m,
            self.use,
            position,
            heading_deg,
            label,
            paint=paint,
            scale=scale,
        )

    def add(
        self,
        name: str,
        asset_id: str,
        x: float,
        y: float,
        heading_deg: float,
        label: str,
        *,
        z: float = 0.0,
        paint: str | None = None,
        scale: float = 1.0,
    ) -> None:
        entry = self.entry(asset_id, (x, y, z), heading_deg, label, paint, scale)
        entry["instance_id"] = len(self.objects) + 1
        self.objects[name] = entry

    def write(
        self, document: dict[str, Any], folder: Path, extra: list[dict[str, Any]] | None = None
    ) -> None:
        """Save the scene with its model files beside it; ``extra`` are scattered choices."""
        from orss.scene.recipes.assets import install_assets

        document["materials"] = dict(self.use.table) | document["materials"]
        if self.use.details:
            document["details"] = self.use.details
        copies = {f"choice_{i}": choice for i, choice in enumerate(extra or [])}
        install_assets(
            {**document, "objects": {**document["objects"], **copies}}, self.library, folder
        )
        text = yaml.dump(document, sort_keys=False, Dumper=_NoAlias)
        (folder / "scene.yaml").write_text(text, "utf-8")


def library_houses_only(folder: Path) -> None:
    """Put a library house on each plot where a recipe built one from boxes and plates.

    Such a house has no windows or door and reads as a box. The model stands where it stood and
    faces the road as the recipe's own library houses do.
    """
    path = folder / "scene.yaml"
    document = yaml.load(path.read_text("utf-8"), Loader=yaml.CSafeLoader)
    objects = document["objects"]
    plain: dict[str, list[str]] = {}
    for name, entry in objects.items():
        if str(entry.get("group", "")).startswith("building_h"):
            plain.setdefault(entry["group"], []).append(name)
    if not plain:
        return
    road = next(o for n, o in objects.items() if n.startswith("house"))
    heading = float(road["transform"]["rotation_deg"][2])
    place = _Placing(0.1)
    # (model, scale, turn from facing the road): the scales keep them clear of each other
    models = [("farmhouse_american", 0.72, 0.0), ("mobile_home_gable", 1.0, -90.0)]
    for number, (group, names) in enumerate(plain.items()):
        walls = objects[names[0]]
        x, y, _ = walls["transform"]["translation_m"]
        model, scale, turn = models[number % 2]
        entry = place.entry(model, (x, y, 0.0), heading + turn, "building", None, scale)
        entry["instance_id"] = walls["instance_id"]
        for name in names:
            del objects[name]
        place.objects[group] = entry
    document["materials"] = dict(place.use.table) | document["materials"]
    for key, value in place.use.details.items():
        document.setdefault("details", {}).setdefault(key, value)
    objects.update(place.objects)
    place.write({"objects": place.objects, "materials": {}}, folder)
    path.write_text(yaml.dump(document, sort_keys=False, Dumper=_NoAlias), "utf-8")


# ------------------------------------------------------------------------------- the marina


def marina(folder: Path, seed: int = 6) -> None:
    """A timber jetty with boats off a sandy beach; the bed falls to 4.5 m."""
    from orss.scene.recipes._grass import noise
    from orss.scene.recipes.ground import open_ground

    place = _Placing(0.08)
    rng = np.random.default_rng(seed)

    def slab(name: str, outline: list[list[float]], base: float, top: float, material: str,
             label: str) -> None:  # fmt: skip
        place.objects[name] = {
            "geometry": {
                "type": "extruded_polygon",
                "outer_m": outline,
                "base_m": base,
                "top_m": top,
            },
            "material": material,
            "semantic_class": label,
            "instance_id": len(place.objects) + 1,
        }

    def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    def deck(name: str, x0: float, y0: float, x1: float, y1: float, along_y: bool) -> None:
        """Planks with gaps across the walking direction, on two beams."""
        start, end = (y0, y1) if along_y else (x0, x1)
        for n in range(int((end - start) / 0.26)):
            a = start + 0.26 * n
            jut = float(rng.uniform(-0.03, 0.03))
            outline = (
                rect(x0 + jut, a, x1 + jut, a + 0.21)
                if along_y
                else rect(a, y0 + jut, a + 0.21, y1 + jut)
            )
            wood = f"timber_{int(rng.integers(3))}"
            slab(f"{name}_plank{n}", outline, 0.38, 0.45, wood, "other")
        for k, side in enumerate((0.08, 0.78)):
            beam = (
                rect(x0 + side * (x1 - x0), y0, x0 + (side + 0.14) * (x1 - x0), y1)
                if along_y
                else rect(x0, y0 + side * (y1 - y0), x1, y0 + (side + 0.14) * (y1 - y0))
            )
            slab(f"{name}_beam{k}", beam, 0.2, 0.38, "pile", "other")

    def post(name: str, x: float, y: float) -> None:
        turns = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        outline = [
            [round(x + 0.14 * float(np.cos(a)), 3), round(y + 0.14 * float(np.sin(a)), 3)]
            for a in turns
        ]
        slab(name, outline, -0.4, 0.95, "pile", "other")

    deck("pier", -1.2, -4, 1.2, 22, along_y=True)
    for k, y in enumerate((-3.9, 1, 8, 15, 21)):
        post(f"post_w{k}", -1.34, y)
        post(f"post_e{k}", 1.34, y)
    for k, y in enumerate((1, 8, 15)):
        deck(f"finger_w{k}", -9, y - 0.5, -1.2, y + 0.5, along_y=False)
        deck(f"finger_e{k}", 1.2, y - 0.5, 9, y + 0.5, along_y=False)
        for side, x in (("w", -9.15), ("e", 9.15)):
            post(f"post_{side}{k}_s", x, y - 0.4)
            post(f"post_{side}{k}_n", x, y + 0.4)
    boats = [
        ("boat_cabin_cruiser", -6.0, 4.4, 180),
        ("boat_runabout_wooden", 5.5, 4.3, 0),
        ("boat_fishing_small", -5.5, 11.5, 0),
        ("boat_motor_yacht", 7.6, 11.4, 0),
        ("boat_runabout_wooden", -5.0, -2.0, 190),
        ("boat_cabin_cruiser", 6.0, -2.4, 5),
    ]
    for i, (boat, x, y, heading) in enumerate(boats):
        # z = 0 is the model's waterline
        place.add(f"boat_{i}", boat, x, y, heading, "vehicle", z=0.0)
        place.objects[f"boat_{i}"]["floating"] = True  # no water inside a hull
    trees = ["broadleaf_tree_small", "broadleaf_tree_island", "conifer_fir_young"]
    spots = [
        (-17, 24),
        (-10, 29),
        (2, 30),
        (14, 27),
        (20, 31),
        (-23, 30),
        (9, 33),
        (-3, 34),
        (24, 24),
    ]
    for i, (x, y) in enumerate(spots):
        scale = 2.0 if i % 3 == 2 else float(rng.uniform(0.9, 1.2))
        place.add(f"tree_{i}", trees[i % 3], x, y, float(rng.uniform(0, 360)), "tree",
                  z=0.25, scale=scale)  # fmt: skip
    cars = [("suv_compact", -12, "car_white"), ("estate_midsize", -9, "car_blue"),
            ("pickup_extended_cab", 8, "car_red")]  # fmt: skip
    for i, (car, x, paint) in enumerate(cars):
        place.add(f"car_{i}", car, x, 37, 90, "vehicle", z=0.28, paint=paint)

    def shore(x: float, out: float = 0.0) -> float:
        """Where the water ends, or the line ``out`` metres out from it: smoother farther out."""
        wiggle = 1.6 * sin(x / 7.0) + 0.7 * sin(x / 2.9) + 0.18 * sin(x / 0.9 + 1.0)
        return 22.0 + wiggle * float(np.exp(-abs(out) / 7.0)) - out

    across = [float(x) for x in np.linspace(-32.0, 32.0, 129)]

    def inland(x: float) -> float:
        return shore(x) + 4.2 + 0.9 * sin(x / 4.3) + 0.35 * sin(x / 1.3)

    def band(name: str, low: Any, high: Any, top: float, material: str) -> None:
        outline = [[x, round(low(x), 2)] for x in across]
        outline += [[x, round(high(x), 2)] for x in reversed(across)]
        slab(name, outline, -0.2, top, material, "ground")
        place.objects[name]["slots"] = {"walls": "sand_wet"}  # walls cannot be layered

    band("wet_sand", shore, lambda x: shore(x) + 0.7 + 0.25 * sin(x / 2.1), 0.02, "sand_wet")
    band("beach", lambda x: shore(x) + 0.7 + 0.25 * sin(x / 2.1), inland, 0.028, "beach")
    band("land", inland, lambda x: 60.0, 0.045, "meadow")
    # beach grass in clumps where the sand ends
    for i in range(46):
        x = float(rng.uniform(-28, 28))
        for k in range(3):
            u, v = float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.7, 0.4))
            if abs(x + u) > 2.0:
                place.add(f"grass_{i}_{k}", "grass_tuft", x + u, inland(x + u) + v,
                          float(rng.uniform(0, 360)), "vegetation", z=0.02,
                          scale=float(rng.uniform(1.1, 1.9)))  # fmt: skip
    slab("path", rect(-30, 34, 30, 40), 0.25, 0.28, "paving", "road")

    # depth contours along the shore, close together so that the bed reads as a slope
    count = 62
    outs = [34.0 * (i / count) ** 1.6 for i in range(count + 1)]
    zones = []
    for i, (near, far) in enumerate(pairwise(outs)):
        depth = round(0.02 + 4.5 * (0.5 * (near + far) / 34.0) ** 1.25, 3)
        outline = [[x, round(shore(x, near), 2)] for x in across[::2]]
        outline += [[x, round(shore(x, far), 2)] for x in reversed(across[::2])]
        material = "sand_wet" if i < 5 else "sand_damp" if i < 12 else "sand"
        zones.append({"depth_m": depth, "material": material, "areas": [{"outer_m": outline}]})

    verge = open_ground(place.use, "lawn", 0.2, season="summer", seed=seed, size_m=20.0)

    def spectrum(blue: float, red: float) -> dict[str, Any]:
        table = {"type": "tabulated", "wavelength_nm": [350.0, 450.0, 650.0, 2600.0]}
        return {"reflectance": table | {"values": [blue, blue, red, red]}}

    document = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40, "solar_azimuth_deg": 215},
        "ground": {"material": "meadow", "semantic_class": "ground"},
        "water": {
            "preset": "pure_water",
            "level_m": 0.0,
            "bottom": {"depth": 6.0, "material": "bed", "zones": zones},
        },
        "materials": {
            "timber_0": spectrum(0.13, 0.19),  # grey-brown boards
            "timber_1": spectrum(0.17, 0.23),
            "timber_2": spectrum(0.10, 0.17),
            "pile": {"reflectance": 0.08},
            "sand": {"reflectance": {"type": "class", "class": "sand.dry"}},
            "sand_wet": spectrum(0.095, 0.195),
            "sand_damp": spectrum(0.125, 0.25),
            "sand_dry": spectrum(0.15, 0.29),
            "sand_shade": spectrum(0.12, 0.23),
            "sand_pale": spectrum(0.19, 0.34),
            "beach": {
                "type": "layered",
                "base": {"material": "sand_dry"},
                "layers": [
                    noise("drifts", "sand_shade", 0.35, [2.5, 0.8], softness=1.0),
                    noise("shells", "sand_pale", 0.2, [0.6, 0.2], softness=1.0),
                    noise("grain", "sand_shade", 0.3, [0.2, 0.1], softness=0.6),
                ],
                "area": {"type": "rectangle", "center_m": [0.0, 25.0], "size_m": [80.0, 20.0]},
            },
            "bed": {"reflectance": {"type": "class", "class": "soil.dry.loam"}},
            "meadow": {
                "type": "layered",
                "base": verge.ramp,
                "layers": [verge.grain("leaves")],
                "area": {"type": "rectangle", "center_m": [0.0, 40.0], "size_m": [130.0, 50.0]},
            },
            "paving": {"reflectance": 0.18},
        },
        "objects": place.objects,
    }
    folder.mkdir(parents=True, exist_ok=True)
    place.write(document, folder)


# ------------------------------------------------------------------------------- the foothills


#: the scene's origin, at the foot of the hills west of Boulder, Colorado
FOOTHILLS_ORIGIN = (39.9870, -105.2865)


def foothills(folder: Path, elevation: Path, seed: int = 5) -> None:
    """Pine woods on the slopes of ``elevation`` (a USGS 3DEP tile), houses at their foot."""
    from orss.scene.recipes.ground import open_ground

    place = _Placing(0.3)
    rng = np.random.default_rng(seed)
    houses = ["farmhouse_american", "rural_two_storey_house", "rural_bungalow",
              "farmhouse_american", "wooden_hall_porch"]  # fmt: skip
    cars = ["suv_compact", "pickup_extended_cab", "suv_large", "hatchback_compact"]
    paints = ["car_white", "car_silver", "car_red", "car_blue", "car_black"]
    spots = [
        (60, -90, 10),
        (85, -50, 100),
        (55, -10, 185),
        (95, 20, 95),
        (70, 60, 5),
        (105, 95, 80),
        (130, -20, 275),
        (135, 55, 185),
        (40, 105, 15),
        (120, -85, 100),
    ]
    for k, (x, y, heading) in enumerate(spots):
        place.add(f"house_{k}", houses[k % len(houses)], x, y, heading, "building")
        turn = radians(heading)
        place.add(f"car_{k}", cars[int(rng.integers(len(cars)))], x + 13 * cos(turn),
                  y + 13 * sin(turn), heading + 90, "vehicle",
                  paint=paints[int(rng.integers(len(paints)))])  # fmt: skip
    choices = []
    for asset_id, weight in (("conifer_fir_young", 8.0), ("broadleaf_tree_small", 1.2),
                             ("broadleaf_tree_island", 0.6)):  # fmt: skip
        entry = place.entry(asset_id, (0.0, 0.0, 0.0), 0.0, "tree")
        del entry["transform"]
        choices.append(entry | {"weight": weight})

    def woods(count: int, region: dict[str, Any], seed: int, spacing: float,
              scale: tuple[float, float]) -> dict[str, Any]:  # fmt: skip
        return {
            "count": count,
            "region": region,
            "min_spacing_m": spacing,
            "rotation_deg": [0, 360],
            "scale": list(scale),
            "seed": seed,
            "choices": choices,
        }

    scatter: dict[str, Any] = {}
    patches = [
        (-160, -20, 150, 170, 1500),
        (-300, 190, 170, 150, 1300),
        (-330, -220, 170, 140, 1300),
        (-460, 20, 120, 120, 600),
        (-90, 270, 100, 80, 350),
        (-100, -290, 110, 80, 350),
        (30, 150, 70, 60, 120),
        (-40, -120, 50, 60, 90),
    ]
    for k, (cx, cy, rx, ry, count) in enumerate(patches):
        angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        stretch = 1 + 0.35 * np.random.default_rng(20 + k).uniform(-1, 1, 14)
        corners = [
            [round(float(cx + rx * r * np.cos(a)), 1), round(float(cy + ry * r * np.sin(a)), 1)]
            for a, r in zip(angles, stretch, strict=True)
        ]
        region = {"type": "polygon", "vertices_m": corners}
        scatter[f"wood_{k}"] = woods(count, region, 20 + k, 4.5, (1.8, 3.4))
    whole = {"type": "rectangle", "center_m": [-80, 0], "size_m": [700, 700]}
    scatter["singles"] = woods(700, whole, 9, 9.0, (1.0, 2.4))

    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(elevation, folder / "dem.tif")
    latitude, longitude = FOOTHILLS_ORIGIN
    hill = open_ground(place.use, "meadow", 0.8, season="summer", seed=seed, size_m=300.0)
    document = {
        "kind": "scene",
        "schema_version": 0,
        "origin": {"latitude_deg": latitude, "longitude_deg": longitude},
        "sun": {"type": "angles", "solar_zenith_deg": 68, "solar_azimuth_deg": 150},
        "ground": {
            "type": "terrain",
            "material": "meadow",
            "elevation": {
                "path": "dem.tif",
                "sha256": hashlib.sha256((folder / "dem.tif").read_bytes()).hexdigest(),
                "vertical_datum": "NAVD88",
                "unit": "m",
                "credit": "usgs-3dep",
            },
        },
        "materials": {
            "meadow": {
                "type": "layered",
                "base": hill.ramp,
                "layers": [],
                "area": {"type": "rectangle", "center_m": [-80, 0], "size_m": [1200, 1200]},
            }
        },
        "objects": place.objects,
        "scatter": scatter,
    }
    place.write(document, folder, extra=choices)
