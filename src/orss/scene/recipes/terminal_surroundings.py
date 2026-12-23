"""What lies around the container terminal: sea, shore, roads, yards, rough grass and trees.

Flat surfaces and a sparse planting of the library's trees, so that a satellite sensor's frame
does not end at the terminal's fence. Every size and share is chosen, not surveyed.
"""

import math
from dataclasses import dataclass

from orss.scene.recipes._common import Document, Materials, stream

Bounds = tuple[float, float, float, float]
"""West, south, east and north in metres."""

ROAD_X_M = 156.0
"""x of the road that leaves the gate northwards."""
CROSS_ROAD_M = 260.0
"""How far north of the road along the fence the second road runs."""
MAX_TREES = 350


@dataclass(frozen=True)
class Land:
    """The plan of the land around the terminal."""

    regions: tuple[Bounds, ...]
    """Rough ground: west of the terminal, east of it and north of the road."""
    yards: tuple[Bounds, ...]
    roads: tuple[Bounds, ...]


def overlaps(a: Bounds, b: Bounds) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def land_plan(
    seed: int,
    far_m: float,
    half_m: float,
    quay_m: float,
    fence_m: float,
    road_m: tuple[float, float],
) -> Land:
    """Where the yards and roads lie ``far_m`` beyond a terminal ``half_m`` to either side."""
    rng = stream(seed, "surroundings")
    south, north = road_m
    wide, top = half_m + far_m, fence_m + far_m
    regions = (
        (-wide, quay_m, -half_m, south - 4.0),
        (half_m, quay_m, wide, south - 4.0),
        (-wide, north + 8.0, wide, max(top, north + 8.5)),
    )
    cross = north + CROSS_ROAD_M
    roads: list[Bounds] = [(ROAD_X_M - 7.0, fence_m, ROAD_X_M + 7.0, south)]
    if top > north:
        roads.append((ROAD_X_M - 4.0, north, ROAD_X_M + 4.0, top))
    if top > cross + 8.0:
        roads.append((-wide, cross, wide, cross + 8.0))
    yards: list[Bounds] = []
    for _ in range(400):
        region = regions[int(rng.integers(len(regions)))]
        width, depth = float(rng.uniform(45, 150)), float(rng.uniform(35, 110))
        if region[2] - region[0] < width + 20 or region[3] - region[1] < depth + 20:
            continue
        x = float(rng.uniform(region[0] + 10, region[2] - width - 10))
        # the shore strip stays clear of yards
        low = max(region[1] + 10, quay_m + 45.0)
        if region[3] - depth - 10 <= low:
            continue
        y = float(rng.uniform(low, region[3] - depth - 10))
        box = (round(x, 1), round(y, 1), round(x + width, 1), round(y + depth, 1))
        clear = (box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8)
        if not any(overlaps(clear, other) for other in (*yards, *roads)):
            yards.append(box)
        if len(yards) >= round(far_m / 40):
            break
    return Land(regions, tuple(yards), tuple(roads))


def trees(seed: int, land: Land, room: int) -> list[tuple[float, float, float, float]]:
    """(x, y, turn in degrees, scale) of at most ``room`` trees, in loose groups on rough ground."""
    rng = stream(seed, "surroundings_trees")
    found: list[tuple[float, float, float, float]] = []
    taken = [*land.yards, *land.roads]
    areas = [max(0.0, (r[2] - r[0]) * (r[3] - r[1])) for r in land.regions]
    total = sum(areas)
    if total <= 0:
        return found
    wanted = min(room, MAX_TREES, int(total / 2500))
    for _ in range(20 * wanted):
        if len(found) >= wanted:
            break
        region = land.regions[int(rng.choice(len(areas), p=[a / total for a in areas]))]
        cx = float(rng.uniform(region[0], region[2]))
        cy = float(rng.uniform(region[1], region[3]))
        for _member in range(int(rng.integers(1, 10))):
            x = cx + float(rng.normal(0.0, 12.0))
            y = cy + float(rng.normal(0.0, 12.0))
            crown = (x - 5.0, y - 5.0, x + 5.0, y + 5.0)
            inside = any(r[0] + 5 < x < r[2] - 5 and r[1] + 30 < y < r[3] - 5 for r in land.regions)
            apart = all(math.hypot(x - a, y - b) > 6.0 for a, b, _, _ in found)
            if (
                inside
                and apart
                and len(found) < wanted
                and not any(overlaps(crown, t) for t in taken)
            ):
                turn, scale = float(rng.uniform(0, 360)), float(rng.uniform(0.75, 1.25))
                found.append((round(x, 2), round(y, 2), round(turn, 1), round(scale, 3)))
    return found


def rectangles(boxes: tuple[Bounds, ...] | list[Bounds]) -> Document:
    """A mask of the inside of rectangles."""
    return {
        "type": "inside_areas",
        "areas": [{"outer_m": [[w, s], [e, s], [e, n], [w, n]]} for w, s, e, n in boxes],
    }


def surfaces(
    land: Land, use: Materials, far_m: float, half_m: float, quay_m: float
) -> list[Document]:
    """The ground layers of the land around the terminal, to lie under the terminal's own."""
    wide = half_m + far_m

    def noise(name: str, material: str, boxes: list[Bounds] | tuple[Bounds, ...], *,
              coverage: float = 1.0, scales: tuple[float, ...] = (1.0,), cv: float = 0.0,
              label: str | None = None) -> Document:  # fmt: skip
        layer: Document = {"type": "noise", "name": name, "material": material,
                           "coverage": coverage, "scales_m": list(scales), "softness": 1.0,
                           "masks": [rectangles(boxes)]}  # fmt: skip
        if cv:
            layer["brightness"] = {"cv": cv, "scales_m": [18.0, 4.0, 0.8]}
        if label:
            layer["semantic_class"] = label
        return layer

    layers = [
        noise("far_grass", use("grass_thin"), land.regions, cv=0.12, label="vegetation"),
        noise("far_worn", use.tone("worn_ground", "grass_thin", "dirt", 0.7), land.regions,
              coverage=0.3, scales=(60.0, 14.0, 3.0), cv=0.1),
        # the shore: a plain quay to the west, a bank of broken rock to the east
        noise("far_quay", use("concrete"), [(-wide, quay_m, -half_m, quay_m + 24.0)], cv=0.05,
              label="ground"),
        noise("far_bank", use.tone("riprap", "concrete", "asphalt_dark", 0.5),
              [(half_m, quay_m, wide, quay_m + 9.0)], cv=0.35, label="ground"),
    ]  # fmt: skip
    for n, material in enumerate(("concrete", "asphalt_pale")):
        boxes = land.yards[n::2]
        if not boxes:
            continue
        role = (
            use("concrete")
            if material == "concrete"
            else use.tone("asphalt_pale", "asphalt_aged", "concrete", 0.45)
        )
        layers.append(noise(f"far_yards_{n}", role, boxes, cv=0.1, label="ground"))
    layers.append(noise("far_roads", use("asphalt_dark"), land.roads, cv=0.05, label="road"))
    return layers
