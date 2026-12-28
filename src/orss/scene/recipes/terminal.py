"""``container_terminal``: a quay, stacked containers, lanes, cranes, a gate and a depot.

Layout in metres (x east, y north, centred on the origin), about 420 by 250:

* y -139 to -105: water, a narrow strip (it is an opaque surface, not water optics), with a
  berth from x -172 to 62 where a container ship of 228 by 32 m lies, if the library has it;
* y -105 to -59: the quay apron with mobile harbour cranes and the quay road;
* y -52 to 56: the stacking yard, four rows of three blocks with driving aisles between;
* y 58 to 66: the perimeter road; north of it the depot (warehouse, offices, staff parking,
  gate lanes) behind a chain-link fence, with an empty trailer park east of the gate.

Containers stand in 40 ft bays, one box or two 20 ft boxes end to end, stacked up to four
high. Heights, gaps, colours and wear are drawn from the seed, with neighbours alike, as
stacks of one owner are. Every size and share here is chosen, not surveyed: the layout is that
of a small yard worked by lift trucks, as seen on aerial photographs, and no particular port.

Without an asset library every object is a box of the asset's size.
"""

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Literal, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from orss.scene.recipes._common import (
    Document,
    Materials,
    RecipeParams,
    curve,
    description,
    mm,
    parse,
    stream,
    xy,
)
from orss.scene.recipes._place import (
    matching,
    mesh_object,
    metadata,
    road_label,
    shapes_note,
    stretch_note,
)
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.terminal_plan import (
    BAY_GAP_M,
    BAY_M,
    QUAY_EDGE_M,
    ROW_PITCH_M,
    SHIP,
    SHIP_GENERAL,
    SHIP_TANKER,
    STANDARD,
    TERMINAL_SITES,
    Plan,
    terminal_plan,
)
from orss.scene.recipes.terminal_surroundings import (
    MAX_TREES,
    QUAY_RUN_M,
    ROAD_X_M,
    hedge_runs,
    hedges,
    land_plan,
    polygons,
    roof_material,
    sea_outlines,
    shore_y,
    trees,
    yard_items,
)
from orss.scene.recipes.terminal_surroundings import surfaces as far_surfaces

WIDTH_M = 424.0
WATER_SOUTH_M, APRON_NORTH_M = -139.0, -58.0
BERTH_M = (-172.0, 62.0)
"""x of the berth where the container ship is moored in the standard plan. No small craft share
the water."""
SHIP_M = (STANDARD.ship_x_m, STANDARD.ship_y_m)
"""Centre of the moored ship in the standard plan, which lies bow east."""
TRAILER = "trailer_semi_reefer"
#: The ship's cargo bays, from its manifest: x, floor above the water, rows across, most tiers.
CARGO_BAYS = (
    (-107.11, 10.45, 12, 5), (-94.65, 10.45, 13, 5), (-82.22, 10.45, 13, 5),
    (-69.79, 10.45, 13, 5), (-57.37, 10.45, 13, 5), (-44.94, 10.45, 13, 5),
    (-32.51, 10.45, 13, 5), (-0.89, 10.45, 13, 5), (11.54, 10.45, 13, 4),
    (23.97, 10.45, 13, 4), (36.4, 10.45, 13, 4), (48.83, 10.45, 13, 4),
    (61.25, 10.45, 13, 3), (73.67, 10.45, 13, 3), (86.07, 10.45, 13, 3),
    (98.14, 11.05, 9, 3),
)  # fmt: skip
CARGO_ROW_PITCH_M = 2.48
TREE_PIXEL_M = 1.0
"""The pixel trees are chosen and detailed for, so that their coarse level is used."""
PUBLIC_ROAD_M = (127.0, 135.0)
"""South and north edges of the road beyond the fence."""
QUAY_ROAD_M = -63.0
FENCE_NORTH_M = 123.0
FENCE_SIDE_M = 212.0
CONTAINER_HEIGHT_M = 2.591
BAYS, ROWS, COLUMNS = STANDARD.bays, STANDARD.rows, STANDARD.columns
CROSS_AISLE_M = STANDARD.cross_aisle_m
BLOCK_LENGTH_M = STANDARD.block_length_m
BLOCK_DEPTH_M = STANDARD.block_depth_m
BLOCK_SOUTH_M = STANDARD.block_south_m
AISLES_M = STANDARD.aisles_m
NORTH_ROAD_M = 62.0
GATE_LANES_M = (150.0, 156.0, 162.0)
CRANES_M = STANDARD.cranes_x_m
WAREHOUSE_BAYS = 4
#: How far each bay's roof has weathered towards dirt (chosen).
ROOF_WEATHER = (0.05, 0.3, 0.14, 0.22)
"""x of the mobile cranes; their boom reaches over the water."""
CRANE_Y_M = -97.0
CRANE_TIP_Y_M = -127.0
"""How far south the mobile cranes reach."""

#: Container paints and how often each occurs (chosen).
CONTAINER_COLOURS = (
    ("red", 0.20), ("brown", 0.20), ("blue", 0.25), ("green", 0.11),
    ("grey", 0.10), ("white", 0.07), ("yellow", 0.05), ("black", 0.02),
)  # fmt: skip
#: Wear of a box: name, the role its paint moves towards, the share and the brightness factor.
_WEAR = (
    ("fresh", "dirt", 0.04, 1.0),
    ("faded", "dirt", 0.22, 1.12),
    ("rusty", "car_brown", 0.5, 0.9),
)
_CARS = (
    "hatchback_city", "hatchback_compact", "hatchback_supermini", "saloon_compact",
    "saloon_midsize", "estate_midsize", "suv_compact", "suv_large", "mpv_large",
    "pickup_extended_cab",
)  # fmt: skip
_TRUCKS = (
    "truck_box_cabover", "truck_box_cabover_deflector", "truck_recovery_flatbed",
    "truck_utility_service_body", "truck_service_pickup", "van_full_size", "van_panel_large",
)  # fmt: skip
TRAILER_M = (13.9, 2.55)
"""Length and width of the library's semi-trailer that :attr:`Yard.trailer_slots` leave room for."""
#: The trailer park east of the gate: x of the first bay, y of the row, bay pitch and number.
TRAILER_PARK = (173.5, 90.0, 3.8, 10)
#: Length, width and height in metres of what stands in when there is no library.
_SIZES: Mapping[str, tuple[float, float, float]] = {
    SHIP: (228.4, 32.2, 42.3),
    SHIP_GENERAL: (127.07, 19.26, 39.75),
    SHIP_TANKER: (274.99, 44.87, 62.39),
    TRAILER: (13.9, 2.55, 4.01),
    "iso_container_20ft": (6.058, 2.438, 2.591),
    "iso_container_40ft": (12.192, 2.438, 2.591),
    "harbour_crane_mobile": (55.85, 12.19, 48.37),
    "portal_crane_yard": (20.95, 9.43, 18.6),
    "warehouse_metal_roof": (13.36, 33.82, 11.12),
    "office_cabin_portable": (5.81, 11.29, 3.93),
    "forklift_counterbalance": (3.48, 1.16, 2.14),
    "wooden_pallet": (1.14, 1.14, 0.1385),
    "street_lamp_two_arm": (3.86, 3.28, 8.0),
    "fence_chainlink_panel": (2.13, 0.15, 2.52),
    "road_barrier_concrete": (1.55, 0.64, 0.835),
    **dict.fromkeys(_CARS, (4.6, 1.9, 1.5)),
    **dict.fromkeys(_TRUCKS, (6.2, 2.6, 2.9)),
}


class ContainerTerminalParams(RecipeParams):
    """Parameters of :func:`container_terminal`."""

    fill: float = Field(
        default=0.8, ge=0, le=1, description="Share of the yard's bays that hold containers."
    )
    max_tiers: int = Field(default=4, ge=1, le=4, description="Containers stacked at most.")
    traffic: float = Field(
        default=1.0, ge=0, le=2, description="Trucks, cars and fork-lifts relative to usual."
    )
    ship: bool = Field(default=True, description="Whether the container ship lies at the berth.")
    surroundings_m: float = Field(
        default=0.0,
        ge=0,
        le=700,
        description="How far shore, fields, works, roads and trees reach beyond the terminal "
        "on each side: 0 (the terminal alone) or 200 to 700; 600 fills the frame of a 5 m "
        "satellite sensor. Fields have tramlines and furrows seen from about 0.5 m.",
    )
    pixel_m: float = Field(
        default=0.2,
        ge=0.01,
        le=10,
        description="The ground pixel the scene is meant for; up to 0.15 m the library's finer "
        "level of detail is used, which makes larger files.",
    )

    layout: Literal["standard", "varied"] = Field(
        default="standard",
        description="'standard': one plan, whatever the seed. 'varied': the block grid, aisles, "
        "ship (model, place and heading), cranes, warehouse and staff car park follow the seed.",
    )
    site: int | None = Field(
        default=None,
        ge=0,
        lt=len(TERMINAL_SITES),
        description="With layout 'varied': which block grid (columns, bays, rows of blocks and "
        "of containers) the yard has; default drawn from the seed.",
    )
    sea_m: float = Field(
        default=0.0,
        ge=0,
        le=20000,
        description="Water beyond the usual sea, south and to the sides, for a camera that sees "
        "further than the scene.",
    )

    @model_validator(mode="after")
    def _site_of_a_varied_plan(self) -> Self:
        if self.site is not None and self.layout != "varied":
            raise ValueError("site needs layout 'varied'")
        return self

    @field_validator("surroundings_m")
    @classmethod
    def _wide_enough(cls, value: float) -> float:
        if 0 < value < 200:
            raise ValueError("give 0 (no surroundings) or 200 to 700")
        return value


@dataclass(frozen=True)
class Placement:
    """One object: which asset, where (metres, degrees anticlockwise from +x) and in what paint."""

    asset: str
    x: float
    y: float
    heading_deg: float
    label: str
    z: float = 0.0
    paint: str | None = None
    """A material role, or a container's ``(colour, wear)`` written ``colour/wear``."""


@dataclass
class Yard:
    """The places of a terminal, and the block outlines for the ground."""

    plan: Plan = STANDARD
    have: frozenset[str] | None = None
    """The library's asset ids; ``None`` without a library, when boxes stand in."""
    placements: list[Placement] = field(default_factory=list)
    blocks: list[tuple[float, float, float, float]] = field(default_factory=list)
    trailer_slots: list[tuple[float, float, float]] = field(default_factory=list)

    def present(self, assets: tuple[str, ...]) -> tuple[str, ...]:
        """The ones the library has: without a library, all of them."""
        return assets if self.have is None else tuple(a for a in assets if a in self.have)

    def add(self, asset: str, x: float, y: float, heading_deg: float, label: str,
            z: float = 0.0, paint: str | None = None) -> None:  # fmt: skip
        self.placements.append(Placement(asset, x, y, heading_deg, label, z, paint))


def _choose(rng: np.random.Generator, weighted: tuple[tuple[str, float], ...]) -> str:
    weights = np.array([w for _, w in weighted])
    return weighted[int(rng.choice(len(weighted), p=weights / weights.sum()))][0]


def _wear(rng: np.random.Generator, condition: float) -> str:
    faded, rusty = curve(condition, 0.35, 0.45, 0.05), curve(condition, 0.15, 0.4, 0.0)
    return str(rng.choice(["fresh", "faded", "rusty"], p=[1 - faded - rusty, faded, rusty]))


def _plan_of(params: ContainerTerminalParams, have: Collection[str] | None) -> Plan:
    if params.layout == "standard":
        return STANDARD
    return terminal_plan(params.seed, params.site, have)


def _stacks(yard: Yard, params: ContainerTerminalParams) -> None:
    rng = stream(params.seed, "stacks")
    plan = yard.plan
    for south in plan.block_south_m:
        for column in range(plan.columns):
            west = plan.column_x_m(column)
            yard.blocks.append(
                (west, south, west + plan.block_length_m, south + plan.block_depth_m)
            )
            share = params.fill * float(rng.uniform(0.6, 1.2))
            mean = float(rng.uniform(0.45, 1.0)) * params.max_tiers
            colour = _choose(rng, CONTAINER_COLOURS)
            for row in range(plan.rows):
                y = south + 0.3 + 1.219 + row * ROW_PITCH_M
                level = mean
                for bay in range(plan.bays):
                    x = west + BAY_M / 2 + bay * (BAY_M + BAY_GAP_M)
                    level += 0.5 * (mean - level) + float(rng.normal(0.0, 0.8))
                    if rng.random() > share:
                        continue
                    high = int(np.clip(round(level), 1, params.max_tiers))
                    twenties = rng.random() < 0.3
                    for end in (-1, 1) if twenties else (0,):
                        asset = f"iso_container_{'20' if twenties else '40'}ft"
                        own = high - int(rng.random() < 0.3) if twenties else high
                        for tier in range(own):
                            if rng.random() > 0.5:  # boxes of one owner stand together
                                colour = _choose(rng, CONTAINER_COLOURS)
                            yard.add(
                                asset,
                                x + end * 3.067 + float(rng.normal(0.0, 0.015)),
                                y + float(rng.normal(0.0, 0.03)),
                                180.0 * int(rng.integers(2)) + float(rng.normal(0.0, 0.15)),
                                "container",
                                z=tier * CONTAINER_HEIGHT_M,
                                paint=f"{colour}/{_wear(rng, params.condition)}",
                            )


def _quay(yard: Yard, params: ContainerTerminalParams) -> None:
    rng = stream(params.seed, "quay")
    trucks = yard.present(_TRUCKS)
    for x in yard.plan.cranes_x_m:
        yard.add("harbour_crane_mobile", x, CRANE_Y_M, 270.0 + float(rng.normal(0.0, 3.0)), "crane")
    for x in np.arange(-195.0, 200.0, 26.0):
        if trucks and rng.random() < 0.35 * params.traffic:
            truck = str(rng.choice(trucks))
            heading = 0.0 if rng.random() < 0.7 else 180.0
            paint = _choose(rng, (("white", 0.6), ("silver", 0.15), ("blue", 0.15), ("red", 0.1)))
            yard.add(truck, float(x) + float(rng.uniform(-6, 6)), QUAY_ROAD_M, heading,
                     road_label(truck), paint=f"car_{paint}")  # fmt: skip


def _set_down(yard: Yard, params: ContainerTerminalParams) -> None:
    """Boxes a crane has set on the apron, and a truck or two waiting by them."""
    rng = stream(params.seed, "set_down")
    heavy = yard.present(_TRUCKS[:3]) or yard.present(_TRUCKS)
    for crane_x in yard.plan.cranes_x_m:
        for side, share in ((1.0, 0.85), (-1.0, 0.4)):
            for row in range(3):
                if rng.random() > share * min(1.0, 1.25 * params.fill):
                    continue
                x = crane_x + side * 17.0 + float(rng.normal(0.0, 0.8))
                y = -96.0 + 3.6 * row + float(rng.normal(0.0, 0.15))
                heading = float(rng.normal(0.0, 1.5))
                for tier in range(min(params.max_tiers, 2 if rng.random() < 0.25 else 1)):
                    colour = _choose(rng, CONTAINER_COLOURS)
                    yard.add("iso_container_40ft", x, y, heading, "container",
                             z=tier * CONTAINER_HEIGHT_M,
                             paint=f"{colour}/{_wear(rng, params.condition)}")  # fmt: skip
        if heavy and rng.random() < 0.8 * params.traffic:
            truck = str(rng.choice(heavy))
            yard.add(truck, crane_x + 16.0 + float(rng.uniform(-6, 6)), -80.0,
                     float(rng.normal(0.0, 3.0)), road_label(truck),
                     paint="car_white")  # fmt: skip


def _traffic(yard: Yard, params: ContainerTerminalParams) -> None:
    rng = stream(params.seed, "traffic")
    paints = (("white", 0.55), ("silver", 0.15), ("blue", 0.12), ("red", 0.08), ("grey", 0.1))
    trucks = yard.present(_TRUCKS)
    lifts = bool(yard.present(("forklift_counterbalance",)))
    heavy = yard.present(_TRUCKS[:3]) or trucks
    for y in yard.plan.aisles_m:
        for x in np.arange(-190.0, 200.0, 38.0):
            x += float(rng.uniform(-8, 8))
            near = min((abs(x - c) for c in yard.plan.cross_x_m), default=math.inf)
            if near < 12.0 or rng.random() > 0.3 * params.traffic:
                continue
            lift = rng.random() < 0.3 and lifts
            if not (lift or trucks):
                continue
            asset = "forklift_counterbalance" if lift else str(rng.choice(trucks))
            side = -1.0 if rng.random() < 0.5 else 1.0
            heading = (0.0 if side < 0 else 180.0) + float(rng.normal(0.0, 1.5))
            paint = "car_yellow" if lift else f"car_{_choose(rng, paints)}"
            yard.add(asset, float(x), y + side * 3.0, heading, road_label(asset),
                     paint=paint)  # fmt: skip
    # the queue at the gate
    for lane in GATE_LANES_M:
        y = 71.0 + float(rng.uniform(0.0, 4.0))
        while heavy and rng.random() < 0.85 * min(params.traffic, 1.2):
            truck = str(rng.choice(heavy))
            length = _length_m(truck)
            if y + length + TRAILER_M[0] > FENCE_NORTH_M - 1.0:
                break
            yard.add(truck, lane + float(rng.normal(0.0, 0.2)), y + length / 2,
                     270.0 + float(rng.normal(0.0, 1.0)), road_label(truck),
                     paint=f"car_{_choose(rng, paints)}")  # fmt: skip
            y += length + TRAILER_M[0] + float(rng.uniform(1.5, 3.0))


def _depot(yard: Yard, params: ContainerTerminalParams) -> None:
    rng = stream(params.seed, "depot")
    plan = yard.plan
    for n in range(plan.warehouse_bays):  # one shed, each bay's roof weathered its own way
        yard.add("warehouse_metal_roof", plan.warehouse_x_m + 13.4 * n, 96.0, 0.0, "building",
                 paint=f"roof_{n % len(ROOF_WEATHER)}")  # fmt: skip
    for n in range(4):
        yard.add("office_cabin_portable", 118.0 + 7.2 * n, 103.0, 0.0, "building",
                 paint="car_white")  # fmt: skip
    yard.add("portal_crane_yard", plan.portal_x_m, 92.0, float(rng.normal(0.0, 1.0)), "crane")
    for x in plan.pallet_x_m:  # pallet stacks beside the warehouse
        for y in np.arange(82.0, 109.0, 2.2):
            if rng.random() < 0.65:
                for tier in range(int(rng.integers(1, 9))):
                    yard.add("wooden_pallet", x + float(rng.normal(0, 0.03)),
                             float(y) + float(rng.normal(0, 0.03)),
                             float(rng.normal(0.0, 2.0)), "pallet", z=0.1385 * tier)  # fmt: skip
    for n in range(4):
        if yard.present(("forklift_counterbalance",)) and rng.random() < 0.8 * params.traffic:
            yard.add("forklift_counterbalance",
                     plan.forklift_x_m + float(rng.uniform(-2, 2)), 82.0 + 8.0 * n,
                     float(rng.uniform(0, 360)), "vehicle", paint="car_yellow")  # fmt: skip
    paints = (("white", 0.3), ("black", 0.2), ("grey", 0.2), ("silver", 0.15), ("blue", 0.1),
              ("red", 0.05))  # fmt: skip
    cars = yard.present(_CARS)
    for y, heading in ((79.0, 90.0), (90.0, 270.0), (96.0, 90.0), (112.0, 270.0)):
        for bay in range(plan.parking_bays):
            if cars and rng.random() < 0.6 * min(params.traffic, 1.5):
                yard.add(str(rng.choice(cars)),
                         plan.parking_x_m + 2.6 * bay + float(rng.normal(0, 0.08)),
                         y + float(rng.normal(0, 0.15)),
                         heading + float(rng.normal(0.0, 1.5)), "vehicle",
                         paint=f"car_{_choose(rng, paints)}")  # fmt: skip
    for x in np.arange(-195.0, 200.0, 39.0):
        if all(abs(x - lane) > 9.0 for lane in GATE_LANES_M):
            yard.add("street_lamp_two_arm", float(x), 68.5, 90.0, "lamp")
    for x in plan.cross_x_m:
        for y in (-37.0, 23.0):
            yard.add("street_lamp_two_arm", x, y, 0.0, "lamp")
    for x in (147.0, 153.0, 159.0, 165.0):
        for y in np.arange(72.0, 108.0, 1.7):
            yard.add("road_barrier_concrete", x, float(y), 90.0 + float(rng.normal(0, 1.0)),
                     "barrier")  # fmt: skip


def _fence(yard: Yard) -> None:
    step = 2.14
    for x in np.arange(-FENCE_SIDE_M + 1.1, FENCE_SIDE_M - 1.0, step):
        if not 145.0 < x < 167.0:  # the gate
            yard.add("fence_chainlink_panel", float(x), FENCE_NORTH_M, 0.0, "fence")
    for x in (-FENCE_SIDE_M, FENCE_SIDE_M):
        for y in np.arange(APRON_NORTH_M, FENCE_NORTH_M - 1.1, step):
            yard.add("fence_chainlink_panel", x, float(y) + 0.5, 90.0, "fence")


def _cargo(yard: Yard, params: ContainerTerminalParams) -> None:
    """The ship and, on the container ship, the boxes on its hatches; heights differ by bay
    and by row."""
    rng = stream(params.seed, "cargo")
    plan = yard.plan
    assert plan.ship is not None  # noqa: S101 - asked for only if one can moor
    x0, y0 = plan.ship_x_m, plan.ship_y_m
    yard.add(plan.ship, x0, y0, plan.ship_heading_deg, "ship")
    if plan.ship != SHIP:
        return
    ahead = -1.0 if plan.ship_heading_deg else 1.0  # bays are counted from the stern
    colour = _choose(rng, CONTAINER_COLOURS)
    for bay_x, floor_m, rows, tiers in CARGO_BAYS:
        level = float(rng.uniform(0.55, 1.0)) * tiers
        height = level
        for row in range(rows):
            y = y0 + (row - (rows - 1) / 2) * CARGO_ROW_PITCH_M
            height += 0.6 * (level - height) + float(rng.normal(0.0, 0.6))
            if rng.random() > min(1.0, 1.15 * params.fill):
                continue
            twenties = rng.random() < 0.2
            for end in (-1, 1) if twenties else (0,):
                x = x0 + ahead * bay_x + end * 3.06
                high = int(np.clip(round(height), 1, tiers))
                # a crane's hook hangs over the near rows: the bay it works holds one tier there
                reach_m = 6.1 + (3.1 if twenties else 6.1) + 0.3
                nearest = min((abs(x - at) for at in plan.cranes_x_m), default=math.inf)
                if y + 1.22 > CRANE_TIP_Y_M and nearest < reach_m:
                    high = 1
                for tier in range(high):
                    if rng.random() > 0.6:  # boxes of one owner stand together
                        colour = _choose(rng, CONTAINER_COLOURS)
                    yard.add(
                        f"iso_container_{'20' if twenties else '40'}ft",
                        x,
                        y,
                        180.0 * int(rng.integers(2)),
                        "container",
                        z=floor_m + tier * CONTAINER_HEIGHT_M,
                        paint=f"{colour}/{_wear(rng, params.condition)}",
                    )


def _trailers(yard: Yard, params: ContainerTerminalParams) -> None:
    """Trailers standing in some bays of the trailer park."""
    rng = stream(params.seed, "trailers")
    paints = (("white", 0.6), ("silver", 0.2), ("blue", 0.1), ("grey", 0.1))
    for x, y, heading in yard.trailer_slots[: TRAILER_PARK[3]]:
        if rng.random() < 0.65:
            x += float(rng.normal(0.0, 0.1))
            heading += float(rng.normal(0.0, 0.8))
            yard.add(TRAILER, x, y, heading, "truck", paint=f"car_{_choose(rng, paints)}")


def _length_m(truck: str) -> float:
    """Room a road vehicle takes along its lane, generous for the library's models."""
    return 9.0 if truck == "truck_recovery_flatbed" else 6.6


def footprint(
    x: float, y: float, heading_deg: float, length_m: float, width_m: float
) -> tuple[float, float, float, float]:
    """West, south, east and north bounds in metres of a turned rectangle."""
    angle_rad = math.radians(heading_deg)
    c, s = abs(math.cos(angle_rad)), abs(math.sin(angle_rad))
    half_x, half_y = (c * length_m + s * width_m) / 2, (s * length_m + c * width_m) / 2
    return (x - half_x, y - half_y, x + half_x, y + half_y)


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _trailer_slots(yard: Yard) -> None:
    """Room for semi-trailers: a parking row, and behind those road trucks that have it free.

    A slot is (x, y, heading) of a ``TRAILER_M`` rectangle. The library has no trailer yet, so
    nothing is placed; one can be added later without moving anything else.
    """
    first, row_y, pitch, number = TRAILER_PARK
    for n in range(number):
        yard.trailer_slots.append((first + pitch * n, row_y, 270.0))
    taken = []
    for p in yard.placements:
        size = _SIZES[p.asset]
        length = _length_m(p.asset) if p.asset in _TRUCKS else size[0]
        taken.append(footprint(p.x, p.y, p.heading_deg, length, size[1]))
    taken += [footprint(*slot, *TRAILER_M) for slot in yard.trailer_slots]
    for n, truck in enumerate(yard.placements):
        on_road = truck.y == QUAY_ROAD_M or min(abs(truck.x - g) for g in GATE_LANES_M) < 1.5
        if truck.asset not in _TRUCKS[:3] or not on_road:
            continue
        angle_rad = math.radians(truck.heading_deg)
        back = (_length_m(truck.asset) + TRAILER_M[0]) / 2 + 0.3
        x, y = truck.x - back * math.cos(angle_rad), truck.y - back * math.sin(angle_rad)
        heading = 90.0 * round(truck.heading_deg / 90.0)
        box = footprint(x, y, heading, *TRAILER_M)
        inside = abs(x) < FENCE_SIDE_M - TRAILER_M[0] / 2 and box[3] < FENCE_NORTH_M - 0.2
        if inside and not any(_overlap(box, other) for i, other in enumerate(taken) if i != n):
            yard.trailer_slots.append((x, y, heading))
            taken.append(box)


def terminal_layout(
    params: ContainerTerminalParams,
    *,
    ship: bool = False,
    trailers: bool = False,
    have: Collection[str] | None = None,
) -> Yard:
    """Where everything stands; the same parameters give the same places.

    ``ship`` moors the container ship with its cargo, ``trailers`` parks semi-trailers; neither
    moves anything else. ``have``, the library's asset ids, restricts the vehicles to those it
    has and chooses the ship; without it every model stands in as a box and no ship can be
    chosen for a varied plan (the standard plan moors the container ship).
    """
    known = None if have is None else frozenset(have)
    yard = Yard(_plan_of(params, known), known)
    _stacks(yard, params)
    _quay(yard, params)
    _set_down(yard, params)
    _traffic(yard, params)
    _depot(yard, params)
    _fence(yard)
    _trailer_slots(yard)
    if ship and yard.plan.ship is not None:
        _cargo(yard, params)
    if trailers:
        _trailers(yard, params)
    return yard


def _rectangle(west: float, south: float, east: float, north: float) -> Document:
    return {"type": "inside_areas", "areas": [
        {"outer_m": [xy(west, south), xy(east, south), xy(east, north), xy(west, north)]}
    ]}  # fmt: skip


def _turns(plan: Plan) -> list[list[tuple[float, float]]]:
    """Quarter turns between the driving aisles and the cross aisles, both ways round."""
    turns = []
    radius = 7.0
    for x in plan.cross_x_m:
        for y in plan.aisles_m:
            for east, north in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                cx, cy = x + east * radius, y + north * radius
                turns.append(
                    [
                        (cx - east * radius * math.cos(a), cy - north * radius * math.sin(a))
                        for a in (math.pi / 2 * i / 6 for i in range(7))
                    ]
                )
    return turns


def _quay_marks(
    params: ContainerTerminalParams, plan: Plan = STANDARD
) -> list[list[tuple[float, float]]]:
    """Paths vehicles take on the apron and the quay road: short runs, none the length of the quay.

    Most turn off the quay road to a crane or to the boxes set down beside it; some come from the
    cross aisles of the yard; the rest are passes along the road and the apron.
    """
    rng = stream(params.seed, "quay_marks")
    paths: list[list[tuple[float, float]]] = []

    def turn(x0: float, y0: float, x1: float, y1: float, run: float) -> list[tuple[float, float]]:
        """From (x0, y0) along an easing curve to (x1, y1), then ``run`` metres along the quay."""
        points = []
        for i in range(8):
            t = i / 7
            ease = t * t * (3 - 2 * t)
            points.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * ease))
        if run:
            points.append((x1 + run, y1 + float(rng.normal(0.0, 0.8))))
        return [(round(x, 2), round(y, 2)) for x, y in points]

    for crane in plan.cranes_x_m:
        for _ in range(9):
            side = -1.0 if rng.random() < 0.5 else 1.0
            x1 = crane + float(rng.uniform(-24.0, 24.0))
            x0 = x1 - side * float(rng.uniform(18.0, 45.0))
            y0 = QUAY_ROAD_M + float(rng.normal(0.0, 1.8))
            paths.append(turn(x0, y0, x1, float(rng.uniform(-93.0, -74.0)),
                              side * float(rng.uniform(4.0, 22.0))))  # fmt: skip
    for x in (-206.0, *plan.cross_x_m, 206.0):  # out of the yard
        for side in (-1.0, 1.0):
            x0 = x + float(rng.normal(0.0, 1.5))
            x1 = x0 + side * float(rng.uniform(12.0, 26.0))
            y1 = QUAY_ROAD_M + float(rng.normal(0.0, 2.0))
            if abs(x1) < WIDTH_M / 2 - 8:
                paths.append(turn(x0, -53.0, x1, y1, side * float(rng.uniform(8.0, 30.0))))
    for _ in range(34):  # passes along the road and the apron
        x0 = float(rng.uniform(-205.0, 165.0))
        y0 = (
            QUAY_ROAD_M + float(rng.normal(0.0, 2.2))
            if rng.random() < 0.7
            else float(rng.uniform(-90.0, -70.0))
        )
        length = float(rng.uniform(15.0, 55.0))
        paths.append(turn(x0, y0, x0 + length, y0 + float(rng.normal(0.0, 3.0)), 0.0))
    order = rng.permutation(len(paths))
    return [paths[int(k)] for k in order]


def _repairs(
    params: ContainerTerminalParams, plan: Plan = STANDARD
) -> list[tuple[float, float, float, float]]:
    """Cut-and-filled repairs (west, south, east, north): slab sized, in the driven lanes."""
    rng = stream(params.seed, "repairs")
    driven = (*plan.aisles_m, NORTH_ROAD_M, QUAY_ROAD_M)
    found = []
    for _ in range(round(curve(params.condition, 10, 30))):
        y = float(rng.choice(driven)) + float(rng.choice((-3.0, 3.0)))
        x = 3.0 * math.floor(float(rng.uniform(-200.0, 196.0)) / 3.0)
        length = 3.0 * int(rng.integers(1, 3))
        width = float(rng.choice((1.5, 2.4, 3.0)))
        found.append((x, y - width / 2, x + length, y + width / 2))
    return found


def _ground(params: ContainerTerminalParams, yard: Yard, use: Materials) -> Document:
    c = params.condition
    plan = yard.plan
    half = WIDTH_M / 2 + 8.0
    water = "illustrative_water"
    use.table[water] = {"reflectance": {
        "type": "tabulated",
        "wavelength_nm": [350.0, 450.0, 550.0, 650.0, 850.0, 1650.0, 2200.0, 2600.0],
        "values": [0.03, 0.045, 0.040, 0.025, 0.012, 0.005, 0.004, 0.004],
    }}  # fmt: skip
    use.illustrative.append(water)
    layers: list[Document] = []
    far = params.surroundings_m
    wide = half + far
    if far > 0:
        land = land_plan(params.seed, far, half, QUAY_EDGE_M, FENCE_NORTH_M, PUBLIC_ROAD_M)
        layers += far_surfaces(land, use, far, half, QUAY_EDGE_M, params.spectra != "illustrative")

    def area(name: str, material: str, box: Document, coverage: float = 1.0,
             scales: tuple[float, ...] = (1.0,), brightness: float = 0.0,
             softness: float = 0.8, label: str | None = None) -> None:  # fmt: skip
        layer: Document = {"type": "noise", "name": name, "material": material,
                           "coverage": round(coverage, 4), "scales_m": list(scales),
                           "softness": softness, "masks": [box]}  # fmt: skip
        if brightness:
            layer["brightness"] = {"cv": round(brightness, 4), "scales_m": [6.0, 1.5, 0.3]}
        if label:
            layer["semantic_class"] = label
        layers.append(layer)

    apron = _rectangle(-half, QUAY_EDGE_M, half, APRON_NORTH_M)
    area("apron", use("concrete"), apron)
    # the joints of the quay's concrete slabs
    joints: list[Document] = [
        {"type": "segment", "start_m": xy(float(x), QUAY_EDGE_M + 0.9),
         "end_m": xy(float(x), APRON_NORTH_M), "width_m": 0.08}
        for x in np.arange(-half + 3.0, half, 6.0)
    ]  # fmt: skip
    joints += [
        {"type": "segment", "start_m": xy(-half, float(y)), "end_m": xy(half, float(y)),
         "width_m": 0.08}
        for y in np.arange(QUAY_EDGE_M + 6.9, APRON_NORTH_M - 1.0, 6.0)
    ]  # fmt: skip
    layers.append({"type": "markings", "name": "slab_joints", "strokes": joints,
                   "material": use.tone("joint", "concrete", "asphalt_dark", 0.6)})  # fmt: skip
    yard_box = _rectangle(-half, APRON_NORTH_M, half, FENCE_NORTH_M)
    if c > 0:
        for n, (strength, fade_m) in enumerate(((0.75, 14.0), (0.5, 9.0))):
            layers.append(
                {"type": "paths", "name": f"quay_tyre_marks_{n}", "material": use("asphalt_dark"),
                 "polylines_m": [[xy(x, y) for x, y in path]
                                 for path in _quay_marks(params, plan)[n::2]],
                 "width_m": 0.6, "gauge_m": 2.1, "softness_m": 0.15, "patchiness": 0.35,
                 "vary": 0.6, "fade_m": fade_m, "wander_m": 0.25,
                 "strength": round(curve(c, strength * 0.6, strength), 4)}
            )  # fmt: skip
        below = {"type": "inside_areas", "areas": [
            area_
            for x in plan.cranes_x_m
            for area_ in _rectangle(
                x - 9.0, CRANE_Y_M + 6.0, x + 9.0, CRANE_Y_M + 30.0
            )["areas"]
        ]}  # fmt: skip
        layers.append(
            {"type": "spots", "name": "crane_stains", "material": use("oil"),
             "density_per_m2": round(curve(c, 0.05, 0.12), 5), "diameter_m": [0.3, 2.4],
             "strength": [0.3, 0.75], "softness": 0.7, "irregularity": 1.2, "masks": [below]}
        )  # fmt: skip
    if c > 0:
        area("yard_blotches", use.tone("asphalt_pale", "asphalt_aged", "concrete", 0.45), yard_box,
             coverage=curve(c, 0.25, 0.4), scales=(18.0, 6.0, 1.5), softness=1.0)  # fmt: skip
    driven = (*plan.aisles_m, NORTH_ROAD_M)
    lanes = [[xy(-half + 14, y + d), xy(half - 14, y + d)] for y in driven for d in (-3.0, 3.0)]
    layers.append(
        {"type": "paths", "name": "tyre_tracks", "material": use("asphalt_dark"),
         "polylines_m": lanes, "width_m": 0.55, "gauge_m": 2.0, "softness_m": 0.3,
         "strength": round(curve(c, 0.55, 0.75, 0.2), 4), "patchiness": 0.45, "wander_m": 0.35}
    )  # fmt: skip
    layers.append(
        {"type": "paths", "name": "turning_marks", "material": use("asphalt_dark"),
         "polylines_m": [[xy(x, y) for x, y in turn] for turn in _turns(plan)], "width_m": 0.35,
         "gauge_m": 2.0, "softness_m": 0.2, "patchiness": 0.5,
         "strength": round(curve(c, 0.35, 0.65, 0.1), 4)}
    )  # fmt: skip
    for n, (west, south, east, north) in enumerate(yard.blocks):
        area(f"block_{n}", use.tone("block_grime", "asphalt_dark", "car_brown", 0.25),
             _rectangle(west - 0.5, south - 0.3, east + 0.5, north + 0.3),
             coverage=curve(c, 0.45, 0.7, 0.05), scales=(5.0, 1.2, 0.3), softness=1.0)  # fmt: skip
    if c > 0:
        if repairs := _repairs(params, plan):  # a little wear may give none
            strokes = [
                {"type": "segment", "start_m": xy(w, (s_ + n) / 2), "end_m": xy(e, (s_ + n) / 2),
                 "width_m": round(n - s_, 2)}
                for w, s_, e, n in repairs
            ]  # fmt: skip
            repair = use.tone("repair", "asphalt_aged", "asphalt_dark", 0.3)
            layers.append(
                {"type": "markings", "name": "repairs", "material": repair, "strokes": strokes}
            )
        layers.append(
            {"type": "spots", "name": "oil_stains", "material": use("oil"),
             "density_per_m2": round(curve(c, 0.012, 0.03), 5), "diameter_m": [0.2, 1.6],
             "strength": [0.3, 0.8], "softness": 0.5, "irregularity": 1.0, "masks": [yard_box]}
        )  # fmt: skip
    white, yellow = use("white_paint"), use("yellow_paint")
    lines: list[Document] = [
        {"type": "rectangle", "center_m": xy((w + e) / 2, (s + n) / 2),
         "size_m": xy(e - w + 1.0, n - s + 0.6), "width_m": 0.15}
        for w, s, e, n in yard.blocks
    ]  # fmt: skip
    layers.append({"type": "markings", "name": "block_lines", "material": yellow,
                   "strokes": lines})  # fmt: skip
    dashes: list[Document] = []
    for y in (*plan.aisles_m, NORTH_ROAD_M):
        for x in np.arange(-half + 16.0, half - 18.0, 6.0):
            dashes.append({"type": "segment", "start_m": xy(float(x), y),
                           "end_m": xy(float(x) + 3.0, y), "width_m": 0.15})  # fmt: skip
    for x in (-206.0, *plan.cross_x_m, 206.0):
        dashes.append({"type": "segment", "start_m": xy(x, -54.0), "end_m": xy(x, 58.0),
                       "width_m": 0.15})  # fmt: skip
    for x in (147.0, 153.0, 159.0, 165.0):
        dashes.append({"type": "segment", "start_m": xy(x, 68.0), "end_m": xy(x, 122.0),
                       "width_m": 0.15})  # fmt: skip
    for row_y in (76.2, 92.9, 99.0, 109.1):
        for bay in range(plan.parking_bays + 1):
            x = plan.parking_x_m - 1.3 + 2.6 * bay
            dashes.append({"type": "segment", "start_m": xy(x, row_y), "end_m": xy(x, row_y + 5.6),
                           "width_m": 0.1})  # fmt: skip
    first, row_y, pitch, number = TRAILER_PARK
    bays: list[Document] = [
        {"type": "segment", "start_m": xy(first + pitch * (n - 0.5), row_y - 7.5),
         "end_m": xy(first + pitch * (n - 0.5), row_y + 7.5), "width_m": 0.12}
        for n in range(number + 1)
    ]  # fmt: skip
    layers.append({"type": "markings", "name": "trailer_bays", "material": white,
                   "strokes": bays})  # fmt: skip
    layers.append({"type": "markings", "name": "lane_lines", "material": white,
                   "strokes": dashes})  # fmt: skip
    layers.append({"type": "markings", "name": "quay_line", "material": yellow, "strokes": [
        {"type": "segment", "start_m": xy(west, QUAY_EDGE_M + 1.6),
         "end_m": xy(half, QUAY_EDGE_M + 1.6), "width_m": 0.3}
    ]})  # fmt: skip
    area("coping", use.tone("coping", "concrete", "dirt", 0.35),
         _rectangle(west, QUAY_EDGE_M, half, QUAY_EDGE_M + 0.9))  # fmt: skip
    if c > 0:
        area("dirt", use("grime"), yard_box,
             coverage=curve(c, 0.04, 0.12), scales=(3.0, 0.7, 0.2), softness=1.0)  # fmt: skip
    south, north = PUBLIC_ROAD_M
    area("verge", use("grass_thin"), _rectangle(-wide, FENCE_NORTH_M + 0.3, wide, south),
         label="vegetation")  # fmt: skip
    area("public_road", use("asphalt_dark"), _rectangle(-wide, south, wide, north), label="road")
    area("verge_far", use("grass_thin"), _rectangle(-wide, north, wide, 143.0), label="vegetation")
    road: list[Document] = [
        {"type": "segment", "start_m": xy(-wide, y), "end_m": xy(wide, y), "width_m": 0.15}
        for y in (south + 0.3, north - 0.3)
    ]
    road += [
        {"type": "segment", "start_m": xy(float(x), (south + north) / 2),
         "end_m": xy(float(x) + 3.0, (south + north) / 2), "width_m": 0.12}
        for x in np.arange(-wide, wide - 3.0, 9.0)
    ]  # fmt: skip
    layers.append({"type": "markings", "name": "public_road_lines", "material": white,
                   "strokes": road})  # fmt: skip
    west = -half - (QUAY_RUN_M if far else 0.0)  # where the quay ends
    sea_south = -152.0 - far  # the south edge of the ground
    sea = _rectangle(-half, sea_south, half, QUAY_EDGE_M)
    if far > 0:  # one layer for all the water, so that it looks alike
        sea["areas"] += polygons(sea_outlines(land, half, far, sea_south))["areas"]
    if params.sea_m > 0:
        sea["areas"] += polygons([tuple(_box(b)) for b in _open_sea(params)])["areas"]
    area("water", water, sea, brightness=0.03 if far > 0 else 0.0, label="water")
    if far > 0:  # the road from the gate crosses the verge
        area("gate_road", use("asphalt_dark"),
             _rectangle(ROAD_X_M - 7.0, FENCE_NORTH_M, ROAD_X_M + 7.0, south),
             label="road")  # fmt: skip
    return {
        "type": "layered",
        "base": {"material": use("asphalt_aged"),
                 "brightness": {"cv": round(curve(c, 0.07, 0.1, 0.03), 4),
                                "scales_m": [30.0, 8.0, 1.5, 0.3]}},
        "layers": layers,
        "area": {"type": "rectangle", "center_m": [0.0, -4.0],
                 "size_m": xy(2 * wide + 20.0, 296.0 + 2 * far)},
    }  # fmt: skip


def _container_paint(use: Materials, paint: str) -> str:
    colour, wear = paint.split("/")
    towards, share, factor = next((r, s, f) for name, r, s, f in _WEAR if name == wear)
    return use.tone(f"box_{colour}_{wear}", f"car_{colour}", towards, share, factor)


def _object(
    place: Placement, library: AssetLibrary | None, pixel_m: float, use: Materials
) -> Document:
    # any real model beats a box, so one is used below its finest pixel too (the document records
    # which are stretched)
    asset = None if library is None else library.assets.get(place.asset)
    paint = place.paint
    roof = None
    if paint is not None and paint.startswith("roof_"):
        weather = ROOF_WEATHER[int(paint.removeprefix("roof_"))]
        roof, paint = use.tone(paint, "roof_metal", "dirt", weather), None
    if paint is not None and "/" in paint:
        paint = _container_paint(use, paint)
    elif paint is not None:
        vehicle = place.label in ("vehicle", "truck")
        paint = use.car_paint(paint) if vehicle else use(paint)
    if asset is None:
        length, width, height = _SIZES[place.asset]
        material = roof or paint or use(_STAND_IN[place.label])
        return {
            "geometry": {"type": "box", "size_m": [length, width, height]},
            "transform": {
                "translation_m": [mm(place.x), mm(place.y), mm(place.z + height / 2)],
                "rotation_deg": [0.0, 0.0, round(place.heading_deg % 360.0, 2)],
            },
            "material": material,
            "semantic_class": place.label,
        }
    # mesh_object takes a role for the paint; here the material is already in the table
    entry = mesh_object(
        asset, pixel_m, use, (place.x, place.y, place.z), place.heading_deg, place.label
    )
    for slot in asset.slots:
        if paint is not None and any(v.startswith("paint.automotive") for v in slot.variants):
            entry["slots"][slot.name] = paint
        elif roof is not None and slot.material_class == "roof.metal_sheet":
            entry["slots"][slot.name] = roof
        elif slot.material_class == "paint.marine_hull":
            entry["slots"][slot.name] = use("car_red")
    return entry


_STAND_IN = {
    "ship": "car_black",
    "container": "metal", "crane": "metal", "vehicle": "car_grey", "truck": "car_grey",
    "tank": "roof_metal",
    "building": "roof_metal", "lamp": "galvanised", "fence": "galvanised", "barrier": "concrete",
    "pallet": "wall_timber",
}  # fmt: skip


def _surround(
    objects: dict[str, Document],
    params: ContainerTerminalParams,
    library: AssetLibrary | None,
    use: Materials,
) -> None:
    """Add what stands in the surroundings: works, yard contents, hedges and trees."""
    land = land_plan(
        params.seed, params.surroundings_m, WIDTH_M / 2 + 8.0, QUAY_EDGE_M, FENCE_NORTH_M,
        PUBLIC_ROAD_M,
    )  # fmt: skip
    room = 4950

    def add(name: str, entry: Document) -> None:
        entry["instance_id"] = len(objects) + 1
        objects[name] = entry

    for n, building in enumerate(land.buildings, 1):
        asset = None if library is None else library.assets.get(building.asset)
        if asset is None:  # no model, no building: a box would not pass for one
            continue
        entry = mesh_object(
            asset, params.pixel_m, use, (building.x, building.y, 0.0), building.heading_deg,
            "tank" if building.asset == "storage_tank_flat_roof" else "building",
        )  # fmt: skip
        for slot in asset.slots:
            if slot.material_class.startswith("roof."):
                entry["slots"][slot.name] = roof_material(use, building.roof)
        add(f"works_{n:03d}", entry)
    have = None if library is None else frozenset(library.assets)
    found = yard_items(params.seed, land, room - len(objects), have)
    for n, item in enumerate(found, 1):
        place = Placement(item.asset, item.x, item.y, item.heading_deg, item.label, item.z,
                          item.paint)  # fmt: skip
        add(f"yard_{n:03d}", _object(place, library, params.pixel_m, use))
    runs = hedge_runs(land)
    leaves = (
        use.tone("hedge", "leaves", "soil", 0.1, 0.85),
        use.tone("hedge_light", "leaves", "grass_thin", 0.4, 1.1),
    )
    # trees come after the hedges: leave them their room
    for n, hedge in enumerate(hedges(params.seed, runs, room - len(objects) - MAX_TREES), 1):
        add(
            f"hedge_{n:03d}",
            {
                "geometry": {
                    "type": "extruded_polygon",
                    "outer_m": [[x, y] for x, y in hedge.outline],
                    "top_m": hedge.top_m,
                },
                "transform": {"translation_m": [hedge.x, hedge.y, 0.0]},
                "material": leaves[n % 2],
                "semantic_class": "tree",
            },
        )
    pick = stream(params.seed, "tree_species")
    species = matching(library, TREE_PIXEL_M, "vegetation", "tree", "conifer")
    for n, (x, y, turn, scale) in enumerate(trees(params.seed, land, room - len(objects)), 1):
        if species:
            tree = species[int(pick.integers(len(species)))]
            # the coarse level: these stand far from the terminal and keep the memory small
            entry = mesh_object(tree, TREE_PIXEL_M, use, (x, y, 0.0), turn, "tree", scale=scale)
        else:
            radius = round(2.6 * scale, 2)
            entry = {
                "geometry": {"type": "sphere", "radius_m": radius},
                "transform": {"translation_m": [mm(x), mm(y), mm(radius + 1.2)]},
                "material": use("leaves"),
                "semantic_class": "tree",
            }
        add(f"tree_{n:03d}", entry)


def _box(bounds: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    west, south, east, north = bounds
    return [(west, south), (east, south), (east, north), (west, north)]


def _sea_south_m(params: ContainerTerminalParams) -> float:
    return -152.0 - params.surroundings_m


def _open_sea(params: ContainerTerminalParams) -> list[tuple[float, float, float, float]]:
    """The water ``sea_m`` adds: south of the sea and beside it."""
    if params.sea_m <= 0:
        return []
    far, more = params.surroundings_m, params.sea_m
    wide = WIDTH_M / 2 + 8.0 + far
    south = _sea_south_m(params)
    north = QUAY_EDGE_M
    out = [(-wide - more, south - more, wide + more, south)]
    for side in (-1.0, 1.0):
        coast_north = north
        if far > 0:
            land = land_plan(
                params.seed, far, WIDTH_M / 2 + 8.0, QUAY_EDGE_M, FENCE_NORTH_M, PUBLIC_ROAD_M
            )
            coast = land.west_coast if side < 0 else land.east_coast
            coast_north = shore_y(coast, side * wide)
        edge = sorted((side * wide, side * (wide + more)))
        out.append((edge[0], south, edge[1], max(coast_north, south + 1.0)))
    return out


def scene_bounds(params: ContainerTerminalParams) -> list[tuple[float, float, float, float]]:
    """The ground that the scene describes, as rectangles (west, south, east, north), metres.
    Ground seen outside them is the plain plane under the scene and is no part of it."""
    far = params.surroundings_m
    half = WIDTH_M / 2 + 8.0
    top = 143.0 if far == 0 else FENCE_NORTH_M + far
    sea_south = _sea_south_m(params)
    land = (
        (-half, QUAY_EDGE_M, half, top) if far == 0 else (-half - far, QUAY_EDGE_M, half + far, top)
    )
    sea = (-half - far, sea_south, half + far, QUAY_EDGE_M)
    return [land, sea, *_open_sea(params)]


def build_container_terminal(
    params: ContainerTerminalParams, library: AssetLibrary | None = None
) -> Document:
    """The scene document of validated parameters, with the library's assets if one is given."""
    use = Materials(params)
    library = None if library is None else library.drawn(params.maps, params.map_max_side)
    have = frozenset() if library is None else frozenset(library.assets)
    yard = terminal_layout(
        params,
        ship=params.ship and (SHIP in have or params.layout == "varied"),
        trailers=TRAILER in have,
        have=None if library is None else have,
    )
    plan = yard.plan
    objects: dict[str, Document] = {}
    for number, place in enumerate(yard.placements, start=1):
        entry = _object(place, library, params.pixel_m, use)
        entry["instance_id"] = number
        objects[f"{place.label}_{number:04d}"] = entry
    if params.surroundings_m > 0:
        _surround(objects, params, library, use)
    ground = _ground(params, yard, use)
    boxes = sum(p.label == "container" for p in yard.placements)
    moored = params.ship and plan.ship is not None and plan.ship in have
    berth = BERTH_M if params.layout == "standard" else plan.berth_m
    text = description(
        [
            f"A container terminal of {WIDTH_M:g} m by {FENCE_NORTH_M - WATER_SOUTH_M:g} m with "
            f"{boxes} containers, condition {params.condition:g}, seed {params.seed}. Written by "
            "the container_terminal recipe; edit freely.",
            "The water along the quay is an opaque surface with a drawn spectrum: its depth, "
            "glint and what lies below are not simulated. The library has no terminal tractor "
            "or reach stacker, so there are none.",
            *(
                []
                if moored
                else [
                    f"The berth from x {berth[0]:g} to {berth[1]:g} is empty: "
                    + (
                        "no ship was asked for."
                        if not params.ship
                        else "the library has no container ship."
                    )
                ]
            ),
            shapes_note(library),
            *stretch_note(objects, library, params.pixel_m),
        ],
        use,
    )
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": metadata("Container terminal", text, objects, library),
        "seed": params.seed,
        "sun": {"type": "angles", "solar_zenith_deg": 48.0, "solar_azimuth_deg": 130.0},
        "ground": {"material": "terminal_ground", "semantic_class": "ground"},
        "materials": {**use.table, "terminal_ground": ground},
        **({"details": use.details} if use.details else {}),
        "objects": objects,
    }


def container_terminal(library: AssetLibrary | None = None, **values: object) -> Document:
    """An ordinary scene document of a container terminal; see :class:`ContainerTerminalParams`.

    Raises:
        InvalidRecipeParameterError: a parameter is unknown or out of range.
    """
    return build_container_terminal(parse(ContainerTerminalParams, values), library)
