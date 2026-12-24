"""Where the parts of a container terminal lie: the ``standard`` plan, or one varied by the seed.

A *site* is one block grid of the stacking yard: how many columns and rows of blocks there are,
and how many bays and rows of containers each block holds. A dataset gives every split sites of
its own. Everything else that varies (aisle widths, the ship, the cranes, which side the
warehouse stands on) follows from the recipe's seed. Every range is chosen, not surveyed.
"""

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from orss.scene.recipes._common import stream

SHIP = "ship_container_panamax"
SHIP_GENERAL = "ship_general_cargo"
SHIP_TANKER = "ship_tanker"
#: The ships that may moor, with how often each does (chosen). Only the first carries containers.
SHIP_MODELS = ((SHIP, 0.6), (SHIP_GENERAL, 0.25), (SHIP_TANKER, 0.15))
#: Length and width in metres of each ship (from its manifest).
SHIP_SIZES_M = {SHIP: (228.4, 32.2), SHIP_GENERAL: (127.07, 19.26), SHIP_TANKER: (274.99, 44.87)}

QUAY_EDGE_M = -105.0
BAY_M, BAY_GAP_M = 12.192, 0.4
ROW_PITCH_M = 2.79

#: (columns of blocks, 40 ft bays in a block): each fits between the fences with 14 m aisles.
_COLUMNS = ((2, 12), (2, 13), (2, 14), (2, 15), (3, 8), (3, 9), (3, 10), (4, 6), (4, 7))
#: (rows of blocks, rows of containers in a block): each fits between the quay and the road.
_BLOCK_ROWS = ((3, 6), (3, 7), (3, 8), (4, 4), (4, 5), (4, 6), (5, 3), (5, 4))
#: Every site, in an order that mixes both choices: ``(columns, bays, block rows, rows)``.
TERMINAL_SITES: tuple[tuple[int, int, int, int], ...] = tuple(
    (*_COLUMNS[i % len(_COLUMNS)], *_BLOCK_ROWS[i % len(_BLOCK_ROWS)])
    for i in range(len(_COLUMNS) * len(_BLOCK_ROWS))
)
assert len(set(TERMINAL_SITES)) == len(TERMINAL_SITES)  # noqa: S101 - 9 and 8 share no factor

_YARD_SOUTH_M, _YARD_DEPTH_M = -52.0, 108.0
_YARD_WIDTH_M = 409.0


@dataclass(frozen=True)
class Plan:
    """The places of a terminal's parts, in metres (x east, y north)."""

    columns: int
    bays: int
    rows: int
    """Rows of containers in a block."""
    block_south_m: tuple[float, ...]
    block_depth_m: float
    aisles_m: tuple[float, ...]
    """y of the driving aisles between the rows of blocks."""
    cross_aisle_m: float
    cross_x_m: tuple[float, ...]
    """x of the aisles between the columns of blocks."""
    cranes_x_m: tuple[float, ...]
    ship: str | None
    """The ship's model; ``None`` if none can moor."""
    ship_x_m: float
    ship_y_m: float
    ship_heading_deg: float
    warehouse_x_m: float
    """x of the middle of the warehouse's first bay."""
    warehouse_bays: int
    pallet_x_m: tuple[float, float, float]
    forklift_x_m: float
    portal_x_m: float
    parking_x_m: float
    """x of the first car of the staff car park."""
    parking_bays: int

    @property
    def block_length_m(self) -> float:
        return self.bays * BAY_M + (self.bays - 1) * BAY_GAP_M

    def column_x_m(self, column: int) -> float:
        """x of the west end of a column of blocks."""
        total = self.columns * self.block_length_m + (self.columns - 1) * self.cross_aisle_m
        return -total / 2 + column * (self.block_length_m + self.cross_aisle_m)

    @property
    def berth_m(self) -> tuple[float, float]:
        """x of the berth where the ship lies: its length and a little water at each end."""
        length = SHIP_SIZES_M[self.ship or SHIP][0]
        return (self.ship_x_m - length / 2 - 3.0, self.ship_x_m + length / 2 + 3.0)


STANDARD = Plan(
    columns=3,
    bays=10,
    rows=6,
    block_south_m=(-52.0, -21.6, 8.8, 39.2),
    block_depth_m=16.4,
    aisles_m=(-28.6, 1.8, 32.2),
    cross_aisle_m=16.0,
    cross_x_m=(-70.75, 70.75),
    cranes_x_m=(-100.0, 10.0),
    ship=SHIP,
    ship_x_m=-55.0,
    ship_y_m=-122.2,
    ship_heading_deg=0.0,
    warehouse_x_m=-188.5,
    warehouse_bays=4,
    pallet_x_m=(-134.0, -130.0, -126.0),
    forklift_x_m=-118.0,
    portal_x_m=-98.0,
    parking_x_m=-58.0,
    parking_bays=30,
)


def _round(value: float) -> float:
    return round(float(value), 2)


def _cranes(rng: np.random.Generator, ship_span: tuple[float, float] | None) -> list[float]:
    """One to three cranes at least 60 m apart, the first at the ship if there is one."""
    number = int(rng.choice((1, 2, 3), p=(0.2, 0.55, 0.25)))
    found: list[float] = []
    for attempt in range(200):
        if len(found) >= number:
            break
        low, high = (-184.0, 184.0)
        if ship_span is not None and attempt < 100:
            low, high = max(low, ship_span[0] + 15.0), min(high, ship_span[1] - 15.0)
        x = _round(rng.uniform(low, high))
        if all(abs(x - other) >= 60.0 for other in found):
            found.append(x)
    return sorted(found)


def terminal_plan(seed: int, site: int | None = None, have: Collection[str] | None = None) -> Plan:
    """The varied plan of ``seed``. ``site`` is a number in :data:`TERMINAL_SITES`, drawn from
    the seed if not given; ``have`` the library's asset ids, without which no ship moors."""
    rng = stream(seed, "plan")
    drawn = int(rng.integers(len(TERMINAL_SITES)))
    columns, bays, block_rows, rows = TERMINAL_SITES[drawn if site is None else site]

    depth = round(ROW_PITCH_M * rows - 0.34, 2)
    widest = min(16.0, (_YARD_DEPTH_M - block_rows * depth) / (block_rows - 1))
    aisle = _round(rng.uniform(10.0, max(10.0, widest)))
    south = tuple(_round(_YARD_SOUTH_M + i * (depth + aisle)) for i in range(block_rows))
    aisles = tuple(_round(low + depth + aisle / 2) for low in south[:-1])

    length = bays * BAY_M + (bays - 1) * BAY_GAP_M
    most = min(22.0, (_YARD_WIDTH_M - columns * length) / (columns - 1))
    cross = _round(rng.uniform(14.0, max(14.0, most)))
    west = -(columns * length + (columns - 1) * cross) / 2
    cross_x = tuple(_round(west + i * (length + cross) - cross / 2) for i in range(1, columns))

    models = [(m, w) for m, w in SHIP_MODELS if have is not None and m in have]
    ship = None
    pick, place, turn = rng.random(3)  # always drawn, so that a library moves nothing else
    if models:
        shares = np.cumsum([w for _, w in models])
        ship = models[int(np.searchsorted(shares, pick * shares[-1], side="right"))][0]
    ship_length, ship_width = SHIP_SIZES_M[ship or SHIP]
    room = 206.0 - ship_length / 2
    ship_x = _round(-room + 2 * room * place)
    heading = 0.0 if turn < 0.5 else 180.0
    span = None if ship is None else (ship_x - ship_length / 2, ship_x + ship_length / 2)

    cranes = _cranes(rng, span)

    warehouse_bays = int(rng.integers(2, 6))
    parking_bays = int(rng.integers(18, 35))
    works = 13.4 * warehouse_bays + 54.0  # warehouse, pallets and the portal crane beside it
    park = 2.6 * parking_bays + 2.0
    first = -200.0 + float(rng.uniform(0.0, 14.0))
    free = 108.0 - first - works - park
    second_gap = float(rng.uniform(3.0, free))
    if rng.random() < 0.5:  # the warehouse west of the car park, or east of it
        works_west, park_west = first, first + works + second_gap
    else:
        park_west, works_west = first, first + park + second_gap
    east = works_west + 13.4 * warehouse_bays
    return Plan(
        columns=columns,
        bays=bays,
        rows=rows,
        block_south_m=south,
        block_depth_m=depth,
        aisles_m=aisles,
        cross_aisle_m=cross,
        cross_x_m=cross_x,
        cranes_x_m=tuple(cranes),
        ship=ship,
        ship_x_m=ship_x,
        ship_y_m=_round(QUAY_EDGE_M - 1.1 - ship_width / 2),
        ship_heading_deg=heading,
        warehouse_x_m=_round(works_west + 6.5),
        warehouse_bays=warehouse_bays,
        pallet_x_m=(_round(east + 7.4), _round(east + 11.4), _round(east + 15.4)),
        forklift_x_m=_round(east + 23.4),
        portal_x_m=_round(east + 43.4),
        parking_x_m=_round(park_west + 2.0),
        parking_bays=parking_bays,
    )
