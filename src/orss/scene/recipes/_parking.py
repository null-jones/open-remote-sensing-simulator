"""What the car park layouts share: parameters, sizes, the wear of the asphalt, road paint
and the cars. Used by :mod:`~orss.scene.recipes.car_park` (the ``rows`` layout) and by
:mod:`~orss.scene.recipes.parking`."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field

from orss.scene.recipes._common import (
    Document,
    Materials,
    Point,
    RecipeParams,
    curve,
    mm,
    pick,
    stream,
    xy,
)
from orss.scene.recipes._place import mesh_object
from orss.scene.recipes.assets import Asset, AssetLibrary

LINE_M = 0.1

KERB_HEIGHT_M = 0.12

BROKEN = 0.25

CRACK_AREA = 0.71
"""Area of a crack field over width times its nominal length: its cracks taper to their ends,
and their widths vary. Measured on the field (0.66 to 0.72 for spacings of 0.8 to 6 m)."""

MAX_BAYS = 400


@dataclass(frozen=True)
class Standard:
    bay_width_m: float
    bay_depth_m: float
    aisle_m: float
    hatch_m: float
    keeps_left: bool


class CarParkParams(RecipeParams):
    """Parameters of :func:`car_park`. ``None`` overrides follow ``condition``."""

    bays: int = Field(default=60, ge=4, le=MAX_BAYS, description="Number of parking bays.")
    rows: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="Rows of bays. Default: whatever makes the lot about 1.4 times as wide "
        "as deep.",
    )
    standard: Literal["uk", "us", "nl"] = Field(default="uk", description="Bay and aisle sizes.")
    layout: Literal["rows", "any", "blocks", "angled", "l_shape", "ring", "strip", "roadside"] = (
        Field(
            default="rows",
            description="'rows': straight rows of bays by one aisle pattern. The others are "
            "drawn from the seed (orss.scene.recipes.parking); 'any' draws the type too.",
        )
    )
    occupancy: float = Field(default=0.7, ge=0, le=1, description="Share of bays with a car.")
    building: str | None = Field(
        default=None,
        max_length=64,
        description="The building beside a 'rows' car park: a library asset's id, or 'box'. "
        "Default: a library building that fits (by the seed), the box without a library.",
    )
    glazing: bool = Field(default=True, description="Draw windscreens and rear windows.")
    ball_trees: bool = Field(
        default=True,
        description="Where no asset library has a tree, stand a ball in its place.",
    )
    paint_left: float | None = Field(
        default=None, ge=0.17, le=1, description="Share of the line paint still there."
    )
    ageing: float | None = Field(
        default=None, ge=0, le=1, description="Share of the asphalt that has weathered pale."
    )
    crack_m_per_m2: float | None = Field(
        default=None, ge=0, le=2, description="Length of linear crack per square metre."
    )
    sealed_share: float | None = Field(
        default=None, ge=0, le=1, description="Share of the crack length that is sealed."
    )
    heading_deg: float | None = Field(
        default=None,
        ge=0,
        lt=360,
        description="Turn of a site that is not 'rows', anticlockwise; drawn from the seed.",
    )
    patch_share: float | None = Field(
        default=None, ge=0, le=0.6, description="Share of the area that is repair patches."
    )
    oil_bay_share: float | None = Field(
        default=None, ge=0, le=1, description="Share of bays with an oil stain."
    )
    tyre_tracks: float | None = Field(
        default=None, ge=0, le=1, description="Strength of the wheel tracks in the aisles."
    )
    kerb_dirt: float | None = Field(
        default=None, ge=0, le=1, description="Cover of dirt along the kerbs."
    )
    dirt: float | None = Field(
        default=None, ge=0, le=1, description="Cover of dirt away from kerbs and drains."
    )
    weeds: float | None = Field(
        default=None, ge=0, le=1, description="Cover of weeds and moss along the kerbs."
    )
    litter_per_100m2: float | None = Field(
        default=None, ge=0, le=20, description="Pieces of litter per 100 square metres."
    )
    car_dirt: float | None = Field(
        default=None, ge=0, le=1, description="Most dirt on a car (each has its own amount)."
    )


def accessible_bays(bays: int) -> int:
    """ADA 2010 table 208.2 up to 500 spaces."""
    for limit, count in (
        (25, 1),
        (50, 2),
        (75, 3),
        (100, 4),
        (150, 5),
        (200, 6),
        (300, 7),
        (400, 8),
    ):
        if bays <= limit:
            return count
    return 9


def paint_segment(a: Point, b: Point, width: float = LINE_M) -> Document:
    return {"type": "segment", "start_m": xy(*a), "end_m": xy(*b), "width_m": mm(width)}


def paint_arrow(x: float, y: float, heading: float) -> Document:
    """An arrow 2.4 m long centred on ``(x, y)``."""
    turn = math.radians(heading)
    tail = (x - 1.2 * math.cos(turn), y - 1.2 * math.sin(turn))
    return {"type": "arrow", "tail_m": xy(*tail), "rotation_deg": heading, "length_m": 2.4}


def wear_ageing(params: CarParkParams) -> float:
    """How far the asphalt has weathered from dark (0) towards pale (1)."""
    return pick(params.ageing, params.condition, 0.3, 0.7)


def asphalt_surface(use: Materials, ageing: float) -> str:
    if use.measured:
        return use("asphalt_aged" if ageing >= 0.5 else "asphalt_dark")
    return use.tone("asphalt", "asphalt_dark", "asphalt_aged", ageing)


def paler_asphalt(use: Materials, ageing: float) -> str:
    """Polished by wheels."""
    if use.measured:
        return use("asphalt_aged")
    return use.tone("asphalt_polished", "asphalt_dark", "asphalt_aged", ageing, 1.15)


def patch_asphalt(use: Materials, ageing: float) -> str:
    """Newer than what is round it."""
    if use.measured:
        return use("asphalt_dark")
    return use.tone("asphalt_patch", "asphalt_dark", "asphalt_aged", ageing, 0.90)


def crack_fill(use: Materials, ageing: float) -> str:
    """The shaded inside of a crack."""
    return use.tone("crack_shade", "asphalt_dark", "asphalt_aged", ageing, 0.55)


def oil_drips(params: CarParkParams, use: Materials, stains: list[list[float]]) -> list[Document]:
    if not stains:
        return []
    size = curve(params.condition, 0.35, 0.6, new=0.15)
    return [
        {"type": "spots", "name": "oil_drips", "material": use("oil"), "centers_m": stains,
         "diameter_m": [mm(size), mm(2 * size)], "strength": [0.12, 0.35], "softness": 1.0,
         "droplets": 16, "scatter_m": 0.25},
        {"type": "spots", "name": "oil_stains", "material": use("oil"), "centers_m": stains,
         "diameter_m": [mm(0.5 * size), mm(size)], "strength": [0.5, 0.95], "softness": 0.6,
         "droplets": 6, "scatter_m": 0.15},
    ]  # fmt: skip


@dataclass(frozen=True)
class CarType:
    name: str
    size: tuple[float, float, float]
    share: float


CAR_TYPES = (
    CarType("hatchback", (4.15, 1.78, 1.5), 0.35),
    CarType("saloon", (4.6, 1.82, 1.45), 0.25),
    CarType("suv", (4.5, 1.9, 1.7), 0.3),
    CarType("van", (4.7, 1.9, 1.95), 0.1),
)

FLEET_PAINTS = {
    "uk": (("car_grey", 0.26), ("car_white", 0.25), ("car_black", 0.22), ("car_blue", 0.10),
           ("car_silver", 0.09), ("car_red", 0.05), ("car_brown", 0.01), ("car_green", 0.01),
           ("car_yellow", 0.01)),
    "us": (("car_white", 0.31), ("car_grey", 0.21), ("car_black", 0.19), ("car_blue", 0.10),
           ("car_red", 0.07), ("car_silver", 0.08), ("car_brown", 0.015), ("car_green", 0.01),
           ("car_yellow", 0.015)),
}  # fmt: skip
"""Shares of paint colours for Europe (``uk``) and North America (``us``), from the Axalta
Global Automotive Color Popularity Report 2025 as reported by two trade sites. Europe: grey
26 %, white 25 %, black 22 % (pcimag.com/articles/114283). North America: white 31 %, grey 21 %,
black 19 %, blue 10 %, silver 8 %, red 7 % (autobodynews.com/news/
what-axaltas-2025-color-data-reveals-about-refinish-complexity). The other shares are chosen to
make up the rest. These are shares of new cars, not of parked ones."""

VEHICLE_WORDS = {
    "hatchback": ("hatchback_city", "hatchback_compact", "hatchback_supermini"),
    "saloon": ("saloon_compact", "saloon_midsize"),
    "estate": ("estate_midsize", "estate_large_1980s"),
    "suv": ("suv_compact", "suv_large", "offroad_short"),
    "mpv": ("mpv_large",),
    "van": ("van_full_size", "van_panel_large"),
    "pickup": ("pickup_extended_cab", "pickup_dual_rear_wheel"),
    "coupe": ("coupe_fastback", "sports_car_mid_engine"),
    "truck": ("truck_service_pickup", "truck_box_cabover", "truck_box_cabover_deflector"),
}

FLEET_MIX = {
    "uk": {"hatchback": 0.44, "saloon": 0.12, "estate": 0.11, "suv": 0.22, "mpv": 0.04,
           "van": 0.05, "coupe": 0.012, "pickup": 0.005, "truck": 0.003},
    "us": {"saloon": 0.21, "suv": 0.42, "pickup": 0.18, "hatchback": 0.07, "estate": 0.02,
           "mpv": 0.04, "van": 0.03, "coupe": 0.027, "truck": 0.003},
}  # fmt: skip
"""Shares of kinds of vehicle in a European and a North American car park, chosen."""

FLEET_PAINTS["nl"], FLEET_MIX["nl"] = FLEET_PAINTS["uk"], FLEET_MIX["uk"]

OVERHANG_M = 0.7
"""How far a long vehicle may stick out of its bay into the aisle (chosen)."""

CLEARANCE_M = 0.02
"""Least width of the bay a footprint leaves free, so that neighbours never touch."""


def vehicle_models(
    library: AssetLibrary | None, std: Standard, pixel_m: float
) -> dict[str, list[Asset]]:
    """The library's vehicles of each kind that fit a bay."""
    if library is None:
        return {}
    out = {}
    for kind, ids in VEHICLE_WORDS.items():
        # the library's marked categories after the listed models, so that without a mark
        # the order, and what a seed draws, stay as they were
        marked = sorted(
            i for i, a in library.assets.items()
            if a.plays == "vehicles" and a.kind == kind and i not in ids
        )  # fmt: skip
        fitting = [
            a
            for a in (library.get(i, pixel_m) for i in (*ids, *marked))
            if a is not None
            and a.length_m <= std.bay_depth_m + OVERHANG_M
            and a.width_m <= std.bay_width_m - CLEARANCE_M
        ]
        if fitting:
            out[kind] = fitting
    return out


def engine_at_back(seed: int, bays: int) -> np.ndarray:
    """Whether each bay is usually parked in nose first (so the engine is at its back)."""
    return stream(seed, "nose").random(bays) < 0.7


MODEL_CAP = 0.2
"""No one model is expected to make up more of the cars than this, when at least five qualify
(chosen)."""


def model_shares(models: Mapping[str, list[Asset]], mix: Mapping[str, float]) -> list[float]:
    """The probability of each model, in the order of ``models``: its kind's share split among
    the models of that kind, then capped, the excess going to the others."""
    raw = np.array([mix[kind] / len(found) for kind, found in models.items() for _ in found])
    shares = raw / raw.sum()
    cap = max(MODEL_CAP, 1.0 / len(shares))
    capped = np.zeros(len(shares), dtype=bool)
    while bool((shares > cap + 1e-12).any()):
        capped |= shares > cap
        rest = raw[~capped]
        shares = np.full(len(raw), cap)
        shares[~capped] = rest * (1.0 - cap * capped.sum()) / rest.sum()
    return [float(s) for s in shares]


def parked_car(
    pixel_m: float,
    glazing: bool,
    use: Materials,
    name: str,
    place: tuple[float, float, float],
    kind: str,
    size: tuple[float, float, float],
    asset: Asset | None,
    role: str,
    amount: float,
) -> tuple[Document, dict[str, Document]]:
    """One car at ``(x, y, heading)``: the asset if there is one, else a box of ``size`` in the
    paint ``role``; with ``amount`` of dirt. Returns the object and its layered surface."""
    x, y, heading = place
    length, width, height = size
    turn = math.radians(heading)
    if asset is not None:
        entry = mesh_object(asset, pixel_m, use, (x, y, 0.0), heading, "vehicle", paint=role)
        if amount > 0:
            entry["dirt"] = {"material": use("car_dirt"), "amount": amount}
        return entry, {}
    surfaces: dict[str, Document] = {}
    material = use(role)
    if glazing:
        surface = f"surface_{name}"
        ahead = (math.cos(turn), math.sin(turn))
        aside = (-ahead[1], ahead[0])

        def pane(along: float, depth: float) -> Document:
            cx, cy = x + ahead[0] * along * length, y + ahead[1] * along * length
            half = width / 2 - 0.15
            return paint_segment(
                (cx - aside[0] * half, cy - aside[1] * half),
                (cx + aside[0] * half, cy + aside[1] * half),
                depth,
            )

        glass = [pane(0.16, 0.17 * length)]
        glass.append(pane(-0.3 if kind != "saloon" else -0.22, 0.1 * length))
        surfaces[surface] = {
            "type": "layered",
            "base": {"material": material},
            "layers": [
                {"type": "markings", "name": "glazing", "material": use("windscreen"),
                 "strokes": glass}
            ],
        }  # fmt: skip
        material = surface
    entry = {
        "geometry": {"type": "box", "size_m": [length, width, height]},
        "transform": {
            "translation_m": [mm(x), mm(y), mm(height / 2)],
            "rotation_deg": [0.0, 0.0, heading],
        },
        "material": material,
        "semantic_class": "vehicle",
    }
    if amount > 0:
        entry["dirt"] = {"material": use("car_dirt"), "amount": amount}
    return entry, surfaces


def parametric_tree(centre: list[float], radius: float, height: float, use: Materials) -> Document:
    return {
        "geometry": {"type": "sphere", "radius_m": radius},
        "transform": {"translation_m": [*centre, mm(height)]},
        "material": use("leaves"),
        "semantic_class": "tree",
    }
