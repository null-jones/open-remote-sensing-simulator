"""How much of a place is green where the map does not say: the shares, and the plan of them.

The rule, its sources and what was chosen are in docs/science/research/urban-greenery.md. All
shares are cover seen from above.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from orss.osm.features import Building
from orss.services.osm_scene import assumptions, geometry, unmapped
from orss.services.osm_scene.options import BuilderOptions


class Zone(NamedTuple):
    label: str
    low: float
    high: float
    target: float


ZONES = {
    "sparse": Zone("sparsely built", 0.60, 0.80, 0.65),
    "open_low": Zone("open low-rise", 0.30, 0.60, 0.45),
    "open_mid": Zone("open mid-rise", 0.20, 0.45, 0.32),
    "compact_low": Zone("compact low-rise", 0.15, 0.35, 0.25),
    "compact_mid": Zone("compact mid-rise", 0.05, 0.25, 0.15),
    "large_low": Zone("large low-rise", 0.02, 0.20, 0.10),
}
CLIMATE_SCALE = {"forest": 1.0, "grassland": 0.8, "desert": 0.5}
WOODY_SHARE = 0.4
"""Of a target, the part that trees, shrubs and hedges make; lawn makes the rest."""
_COMPACT, _SPARSE, _MID_M = 0.40, 0.15, 10.0
_LAWN = (0.15, 0.95)
_ROUGH_GREEN = 0.7
"""Of the rough ground under everything, the grass."""

WOOD_COVER = {"closed": 0.90, "open": 0.30, "scrub": 0.60, "heath": 0.20}
ORCHARD_COVER = 0.40
_SPARSE_TAGS = frozenset(["sparse", "open", "low"])
_LEAF_OFF_NORTH = frozenset([11, 12, 1, 2, 3])
_LEAF_OFF_SOUTH = frozenset([5, 6, 7, 8, 9])
_EVERGREEN_BELOW_DEG = 35.0

COVER_M2 = {
    # crown cover seen from above at scale 1, on 0.25 m cells: the small gaps between leaves
    # count as crown, as a forester's crown cover does
    "broadleaf_tree_small": 10.0,
    "broadleaf_tree_island": 16.6,
    "conifer_fir_young": 21.0,
    "shrub_searsia": 3.5,
    "shrub_willowleaf": 1.8,
}
_FILL = 1.0
"""Of the ellipse round its footprint, what a model not in the table is taken to cover."""

Bools = npt.NDArray[np.bool_]
Floats = npt.NDArray[np.float64]
ZONE_KINDS = ("residential", "central", "industrial")
_LAND = {"residential": 1, "commercial": 2, "retail": 2, "industrial": 3}
_HOUSE_STREETS_M = 25.0


def cover_m2(asset: Any) -> float:
    """Cover from above of one library model at scale 1."""
    found = COVER_M2.get(asset.id)
    return found if found else _FILL * math.pi / 4 * asset.length_m * asset.width_m


def leaf_off(month: int | None, latitude_deg: float) -> bool:
    """Whether deciduous trees are bare: winter, poleward of 35 degrees."""
    if month is None or abs(latitude_deg) < _EVERGREEN_BELOW_DEG:
        return False
    return month in (_LEAF_OFF_NORTH if latitude_deg > 0 else _LEAF_OFF_SOUTH)


def wood_kind(value: str, tags: Mapping[str, str]) -> str:
    """``closed``, ``open``, ``scrub`` or ``heath`` for an area of the ``wood`` category."""
    if value in ("scrub", "heath"):
        return value
    density = tags.get("wood:density") or tags.get("density") or ""
    return "open" if density in _SPARSE_TAGS else "closed"


@dataclass
class Plan:
    """The built-up ground of a box, cell by cell: its zone, and how green each cell is."""

    raster: unmapped.Raster
    zone: npt.NDArray[np.int8]
    """0 outside, else 1 + the place in ``ZONE_KINDS``."""
    green: Floats
    """Vegetation seen from above, 0 to 1, of what is painted or planted so far."""
    garden: Bools
    kinds: dict[str, str] = field(default_factory=dict)
    """The zone type (a key of ``ZONES``) of each zone kind present."""
    target: dict[str, float] = field(default_factory=dict)
    woody: dict[str, float] = field(default_factory=dict)
    """Cover of trees, shrubs and hedges to add over ground that is not green, by zone kind."""
    lawn: dict[str, float] = field(default_factory=dict)
    """The share of lawn in the garden ground, by zone kind."""

    def cells(self, kind: str) -> Bools:
        return np.asarray(self.zone == 1 + ZONE_KINDS.index(kind), bool)

    def share(self, kind: str) -> float:
        cells = self.cells(kind)
        return float(self.green[cells].mean()) if cells.any() else 0.0

    def missing_m2(self, kind: str) -> float:
        """Cover still to plant for the zone to reach its target."""
        cells = self.cells(kind)
        lacking = self.target[kind] * cells.sum() - self.green[cells].sum()
        return max(float(lacking), 0.0) * self.raster.cell_m**2

    def paint_disc(self, x: float, y: float, radius_m: float) -> dict[str, float]:
        """Cover the cells of a disc; returns the area gained in each zone, m2."""
        box = (x - radius_m, y - radius_m, x + radius_m, y + radius_m)
        i, j, gx, gy = self.raster.window(box)
        inside = np.hypot(gx - x, gy - y) <= radius_m
        gain = np.where(inside, 1.0 - self.green[i, j], 0.0)
        zone = self.zone[i, j]
        found = {
            kind: float(gain[zone == 1 + n].sum()) * self.raster.cell_m**2
            for n, kind in enumerate(ZONE_KINDS)
        }
        self.green[i, j][inside] = 1.0
        return found


def _heights(building: Building, options: BuilderOptions) -> float:
    if building.height_m:
        return building.height_m
    if building.levels:
        return building.levels * options.level_height_m
    key = building.value if building.value in assumptions.BUILDING_HEIGHTS_M else "other"
    return options.building_height(key)


def zone_type(kind: str, built: float, height_m: float) -> str:
    """A key of ``ZONES`` from the share of ground under buildings and their mean height."""
    if built >= _COMPACT:
        return "compact_mid" if height_m >= _MID_M else "compact_low"
    if kind != "residential":
        return "open_mid" if height_m >= _MID_M else "large_low"
    if built < _SPARSE:
        return "sparse"
    return "open_mid" if height_m >= _MID_M else "open_low"


def plan(
    found: unmapped.Unmapped,
    land: Sequence[tuple[str, Sequence[Sequence[Sequence[float]]]]],
    buildings: Sequence[Building],
    commercial: Sequence[bool],
    vegetated: Bools,
    crowns: Sequence[tuple[float, float, float]],
    options: BuilderOptions,
) -> Plan:
    """The zones of the box and what each needs. ``land`` is ``(landuse value, rings)`` of the
    built land uses, ``vegetated`` the cells that mapped areas make green and ``crowns`` the
    ``(x, y, radius_m)`` of mapped trees."""
    raster = found.raster
    shape = (raster.rows, raster.columns)
    zone = np.zeros(shape, np.int8)
    for value, rings in sorted(land, key=lambda a: -geometry.ring_area(a[1][0])):
        i, j, cells = raster.polygon(rings)
        zone[i, j][cells] = _LAND.get(value, 0)
    residential = zone.copy()
    built = np.zeros(shape, bool)
    height = np.zeros(shape)
    near = {name: np.zeros(shape, bool) for name in ("any", "business")}
    for building, business in zip(buildings, commercial, strict=True):
        for polygon in building.polygons:
            outer = geometry.clean_ring(polygon.outer)
            if len(outer) < 3:
                continue
            i, j, cells = raster.polygon([outer, *map(geometry.clean_ring, polygon.holes)])
            built[i, j][cells] = True
            height[i, j][cells] = _heights(building, options)
            near["any"][i, j] |= cells
            if business:
                near["business"][i, j] |= cells
    # ground no land use names belongs to the buildings near it
    if near["any"].any():
        cell = raster.cell_m
        away = ndimage.distance_transform_edt(~near["any"], sampling=cell)
        zone[(zone == 0) & (away <= _HOUSE_STREETS_M)] = 1
    if near["business"].any():
        away = ndimage.distance_transform_edt(~near["business"], sampling=raster.cell_m)
        zone[(zone == 1) & (away <= assumptions.YARD_M.value)] = 2
    green = np.where(vegetated, 1.0, 0.0)
    # the private ground of houses: by a house, or in residential land that nothing claims
    taken = found.hidden | found.yards
    for cells in found.gaps.values():
        taken = taken | cells
    garden = found.gardens | ((residential == 1) & ~taken)
    # what is left of a zone is the rough ground under everything, mostly grass
    green[(zone > 0) & ~garden & ~taken & ~vegetated] = _ROUGH_GREEN
    out = Plan(raster, zone, green, garden & (zone > 0))
    for x, y, radius in crowns:
        out.paint_disc(x, y, radius)
    scale = CLIMATE_SCALE[options.climate]
    for number, kind in enumerate(ZONE_KINDS):
        cells = zone == 1 + number
        if not cells.any():
            continue
        roofs = cells & built
        share = float(roofs.sum() / cells.sum())
        mean_height = float(height[roofs].mean()) if roofs.any() else 0.0
        out.kinds[kind] = zone_type(kind, share, mean_height)
        target = (
            options.greenery
            if isinstance(options.greenery, float)
            else ZONES[out.kinds[kind]].target * scale
        )
        out.target[kind] = target
        mapped = float(out.green[cells].mean())
        garden = out.garden & cells
        room = float(garden.sum() / cells.sum())
        woody = min(WOODY_SHARE * target, max(target - mapped, 0) / max(1 - mapped, 1e-9))
        lawn = _LAWN[0]
        if room:
            needed = target - mapped - woody * (1 - mapped)
            lawn = needed / (room * (1 - woody))
            if lawn > _LAWN[1]:  # too little garden: more has to be crowns
                lawn = _LAWN[1]
                covered = mapped + room * lawn
                woody = min((target - covered) / max(1 - covered, 1e-9), 0.6)
        else:
            woody = min(max(target - mapped, 0) / max(1 - mapped, 1e-9), 0.6)
        out.lawn[kind] = float(np.clip(lawn, *_LAWN))
        out.woody[kind] = float(max(woody, 0.0))
    for kind in out.lawn:
        cells = out.garden & out.cells(kind) & (out.green < 1.0)
        out.green[cells] = out.lawn[kind]
    return out


def garden_mix(lawn: float) -> tuple[tuple[str, float], ...]:
    """Garden ground with the share of lawn given: the rest paving and soil."""
    rest = 1.0 - lawn
    return (("lawn", lawn), ("concrete_paver", 0.7 * rest), ("soil", 0.3 * rest))
