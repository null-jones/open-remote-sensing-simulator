"""A water body of a render scene: the interface that the scene document (WP-8.3) fills.

    scene = with_water(compile_scene(document), Water(bottom=(BottomZone(2.0, sand),), ...))

The surface is level at :attr:`Water.level_m` and covers :attr:`Water.outline` (everywhere if
there is none). Where it covers, the endless ground plane *is* the water surface; the bottom is
below it and seen along the refracted ray. ``material`` numbers are those of the scene's
material table (the order given to ``build_scene``, or a layered surface's marker such as
``scene.ground_material``), so that the bottom uses the layers of ADR-0002.

What this version does: flat water that absorbs and scatters (ADR-0009, WP-8.2 and 8.1b) over
a bed of level zones and a level or sloping rest, with upright walls at the outline and at the
steps (:mod:`orss.render.water_bed`, WP-8.9a). No waves or shores; a scene with terrain is
refused; objects below the surface are not seen through it and only cast shadows on the bottom.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from orss.errors import RenderError
from orss.render.materials import LAMBERT
from orss.render.water_bed import Bed, Slope, bed_of
from orss.render.water_column import WaterOptics, pure_water
from orss.scene.surface.areas import InsideAreas

if TYPE_CHECKING:
    from orss.render.scene import RenderScene

__all__ = ["WATER_LABEL", "BottomZone", "Slope", "Water", "water_shape_sha256", "with_water"]

WATER_LABEL = "water"
"""The material and class of the surface in the truth layers."""


@dataclass(frozen=True, eq=False)
class BottomZone:
    """A part of the bottom: level, or, for the rest, sloping (:attr:`Water.slope`).

    Attributes:
        depth_m: below the water level, m, >= 0; of a sloping rest, at the slope's point.
        material: of the bottom there (module docstring).
        areas: where, seen from above (metres east and north); None: everywhere else.
    """

    depth_m: float
    material: int
    areas: InsideAreas | None = None


@dataclass(frozen=True, eq=False)
class Water:
    """A level water body.

    Attributes:
        bottom: the zones. The last one has no areas; the others are level parts in it, and,
            over a level rest, not deeper than it. Where a part of the bed is shallower than
            the next, and at the outline, there is an upright wall with the material of the
            shallower part (at the outline, of the part it borders).
        optics: absorption, scattering and refractive index
            (:func:`~orss.render.water_column.pure_water` by default: fresh water with its own
            molecular scattering).
        outline: where the water is; None: everywhere.
        level_m: of the surface in the scene's height frame. With an outline it must be 0, the
            ground plane.
        slope: of the rest of the bottom; None: level. A slope above 0 needs an outline
            inside which the depth is not below 0.
        wall_material: of every wall; None: that of the zone a wall belongs to.
    """

    bottom: tuple[BottomZone, ...]
    optics: WaterOptics = field(default_factory=pure_water)
    outline: InsideAreas | None = None
    level_m: float = 0.0
    slope: Slope | None = None
    wall_material: int | None = None

    @cached_property
    def bed(self) -> Bed:
        """What finds where a ray under the water stops."""
        return bed_of(self)

    def __post_init__(self) -> None:
        if not self.bottom or self.bottom[-1].areas is not None:
            raise RenderError("water.bottom: the last zone is the rest of the bottom: no areas")
        if any(zone.areas is None for zone in self.bottom[:-1]):
            raise RenderError("water.bottom: only the last zone may be without areas")
        depths = [zone.depth_m for zone in self.bottom]
        if not all(np.isfinite(depths)) or min(depths) < 0:
            raise RenderError("water.bottom: depth_m must be finite and not negative")
        sloping = self.slope is not None and self.slope.slope_deg > 0
        if max(depths) > depths[-1] and not sloping:
            raise RenderError("water.bottom: no step may be deeper than the last zone, the rest")
        if self.slope is not None:
            self._check_slope(depths[-1], self.slope)
        if not np.isfinite(self.level_m):
            raise RenderError("water.level_m must be finite")
        if self.outline is not None and self.level_m != 0:
            raise RenderError(
                "water.level_m must be 0 with an outline: the ground beside the water is at 0"
            )

    def _check_slope(self, depth_m: float, slope: Slope) -> None:
        values = (*slope.at_m, slope.slope_deg, slope.down_toward_deg)
        if not all(np.isfinite(values)) or not 0 <= slope.slope_deg <= 45:
            raise RenderError("water.slope: finite, slope_deg from 0 to 45")
        if slope.slope_deg == 0:
            return
        if self.outline is None:
            raise RenderError(
                "water.slope: a sloping bottom needs an outline; without one it rises above "
                "the water"
            )
        corners = np.concatenate([np.asarray(o, np.float64) for o, _ in self.outline.areas])
        depths = depth_m + (corners - slope.at_m) @ slope.gradient
        if depths.min() < -1e-9:
            x, y = corners[int(np.argmin(depths))]
            raise RenderError(
                f"water.slope: the bottom would be above the water at ({x:g}, {y:g}): "
                f"{depths.min():.3g} m deep"
            )


def water_shape_sha256(water: Water) -> str:
    """A digest of where the water and the parts of its bed are: the outline and, zone by zone,
    depth, material and areas; and the slope and the wall material, if any."""

    def shape(areas: InsideAreas | None) -> object:
        if areas is None:
            return None
        outlines = [
            [np.asarray(ring, np.float64).tolist() for ring in (outer, *holes)]
            for outer, holes in areas.areas
        ]
        lines = [
            [np.asarray(points, np.float64).tolist(), float(width)] for points, width in areas.lines
        ]
        return [outlines, lines]

    record = [
        shape(water.outline),
        [[zone.depth_m, zone.material, shape(zone.areas)] for zone in water.bottom],
    ]
    if water.slope is not None and water.slope.slope_deg > 0:
        s = water.slope
        record.append(["slope", list(s.at_m), s.slope_deg, s.down_toward_deg])
    if water.wall_material is not None:
        record.append(["wall", water.wall_material])
    return hashlib.sha256(json.dumps(record).encode()).hexdigest()


def _check_bottom(scene: RenderScene, materials: Sequence[int]) -> None:
    """The bottom must be Lambertian without maps (ADR-0009, section 4)."""
    table = scene.materials
    layered = scene.layered
    for material in materials:
        if not 0 <= material < len(table.materials):
            raise RenderError(f"water.bottom: material {material} is not in the scene")
        rows = [material]
        if layered is not None and layered.entry_of[material] >= 0:
            entry = layered.entries[layered.entry_of[material]]
            if entry.under_map:
                raise RenderError("water.bottom: a mapped surface cannot be a bottom yet")
            rows = [material] if entry.mixed else list(entry.materials)
        for row in rows:
            maps = (table.mix_texture[row], table.scale_texture[row], table.tint_texture[row])
            if table.kind[row] != LAMBERT or max(maps) >= 0:
                raise RenderError(
                    "water.bottom: a bottom is matt, without texture maps; material "
                    f"{material} is not"
                )


def _bed_materials(water: Water) -> list[int]:
    walls = [] if water.wall_material is None else [water.wall_material]
    return [*(zone.material for zone in water.bottom), *walls]


def with_water(scene: RenderScene, water: Water) -> RenderScene:
    """``scene`` with ``water``, and the material and class :data:`WATER_LABEL`.

    Raises:
        RenderError: the scene has terrain (WP-8.9), or a bottom material that is not matt.
    """
    if scene.terrain is not None:
        raise RenderError("water on terrain is not supported yet (ADR-0009, WP-8.9)")
    _check_bottom(scene, _bed_materials(water))
    labels = scene.labels
    materials, classes = labels.materials, labels.classes
    if WATER_LABEL not in materials:
        materials = (*materials, WATER_LABEL)
    if WATER_LABEL not in classes:
        classes = (*classes, WATER_LABEL)
    return replace(scene, water=water, labels=replace(labels, materials=materials, classes=classes))
