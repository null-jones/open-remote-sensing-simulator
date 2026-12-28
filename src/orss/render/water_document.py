"""A scene document's ``water`` as the renderer's :class:`~orss.render.water.Water` (WP-8.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from orss.errors import RenderError
from orss.render.geometry import TriangleMesh
from orss.render.water import BottomZone, Slope, Water
from orss.render.water_column import WaterOptics
from orss.render.water_constituents import Constituents, constituent_optics, illustrative_values
from orss.render.water_hulls import DryHulls
from orss.scene.spec.models import ExtrudedPolygon, SceneObject, SceneSpec
from orss.scene.spec.water import WaterBody
from orss.scene.spec.water_checks import areas_overlap
from orss.scene.surface.areas import InsideAreas
from orss.specs.issues import json_pointer

__all__ = [
    "OPTICS_NOTE",
    "bottom_materials",
    "check_above_water",
    "compile_water",
    "constituents",
    "document_optics",
    "optics_note",
    "over_water",
]

OPTICS_NOTE = (
    "Water: pure fresh water, which absorbs light and scatters it a little (its own molecules, "
    "Morel 1974). Its absorption below 700 nm is illustrative, not measured; from 700 nm and its "
    "refractive index it is Segelstein's (1981). The light is that of level layers without end, "
    "also on walls and slopes (approximate): no turbidity, algae or waves."
)


def constituents(water: WaterBody) -> Constituents:
    """What a document's water has in it, for :mod:`orss.render.water_constituents`."""
    content = water.content
    if content is None:
        return Constituents()
    cyano = content.cyanobacteria
    return Constituents(
        minerals_mg_l=content.minerals_mg_l,
        chlorophyll_mg_m3=content.chlorophyll_mg_m3,
        cyanobacteria_chlorophyll_mg_m3=0.0 if cyano is None else cyano.chlorophyll_mg_m3,
        phycocyanin_mg_m3=None if cyano is None else cyano.phycocyanin_mg_m3,
        dissolved_440_per_m=content.dissolved_440_per_m,
        minerals_backscatter_fraction=content.minerals_backscatter_fraction,
    )


def document_optics(water: WaterBody) -> WaterOptics:
    """The optics of a document's water, at 350 to 4000 nm."""
    return constituent_optics(constituents(water), water.salinity)


def optics_note(water: WaterBody) -> str:
    """What the run says about the optics of this water and what of them is illustrative."""
    found = constituents(water)
    if found.empty:
        if water.salinity == "fresh":
            return OPTICS_NOTE
        return OPTICS_NOTE.replace("pure fresh water", "pure sea water")
    amounts = [
        f"{value:g} {unit} {what}"
        for value, unit, what in (
            (found.minerals_mg_l, "mg/L", "minerals"),
            (found.chlorophyll_mg_m3, "mg/m3", "chlorophyll of algae"),
            (found.cyanobacteria_chlorophyll_mg_m3, "mg/m3", "chlorophyll of cyanobacteria"),
            (found.phycocyanin_mg_m3, "mg/m3", "phycocyanin"),
            (found.dissolved_440_per_m, "1/m", "dissolved matter at 440 nm"),
        )
        if value
    ]
    doubts = ("pure water's absorption below 700 nm", *illustrative_values(found))
    stand_in = (
        " The cyanobacteria absorb as a species without gas vacuoles (Synechococcus), standing "
        "in for bloom-forming ones, and scatter as a bright surface bloom of vacuolate ones."
        if found.cyanobacteria_chlorophyll_mg_m3
        else ""
    )
    return (
        f"Water: {water.salinity} water with {', '.join(amounts)}, the same at every depth. "
        f"Illustrative, not measured: {'; '.join(doubts)}. Pigments: measured cultures "
        f"(Clementson and Wojtasiewicz, 2019).{stand_in} Left out: Raman scattering and "
        "fluorescence "
        "(the 685 nm peak of chlorophyll is missing), waves. Beyond 900 nm water "
        "absorbs nearly everything: pigments are 0 beyond 800 nm and the laws of particles and "
        "dissolved matter are carried on."
    )


def bottom_materials(scene: SceneSpec) -> tuple[str, ...]:
    """The materials of the bottom, the rest first, then each zone's, then the walls' where
    one is stated; none without water."""
    water = scene.water
    if water is None:
        return ()
    rest = water.bottom.material or scene.ground.material
    walls = () if water.bottom.wall_material is None else (water.bottom.wall_material,)
    return (rest, *(z.material or rest for z in water.bottom.zones), *walls)


def compile_water(water: WaterBody, materials: Sequence[int]) -> Water:
    """``water`` of a document; ``materials`` are the table numbers of
    :func:`bottom_materials` (the rest first)."""

    def inside(areas: Sequence[object]) -> InsideAreas:
        return InsideAreas([(a.outer_m, a.holes_m) for a in areas])  # type: ignore[attr-defined]

    rest, *steps = materials
    wall = steps.pop() if water.bottom.wall_material is not None else None
    depth = water.bottom.depth
    slope = None
    if depth.type == "slope":
        slope = Slope(depth.at_m, depth.slope_deg, depth.down_toward_deg)
    zones = [
        BottomZone(zone.depth_m, material, inside(zone.areas))
        for zone, material in zip(water.bottom.zones, steps, strict=True)
    ]
    zones.append(BottomZone(water.bottom.depth.depth_m, rest))
    return Water(
        tuple(zones),
        document_optics(water),
        None if water.outline is None else inside(water.outline.areas),
        water.level_m,
        slope,
        wall,
    )


def over_water(rings: Sequence[np.ndarray], outline: InsideAreas | None) -> bool:
    """Whether an object's footprint has water under it: ``rings`` its outline and then its
    holes, ``(n, 2)`` metres east and north, seen from above; ``outline`` the water's, None:
    everywhere. Touching the water's edge is not being over it."""
    if outline is None:
        return True
    outer = rings[0]
    if len(outer) >= 3 and np.ptp(outer, axis=0).min() > 1e-9:
        if areas_overlap(InsideAreas([(outer, rings[1:])]), outline):  # type: ignore[list-item]
            return True
        if len(rings) > 1:
            return False
    # a footprint without width, or thinner than the grid: its middle
    return bool(outline.evaluate(outer.mean(axis=0)[None])[0] > 0)


def _hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of ``(n, 2)`` points, or the points if they are on one line."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        found: np.ndarray = points[ConvexHull(points).vertices]
    except QhullError:
        return points
    return found


def check_above_water(
    water: WaterBody,
    objects: Mapping[str, SceneObject],
    meshes: Sequence[TriangleMesh],
    placed: Sequence[tuple[int, np.ndarray]],
    dry: DryHulls | None = None,
) -> None:
    """Refuse an object that lies wholly under the water, which no picture would show (it is
    seen only as a shadow on the bottom). Two things are seen all the same and stay: a part of
    a floating thing (all objects of an ``instance_id`` of which one floats) that reaches above
    the water, and whatever lies, by the middle of its box, in a dry hull of ``dry``. ``placed``
    is
    ``(mesh, 3 x 4 matrix)`` of each of ``objects``; heights are those of the box around its
    mesh, and what has water under it is judged by the outline of an extruded polygon, else by
    that box seen from above.

    Raises:
        RenderError: with the object's path.
    """
    outline = None
    if water.outline is not None:
        outline = InsideAreas([(a.outer_m, a.holes_m) for a in water.outline.areas])
    boxes: dict[int, np.ndarray] = {}
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    heights = []
    for mesh, matrix in placed:
        if mesh not in boxes:
            vertices = meshes[mesh].vertices
            boxes[mesh] = np.where(corners, vertices.max(axis=0), vertices.min(axis=0))
        heights.append(float((boxes[mesh] @ matrix[2, :3] + matrix[2, 3]).max()))
    floating = {item.instance_id for item in objects.values() if item.floating}
    afloat = {
        item.instance_id
        for item, top in zip(objects.values(), heights, strict=True)
        if item.instance_id in floating and top > water.level_m + 1e-6
    }
    for (name, item), (mesh, matrix), top in zip(objects.items(), placed, heights, strict=True):
        at = boxes[mesh] @ matrix[:, :3].T + matrix[:, 3]
        if top > water.level_m + 1e-6 or item.instance_id in afloat:
            continue
        if dry is not None and dry.covers(
            (at[:, :2].min(axis=0) + at[:, :2].max(axis=0))[None] / 2
        ):
            continue  # lies in a boat
        if isinstance(item.geometry, ExtrudedPolygon):
            rings = [
                np.asarray(ring, np.float64) @ matrix[:2, :2].T + matrix[:2, 3]
                for ring in (item.geometry.outer_m, *item.geometry.holes_m)
            ]
        else:
            rings = [_hull(at[:, :2])]
        if not over_water(rings, outline):
            continue  # under the ground beside the water
        raise RenderError(
            f"object {name!r} lies wholly under the water, where nothing is seen but its shadow "
            f"on the bottom (the water level is {water.level_m:g} m): raise it above the water, "
            "move it outside the water's outline, or remove it",
            pointer=json_pointer(["objects", name, "transform", "translation_m"]),
        )
