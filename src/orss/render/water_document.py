"""A scene document's ``water`` as the renderer's :class:`~orss.render.water.Water` (WP-8.3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np

from orss.errors import RenderError
from orss.render.geometry import TriangleMesh
from orss.render.optical_constants import named_constants
from orss.render.water import BottomZone, Water
from orss.render.water_column import WaterOptics, pure_water
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.water import WaterBody
from orss.scene.surface.areas import InsideAreas
from orss.specs.issues import json_pointer

__all__ = [
    "OPTICS_NOTE",
    "bottom_materials",
    "check_above_water",
    "compile_water",
    "document_optics",
]

_HIGHEST_NM = 2600.0

OPTICS_NOTE = (
    "Water: absorption only, pure fresh water. Its absorption below 700 nm is illustrative, "
    "not measured; from 700 nm and its refractive index it is Segelstein's (1981). No "
    "scattering, turbidity, waves or walls."
)


@lru_cache(maxsize=1)
def document_optics() -> WaterOptics:
    """:func:`~orss.render.water_column.pure_water`, carried from 2500 to 2600 nm with the same
    constants, so that a band near 2500 nm has a value."""
    base = pure_water()
    last = float(base.wavelength_nm[-1])
    above = np.arange(last + 5.0, _HIGHEST_NM + 1.0, 5.0)
    n, k = named_constants("water").evaluate(above)
    return WaterOptics(
        np.concatenate([base.wavelength_nm, above]),
        np.concatenate([base.absorption_per_m, 4.0 * np.pi * k / (above * 1e-9)]),
        np.concatenate([base.n, n]),
        np.concatenate([base.k, k]),
    )


def bottom_materials(scene: SceneSpec) -> tuple[str, ...]:
    """The materials of the bottom, the rest first, then each zone's; none without water."""
    water = scene.water
    if water is None:
        return ()
    rest = water.bottom.material or scene.ground.material
    return (rest, *(z.material or rest for z in water.bottom.zones))


def compile_water(water: WaterBody, materials: Sequence[int]) -> Water:
    """``water`` of a document; ``materials`` are the table numbers of
    :func:`bottom_materials` (the rest first)."""

    def inside(areas: Sequence[object]) -> InsideAreas:
        return InsideAreas([(a.outer_m, a.holes_m) for a in areas])  # type: ignore[attr-defined]

    rest, *steps = materials
    zones = [
        BottomZone(zone.depth_m, material, inside(zone.areas))
        for zone, material in zip(water.bottom.zones, steps, strict=True)
    ]
    zones.append(BottomZone(water.bottom.depth.depth_m, rest))
    return Water(
        tuple(zones),
        document_optics(),
        None if water.outline is None else inside(water.outline.areas),
        water.level_m,
    )


def check_above_water(
    water: WaterBody,
    object_ids: Sequence[str],
    meshes: Sequence[TriangleMesh],
    placed: Sequence[tuple[int, np.ndarray]],
    bounds: Callable[[TriangleMesh], tuple[np.ndarray, np.ndarray]] = lambda m: (
        m.vertices.min(axis=0),
        m.vertices.max(axis=0),
    ),
) -> None:
    """Refuse an object that lies wholly under the water, which no picture would show (it is
    seen only as a shadow on the bottom). ``placed`` is ``(mesh, 3 x 4 matrix)`` of each
    object of ``object_ids``; the test is on the box around its mesh.

    Raises:
        RenderError: with the object's path.
    """
    outline = None
    if water.outline is not None:
        outline = InsideAreas([(a.outer_m, a.holes_m) for a in water.outline.areas])
    boxes: dict[int, np.ndarray] = {}
    for name, (mesh, matrix) in zip(object_ids, placed, strict=True):
        if mesh not in boxes:
            low, high = bounds(meshes[mesh])
            corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
            boxes[mesh] = np.where(np.array(corners), high, low)
        at = boxes[mesh] @ matrix[:, :3].T + matrix[:, 3]
        if at[:, 2].max() > water.level_m + 1e-6:
            continue
        points = np.concatenate([at[:, :2], at[:, :2].mean(axis=0, keepdims=True)])
        if outline is not None and not (outline.evaluate(points) > 0).any():
            continue  # under the ground beside the water
        raise RenderError(
            f"object {name!r} lies wholly under the water, where nothing is seen but its shadow "
            f"on the bottom (the water level is {water.level_m:g} m): raise it above the water, "
            "move it outside the water's outline, or remove it",
            pointer=json_pointer(["objects", name, "transform", "translation_m"]),
        )
