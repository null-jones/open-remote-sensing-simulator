"""Checks of a scene's ``water`` against the rest of the scene (ADR-0009, WP-8.3).

Areas are compared on a grid of points over their overlap, so a part much thinner than
1/96 of an outline's extent can be missed; the renderer then takes the shallower step.
Objects under water are checked when the scene is compiled, which knows their shapes.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from orss.scene.spec.surfaces import AreaShape, LayeredMaterial
from orss.scene.spec.terrain import TerrainGround
from orss.specs.base import Problem
from orss.specs.codes import IssueCode, Severity

if TYPE_CHECKING:
    import numpy as np

    from orss.scene.spec.models import SceneSpec
    from orss.scene.surface.areas import InsideAreas

__all__ = ["water_errors", "water_warnings"]

_GRID = 96
#: a zone with less than this share of it inside the outline is worth a warning
_OUTSIDE_SHARE = 0.01

Box = tuple[float, float, float, float]


def _inside(areas: Sequence[AreaShape]) -> "InsideAreas":
    from orss.scene.surface import InsideAreas

    return InsideAreas([(a.outer_m, a.holes_m) for a in areas])


def _box(areas: Sequence[AreaShape]) -> Box:
    import numpy as np

    points = np.array([p for a in areas for p in a.outer_m], np.float64)
    low, high = points.min(axis=0), points.max(axis=0)
    return float(low[0]), float(low[1]), float(high[0]), float(high[1])


def _points(box: Box) -> "np.ndarray":
    """Cell centres of a grid over ``box``, so that a shared edge is not on them by design."""
    import numpy as np

    along = (np.arange(_GRID) + 0.5) / _GRID
    x, y = np.meshgrid(box[0] + along * (box[2] - box[0]), box[1] + along * (box[3] - box[1]))
    return np.stack([x.ravel(), y.ravel()], axis=1)


def _shared(first: Box, second: Box) -> Box | None:
    low = (max(first[0], second[0]), max(first[1], second[1]))
    high = (min(first[2], second[2]), min(first[3], second[3]))
    if high[0] - low[0] <= 1e-9 or high[1] - low[1] <= 1e-9:
        return None
    return (*low, *high)


def _glossy(scene: "SceneSpec", name: str) -> str | None:
    """The glass or metal that the material ``name`` draws, if any."""
    from orss.scene.layered import _walk
    from orss.scene.spec.models import GlassMaterial, MetalMaterial

    if name not in scene.materials:
        return None  # an unknown reference is reported on its own
    plain, _ = _walk(scene, {name}, {})
    for used in sorted(plain):
        if isinstance(scene.materials.get(used), GlassMaterial | MetalMaterial):
            return used
    return None


def _bottom_materials(scene: "SceneSpec") -> list[tuple[tuple[str | int, ...], str]]:
    """``(path, material)`` of every part of the bottom, with the ground's where none is said."""
    water = scene.water
    assert water is not None  # noqa: S101 - callers check
    rest = water.bottom.material or scene.ground.material
    found: list[tuple[tuple[str | int, ...], str]] = [(("water", "bottom", "material"), rest)]
    for number, zone in enumerate(water.bottom.zones):
        if zone.material is not None:
            found.append((("water", "bottom", "zones", number, "material"), zone.material))
    return found


def water_errors(scene: "SceneSpec") -> list[Problem]:
    """What makes a scene's water unusable."""
    water = scene.water
    if water is None:
        return []
    problems: list[Problem] = []
    if isinstance(scene.ground, TerrainGround):
        problems.append(
            Problem(
                ("water",),
                IssueCode.NOT_YET_SUPPORTED,
                "water on terrain is not there yet: use a flat ground, or remove water",
            )
        )
    for path, name in _bottom_materials(scene):
        if isinstance(scene.materials.get(name), LayeredMaterial) or name in scene.materials:
            glossy = _glossy(scene, name)
            if glossy is not None:
                what = "" if glossy == name else f" (in {name!r})"
                problems.append(
                    Problem(
                        path,
                        IssueCode.NOT_YET_SUPPORTED,
                        f"glass and metal bottoms are not there yet: {glossy!r}{what} is one. "
                        "Give a matt material",
                        name,
                    )
                )
    zones = water.bottom.zones
    shapes = [_inside(z.areas) for z in zones]
    boxes = [_box(z.areas) for z in zones]
    if water.outline is not None:
        outline = _inside(water.outline.areas)
        for number, (shape, box) in enumerate(zip(shapes, boxes, strict=True)):
            points = _points(box)
            points = points[shape.evaluate(points) > 0]
            if len(points) and not (outline.evaluate(points) > 0).any():
                problems.append(
                    Problem(
                        ("water", "bottom", "zones", number, "areas"),
                        IssueCode.INVALID_RANGE,
                        "lies outside water.outline, so it would never be seen: move it inside "
                        "the outline, or widen the outline",
                    )
                )
    for second in range(len(zones)):
        for first in range(second):
            common = _shared(boxes[first], boxes[second])
            if common is None:
                continue
            points = _points(common)
            both = (shapes[first].evaluate(points) > 0) & (shapes[second].evaluate(points) > 0)
            if both.any():
                problems.append(
                    Problem(
                        ("water", "bottom", "zones", second, "areas"),
                        IssueCode.INVALID_RANGE,
                        "overlaps {related}: zones may touch but not overlap. Cut a hole in one "
                        "(holes_m) or move its edge",
                        related=("water", "bottom", "zones", first, "areas"),
                    )
                )
    return problems


def water_warnings(scene: "SceneSpec") -> list[Problem]:
    """What is probably not meant."""
    import numpy as np

    water = scene.water
    if water is None:
        return []
    found: list[Problem] = []
    if water.outline is None:
        return found
    outline = _inside(water.outline.areas)
    for number, zone in enumerate(water.bottom.zones):
        points = _points(_box(zone.areas))
        points = points[_inside(zone.areas).evaluate(points) > 0]
        if len(points):
            outside = float(np.mean(outline.evaluate(points) <= 0))
            if _OUTSIDE_SHARE < outside < 1:
                found.append(
                    Problem(
                        ("water", "bottom", "zones", number, "areas"),
                        IssueCode.APPROXIMATED,
                        f"reaches {outside:.0%} outside water.outline; that part is under the "
                        "ground",
                        severity=Severity.WARNING,
                    )
                )
    return found
