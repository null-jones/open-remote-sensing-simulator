"""Checks of a scene's ``water`` against the rest of the scene (ADR-0009, WP-8.3).

Areas are compared on a grid of points over their overlap, so a part much thinner than
1/96 of an outline's extent can be missed; the renderer then takes the shallower step.
Objects under water are checked when the scene is compiled, which knows their shapes.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from orss.scene.spec.surfaces import AreaShape
from orss.scene.spec.terrain import TerrainGround
from orss.scene.spec.water import MAX_DEPTH_M
from orss.specs.base import Problem
from orss.specs.codes import IssueCode, Severity

if TYPE_CHECKING:
    import numpy as np

    from orss.scene.spec.models import SceneSpec
    from orss.scene.spec.water import WaterBody
    from orss.scene.surface.areas import InsideAreas

__all__ = ["areas_overlap", "water_errors", "water_warnings"]

_GRID = 96
#: an area no wider than this anywhere holds no water, m
_NO_WIDTH_M = 1e-9
#: a depth below this is practically no water: more likely a mistake of units, m
_HARDLY_M = 0.001
#: a bottom steeper than this is warned of, degrees (ADR-0009, section 2)
_STEEP_DEG = 20.0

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


def areas_overlap(first: "InsideAreas", second: "InsideAreas") -> bool:
    """Whether two sets of areas share ground, on a grid over what their boxes share: touching
    is not overlapping, and a part much thinner than 1/96 of the shared box can be missed."""
    import numpy as np

    boxes = []
    for shape in (first, second):
        points = np.array([p for outer, _ in shape.areas for p in outer], np.float64)
        boxes.append((*points.min(axis=0).tolist(), *points.max(axis=0).tolist()))
    common = _shared(boxes[0], boxes[1])
    if common is None:
        return False
    at = _points(common)
    return bool(((first.evaluate(at) > 0) & (second.evaluate(at) > 0)).any())


def _has_water(area: AreaShape) -> bool:
    """Whether anything of ``area``'s outline is left outside its holes: a horizontal line
    between two corners' heights crosses it. An outline on one straight line, or one that a
    hole takes away, has none."""
    import numpy as np

    rings = [np.asarray(r, np.float64) for r in (area.outer_m, *area.holes_m)]
    heights = np.unique(np.concatenate([r[:, 1] for r in rings]))

    def spans(ring: "np.ndarray", y: float) -> list[tuple[float, float]]:
        a, b = ring, np.roll(ring, -1, axis=0)
        cross = (a[:, 1] > y) != (b[:, 1] > y)
        a, b = a[cross], b[cross]
        x = np.sort(a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
        return list(zip(x[::2].tolist(), x[1::2].tolist(), strict=True))

    for y in ((heights[1:] + heights[:-1]) / 2).tolist():
        holes = sorted(span for ring in rings[1:] for span in spans(ring, y))
        for start, end in spans(rings[0], y):
            for hole_start, hole_end in holes:
                if hole_end <= start:
                    continue
                if hole_start - start > _NO_WIDTH_M:
                    break
                start = max(start, hole_end)
            if end - start > _NO_WIDTH_M:
                return True
    return False


def _glossy(scene: "SceneSpec", name: str) -> str | None:
    """The glass, metal or coated paint that the material ``name`` draws, if any."""
    from orss.scene.layered import _walk
    from orss.scene.spec.models import GlassMaterial, Material, MetalMaterial

    if name not in scene.materials:
        return None  # an unknown reference is reported on its own
    plain, _ = _walk(scene, {name}, {})
    for used in sorted(plain):
        entry = scene.materials.get(used)
        if isinstance(entry, GlassMaterial | MetalMaterial):
            return used
        if isinstance(entry, Material) and entry.coat is not None:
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
    if water.bottom.wall_material is not None:
        found.append((("water", "bottom", "wall_material"), water.bottom.wall_material))
    return found


def _slope_errors(water: "WaterBody") -> list[Problem]:
    """A sloping bottom that is not under water everywhere inside the outline."""
    import numpy as np

    depth = water.bottom.depth
    if depth.type != "slope" or depth.slope_deg == 0:
        return []
    path = ("water", "bottom", "depth")
    if water.outline is None:
        return [
            Problem(
                (*path, "slope_deg"),
                IssueCode.CONFLICTING_FIELDS,
                "a sloping bottom without water.outline rises above the water somewhere: give "
                "an outline, or slope_deg 0",
                depth.slope_deg,
            )
        ]
    corners = np.array([p for a in water.outline.areas for p in a.outer_m], np.float64)
    azimuth = np.radians(depth.down_toward_deg)
    along = (corners - depth.at_m) @ (np.sin(azimuth), np.cos(azimuth))
    rise = np.tan(np.radians(depth.slope_deg))
    depths = depth.depth_m + rise * along
    low, high = int(np.argmin(depths)), int(np.argmax(depths))
    problems = []
    if depths[low] < -1e-9:
        x, y = corners[low]
        most = np.degrees(np.arctan(depth.depth_m / -along[low]))
        least = -rise * along[low]
        problems.append(
            Problem(
                (*path, "depth_m"),
                IssueCode.INVALID_RANGE,
                f"the sloping bottom would be {-depths[low]:.3g} m above the water at the "
                f"outline's corner ({x:g}, {y:g}): make depth_m at least {least:.4g}, or "
                f"slope_deg at most {most:.4g}",
                depth.depth_m,
            )
        )
    if depths[high] > MAX_DEPTH_M:
        x, y = corners[high]
        problems.append(
            Problem(
                (*path, "slope_deg"),
                IssueCode.OUT_OF_RANGE,
                f"the sloping bottom would be deeper than {MAX_DEPTH_M:g} m at ({x:g}, {y:g}): "
                "reduce slope_deg or depth_m",
                depth.slope_deg,
            )
        )
    return problems


def water_errors(scene: "SceneSpec") -> list[Problem]:
    """What makes a scene's water unusable."""
    water = scene.water
    if water is None:
        return []
    problems: list[Problem] = _slope_errors(water)
    if isinstance(scene.ground, TerrainGround):
        problems.append(
            Problem(
                ("water",),
                IssueCode.NOT_YET_SUPPORTED,
                "water on terrain is not there yet: use a flat ground, or remove water",
            )
        )
    for path, name in _bottom_materials(scene):
        glossy = _glossy(scene, name)
        if glossy is not None:
            what = "" if glossy == name else f" (in {name!r})"
            problems.append(
                Problem(
                    path,
                    IssueCode.NOT_YET_SUPPORTED,
                    f"glass, metal and coated bottoms are not there yet: {glossy!r}{what} is one. "
                    "Give a matt material",
                    name,
                )
            )
    zones = water.bottom.zones
    shapes = [_inside(z.areas) for z in zones]
    boxes = [_box(z.areas) for z in zones]
    if water.outline is not None and not any(_has_water(a) for a in water.outline.areas):
        problems.append(
            Problem(
                ("water", "outline", "areas"),
                IssueCode.INVALID_RANGE,
                "holds no water: its corners are on one line, or its holes take all of it. "
                "Give an outline with an area, or remove water",
            )
        )
    elif water.outline is not None:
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
            if areas_overlap(shapes[first], shapes[second]):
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
    water = scene.water
    if water is None:
        return []
    depths: list[tuple[tuple[str | int, ...], float]]
    depths = [(("water", "bottom", "depth", "depth_m"), water.bottom.depth.depth_m)]
    depths += [
        (("water", "bottom", "zones", i, "depth_m"), zone.depth_m)
        for i, zone in enumerate(water.bottom.zones)
    ]
    steep = []
    bed = water.bottom.depth
    if bed.type == "slope" and bed.slope_deg > _STEEP_DEG:
        steep.append(
            Problem(
                ("water", "bottom", "depth", "slope_deg"),
                IssueCode.APPROXIMATED,
                f"a bottom steeper than {_STEEP_DEG:g} degrees: its light is approximate "
                "(errors to 7 % at 30 degrees, not tested beyond)",
                bed.slope_deg,
                severity=Severity.WARNING,
            )
        )
    bottom = water.bottom
    # without them there is no edge for a wall to stand on (a sloping bottom has an outline)
    if bottom.wall_material is not None and water.outline is None and not bottom.zones:
        steep.append(
            Problem(
                ("water", "bottom", "wall_material"),
                IssueCode.CONFLICTING_FIELDS,
                "water without an outline and without zones has no walls, so this material "
                "shows nowhere: give water.outline or bottom.zones, or remove it",
                severity=Severity.WARNING,
            )
        )
    return (
        steep
        + [
            Problem(
                path,
                IssueCode.APPROXIMATED,
                f"{depth:g} m is under 1 mm, practically no water: depths are in metres. For dry "
                "ground, leave the place out of the water's outline",
                severity=Severity.WARNING,
            )
            for path, depth in depths
            if depth < _HARDLY_M
        ]
        + _content_warnings(water)
    )


#: ``(path below content, most that the fits cover, unit, what is beyond them)``
_FIT_LIMITS = (
    (("chlorophyll_mg_m3",), 25.0, "mg/m3", "the laws of algae are fitted below it"),
    (("minerals_mg_l",), 100.0, "mg/L", "the laws of minerals are fitted below it"),
    (
        ("cyanobacteria", "chlorophyll_mg_m3"),
        500.0,
        "mg/m3",
        "a bloom so dense floats as a scum, which is not modelled",
    ),
    (("dissolved_440_per_m",), 20.0, "1/m", "few measured waters are browner"),
)


#: phycocyanin over chlorophyll-a beyond which the two do not fit: a choice of ORSS
_MOST_PHYCOCYANIN_PER_CHLOROPHYLL = 5.0


def _content_warnings(water: "WaterBody") -> list[Problem]:
    found = []
    for path, most, unit, why in _FIT_LIMITS:
        value: object = water.content
        for name in path:
            value = getattr(value, name, None)
        if isinstance(value, float) and value > most:
            found.append(
                Problem(
                    ("water", "content", *path),
                    IssueCode.APPROXIMATED,
                    f"{value:g} {unit} is above {most:g}: {why}; the result there is carried "
                    "on, not validated",
                    severity=Severity.WARNING,
                )
            )
    cyano = None if water.content is None else water.content.cyanobacteria
    if cyano is not None and cyano.phycocyanin_mg_m3:
        pigment, chlorophyll = cyano.phycocyanin_mg_m3, cyano.chlorophyll_mg_m3
        if pigment > _MOST_PHYCOCYANIN_PER_CHLOROPHYLL * chlorophyll:
            found.append(
                Problem(
                    ("water", "content", "cyanobacteria", "phycocyanin_mg_m3"),
                    IssueCode.APPROXIMATED,
                    f"{pigment:g} mg/m3 of phycocyanin with {chlorophyll:g} mg/m3 of "
                    f"chlorophyll: cyanobacteria rarely have more than "
                    f"{_MOST_PHYCOCYANIN_PER_CHLOROPHYLL:g} times their chlorophyll; give "
                    "cyanobacteria.chlorophyll_mg_m3 to match, or leave phycocyanin_mg_m3 out",
                    severity=Severity.WARNING,
                )
            )
    return found
