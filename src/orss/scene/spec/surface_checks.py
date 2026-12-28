"""Rules on layered surfaces beyond the types: hidden layers, markings off the surface,
brightness that would exceed 1, and documents too expensive to evaluate.

The time limit is on seconds per million evaluated points (the fitted charges are in
:mod:`orss.scene.spec.surface_cost`), with bounds on how many random shapes a surface may have
and how many may overlap one point.
"""

import functools
import math
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from orss.scene.spec.surfaces import (
    ArcStroke,
    ArrowStroke,
    BaysStroke,
    BlendLayer,
    CracksLayer,
    CrossingStroke,
    InsideAreasMask,
    LayeredMaterial,
    MarkingsLayer,
    NearObjectsMask,
    NoiseLayer,
    OfLayerMask,
    PatchesLayer,
    PathsLayer,
    PolylineStroke,
    RampArea,
    RampBase,
    RampLayer,
    RampStop,
    RectangleStroke,
    SegmentStroke,
    SpotsLayer,
    Stroke,
    terrain_uses,
)
from orss.specs.base import Problem, name_listing
from orss.specs.codes import IssueCode, Severity

if TYPE_CHECKING:
    import numpy as np

    from orss.scene.spec.models import SceneSpec, Transform

MAX_SECONDS_PER_MILLION = 30.0
"""Largest estimated time to evaluate one surface at a million points."""
MAX_SHAPES = 1_000_000
"""Most random or listed shapes (patches, spots, crack pieces, strokes) over one surface."""
MAX_EDGE_TESTS = 2000.0
"""Most outline edges and line pieces one point may be tested against in an ``inside_areas``
mask: about 20 microseconds per point on one core."""
MAX_OVERLAP = 100.0
"""Most random shapes expected to overlap the neighbourhood of one point."""

Point = tuple[float, float]

_EDGE_TOLERANCE_M = 0.01


def surfaces_of(scene: "SceneSpec") -> Iterator[tuple[str, LayeredMaterial]]:
    """The layered surfaces of the materials table."""
    for name, material in scene.materials.items():
        if isinstance(material, LayeredMaterial):
            yield name, material


# --------------------------------------------------------------------------- geometry of strokes


def _turn(x: float, y: float, rotation_deg: float) -> Point:
    turn = math.radians(rotation_deg)
    cos, sin = math.cos(turn), math.sin(turn)
    return x * cos - y * sin, x * sin + y * cos


def _offset(centre: Point, x: float, y: float, rotation_deg: float) -> Point:
    dx, dy = _turn(x, y, rotation_deg)
    return centre[0] + dx, centre[1] + dy


def rectangle_corners(centre: Point, size: Point, rotation_deg: float) -> list[Point]:
    """The four corners of an oriented rectangle."""
    half_x, half_y = size[0] / 2, size[1] / 2
    return [
        _offset(centre, sx * half_x, sy * half_y, rotation_deg)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]


def bay_lines(stroke: BaysStroke) -> list[tuple[Point, Point]]:
    """The painted lines of a row of bays, as segments."""
    start = stroke.start_m
    lines = [
        (
            _offset(start, n * stroke.bay_width_m, 0.0, stroke.rotation_deg),
            _offset(start, n * stroke.bay_width_m, stroke.depth_m, stroke.rotation_deg),
        )
        for n in range(stroke.count + 1)
    ]
    if stroke.back_line:
        far = stroke.count * stroke.bay_width_m
        lines.append(
            (
                _offset(start, 0.0, stroke.depth_m, stroke.rotation_deg),
                _offset(start, far, stroke.depth_m, stroke.rotation_deg),
            )
        )
    return lines


def stroke_points(stroke: Stroke) -> list[Point]:
    """Points along the middle of a drawing element (its corners and ends)."""
    if isinstance(stroke, SegmentStroke):
        return [stroke.start_m, stroke.end_m]
    if isinstance(stroke, PolylineStroke):
        return list(stroke.points_m)
    if isinstance(stroke, ArcStroke):
        return [
            _offset(
                stroke.center_m, stroke.radius_m, 0.0, stroke.start_deg + stroke.sweep_deg * n / 16
            )
            for n in range(17)
        ]
    if isinstance(stroke, RectangleStroke):
        return rectangle_corners(stroke.center_m, stroke.size_m, stroke.rotation_deg)
    if isinstance(stroke, ArrowStroke):
        return [stroke.tail_m, _offset(stroke.tail_m, stroke.length_m, 0.0, stroke.rotation_deg)]
    if isinstance(stroke, CrossingStroke):
        return rectangle_corners(
            stroke.center_m, (stroke.span_m, stroke.length_m), stroke.rotation_deg
        )
    return [point for line in bay_lines(stroke) for point in line]


def _inside(point: Point, polygon: Sequence[Point]) -> bool:
    x, y = point
    inside = False
    for (ax, ay), (bx, by) in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        length2 = (bx - ax) ** 2 + (by - ay) ** 2
        t = 0.0
        if length2 > 0:
            t = min(1.0, max(0.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length2))
        if math.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)) <= _EDGE_TOLERANCE_M:
            return True
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def _roof(outer_m: tuple[Point, ...], turn_deg: float, place: "Transform") -> list[Point]:
    """An extruded polygon's outline on the ground (holes ignored)."""
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    east, north = place.translation_m[0], place.translation_m[1]
    return [
        (
            east + c * x * place.scale[0] - s * y * place.scale[1],
            north + s * x * place.scale[0] + c * y * place.scale[1],
        )
        for x, y in outer_m
    ]


def _areas(scene: "SceneSpec", name: str, surface: LayeredMaterial) -> list[list[Point]]:
    """Polygons the surface lies on: its ``area``, else the footprints of the flat objects that
    are its only users. Empty when unbounded or unknown."""
    area = surface.area
    if area is not None:
        if area.type == "polygon":
            return [list(area.vertices_m)]
        return [rectangle_corners(area.center_m, area.size_m, area.rotation_deg)]
    if scene.ground.material == name:
        return []
    for entry in scene.scatter.values():
        for choice in entry.choices:
            drawn = [w.material for w in choice.materials or ()]
            if name in (choice.material, *drawn, *(choice.slots or {}).values()):
                return []
    found: list[list[Point]] = []
    for obj in scene.objects.values():
        if name not in (obj.material, *(obj.slots or {}).values()):
            continue
        geometry = obj.geometry
        place = obj.transform
        if geometry.type == "extruded_polygon":
            # only its roof can be layered
            if (obj.slots or {}).get("roof", obj.material) != name:
                continue
            found.append(_roof(geometry.outer_m, place.rotation_deg[2], place))
            continue
        if geometry.type not in ("plane", "box"):
            return []
        size = (geometry.size_m[0] * place.scale[0], geometry.size_m[1] * place.scale[1])
        centre = (place.translation_m[0], place.translation_m[1])
        found.append(rectangle_corners(centre, size, place.rotation_deg[2]))
    return found


# --------------------------------------------------------------------------- cost


def _peak(layer: object) -> float:
    """How much denser than its mean a gathered layer is at most (and is generated at)."""
    cluster = getattr(layer, "cluster", None)
    return 1.0 if cluster is None else 1.0 + 3.0 * cluster.contrast


def _random_shapes(layer: object) -> tuple[float, float]:
    """``(shapes per square metre, shapes expected near one point)`` of a layer's random ones."""
    if isinstance(layer, PatchesLayer):
        low, high = layer.size_m
        aspect = (1 + layer.aspect_min) / 2
        mean_square = low**2 if low == high else (high**2 - low**2) / (2 * math.log(high / low))
        density = layer.density_per_m2
        if density is None:
            assert layer.coverage is not None  # noqa: S101 - the model requires one of the two
            density = -math.log1p(-layer.coverage) / (mean_square * aspect)
        density *= _peak(layer)
        return density, density * (1.5 * high) ** 2
    if isinstance(layer, SpotsLayer):
        reach = layer.diameter_m[1] * (1.6 if layer.droplets == 0 else 6.4)
        density = (layer.density_per_m2 or 0.0) * _peak(layer)
        return density * (1 + layer.droplets), density * reach**2
    if isinstance(layer, CracksLayer) and layer.pattern == "linear":
        step = min(layer.spacing_m / 10, 0.4)
        pieces = 2.0 / layer.spacing_m / step * _peak(layer)
        return pieces, pieces * 0.25
    return 0.0, 0.0


def _own_masks(surface: LayeredMaterial, masks: Sequence[object]) -> Iterator[object]:
    """The masks a layer is evaluated with: an ``of_layer`` mask costs what it stands for."""
    for mask in masks:
        if isinstance(mask, OfLayerMask):
            yield from surface.layer_masks(mask.layer)
        else:
            yield mask


def _layer_seconds(layer: object, surface: LayeredMaterial) -> float:
    if isinstance(layer, NoiseLayer):
        seconds = 0.15 * len(layer.scales_m) + (0.3 if layer.warp else 0.0)
    elif isinstance(layer, BlendLayer):
        seconds = 0.3 * len(layer.blend)
    elif isinstance(layer, RampLayer):
        seconds = _ramp_seconds(layer)
    elif isinstance(layer, CracksLayer):
        seconds = 1.5 if layer.pattern == "linear" else 0.6
    elif isinstance(layer, PathsLayer):
        seconds = 1.0 + 0.001 * sum(len(line) for line in layer.polylines_m)
    elif isinstance(layer, MarkingsLayer):
        seconds = 0.6 + 0.0001 * len(layer.strokes)
    elif isinstance(layer, SpotsLayer):
        seconds = 0.8 + 0.0001 * len(layer.centers_m or ()) * (1 + layer.droplets)
    else:
        seconds = 0.6
    seconds += 0.02 * _random_shapes(layer)[1]
    for mask in _own_masks(surface, getattr(layer, "masks", ())):
        seconds += 0.1
        if isinstance(mask, InsideAreasMask):
            seconds += 0.03 * _edge_tests(mask)
    return seconds


def _ramp_seconds(ramp: RampBase | RampLayer) -> float:
    seconds = 0.15 * len(ramp.scales_m) + 0.1 + (0.3 if ramp.warp else 0.0)
    if ramp.areas:
        seconds += 0.1 + 0.03 * _edge_tests(_as_mask(ramp.areas))
    return seconds


@functools.lru_cache(maxsize=512)
def _as_mask(areas: tuple[RampArea, ...]) -> InsideAreasMask:
    """The outlines of a ramp's areas as a mask, which costs what looking them up does."""
    return InsideAreasMask.model_construct(type="inside_areas", areas=areas, lines=())


@functools.lru_cache(maxsize=512)
def _edge_tests(mask: InsideAreasMask) -> float:
    # loaded here: opening a document must not load numpy
    from orss.scene.surface import InsideAreas

    return InsideAreas(
        tuple((area.outer_m, area.holes_m) for area in mask.areas),
        tuple((line.points_m, line.width_m) for line in mask.lines),
    ).tests_per_point


def estimate_seconds_per_million(surface: LayeredMaterial) -> float:
    """Every layer's cost added up, wherever it is: seconds per million points on one core.

    Recipes, the 3D view's textures and the run estimate use it. Whether a document is refused
    is decided by :mod:`orss.scene.spec.surface_cost` when this is above the limit."""
    base = surface.base
    if isinstance(base, RampBase):
        seconds = _ramp_seconds(base)
        seconds += 0.2 * sum(stop.brightness is not None for stop in base.stops)
        seconds += 0.2 * (base.brightness is not None)
    else:
        seconds = 0.3 * len(base.blend or ())
        seconds += 0.2 * (base.brightness is not None)
    for layer in surface.layers:
        seconds += _layer_seconds(layer, surface) + 0.2 * (
            getattr(layer, "brightness", None) is not None
        )
        seconds += 0.2 * sum(s.brightness is not None for s in getattr(layer, "stops", ()))
    return seconds


def _polygon_area(polygon: Sequence[Point]) -> float:
    pairs = zip(polygon, (*polygon[1:], polygon[0]), strict=True)
    return abs(sum(ax * by - bx * ay for (ax, ay), (bx, by) in pairs)) / 2


def _cost_problems(name: str, surface: LayeredMaterial, area_m2: float) -> Iterator[Problem]:
    def problem(path: tuple[str | int, ...], message: str) -> Problem:
        return Problem(("materials", name, *path), IssueCode.TOO_MANY, message)

    shapes = 0.0
    for path, areas in _ramp_areas(surface):
        if (tests := _edge_tests(_as_mask(areas))) > MAX_EDGE_TESTS:
            yield problem(
                (*path, "areas"),
                f"a point would be tested against about {tests:.0f} edges (at most "
                f"{MAX_EDGE_TESTS:.0f}): simplify ragged outlines, or overlap fewer areas",
            )
    for index, layer in enumerate(surface.layers):
        for j, mask in enumerate(layer.masks):
            if isinstance(mask, InsideAreasMask) and (tests := _edge_tests(mask)) > MAX_EDGE_TESTS:
                yield problem(
                    ("layers", index, "masks", j),
                    f"a point would be tested against about {tests:.0f} edges and line pieces "
                    f"(at most {MAX_EDGE_TESTS:.0f}): simplify ragged outlines, or overlap "
                    "fewer areas and lines",
                )
        density, overlap = _random_shapes(layer)
        if overlap > MAX_OVERLAP:
            yield problem(
                ("layers", index),
                f"about {overlap:.0f} shapes would lie near every point (at most "
                f"{MAX_OVERLAP:.0f}): lower the density or coverage, the sizes or the droplets, "
                "or widen the crack spacing",
            )
        listed = 0
        if isinstance(layer, SpotsLayer) and layer.centers_m:
            listed = len(layer.centers_m) * (1 + layer.droplets)
        if isinstance(layer, MarkingsLayer):
            listed = sum(s.count + 2 if isinstance(s, BaysStroke) else 1 for s in layer.strokes)
        shapes += density * area_m2 + listed
    if shapes > MAX_SHAPES:
        yield problem(
            ("layers",),
            f"about {shapes:.3g} shapes over the surface (at most {MAX_SHAPES:.0e}): shrink "
            "'area', lower densities or widen the crack spacing",
        )
    # The flat sum accepts at once what it always has; above it, the charge of the dearest
    # place decides (orss.scene.spec.surface_cost).
    if estimate_seconds_per_million(surface) > MAX_SECONDS_PER_MILLION:
        from orss.scene.spec.surface_cost import charge, too_dear

        found = charge(surface)
        if found.seconds > MAX_SECONDS_PER_MILLION:
            yield problem(("layers",), too_dear(found))


# --------------------------------------------------------------------------- the rules


_MOST_CHECKED_CORNERS = 2000
"""Longer rings are not tested for crossing themselves: the test takes the square of them."""


def _crosses_itself(ring: "np.ndarray[Any, Any]") -> bool:
    """Whether two edges cross at a point inside both."""
    import numpy as np

    a, b = ring, np.roll(ring, -1, axis=0)
    d = b - a
    # side[i, j]: on which side of edge i the two ends of edge j lie
    start = a[None, :, :] - a[:, None, :]
    stop = b[None, :, :] - a[:, None, :]
    first = d[:, None, 0] * start[..., 1] - d[:, None, 1] * start[..., 0]
    second = d[:, None, 0] * stop[..., 1] - d[:, None, 1] * stop[..., 0]
    apart = first * second < 0
    return bool(np.any(apart & apart.T))


@functools.lru_cache(maxsize=512)
def _odd_ring(mask: InsideAreasMask) -> tuple[tuple[str | int, ...], str] | None:
    """The first ring with no area or crossing itself, as (path in ``areas``, what)."""
    import numpy as np

    for i, area in enumerate(mask.areas):
        rings: list[tuple[tuple[str | int, ...], tuple[tuple[float, float], ...]]] = [
            ((i, "outer_m"), area.outer_m)
        ]
        rings += [((i, "holes_m", k), hole) for k, hole in enumerate(area.holes_m)]
        for where, points in rings:
            ring = np.array(points, dtype=np.float64)
            ring = ring - ring[0]
            x, y = ring[:, 0], ring[:, 1]
            twice = abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            crossing = len(ring) <= _MOST_CHECKED_CORNERS and _crosses_itself(ring)
            if crossing:
                return where, "the outline crosses itself"
            if twice < 2e-6:
                return where, "the outline has no area"
    return None


def _ramp_areas(
    surface: LayeredMaterial,
) -> Iterator[tuple[tuple[str | int, ...], tuple[RampArea, ...]]]:
    """The areas of every ramp of a surface that has some, with the path of the ramp."""
    if isinstance(surface.base, RampBase) and surface.base.areas:
        yield ("base",), surface.base.areas
    for i, layer in enumerate(surface.layers):
        if isinstance(layer, RampLayer) and layer.areas:
            yield ("layers", i), layer.areas


def _mask_problems(scene: "SceneSpec", name: str, surface: LayeredMaterial) -> Iterator[Problem]:
    """``near_objects`` masks must find objects whose outlines are known; an outline of an
    ``inside_areas`` mask that looks mistaken is warned of."""
    for path, areas in _ramp_areas(surface):
        if (found := _odd_ring(_as_mask(areas))) is not None:
            where, what = found
            yield Problem(
                ("materials", name, *path, "areas", *where),
                IssueCode.INVALID_VALUE,
                f"{what}; it is filled by the even-odd rule all the same",
                severity=Severity.WARNING,
            )
    for i, layer in enumerate(surface.layers):
        for j, mask in enumerate(layer.masks):
            if isinstance(mask, InsideAreasMask) and (found := _odd_ring(mask)) is not None:
                where, what = found
                yield Problem(
                    ("materials", name, "layers", i, "masks", j, "areas", *where),
                    IssueCode.INVALID_VALUE,
                    f"{what}; it is filled by the even-odd rule all the same",
                    severity=Severity.WARNING,
                )
            if not isinstance(mask, NearObjectsMask):
                continue
            wanted = set(mask.semantic_classes)
            shapes = [o.geometry.type for o in scene.objects.values() if o.semantic_class in wanted]
            shapes += [
                c.geometry.type
                for entry in scene.scatter.values()
                for c in entry.choices
                if c.semantic_class in wanted
            ]
            path = ("materials", name, "layers", i, "masks", j, "semantic_classes")
            if not shapes:
                known = {o.semantic_class for o in scene.objects.values()}
                known |= {c.semantic_class for e in scene.scatter.values() for c in e.choices}
                yield Problem(
                    path,
                    IssueCode.UNKNOWN_REFERENCE,
                    "no object has any of these classes; the objects' classes are "
                    f"{name_listing(sorted(known)) if known else '(there are no objects)'}",
                )
            elif "mesh" in shapes:
                yield Problem(
                    path,
                    IssueCode.UNSUPPORTED_BY_BACKEND,
                    "selects mesh objects, whose outline is not known here; give the outlines "
                    "with a 'near_footprints' mask instead",
                )


def _total(layer: object) -> bool:
    """Whether a layer covers everything beneath it at every point."""
    covering = NoiseLayer | BlendLayer | RampLayer
    return isinstance(layer, covering) and layer.coverage == 1 and not layer.masks


def _brightness_problems(
    scene: "SceneSpec", name: str, surface: LayeredMaterial
) -> Iterator[Problem]:
    from orss.scene.spec.models import (
        ConstantSpectrum,
        GlassMaterial,
        Material,
        MetalMaterial,
        TabulatedSpectrum,
    )

    base = surface.base
    parts: list[tuple[tuple[str | int, ...], object]] = []
    if isinstance(base, RampBase):
        parts += [(("base", "stops", i), p) for i, p in enumerate(base.stops)]
    else:
        parts.append((("base",), base))
        parts += [(("base", "blend", i), p) for i, p in enumerate(base.blend or ())]
    for i, layer in enumerate(surface.layers):
        parts += [(("layers", i, "stops", j), p) for j, p in enumerate(getattr(layer, "stops", ()))]
        parts.append((("layers", i), layer))
        parts += [(("layers", i, "blend", j), p) for j, p in enumerate(getattr(layer, "blend", ()))]
        if isinstance(layer, PatchesLayer) and layer.seam:
            parts.append((("layers", i, "seam"), layer.seam))
    for path, part in parts:
        brightness = getattr(part, "brightness", None)
        if brightness is None and isinstance(part, RampStop):  # the ramp's, for all its stops
            of = base if path[0] == "base" else surface.layers[int(path[1])]
            brightness = getattr(of, "brightness", None)
        used = scene.materials.get(getattr(part, "material", None) or "")
        if brightness is not None and isinstance(used, GlassMaterial | MetalMaterial):
            yield Problem(
                ("materials", name, *path, "brightness"),
                IssueCode.INVALID_CHOICE,
                f"{used.type} has no brightness to vary: its reflectance comes from its optical "
                "constants",
                None,
            )
        if brightness is None or not isinstance(used, Material):
            continue
        spectrum = used.reflectance
        if isinstance(spectrum, ConstantSpectrum):
            peak = spectrum.value
        elif isinstance(spectrum, TabulatedSpectrum):
            peak = max(spectrum.values)
        else:
            continue  # checked when the spectrum is resolved
        factor = 1 + math.sqrt(3) * brightness.cv
        if peak * factor > 1:
            yield Problem(
                ("materials", name, *path, "brightness", "cv"),
                IssueCode.OUT_OF_RANGE,
                f"the lighter copy is {factor:.3f} times the spectrum, which reaches "
                f"{peak * factor:.3f}; reflectance cannot exceed 1, so cv must be at most "
                f"{(1 / peak - 1) / math.sqrt(3):.3f}",
                brightness.cv,
            )


def _marking_problems(
    name: str, surface: LayeredMaterial, areas: list[list[Point]]
) -> Iterator[Problem]:
    if not areas:
        return
    for i, layer in enumerate(surface.layers):
        if not isinstance(layer, MarkingsLayer):
            continue
        for j, stroke in enumerate(layer.strokes):
            points = stroke_points(stroke)
            outside = [p for p in points if not any(_inside(p, area) for area in areas)]
            if not outside:
                continue
            entirely = len(outside) == len(points)
            x, y = outside[0]
            yield Problem(
                ("materials", name, "layers", i, "strokes", j),
                IssueCode.OUT_OF_RANGE,
                f"the marking is {'entirely' if entirely else 'partly'} outside its surface, "
                f"at [{x:.2f}, {y:.2f}]: move it, or enlarge the surface's 'area'",
                severity=Severity.ERROR if entirely else Severity.WARNING,
            )


def _terrain_users(scene: "SceneSpec") -> dict[str, str]:
    """Each material that something other than the ground wears, with who wears it."""
    found: dict[str, str] = {}

    def add(material: str | None, who: str) -> None:
        if material is not None:
            found.setdefault(material, who)

    for key, obj in scene.objects.items():
        for material in (obj.material, obj.plinth_material, *(obj.slots or {}).values()):
            add(material, f"object {key!r}")
    for key, entry in scene.scatter.items():
        for choice in entry.choices:
            for material in (choice.material, *(choice.slots or {}).values()):
                add(material, f"scatter entry {key!r}")
    if scene.water is not None:
        for material in (
            scene.water.bottom.material,
            *(z.material for z in scene.water.bottom.zones),
        ):
            if material != scene.ground.material:
                add(material, "the water's bottom")
    return found


def _terrain_problems(scene: "SceneSpec") -> Iterator[Problem]:
    """``follow`` and ``terrain`` masks need ground that is terrain, and only the ground has
    the terrain's shape under it."""
    from orss.scene.spec.terrain import TerrainGround

    wearers = _terrain_users(scene)
    flat = not isinstance(scene.ground, TerrainGround)
    for name, surface in surfaces_of(scene):
        for path in terrain_uses(surface):
            where = ("materials", name, *path)
            if flat:
                yield Problem(
                    where,
                    IssueCode.CONFLICTING_FIELDS,
                    "needs ground with a shape: ground.type is 'flat'. Give ground.type "
                    "'terrain' with an elevation file, or remove this "
                    f"{'follow' if path[-1] == 'follow' else 'mask'}",
                )
            elif name in wearers:
                yield Problem(
                    where,
                    IssueCode.CONFLICTING_FIELDS,
                    f"works on the ground only, but {wearers[name]} wears this material too: "
                    "give it a copy without follow and terrain masks",
                )


def _surface_problems(scene: "SceneSpec") -> Iterator[Problem]:
    yield from _terrain_problems(scene)
    for name, surface in surfaces_of(scene):
        top = max((i for i, layer in enumerate(surface.layers) if _total(layer)), default=0)
        for index in range(top):
            yield Problem(
                ("materials", name, "layers", index),
                IssueCode.CONFLICTING_FIELDS,
                f"is hidden entirely: layer {top} above it covers everything (coverage 1 with "
                "no mask); remove this layer, move it higher, or lower that coverage",
            )
        areas = _areas(scene, name, surface)
        yield from _mask_problems(scene, name, surface)
        yield from _marking_problems(name, surface, areas)
        area_m2 = sum(_polygon_area(area) for area in areas)
        yield from _cost_problems(name, surface, area_m2)
        yield from _brightness_problems(scene, name, surface)


def surface_errors(scene: "SceneSpec") -> list[Problem]:
    """What makes a scene's layered surfaces unusable."""
    return [p for p in _surface_problems(scene) if p.severity is Severity.ERROR]


ROOF_SURFACES = frozenset({"membrane_roof_surface", "metal_roof_surface"})
"""The layered materials the recipes make for the roofs of building models."""


def surface_warnings(scene: "SceneSpec") -> list[Problem]:
    """What is probably not meant."""
    found = [p for p in _surface_problems(scene) if p.severity is Severity.WARNING]
    layered = {name for name, _ in surfaces_of(scene)}
    for key, obj in scene.objects.items():
        # a recipe lays these on the roof slots of a mesh only, over faces it has measured
        on_slots = set((obj.slots or {}).values()) - ROOF_SURFACES
        used = {obj.material, *on_slots}
        flat_topped = ("plane", "box", "extruded_polygon")
        if used & layered and obj.geometry.type not in flat_topped:
            found.append(
                Problem(
                    ("objects", key, "material"),
                    IssueCode.APPROXIMATED,
                    "a layered surface is evaluated at the horizontal position of each point, "
                    "so it streaks on steep faces; use it on the ground, planes and boxes",
                    severity=Severity.WARNING,
                )
            )
    return found + list(_provenance_problems(scene))


def _provenance_problems(scene: "SceneSpec") -> Iterator[Problem]:
    """Entries of the provenance for objects or layers the scene no longer has."""
    if scene.provenance is None:
        return
    layers = {layer.name for _, surface in surfaces_of(scene) for layer in surface.layers}
    for field, names, known in (
        ("objects", scene.provenance.objects, {*scene.objects, *scene.scatter}),
        ("layers", scene.provenance.layers, layers),
    ):
        missing = [n for n in names if n not in known]
        if missing:
            yield Problem(
                ("provenance", field, missing[0]),
                IssueCode.UNKNOWN_REFERENCE,
                f"{len(missing)} entry(ies) name {field} that the scene does not have, such as "
                f"{missing[0][:60]!r}: remove them, or they are credited for nothing",
                severity=Severity.WARNING,
            )
