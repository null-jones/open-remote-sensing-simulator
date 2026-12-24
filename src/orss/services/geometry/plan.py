"""A top-down plan of a run as a PNG: what the image covers, the objects and the sun.

North is up. Object outlines are the outlines of their bounding boxes seen from above (round
for spheres and upright cylinders), so meshes are approximate. Extruded polygons are drawn by
their own outlines, with their holes.
"""

import io
import itertools
import math
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from orss.geo import TerrainSurface
from orss.scene.footprints import Rings
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surfaces import (
    BlendLayer,
    InsideAreasMask,
    InsidePolygonMask,
    LayeredMaterial,
    NoiseLayer,
    OfLayerMask,
    RampBase,
    RampLayer,
)
from orss.scene.spec.water import WaterBody
from orss.services.geometry.camera import Camera
from orss.services.geometry.instances import CYLINDER, SPHERE, Instances
from orss.services.geometry.models import GeometryReport
from orss.services.geometry.relief import Relief, read_relief

__all__ = ["GroundShapes", "draw_plan", "ground_shapes", "plan_relief", "water_sentence"]

FloatArray = NDArray[np.float64]

_MAP = 800
_PANEL = 300
_MARGIN = 20
_WATER = (190, 219, 240)
_LAND = (222, 212, 184)
_WATER_WORDS = frozenset({"water", "sea", "ocean", "river", "lake", "pond", "harbour", "canal"})
#: Pale ground colours, so that the objects stand out: by the words of a class, else in turn.
_GROUND_WORDS = (
    (frozenset({"vegetation", "grass", "lawn", "wood", "forest", "tree", "park"}), (188, 214, 160)),
    (frozenset({"road", "paved", "asphalt", "parking", "path", "pavement"}), (186, 186, 190)),
    (frozenset({"building", "roof"}), (214, 170, 160)),
    (frozenset({"sand", "beach"}), (240, 226, 160)),
)
_GROUND_OTHERS = ((204, 190, 226), (238, 200, 168), (176, 214, 204))
_INK = (30, 30, 30)
_RED = (204, 0, 0)
_BLUE = (0, 70, 170)
_SUN = (230, 150, 0)
#: Okabe and Ito's colour-blind-safe palette.
_PALETTE = (
    (0, 114, 178),
    (230, 159, 0),
    (0, 158, 115),
    (204, 121, 167),
    (213, 94, 0),
    (240, 228, 66),
    (110, 110, 110),
    (86, 180, 233),  # last: the nearest to water
)
_MOST_SHADOWS = 5000
MAX_PLAN_BYTES = 200_000
_MOST_NUMBERS = 80
_MOST_HEIGHTS = 25
_NEAR_PX = 40.0
SMALL_PX = 24.0
"""An object smaller than this on the map (longer side) is never covered by a label."""
TALL_M = 3.0
STACKED_M = 0.5
"""Heights are shown for objects reaching :data:`TALL_M`, or raised this far off the ground."""

Box = tuple[float, float, float, float]
"""``(left, top, right, bottom)`` in map pixels."""


@dataclass(frozen=True)
class PlanLayout:
    """Where things and their labels are on the map."""

    things: dict[str, Box]
    markers: dict[str, Box]
    heights: dict[str, Box]
    small: dict[str, Box]
    unplaced: tuple[str, ...]


def _hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted(set(points))
    if len(ordered) < 3:
        return ordered

    def half(sequence: list[tuple[float, float]]) -> list[tuple[float, float]]:
        chain: list[tuple[float, float]] = []
        for p in sequence:
            while len(chain) >= 2:
                (ax, ay), (bx, by) = chain[-2], chain[-1]
                if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) > 0:
                    break
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return half(ordered) + half(ordered[::-1])


def _nice(value: float) -> float:
    base = 10 ** math.floor(math.log10(value))
    return float(max(m for m in (1, 2, 5, 10) if m * base <= value * 1.0000001) * base)


def _length(metres: float) -> str:
    return f"{metres / 1000:g} km" if metres >= 1000 else f"{metres:g} m"


class _Map:
    def __init__(self, low: FloatArray, high: FloatArray) -> None:
        self.centre = (low + high) / 2
        self.span = max(float((high - low).max()) * 1.12, 1e-3)
        self.scale = _MAP / self.span

    def __call__(self, x: float, y: float) -> tuple[float, float]:
        return (
            float(_MAP / 2 + (x - self.centre[0]) * self.scale),
            float(_MAP / 2 - (y - self.centre[1]) * self.scale),
        )

    def clamp(self, x: float, y: float) -> tuple[tuple[float, float], bool]:
        px, py = self(x, y)
        held = (min(max(px, 12.0), _MAP - 12.0), min(max(py, 12.0), _MAP - 12.0))
        return held, held != (px, py)


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    colour: tuple[int, int, int],
) -> None:
    draw.line([start, end], fill=colour, width=3)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = [
        (end[0] - 11 * math.cos(angle - a), end[1] - 11 * math.sin(angle - a))
        for a in (0.45, -0.45)
    ]
    draw.polygon([end, *head], fill=colour)


_WATER_AREA = (96, 170, 196)
_WATER_EDGE = (16, 70, 100)


def _ground_colour(ground_class: str) -> tuple[int, int, int]:
    words = set(re.split(r"[_.\-]", ground_class))
    return _WATER if words & _WATER_WORDS else _LAND


_DRAWN_COVERAGE = 0.5
"""A layer that covers less of its masks than this is too thin to fill on the plan."""


@dataclass(frozen=True)
class GroundShapes:
    """Where one labelled layer of the ground lies: the product of these masks (everywhere if
    there are none). ``masks`` is ``None`` for a layer the plan cannot draw."""

    semantic_class: str
    masks: tuple[InsideAreasMask | InsidePolygonMask, ...] | None


def ground_shapes(scene: SceneSpec) -> tuple[GroundShapes, ...]:
    """The labelled layers of the scene's ground, lowest first."""
    material = scene.materials[scene.ground.material]
    if not isinstance(material, LayeredMaterial):
        return ()
    found: list[GroundShapes] = []
    ramps: list[RampBase | RampLayer] = []
    if isinstance(material.base, RampBase):
        ramps.append(material.base)
    ramps += [layer for layer in material.layers if isinstance(layer, RampLayer)]
    for ramp in ramps:  # where one stop lies cannot be drawn: listed as not drawn
        found += [GroundShapes(s.semantic_class, None) for s in ramp.stops if s.semantic_class]
    for layer in material.layers:
        if layer.semantic_class is None:
            continue
        written: list[object] = []
        for mask in layer.masks:
            if isinstance(mask, OfLayerMask) and not mask.invert:
                written.extend(material.layer_masks(mask.layer))
            else:
                written.append(mask)  # an inverted region is not a product of drawn masks
        masks = tuple(m for m in written if isinstance(m, InsideAreasMask | InsidePolygonMask))
        drawable = (
            isinstance(layer, NoiseLayer | BlendLayer | RampLayer)
            and (layer.coverage is None or layer.coverage >= _DRAWN_COVERAGE)
            and len(masks) == len(written)
        )
        found.append(GroundShapes(layer.semantic_class, masks if drawable else None))
    return tuple(found)


def _class_colours(classes: Sequence[str]) -> dict[str, tuple[int, int, int]]:
    found: dict[str, tuple[int, int, int]] = {}
    others = 0
    for name in classes:
        words = set(re.split(r"[_.\-]", name))
        colour = _WATER if words & _WATER_WORDS else None
        colour = colour or next((c for known, c in _GROUND_WORDS if words & known), None)
        if colour is None:
            colour = _GROUND_OTHERS[others % len(_GROUND_OTHERS)]
            others += 1
        found[name] = colour
    return found


def _fill_mask(mask: InsideAreasMask | InsidePolygonMask, to: "_Map") -> Image.Image:
    """A picture of the map, 255 where the mask is."""
    picture = Image.new("L", (_MAP, _MAP), 0)
    draw = ImageDraw.Draw(picture)
    if isinstance(mask, InsidePolygonMask):
        draw.polygon([to(*p) for p in mask.polygon_m], fill=255)
    else:
        for area in mask.areas:
            outer = [to(*p) for p in area.outer_m]
            if not area.holes_m:
                draw.polygon(outer, fill=255)
                continue
            # A hole leaves out part of its own area only, not of another: draw it apart.
            left = max(math.floor(min(x for x, _ in outer)), 0)
            top = max(math.floor(min(y for _, y in outer)), 0)
            right = min(math.ceil(max(x for x, _ in outer)) + 1, _MAP)
            bottom = min(math.ceil(max(y for _, y in outer)) + 1, _MAP)
            if right <= left or bottom <= top:
                continue
            apart = Image.new("L", (right - left, bottom - top), 0)
            inner = ImageDraw.Draw(apart)
            inner.polygon([(x - left, y - top) for x, y in outer], fill=255)
            for hole in area.holes_m:
                inner.polygon([(x - left, y - top) for x, y in (to(*p) for p in hole)], fill=0)
            picture.paste(255, (left, top), apart)
        for line in mask.lines:
            points = [to(*p) for p in line.points_m]
            # Wider than the map several times over is the whole map all the same.
            width = min(max(round(line.width_m * to.scale), 1), 4 * _MAP)
            draw.line(points, fill=255, width=width, joint="curve")
            for x, y in (points[0], points[-1]):
                radius = width / 2
                draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=255)
    return ImageChops.invert(picture) if mask.invert else picture


def _fill(masks: Sequence[InsideAreasMask | InsidePolygonMask], to: "_Map") -> Image.Image:
    """Where the product of ``masks`` is."""
    found = Image.new("L", (_MAP, _MAP), 255)
    for mask in masks:
        found = ImageChops.darker(found, _fill_mask(mask, to))
    return found


def _overlaps(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _free(box: Box, taken: Iterable[Box]) -> bool:
    inside = box[0] >= 0 and box[1] >= 0 and box[2] <= _MAP and box[3] <= _MAP
    return inside and not any(_overlaps(box, other) for other in taken)


def _beside(target: Box, size: tuple[float, float], reaches: Sequence[float]) -> Iterator[Box]:
    """Boxes of ``size`` round ``target``, nearest first."""
    cx, cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
    half_w, half_h = (target[2] - target[0]) / 2, (target[3] - target[1]) / 2
    w, h = size
    for reach in reaches:
        for step in range(16):
            angle = math.radians(-45 + 22.5 * step)
            x = cx + math.cos(angle) * (half_w + reach + w / 2)
            y = cy + math.sin(angle) * (half_h + reach + h / 2)
            yield (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def _anywhere(target: Box, size: tuple[float, float]) -> Iterator[Box]:
    """Every place on the map, on a fine grid, nearest to ``target`` first."""
    cx, cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
    w, h = size
    xs, ys = np.meshgrid(np.arange(w / 2, _MAP - w / 2, 6.0), np.arange(h / 2, _MAP - h / 2, 6.0))
    order = np.argsort(np.hypot(xs - cx, ys - cy), axis=None, kind="stable")
    for x, y in zip(xs.ravel()[order].tolist(), ys.ravel()[order].tolist(), strict=True):
        yield (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def _place(
    target: Box, size: tuple[float, float], hard: Sequence[Box], soft: Sequence[Box]
) -> Box | None:
    """A free place for a label of ``target``: clear of everything if there is one close by,
    else at least clear of ``hard`` (other labels, small objects, the map's furniture)."""
    reaches = (4.0, 16.0, 32.0, 56.0, 90.0, 140.0)
    for box in _beside(target, size, reaches):
        if _free(box, hard) and _free(box, soft):
            return box
    for box in _beside(target, size, reaches):
        if _free(box, hard):
            return box
    return next((box for box in _anywhere(target, size) if _free(box, hard)), None)


def _leader(draw: ImageDraw.ImageDraw, box: Box, target: Box, colour: tuple[int, int, int]) -> None:
    cx, cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
    start = (min(max(cx, box[0]), box[2]), min(max(cy, box[1]), box[3]))
    if math.hypot(start[0] - cx, start[1] - cy) > 4 and not _overlaps(box, target):
        draw.line([start, (cx, cy)], fill=colour, width=1)


def _alike(
    things: Sequence[str], boxes: dict[str, Box], same: dict[str, tuple[str, str]]
) -> list[list[str]]:
    """``things`` in bunches of neighbours of one class and height, which need one label."""
    bunches: list[list[str]] = []
    for thing in things:
        box = boxes[thing]
        near = (box[0] - _NEAR_PX, box[1] - _NEAR_PX, box[2] + _NEAR_PX, box[3] + _NEAR_PX)
        joined = [
            bunch
            for bunch in bunches
            if same[bunch[0]] == same[thing] and any(_overlaps(near, boxes[o]) for o in bunch)
        ]
        merged = [thing]
        for bunch in joined:
            bunches.remove(bunch)
            merged = bunch + merged
        bunches.append(merged)
    return bunches


def _height_text(metres: float) -> str:
    return f"{metres:.0f}m" if metres >= 10 else f"{round(metres, 1):g}m"


def _parts_of(items: Instances, order: NDArray[np.intp]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for k in order.tolist():
        found.setdefault(items.things[k], []).append(k)
    return found


def _draw_thing(
    canvas: Image.Image,
    items: Instances,
    parts: Sequence[int],
    pixels: Sequence[list[tuple[float, float]]],
    fill: tuple[int, int, int],
    bad: bool,
    to: Callable[[float, float], tuple[float, float]],
) -> None:
    """One object, or one group as a single shape with one outline."""
    xs = [p[0] for corners in pixels for p in corners]
    ys = [p[1] for corners in pixels for p in corners]
    across = max(max(xs) - min(xs), max(ys) - min(ys))
    draw = ImageDraw.Draw(canvas)
    if across < 3:
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        r = 3 if bad else 1.5
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_RED if bad else fill)
        return
    edge = _RED if bad else (50, 50, 50)
    # A thick outline would hide the colour of a small object.
    width = 1 if not bad else 2 if min(max(xs) - min(xs), max(ys) - min(ys)) < 14 else 3
    left, top = math.floor(min(xs)) - 4, math.floor(min(ys)) - 4
    right, bottom = math.ceil(max(xs)) + 4, math.ceil(max(ys)) + 4
    mask = Image.new("L", (right - left, bottom - top), 0)
    shape = ImageDraw.Draw(mask)
    for k, corners in zip(parts, pixels, strict=True):
        local = [(x - left, y - top) for x, y in corners]
        if k in items.outlines:
            own = Image.new("L", mask.size, 0)
            _draw_outline(ImageDraw.Draw(own), items.outlines[k], to, (left, top), (0, 0), 255)
            mask = ImageChops.lighter(mask, own)
            shape = ImageDraw.Draw(mask)
        elif items.kind[k] in (SPHERE, CYLINDER) and not np.isnan(items.round_radius[k]):
            px, py = [p[0] for p in local], [p[1] for p in local]
            shape.ellipse([min(px), min(py), max(px), max(py)], fill=255)
        else:
            shape.polygon(_hull(local), fill=255)
    rim = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(2 * width + 1)))
    canvas.paste(fill, (left, top), mask)
    canvas.paste(edge, (left, top), rim)


def _seen_from_above(items: Instances, k: int, corners: FloatArray) -> list[list[float]]:
    found = items.outlines.get(k)
    points = corners[k, :, :2] if found is None else found.points
    out: list[list[float]] = points.tolist()
    return out


def _draw_outline(
    draw: ImageDraw.ImageDraw,
    footprint: Rings,
    to: Callable[[float, float], tuple[float, float]],
    corner: tuple[float, float],
    shift_m: tuple[float, float],
    fill: int,
) -> None:
    """Fill a footprint moved by ``shift_m``, leaving its holes."""
    points = [to(x + shift_m[0], y + shift_m[1]) for x, y in footprint.points.tolist()]
    local = [(x - corner[0], y - corner[1]) for x, y in points]
    # each ring starts where the one before returned to its own start
    starts = [0, *(k + 1 for k, n in enumerate(footprint.following.tolist()) if n <= k)]
    for number, (a, b) in enumerate(itertools.pairwise(starts)):
        draw.polygon(local[a:b], fill=fill if number == 0 else 0)


def _shade_outline(
    draw: ImageDraw.ImageDraw,
    footprint: Rings,
    to: Callable[[float, float], tuple[float, float]],
    fall: FloatArray,
    base_m: float,
    top_m: float,
    fill: int,
    canvas_size: tuple[int, int],
) -> None:
    """The shadow of a solid with vertical walls: its footprint swept from the shadow of its
    base to that of its top."""
    low, high = fall * max(base_m, 0.0), fall * max(top_m, 0.0)
    mask = Image.new("L", canvas_size, 0)
    _draw_outline(ImageDraw.Draw(mask), footprint, to, (0, 0), (low[0], low[1]), 255)
    swept = ImageDraw.Draw(mask)
    for a, b in zip(footprint.points, footprint.ends, strict=True):
        swept.polygon([to(*(a + low)), to(*(b + low)), to(*(b + high)), to(*(a + high))], fill=255)
    draw.bitmap((0, 0), mask, fill=fill)


def _extent(items: Instances, camera: Camera) -> tuple["_Map", NDArray[np.bool_]]:
    """The map of a plan, round what the image covers and the objects near it, and which
    objects it shows."""
    footprint = camera.footprint()
    image_points = np.array(footprint if footprint is not None else [camera.target_m])
    low, high = image_points.min(axis=0), image_points.max(axis=0)
    reach = 3 * max(float((high - low).max()), 1.0)
    shown = np.ones(len(items), dtype=bool)
    if footprint is not None:
        middle = (low + high) / 2
        shown = np.all(np.abs(items.center[:, :2] - middle) <= reach, axis=1)
    if shown.any():
        low = np.minimum(low, items.low[shown, :2].min(axis=0))
        high = np.maximum(high, items.high[shown, :2].max(axis=0))
    if footprint is None and not shown.any():
        low, high = low - 50, high + 50
    return _Map(low, high), shown


def plan_relief(items: Instances, camera: Camera, terrain: TerrainSurface) -> Relief | None:
    """The terrain under the map that :func:`draw_plan` draws."""
    to = _extent(items, camera)[0]
    return read_relief(terrain, (float(to.centre[0]), float(to.centre[1])), to.span)


def water_sentence(water: WaterBody) -> str:
    """The water of a scene in one sentence, for the notes of a check and of the 3D view."""
    where = "everywhere" if water.outline is None else "inside its outline"
    steps = [z.depth_m for z in water.bottom.zones]
    low, high = water.rest_depths_m()
    if low == high:
        depths = [f"{d:g}" for d in sorted({low, *steps})]
    else:
        depths = [f"{d:g}" for d in sorted(set(steps))] + [f"{low:.3g} to {high:.3g} (sloping)"]
    said = depths[0] if len(depths) == 1 else f"{', '.join(depths[:-1])} and {depths[-1]}"
    return f"water, level at {water.level_m:g} m {where}, {said} m deep"


def _water_fill(water: WaterBody, to: "_Map") -> Image.Image:
    """255 where the water is: inside its outline's areas and none of their holes."""
    if water.outline is None:
        return Image.new("L", (_MAP, _MAP), 255)
    return _fill_mask(InsideAreasMask(type="inside_areas", areas=water.outline.areas), to)


def _depth_places(water: WaterBody, to: "_Map") -> list[tuple[tuple[float, float], str]]:
    """Where to write each depth: in each zone, and in the middle of the rest."""
    places = []
    zoned = Image.new("L", (_MAP, _MAP), 0)
    for zone in water.bottom.zones:
        mask = _fill_mask(InsideAreasMask(type="inside_areas", areas=zone.areas), to)
        zoned = ImageChops.lighter(zoned, mask)
        places.append((mask, f"{zone.depth_m:g}"))
    rest = ImageChops.subtract(_water_fill(water, to), zoned)
    low, high = water.rest_depths_m()
    places.append((rest, f"{low:g}" if low == high else f"{low:.3g}-{high:.3g}"))
    found = []
    for mask, depth in places:
        at = np.argwhere(np.asarray(mask) > 0)
        if len(at):
            # the point of the area nearest a place above its middle: the word lies on the
            # water, clear of the camera's mark in the middle of the plan
            aim = at.mean(axis=0) - [(at[:, 0].max() - at[:, 0].min()) / 4, 0]
            y, x = at[np.argmin(((at - aim) ** 2).sum(axis=1))]
            found.append(((float(x), float(y)), f"{depth} m deep"))
    return found


def draw_plan(
    items: Instances,
    camera: Camera,
    sun: tuple[float, float] | None,
    report: GeometryReport,
    ground_class: str = "ground",
    ground_layers: Sequence[GroundShapes] = (),
    note: str | None = None,
    water: WaterBody | None = None,
    terrain: TerrainSurface | None = None,
) -> bytes:
    """A PNG (1140 x 800) of the footprint, the ground and the areas of its labelled layers
    (:func:`ground_shapes`), the objects by class (a group as one),
    the heights of tall and stacked ones, the water with its depths, the sun and shadows, the
    camera, a scale bar and north. Objects with a problem are outlined red and numbered; the
    numbers are listed beside the map. With ``terrain`` the ground is shaded and drawn with
    contour lines and their heights. ``note`` is written under the map."""
    image = _compose(
        items, camera, sun, report, ground_class, ground_layers, water=water, terrain=terrain
    )[0]
    if note:
        draw = ImageDraw.Draw(image)
        draw.text(
            (_MAP + _MARGIN, image.height - 24),
            note,
            fill=(0, 0, 0),
            font=ImageFont.load_default(15),
            stroke_width=3,
            stroke_fill=(255, 255, 255),
        )
    return _png(image)


def _compose(
    items: Instances,
    camera: Camera,
    sun: tuple[float, float] | None,
    report: GeometryReport,
    ground_class: str,
    ground_layers: Sequence[GroundShapes] = (),
    water: WaterBody | None = None,
    terrain: TerrainSurface | None = None,
) -> tuple[Image.Image, PlanLayout]:
    footprint = camera.footprint()
    to, shown = _extent(items, camera)

    ground = _ground_colour(ground_class)
    outside = ground if footprint is None else tuple((c + 215) // 2 for c in ground)
    canvas = Image.new("RGB", (_MAP + _PANEL + _MARGIN * 2, _MAP), outside)
    draw = ImageDraw.Draw(canvas)
    if footprint is not None:
        outline = [to(*p) for p in footprint]
        draw.polygon(outline, fill=ground)

    drawn = [g for g in ground_layers if g.masks is not None]
    laid = _class_colours(list(dict.fromkeys(g.semantic_class for g in drawn)))
    missing = list(dict.fromkeys(g.semantic_class for g in ground_layers if g.masks is None))
    for shapes in drawn:
        assert shapes.masks is not None  # noqa: S101 - chosen above
        canvas.paste(laid[shapes.semantic_class], (0, 0), _fill(shapes.masks, to))
    relief = None if terrain is None else plan_relief(items, camera, terrain)
    contour_labels: list[tuple[float, float, str]] = []
    if relief is not None:
        relief.shaded(canvas, _MAP)
        contour_labels = relief.contours(canvas, _MAP)
    if water is not None:
        canvas.paste(_WATER_AREA, (0, 0), _water_fill(water, to))
        edges = [] if water.outline is None else list(water.outline.areas)
        draw = ImageDraw.Draw(canvas)
        for area in edges + [a for z in water.bottom.zones for a in z.areas]:
            for ring in (area.outer_m, *area.holes_m):
                corners_px = [to(*p) for p in ring]
                draw.line([*corners_px, corners_px[0]], fill=_WATER_EDGE, width=2)
    draw = ImageDraw.Draw(canvas)

    corners = items.corners()
    class_of = dict(zip(items.things, items.classes, strict=True))
    classes = sorted(set(class_of.values()))
    colour = {c: _PALETTE[k % len(_PALETTE)] for k, c in enumerate(classes)}
    order = np.flatnonzero(shown)
    marked = set(report.flagged)
    # Flagged objects are drawn last, so that the others cannot hide them.
    top = items.high[order, 2]
    order = order[np.lexsort((top, [items.things[k] in marked for k in order.tolist()]))]

    if sun is not None and sun[0] < 90:
        away = math.radians(sun[1] + 180)
        stretch = math.tan(math.radians(sun[0]))
        fall = np.array([math.sin(away), math.cos(away)]) * stretch
        shade = Image.new("L", canvas.size, 0)
        shadow_draw = ImageDraw.Draw(shade)
        for k in order[::-1][:_MOST_SHADOWS]:
            if items.high[k, 2] <= 0.05:
                continue
            if k in items.outlines:
                _shade_outline(
                    shadow_draw,
                    items.outlines[k],
                    to,
                    fall,
                    float(items.low[k, 2]),
                    float(items.high[k, 2]),
                    75,
                    shade.size,
                )
                continue
            flat_points = corners[k, :, :2] + np.maximum(corners[k, :, 2:3], 0) * fall
            points = np.concatenate([flat_points, corners[k, :, :2]])
            shadow_draw.polygon(_hull([to(*p) for p in points.tolist()]), fill=75)
        shade.paste(0, (_MAP, 0, canvas.width, canvas.height))
        canvas.paste((60, 60, 80), mask=shade)

    boxes: dict[str, Box] = {}
    tops: dict[str, float] = {}
    bottoms: dict[str, float] = {}
    for thing, parts in _parts_of(items, order).items():
        pixels = [[to(*p) for p in _seen_from_above(items, k, corners)] for k in parts]
        _draw_thing(canvas, items, parts, pixels, colour[class_of[thing]], thing in marked, to)
        xs = [p[0] for outline_ in pixels for p in outline_]
        ys = [p[1] for outline_ in pixels for p in outline_]
        boxes[thing] = (min(xs), min(ys), max(xs), max(ys))
        tops[thing] = float(items.high[parts, 2].max())
        bottoms[thing] = float(items.low[parts, 2].min())
    draw = ImageDraw.Draw(canvas)

    small = ImageFont.load_default(size=12)
    font = ImageFont.load_default(size=15)
    large = ImageFont.load_default(size=19)
    #: Where words and symbols of the map already are; labels keep clear of them.
    furniture: list[Box] = []

    def text(
        at: tuple[float, float],
        words: str,
        colour: tuple[int, int, int] = _INK,
        face: ImageFont.ImageFont | ImageFont.FreeTypeFont = font,
    ) -> None:
        furniture.append(draw.textbbox(at, words, font=face, stroke_width=3))
        draw.text(at, words, fill=colour, font=face, stroke_width=3, stroke_fill=(255, 255, 255))

    if water is not None:
        for (x, y), words in _depth_places(water, to):
            width = draw.textlength(words, font=font)
            text((x - width / 2, y - 8), words, _WATER_EDGE)

    if footprint is not None:
        outline = [to(*p) for p in footprint]
        draw.line([*outline, outline[0]], fill=_BLUE, width=3)
        middle_x = (outline[0][0] + outline[1][0]) / 2
        middle_y = (outline[0][1] + outline[1][1]) / 2
        if 0 <= middle_x <= _MAP and 0 <= middle_y <= _MAP:
            text((middle_x - 40, middle_y + 4), "image top", _BLUE)

    position = camera.position_m
    centre, _ = to.clamp(*camera.target_m)
    draw.line([(centre[0] - 7, centre[1]), (centre[0] + 7, centre[1])], fill=_BLUE, width=2)
    draw.line([(centre[0], centre[1] - 7), (centre[0], centre[1] + 7)], fill=_BLUE, width=2)
    eye, off = to.clamp(float(position[0]), float(position[1]))
    if camera.view_zenith_deg > 0:
        _arrow(draw, eye, centre, _BLUE)
    draw.ellipse([eye[0] - 7, eye[1] - 7, eye[0] + 7, eye[1] + 7], outline=_BLUE, width=3)
    furniture.append((eye[0] - 8, eye[1] - 8, eye[0] + 8, eye[1] + 8))
    text(
        (min(eye[0] + 10, _MAP - 170), min(eye[1] + 6, _MAP - 20)),
        "camera (off the plan)" if off else "camera",
        _BLUE,
    )

    _arrow(draw, (34, 66), (34, 20), _INK)
    text((28, 70), "N", face=large)
    furniture.append((20, 14, 48, 70))
    if sun is not None and sun[0] < 90:
        towards = math.radians(sun[1])
        step = (math.sin(towards), -math.cos(towards))
        hub = (_MAP - 70.0, 70.0)
        at_sun = (hub[0] + 45 * step[0], hub[1] + 45 * step[1])
        _arrow(draw, hub, (hub[0] - 45 * step[0], hub[1] - 45 * step[1]), (60, 60, 80))
        draw.line([hub, at_sun], fill=_SUN, width=3)
        draw.ellipse([at_sun[0] - 9, at_sun[1] - 9, at_sun[0] + 9, at_sun[1] + 9], fill=_SUN)
        furniture.append((hub[0] - 56, hub[1] - 56, hub[0] + 56, hub[1] + 56))
        text((_MAP - 130, 128), "sun / shadow", face=small)

    bar = _nice(to.span / 4)
    x0, y0 = 20.0, _MAP - 24.0
    draw.rectangle([x0, y0, x0 + bar * to.scale, y0 + 7], fill=_INK)
    furniture.append((x0, y0, x0 + bar * to.scale, y0 + 7))
    text((x0, y0 - 22), _length(bar))

    # Problem numbers, top to bottom and left to right, so that one is easy to find.
    flagged = sorted((t for t in boxes if t in marked), key=lambda t: (boxes[t][1], boxes[t][0]))
    tiny = {t: b for t, b in boxes.items() if max(b[2] - b[0], b[3] - b[1]) < SMALL_PX}
    numbers = {thing: n for n, thing in enumerate(flagged[:_MOST_NUMBERS], start=1)}
    markers: dict[str, Box] = {}
    unplaced: list[str] = []
    every = list(boxes.values())
    for thing, number in numbers.items():
        size = (draw.textlength(str(number), font=small) + 8, 16.0)
        hard = [*furniture, *markers.values(), *tiny.values()]
        at = _place(boxes[thing], size, hard, every)
        if at is None:
            unplaced.append(thing)
        else:
            markers[thing] = at

    # Heights of the tall and the stacked, the highest first; only the top of a pile.
    heights: dict[str, Box] = {}
    words_of: dict[str, str] = {}
    tall = [t for t in boxes if tops[t] >= TALL_M or (bottoms[t] >= STACKED_M and tops[t] >= 1)]
    visible = []
    for thing in sorted(tall, key=lambda t: (-tops[t], t)):
        box = boxes[thing]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if not any(
            tops[o] > tops[thing] and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
            for o, b in boxes.items()
            if o != thing
        ):
            visible.append(thing)
    same = {t: (class_of[t], _height_text(tops[t])) for t in visible}
    for bunch in _alike(visible, boxes, same):
        if len(heights) >= _MOST_HEIGHTS:
            break
        # One label for the bunch, on its largest member.
        thing = max(bunch, key=lambda t: (boxes[t][2] - boxes[t][0]) * (boxes[t][3] - boxes[t][1]))
        box = boxes[thing]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        words = same[thing][1] + (f" x{len(bunch)}" if len(bunch) > 1 else "")
        w, h = draw.textlength(words, font=small) + 6, 15.0
        others = [b for t, b in tiny.items() if t != thing]
        hard = [*furniture, *markers.values(), *heights.values(), *others]
        at = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        # Inside only if at least as much of the object stays in sight each way.
        fits = 2 * w <= box[2] - box[0] and 2 * h <= box[3] - box[1]
        if not (fits and _free(at, hard)):
            # Beside it, with a leader: clear of everything, else at least of what matters.
            beside = list(_beside(box, (w, h), (3.0, 12.0, 28.0, 48.0)))
            clear = (b for b in beside if _free(b, hard) and _free(b, every))
            found = next(clear, None) or next((b for b in beside if _free(b, hard)), None)
            if found is None:
                continue
            at = found
        heights[thing] = at
        words_of[thing] = words

    # heights of contour lines, where nothing else is
    written: list[Box] = []
    for x, y, words in contour_labels:
        w = draw.textlength(words, font=small)
        at = (x - w / 2, y - 7.0, x + w / 2, y + 8.0)
        taken = [*furniture, *markers.values(), *heights.values(), *boxes.values(), *written]
        if _free(at, taken):
            written.append(at)
            draw.text(
                (at[0], at[1]),
                words,
                fill=(96, 56, 20),
                font=small,
                stroke_width=3,
                stroke_fill=(255, 255, 255),
            )

    for thing, at in heights.items():
        _leader(draw, at, boxes[thing], _INK)
    for thing, at in markers.items():
        _leader(draw, at, boxes[thing], _RED)
    for thing, at in heights.items():
        draw.rectangle(at, fill=(255, 255, 255), outline=(120, 120, 120))
        draw.text((at[0] + 3, at[1] + 1), words_of[thing], fill=_INK, font=small)
    for thing, at in markers.items():
        draw.rectangle(at, fill=_RED, outline=(255, 255, 255))
        draw.text((at[0] + 4, at[1] + 1), str(numbers[thing]), fill=(255, 255, 255), font=small)

    left = _MAP + _MARGIN
    draw.rectangle([_MAP, 0, canvas.width, canvas.height], fill=(255, 255, 255))
    lines: list[tuple[str, tuple[int, int, int] | None, tuple[int, int, int]]] = []
    lines.append(("Image", _BLUE, _INK))
    lines.append(
        (f"{camera.columns} x {camera.rows} px, GSD {camera.nadir_gsd_m:.3g} m", None, _INK)
    )
    lines.append((f"camera {camera.altitude_m:g} m up", None, _INK))
    if camera.view_zenith_deg:
        lines.append(
            (
                f"{camera.view_zenith_deg:g} deg off nadir, from az {camera.view_azimuth_deg:g}",
                None,
                _INK,
            )
        )
    if footprint is None:
        lines.append(("horizon in view: no footprint", None, _RED))
    if sun is not None:
        lines.append((f"sun zenith {sun[0]:.0f}, azimuth {sun[1]:.0f}", None, _INK))
    if heights:
        lines.append(("boxed: top above ground (xN alike)", None, _INK))
    lines.append(("", None, _INK))
    lines.append((f"ground: {ground_class}", ground, _INK))
    if water is not None:
        where = "everywhere" if water.outline is None else "in its outline"
        lines.append((f"water at {water.level_m:g} m, {where}", _WATER_AREA, _INK))
    lines += [(f"  {name}", swatch, _INK) for name, swatch in list(laid.items())[:8]]
    if len(laid) > 8:
        lines.append((f"  and {len(laid) - 8} more classes", None, _INK))
    lines += [(f"  {name}: not drawn", None, _INK) for name in missing[:4]]
    if len(missing) > 4:
        lines.append((f"  and {len(missing) - 4} more not drawn", None, _INK))
    if relief is not None:
        datum = terrain.vertical_datum if terrain is not None else None
        lines.append((f"ground {relief.lowest_m:.0f} to {relief.highest_m:.0f} m", None, _INK))
        lines.append((f"above {datum or 'unknown datum'}", None, _INK))
        if relief.interval_m is not None:
            lines.append((f"contours every {relief.interval_m:g} m", None, _INK))
    lines.append((f"Objects: {len(set(items.things))}", None, _INK))
    for c in classes[:12]:
        count = sum(1 for value in class_of.values() if value == c)
        lines.append((f"{c} ({count})", colour[c], _INK))
    if len(classes) > 12:
        lines.append((f"and {len(classes) - 12} more classes", None, _INK))
    if not shown.all():
        lines.append((f"{int((~shown).sum())} parts too far to show", None, _RED))
    lines.append(("", None, _INK))
    letters = {p.code: chr(ord("a") + n) for n, p in enumerate(report.problems[:26])}
    if report.problems:
        lines.append(("Problems (red, numbered)", None, _RED))
        for problem in report.problems:
            many = f" ({problem.count})" if problem.count > 1 else ""
            lines.append((f"{letters.get(problem.code, '?')}: {problem.code}{many}", None, _RED))
    else:
        lines.append(("No geometry problems", None, (0, 110, 60)))
    y = 16.0
    for words, swatch, ink in lines:
        x = float(left)
        if swatch is not None:
            draw.rectangle([x, y + 2, x + 13, y + 15], fill=swatch, outline=_INK)
            x += 20
        draw.text((x, y), words[:40], fill=ink, font=font)
        y += 20 if words else 9

    # The numbered objects, in two columns under the legend.
    entries: list[tuple[str, str, str]] = []
    for thing, number in numbers.items():
        codes = "".join(letters.get(c, "?") for c in report.flagged_codes.get(thing, ()))
        entries.append((f"{number} ", thing, f" {codes}" if codes else ""))
    column = _PANEL // 2 + 10
    rows = max(0, int((_MAP - y - 24) // 15))
    listed = entries[: 2 * rows]
    per_column = max(1, math.ceil(len(listed) / 2))
    for n, (head, name, tail) in enumerate(listed):
        while name and draw.textlength(head + name + tail, font=small) > column - 6:
            name = name[:-2] + "~" if len(name) > 2 else ""
        at_x, at_y = left + column * (n // per_column), y + 4 + 15 * (n % per_column)
        draw.text((at_x, at_y), head + name + tail, fill=_INK, font=small)
    more = len(flagged) - len(listed)
    if more > 0:
        draw.text((left, _MAP - 18), f"+{more} more flagged objects", fill=_RED, font=small)

    layout = PlanLayout(boxes, markers, heights, tiny, tuple(unplaced))
    return canvas, layout


def _png(canvas: Image.Image) -> bytes:
    """The canvas as a PNG of at most :data:`MAX_PLAN_BYTES`: a busy plan loses colours,
    then size."""
    picture = canvas
    while True:
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG", optimize=False)
        if buffer.tell() <= MAX_PLAN_BYTES or picture.width <= 300:
            return buffer.getvalue()
        if picture.mode == "RGB":
            picture = picture.quantize(colors=64)
        else:
            size = (picture.width * 3 // 4, picture.height * 3 // 4)
            picture = picture.convert("RGB").resize(size).quantize(colors=64)
