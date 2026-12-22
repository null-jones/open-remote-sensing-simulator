"""A top-down plan of a run as a PNG: what the image covers, the objects and the sun.

North is up. Object outlines are the outlines of their bounding boxes seen from above, so
spheres and cylinders look square-cornered and meshes are approximate.
"""

import io
import math

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from orss.services.geometry.camera import Camera
from orss.services.geometry.instances import CYLINDER, SPHERE, Instances
from orss.services.geometry.models import GeometryReport

__all__ = ["draw_plan"]

FloatArray = NDArray[np.float64]

_MAP = 800
_PANEL = 300
_MARGIN = 20
_GROUND = (214, 214, 208)
_IMAGE = (246, 246, 240)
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
    (86, 180, 233),
    (213, 94, 0),
    (240, 228, 66),
    (110, 110, 110),
)
_MOST_SHADOWS = 5000
MAX_PLAN_BYTES = 200_000
_MOST_LABELS = 12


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


def draw_plan(
    items: Instances,
    camera: Camera,
    sun: tuple[float, float] | None,
    report: GeometryReport,
) -> bytes:
    """A PNG (1140 x 800) of the footprint, the objects by class, the sun and shadows, the
    camera, a scale bar and north, with the problems listed beside it."""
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
    to = _Map(low, high)

    canvas = Image.new("RGB", (_MAP + _PANEL + _MARGIN * 2, _MAP), _GROUND)
    draw = ImageDraw.Draw(canvas)
    if footprint is not None:
        outline = [to(*p) for p in footprint]
        draw.polygon(outline, fill=_IMAGE)

    corners = items.corners()
    classes = sorted(set(items.classes))
    colour = {c: _PALETTE[k % len(_PALETTE)] for k, c in enumerate(classes)}
    order = np.flatnonzero(shown)
    marked = set(report.flagged)
    # Flagged objects are drawn last, so that the others cannot hide them.
    top = items.high[order, 2]
    order = order[np.lexsort((top, [items.names[k] in marked for k in order.tolist()]))]

    if sun is not None and sun[0] < 90:
        away = math.radians(sun[1] + 180)
        stretch = math.tan(math.radians(sun[0]))
        fall = np.array([math.sin(away), math.cos(away)]) * stretch
        shade = Image.new("L", canvas.size, 0)
        shadow_draw = ImageDraw.Draw(shade)
        for k in order[::-1][:_MOST_SHADOWS]:
            if items.high[k, 2] <= 0.05:
                continue
            flat_points = corners[k, :, :2] + np.maximum(corners[k, :, 2:3], 0) * fall
            points = np.concatenate([flat_points, corners[k, :, :2]])
            shadow_draw.polygon(_hull([to(*p) for p in points.tolist()]), fill=75)
        shade.paste(0, (_MAP, 0, canvas.width, canvas.height))
        canvas.paste((60, 60, 80), mask=shade)

    labels: list[tuple[tuple[float, float], str]] = []
    for k in order.tolist():
        name = items.names[k]
        bad = name in marked
        pixel = [to(*p) for p in corners[k, :, :2].tolist()]
        xs, ys = [p[0] for p in pixel], [p[1] for p in pixel]
        if max(max(xs) - min(xs), max(ys) - min(ys)) < 3:
            cx, cy = to(float(items.center[k, 0]), float(items.center[k, 1]))
            r = 3 if bad else 1.5
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r], fill=_RED if bad else colour[items.classes[k]]
            )
        else:
            edge = _RED if bad else (50, 50, 50)
            # A thick outline would hide the colour of a small object.
            width = 1 if not bad else 2 if min(max(xs) - min(xs), max(ys) - min(ys)) < 14 else 3
            fill = colour[items.classes[k]]
            if items.kind[k] in (SPHERE, CYLINDER) and not np.isnan(items.round_radius[k]):
                box = [min(xs), min(ys), max(xs), max(ys)]
                draw.ellipse(box, fill=fill, outline=edge, width=width)
            else:
                draw.polygon(_hull(pixel), fill=fill, outline=edge, width=width)
        if bad and len(labels) < _MOST_LABELS:
            labels.append(((max(xs) + 3, min(ys) - 3), name))

    small = ImageFont.load_default(size=13)
    font = ImageFont.load_default(size=15)
    large = ImageFont.load_default(size=19)

    def text(
        at: tuple[float, float],
        words: str,
        colour: tuple[int, int, int] = _INK,
        face: ImageFont.ImageFont | ImageFont.FreeTypeFont = font,
    ) -> None:
        draw.text(at, words, fill=colour, font=face, stroke_width=3, stroke_fill=(255, 255, 255))

    if footprint is not None:
        outline = [to(*p) for p in footprint]
        draw.line([*outline, outline[0]], fill=_BLUE, width=3)
        top = ((outline[0][0] + outline[1][0]) / 2, (outline[0][1] + outline[1][1]) / 2)
        if 0 <= top[0] <= _MAP and 0 <= top[1] <= _MAP:
            text((top[0] - 40, top[1] + 4), "image top", _BLUE)
    placed: list[tuple[float, float]] = []
    for at, name in labels:
        x, y = min(at[0], _MAP - 110), max(at[1], 2.0)
        while any(abs(x - px) < 60 and abs(y - py) < 14 for px, py in placed):
            y += 14
        placed.append((x, y))
        text((x, y), name, _RED, small)

    position = camera.position_m
    centre, _ = to.clamp(*camera.target_m)
    draw.line([(centre[0] - 7, centre[1]), (centre[0] + 7, centre[1])], fill=_BLUE, width=2)
    draw.line([(centre[0], centre[1] - 7), (centre[0], centre[1] + 7)], fill=_BLUE, width=2)
    eye, off = to.clamp(float(position[0]), float(position[1]))
    if camera.view_zenith_deg > 0:
        _arrow(draw, eye, centre, _BLUE)
    draw.ellipse([eye[0] - 7, eye[1] - 7, eye[0] + 7, eye[1] + 7], outline=_BLUE, width=3)
    text(
        (min(eye[0] + 10, _MAP - 170), min(eye[1] + 6, _MAP - 20)),
        "camera (off the plan)" if off else "camera",
        _BLUE,
    )

    _arrow(draw, (34, 66), (34, 20), _INK)
    text((28, 70), "N", face=large)
    if sun is not None and sun[0] < 90:
        towards = math.radians(sun[1])
        step = (math.sin(towards), -math.cos(towards))
        hub = (_MAP - 70.0, 70.0)
        at_sun = (hub[0] + 45 * step[0], hub[1] + 45 * step[1])
        _arrow(draw, hub, (hub[0] - 45 * step[0], hub[1] - 45 * step[1]), (60, 60, 80))
        draw.line([hub, at_sun], fill=_SUN, width=3)
        draw.ellipse([at_sun[0] - 9, at_sun[1] - 9, at_sun[0] + 9, at_sun[1] + 9], fill=_SUN)
        text((_MAP - 130, 128), "sun / shadow", face=small)

    bar = _nice(to.span / 4)
    x0, y0 = 20.0, _MAP - 24.0
    draw.rectangle([x0, y0, x0 + bar * to.scale, y0 + 7], fill=_INK)
    text((x0, y0 - 22), _length(bar))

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
    lines.append(("", None, _INK))
    lines.append((f"Objects: {len(items)}", None, _INK))
    for c in classes[:14]:
        lines.append((f"{c} ({items.classes.count(c)})", colour[c], _INK))
    if len(classes) > 14:
        lines.append((f"and {len(classes) - 14} more classes", None, _INK))
    if not shown.all():
        lines.append((f"{int((~shown).sum())} too far to show", None, _RED))
    lines.append(("", None, _INK))
    if report.problems:
        lines.append(("Problems (outlined red)", None, _RED))
        for problem in report.problems:
            many = f" ({problem.count})" if problem.count > 1 else ""
            lines.append((f"{problem.code}{many}", None, _RED))
    else:
        lines.append(("No geometry problems", None, (0, 110, 60)))
    y = 16.0
    for words, swatch, ink in lines:
        x = float(left)
        if swatch is not None:
            draw.rectangle([x, y + 2, x + 13, y + 15], fill=swatch, outline=_INK)
            x += 20
        draw.text((x, y), words[:40], fill=ink, font=font)
        y += 22 if words else 10

    return _png(canvas)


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
