"""Procedural roof surfaces: bitumen membrane and profiled metal sheet.

:func:`roof_surface` makes a layered surface over given roof areas (plan view, world metres).
:func:`roof_areas` finds those areas in a mesh, so that parapets, cornices and walls that share
a material slot with the roof stay plain. The same seed gives the same roof.

A layered surface is evaluated at world ``(x, y)`` whatever the height, so every layer is
confined to the areas; what lies outside them shows the base material alone. Lines narrower
than a pixel fade by area because the renderer averages the fractions over its camera samples.

The layout follows usual practice (chosen, not measured): membrane rolls 1 m wide and 8 to
15 m long; sheet ribs every 0.4 to 0.6 m down the slope and sheet ends every 6 to 12 m.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from orss.scene.recipes._common import Document, Materials, mm, stream
from orss.scene.spec.surfaces import MAX_STROKES

__all__ = ["RoofArea", "roof_areas", "roof_surface"]

Point = tuple[float, float]
Loop = tuple[Point, ...]

ROLL_M = 1.0
ROLL_LENGTH_M = (8.0, 15.0)
RIB_M = (0.4, 0.6)
SHEET_M = (6.0, 12.0)
#: the ends of a run of sheets lie this far, as a share of a sheet, from the common line
STAGGER = 0.25
EDGE_M = 0.3
"""The pattern stops this far from an area's edge, where parapet faces and flashings are."""
MIN_AREA_M2 = 10.0
MIN_WIDTH_M = 1.2
"""A narrower flat strip (``2 area / perimeter``) is a coping or a ledge, not a roof."""
LEDGE_WIDTH_M = 3.0
_MAX_LAYER_GROUPS = 4
"""Most markings layers for one kind of line."""


@dataclass(frozen=True)
class RoofArea:
    """One roof surface in plan: its outline, its holes, and which way water runs off it."""

    outer: Loop
    holes: tuple[Loop, ...] = ()
    down: Point | None = None
    """Unit vector downhill in plan; ``None`` for a flat roof."""
    height_m: float = 0.0

    @property
    def loops(self) -> tuple[Loop, ...]:
        return (self.outer, *self.holes)


# --------------------------------------------------------------------------- plan geometry


def _inside(point: Point, loops: Sequence[Loop]) -> bool:
    x, y = point
    crossed = False
    for loop in loops:
        for (ax, ay), (bx, by) in zip(loop, (*loop[1:], loop[0]), strict=True):
            if (ay > y) != (by > y) and x < ax + (y - ay) / (by - ay) * (bx - ax):
                crossed = not crossed
    return crossed


def _distance_to_edge(point: Point, loops: Sequence[Loop]) -> float:
    p = np.asarray(point)
    best = math.inf
    for loop in loops:
        a = np.asarray(loop)
        d = np.roll(a, -1, axis=0) - a
        t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(a + t[:, None] * d - p, axis=1).min()))
    return best


class _Frame:
    """Coordinates turned so that ``u`` runs along ``direction`` and ``v`` across it."""

    def __init__(self, direction: Point) -> None:
        self.c, self.s = direction

    def to(self, p: Point) -> Point:
        return (p[0] * self.c + p[1] * self.s, -p[0] * self.s + p[1] * self.c)

    def back(self, u: float, v: float) -> list[float]:
        return [mm(u * self.c - v * self.s), mm(u * self.s + v * self.c)]


def _spans(turned: Sequence[Sequence[Point]], v: float) -> list[tuple[float, float]]:
    """The parts of the line at ``v`` inside the turned loops."""
    cuts = []
    for loop in turned:
        for (au, av), (bu, bv) in zip(loop, (*loop[1:], loop[0]), strict=True):
            if (av > v) != (bv > v):
                cuts.append(au + (v - av) / (bv - av) * (bu - au))
    cuts.sort()
    return [(a, b) for a, b in zip(cuts[::2], cuts[1::2], strict=False) if b - a > 0.05]


def _longest_side(loop: Loop) -> Point:
    """The direction of the longest straight side (collinear edges joined)."""
    points = list(loop)
    kept = []
    for i, b in enumerate(points):
        a, c = points[i - 1], points[(i + 1) % len(points)]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 0.02 * math.dist(a, b) * math.dist(b, c):
            kept.append(b)
    kept = kept or points
    a, b = max(zip(kept, (*kept[1:], kept[0]), strict=True), key=lambda e: math.dist(*e))
    length = math.dist(a, b) or 1.0
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    return d if d[0] > 0 or (d[0] == 0 and d[1] > 0) else (-d[0], -d[1])


def _segment(a: list[float], b: list[float], width: float) -> Document | None:
    if a == b:
        return None
    return {"type": "segment", "start_m": a, "end_m": b, "width_m": mm(width)}


def _markings(
    name: str,
    material: str,
    strokes: Sequence[Document | None],
    masks: list[Document],
    left: float = 1.0,
    factor: float | None = None,
) -> list[Document]:
    kept = [s for s in strokes if s is not None][: MAX_STROKES * _MAX_LAYER_GROUPS]
    return [
        {
            "type": "markings",
            "name": f"{name}_{n}" if n else name,
            "material": material,
            "strokes": kept[start : start + MAX_STROKES],
            "masks": masks,
            **({"paint_left": left} if left < 1 else {}),
            **({} if factor is None else {"factor": factor}),
        }
        for n, start in enumerate(range(0, len(kept), MAX_STROKES))
    ]


def _confine(areas: Sequence[RoofArea]) -> list[Document]:
    inside = {
        "type": "inside_areas",
        "areas": [
            {
                "outer_m": [[mm(x), mm(y)] for x, y in area.outer],
                "holes_m": [[[mm(x), mm(y)] for x, y in hole] for hole in area.holes],
            }
            for area in areas
        ],
    }
    edges = {
        "type": "near_polyline",
        "polylines_m": [
            [[mm(x), mm(y)] for x, y in (*loop, loop[0])][:1000]
            for area in areas
            for loop in area.loops
        ],
        "distance_m": EDGE_M,
        "fade_m": 0.0,
        "invert": True,
    }
    return [inside, edges]


def _spots(
    name: str,
    material: str,
    centres: Sequence[Point],
    masks: list[Document],
    diameter: tuple[float, float],
    strength: tuple[float, float],
    factor: float | None = None,
) -> list[Document]:
    if not centres:
        return []
    return [
        {
            "type": "spots",
            "name": name,
            "material": material,
            "centers_m": [[mm(x), mm(y)] for x, y in centres][:5000],
            "diameter_m": list(diameter),
            "strength": list(strength),
            "softness": 0.9,
            "irregularity": 1.0,
            "core": 0.1,
            "masks": masks,
            **({} if factor is None else {"factor": factor}),
        }
    ]


# --------------------------------------------------------------------------- patterns


def _random_point(area: RoofArea, rng: np.random.Generator, clear: float) -> Point | None:
    xs, ys = zip(*area.outer, strict=True)
    for _ in range(60):
        p = (float(rng.uniform(min(xs), max(xs))), float(rng.uniform(min(ys), max(ys))))
        if _inside(p, area.loops) and _distance_to_edge(p, area.loops) > clear:
            return p
    return None


def _membrane(
    use: Materials,
    areas: Sequence[RoofArea],
    units: Sequence[Point],
    rng: np.random.Generator,
) -> list[Document]:
    masks = _confine(areas)
    seams: list[Document | None] = []
    laps: list[Document | None] = []
    for area in areas:
        frame = _Frame(_longest_side(area.outer))
        turned = [[frame.to(p) for p in loop] for loop in area.loops]
        across = [v for _, v in turned[0]]
        v = min(across) + float(rng.uniform(0.3, ROLL_M))
        while v < max(across):
            for a, b in _spans(turned, v):
                seams.append(_segment(frame.back(a, v), frame.back(b, v), 0.06))
            # where one roll ends and the next begins, in the strip above this seam
            for a, b in _spans(turned, v + ROLL_M / 2):
                u = a + float(rng.uniform(1.0, ROLL_LENGTH_M[1]))
                while u < b - 1.0:
                    laps.append(_segment(frame.back(u, v), frame.back(u, v + ROLL_M), 0.06))
                    u += float(rng.uniform(*ROLL_LENGTH_M))
            v += ROLL_M

    # water stands near the edges and against what rises from the roof
    low: list[Point] = []
    silt: list[Point] = []
    for area in areas:
        xs, ys = zip(*area.outer, strict=True)
        size = (max(xs) - min(xs)) * (max(ys) - min(ys))
        for found, count in (
            (low, min(3 + int(size / 80), 14)),
            (silt, min(2 + int(size / 150), 8)),
        ):
            for _ in range(count):
                for _ in range(20):
                    p = _random_point(area, rng, 0.8)
                    if p is not None and _distance_to_edge(p, area.loops) < 3.0:
                        found.append(p)
                        break
    for x, y in units:
        p = (x + float(rng.uniform(-1.5, 1.5)), y + float(rng.uniform(-1.5, 1.5)))
        low.append(p)

    fills: tuple[list[Document | None], list[Document | None]] = ([], [])
    outlines: list[Document | None] = []
    wanted = int(rng.integers(3, 6))
    sizes = np.array([abs(_signed(a.outer)) - sum(abs(_signed(h)) for h in a.holes) for a in areas])
    for _ in range(wanted * 8):
        if len(outlines) == wanted:
            break
        area = areas[int(rng.choice(len(areas), p=sizes / sizes.sum()))]
        long, short = float(rng.uniform(2.0, 4.5)), float(rng.uniform(1.2, 2.6))
        centre = _random_point(area, rng, math.hypot(long, short) / 2 + 0.2)
        if centre is None:
            continue
        frame = _Frame(_longest_side(area.outer))
        u, v = frame.to(centre)
        fills[len(outlines) % 2].append(
            _segment(frame.back(u - long / 2, v), frame.back(u + long / 2, v), short)
        )
        outlines.append(
            {
                "type": "rectangle",
                "center_m": [mm(centre[0]), mm(centre[1])],
                "size_m": [mm(long), mm(short)],
                "rotation_deg": round(math.degrees(math.atan2(frame.s, frame.c)), 2),
                "width_m": 0.12,
            }
        )

    # a dark tone is darker than its own roof at every wavelength: where the roof's spectrum
    # is a measured one, it is that material times a factor
    def darker(name: str, factor: float) -> tuple[str, float | None]:
        if use.from_pack("membrane"):
            return use("membrane"), factor
        return use.tone(name, "membrane", factor=factor), None

    seam, seam_factor = darker("roof_seam", 0.72)
    pond, pond_factor = darker("roof_pond", 0.62)
    fresh, fresh_factor = darker("roof_repair_new", 0.65)
    # over a measured roof, which may be very dark, a hand-drawn light tone reads as a cloud:
    # silt is measured soil, thin, and an old repair is the roof itself, a little darker
    silt_strength = (0.35, 0.7)
    if use.from_pack("membrane"):
        dust, silt_strength = use("dirt"), (0.02, 0.06)
        old, old_factor = use("membrane"), 0.85
    else:
        dust = use.tone("roof_silt", "membrane", "concrete", 0.3)
        old, old_factor = use.tone("roof_repair_old", "membrane", "concrete", 0.22), None
    edge, edge_factor = darker("roof_repair_edge", 0.45)
    return [
        *_markings("seams", seam, seams, masks, 0.75, seam_factor),
        *_markings("roll_ends", seam, laps, masks, 0.75, seam_factor),
        *_spots("silt", dust, silt, masks, (2.0, 5.0), silt_strength),
        *_spots("ponding", pond, low, masks, (1.8, 4.5), (0.55, 0.9), pond_factor),
        *_markings("repairs_new", fresh, fills[0], masks, 0.85, fresh_factor),
        *_markings("repairs_old", old, fills[1], masks, 0.85, old_factor),
        *_markings("repair_edges", edge, outlines, masks, factor=edge_factor),
    ]


def _metal(use: Materials, areas: Sequence[RoofArea], rng: np.random.Generator) -> list[Document]:
    masks = _confine(areas)
    pitch = float(rng.uniform(*RIB_M))
    sheet = float(rng.uniform(*SHEET_M))
    light: list[Document | None] = []
    dark: list[Document | None] = []
    ribs: list[Document | None] = []
    streaks: list[Document | None] = []
    rust: list[Point] = []
    for area in areas:
        down = area.down
        if down is None:  # flat: the ribs run the short way
            long = _longest_side(area.outer)
            down = (-long[1], long[0])
        frame = _Frame(down)
        turned = [[frame.to(p) for p in loop] for loop in area.loops]
        along = [u for u, _ in turned[0]]
        across = [v for _, v in turned[0]]
        top, foot = min(along), max(along)
        joints = list(np.arange(top + float(rng.uniform(0.5, 1.0)) * sheet, foot - 1.0, sheet))
        v = min(across) + float(rng.uniform(0.0, pitch))
        # sheets are laid a few ribs at a time, and each such run ends at its own places
        runs: list[tuple[float, float, float]] = []  # first rib, last rib, offset of its ends
        left, offset = 0, 0.0
        while v < max(across):
            if left == 0:
                left = int(rng.integers(3, 9))
                offset = float(rng.uniform(-STAGGER, STAGGER)) * sheet
                runs.append((v, v, offset))
            left -= 1
            runs[-1] = (runs[-1][0], v + pitch, offset)
            for a, b in _spans(turned, v):
                ribs.append(_segment(frame.back(a, v), frame.back(b, v), 0.06))
                if rng.random() < 0.12:
                    x, y = frame.back(b - EDGE_M - 0.1, v)
                    rust.append((x, y))
            middle = v + pitch / 2
            for a, b in _spans(turned, middle):
                ends = [a, *(j + offset for j in joints if a < j + offset < b), b]
                for start, stop in itertools.pairwise(ends):
                    drawn = rng.random()
                    if drawn < 0.56:
                        (light if drawn < 0.28 else dark).append(
                            _segment(frame.back(start, middle), frame.back(stop, middle), pitch)
                        )
                    # dirt runs down from the ridge and from the sheet ends
                    if rng.random() < 0.22:
                        offset = v + float(rng.uniform(0.05, pitch - 0.05))
                        begin = start + float(rng.uniform(0.0, 0.3))
                        end = min(begin + float(rng.uniform(0.5, 3.0)), stop)
                        if end - begin > 0.2:
                            streaks.append(
                                _segment(
                                    frame.back(begin, offset),
                                    frame.back(end, offset),
                                    float(rng.uniform(0.06, 0.16)),
                                )
                            )
            v += pitch
        # across the slope: the same spans, in the frame turned by a quarter
        other = _Frame((-down[1], down[0]))
        turned_across = [[other.to(p) for p in loop] for loop in area.loops]
        for first, last, shift in runs:
            for joint in joints:
                u = float(joint) + shift
                for a, b in _spans(turned_across, -u):
                    a, b = max(a, first), min(b, last)
                    if b - a > 0.1:
                        ribs.append(_segment(other.back(a, -u), other.back(b, -u), 0.06))
    # the two sheet tones make up for the ribs, streaks and rust: the roof keeps its mean
    lighter = use.tone("sheet_light", "galvanised", factor=1.06)
    darker = use.tone("sheet_dark", "galvanised", factor=0.97)
    return [
        *_markings("sheets_light", lighter, light, masks),
        *_markings("sheets_dark", darker, dark, masks),
        *_markings("ribs", use.tone("roof_rib", "galvanised", factor=0.9), ribs, masks),
        *_markings(
            "streaks", use.tone("roof_streak", "galvanised", "grime", 0.7), streaks, masks, 0.45
        ),
        *_spots("rust", use.tone("roof_rust", "soil", factor=0.75), rust, masks,
                (0.2, 0.7), (0.5, 0.9)),
    ]  # fmt: skip


def roof_surface(
    kind: Literal["membrane", "metal"],
    use: Materials,
    areas: Sequence[RoofArea],
    seed: int,
    units: Sequence[Point] = (),
) -> Document:
    """A layered surface for the roofs in ``areas``: a bitumen membrane (seams, roll ends,
    ponding, silt and repairs) or profiled metal sheet (ribs, sheet ends, sheets of slightly
    different brightness, dirt streaks and rust at the eaves).

    ``units`` are points where plant or huts stand on the roof; water collects beside them.
    """
    rng = stream(seed, f"roof.{kind}")
    base_role = "membrane" if kind == "membrane" else "galvanised"
    cv = 0.05 if kind == "membrane" else 0.03
    layers = _membrane(use, areas, units, rng) if kind == "membrane" else _metal(use, areas, rng)
    return {
        "type": "layered",
        "base": {"material": use(base_role), "brightness": {"cv": cv, "scales_m": [3.0, 0.4]}},
        "layers": layers,
    }


# --------------------------------------------------------------------------- from a mesh


def _loops(edges: list[tuple[tuple[int, int], tuple[int, int]]]) -> list[list[tuple[int, int]]]:
    """Closed loops from the boundary edges (vertices keyed by their millimetres)."""
    after: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for a, b in edges:
        after.setdefault(a, []).append(b)
    loops = []
    while after:
        start = next(iter(after))
        loop = [start]
        while True:
            choices = after.get(loop[-1])
            if not choices:
                break
            following = choices.pop()
            if not choices:
                del after[loop[-1]]
            if following == start:
                break
            loop.append(following)
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _signed(loop: Loop) -> float:
    return 0.5 * sum(
        a[0] * b[1] - b[0] * a[1] for a, b in zip(loop, (*loop[1:], loop[0]), strict=True)
    )


def _a_roof(outer: Loop, holes: Sequence[Loop], width_m: float = MIN_WIDTH_M) -> bool:
    """Whether what lies between ``outer`` and ``holes`` is large and wide enough."""
    area = abs(_signed(outer)) - sum(abs(_signed(h)) for h in holes)
    around = sum(
        math.dist(a, b)
        for loop in (outer, *holes)
        for a, b in zip(loop, (*loop[1:], loop[0]), strict=True)
    )
    return area >= MIN_AREA_M2 and 2 * area / around >= width_m


def _uncovered(areas: Sequence[RoofArea]) -> list[RoofArea]:
    """Cut from each area what higher areas cover in plan; what is left may be only a ledge
    or cornice round them, which is then dropped."""
    out = []
    for low in areas:
        over = [
            high.outer
            for high in areas
            if high.height_m > low.height_m + 0.2
            and abs(_signed(high.outer)) < abs(_signed(low.outer))
            and _inside(tuple(np.mean(high.outer, axis=0)), low.loops)
        ]
        over.sort(key=lambda loop: -abs(_signed(loop)))
        holes = list(low.holes)
        ledge = False
        for loop in over:
            if not any(_inside(tuple(np.mean(loop, axis=0)), [h]) for h in holes):
                holes.append(loop)
                ledge = True
        # a narrow ring round a higher surface is a cornice or gutter
        if _a_roof(low.outer, holes, LEDGE_WIDTH_M if ledge else MIN_WIDTH_M):
            out.append(RoofArea(low.outer, tuple(holes), low.down, low.height_m))
    return out


def roof_areas(
    vertices: np.ndarray,
    faces: np.ndarray,
    offset: tuple[float, float, float],
    *,
    sloped: bool,
) -> list[RoofArea]:
    """The roof surfaces among ``faces`` (those of the roof's material slots), moved by
    ``offset``. With ``sloped`` false only flat faces count; otherwise faces are also told
    apart by the way they slope. Narrow strips and small pieces are left out.
    """
    corners = vertices[faces] + np.asarray(offset)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normals, axis=1)
    normals = normals / np.maximum(length, 1e-12)[:, None]
    keep = (length > 1e-6) & (normals[:, 2] > (0.45 if sloped else 0.95))
    flat = np.hypot(normals[:, 0], normals[:, 1])
    facing = np.where(
        flat < 0.03, -1, np.round(np.arctan2(normals[:, 1], normals[:, 0]) / (np.pi / 8)) % 16
    )
    keys = np.round(corners * 1000).astype(np.int64)
    ids = [[(int(x), int(y), int(z)) for x, y, z in keys[f]] for f in range(len(faces))]

    # faces that share an edge (and, for slopes, the way down) make one surface
    parent = list(range(len(faces)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[object, ...], int] = {}
    for f in np.flatnonzero(keep):
        for i in range(3):
            pair = tuple(sorted((ids[f][i], ids[f][(i + 1) % 3])))
            key = (pair, float(facing[f]) if sloped else 0.0)
            if key in seen:
                parent[find(int(f))] = find(seen[key])
            else:
                seen[key] = int(f)
    groups: dict[int, list[int]] = {}
    for f in np.flatnonzero(keep):
        groups.setdefault(find(int(f)), []).append(int(f))

    areas = []
    for members in groups.values():
        directed: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
        for face in members:
            for i in range(3):
                first, second = ids[face][i], ids[face][(i + 1) % 3]
                a, b = (first[0], first[1]), (second[0], second[1])
                if a != b:
                    directed[(a, b)] = directed.get((a, b), 0) + 1
        boundary = [
            (a, b) for (a, b), n in directed.items() for _ in range(n - directed.get((b, a), 0))
        ]
        loops = [tuple((x / 1000.0, y / 1000.0) for x, y in loop) for loop in _loops(boundary)]

        loops.sort(key=lambda loop: -abs(_signed(loop)))
        if not loops:
            continue
        outer, holes = loops[0], tuple(h for h in loops[1:] if abs(_signed(h)) > 1.0)
        if not _a_roof(outer, holes):
            continue
        down = None
        mean = normals[members].mean(axis=0)
        if sloped and math.hypot(mean[0], mean[1]) >= 0.03:
            size = math.hypot(mean[0], mean[1])
            down = (float(mean[0]) / size, float(mean[1]) / size)
        areas.append(RoofArea(outer, holes, down, float(corners[members, :, 2].mean())))
    areas.sort(key=lambda a: (a.height_m, a.outer))
    return _uncovered(areas)
