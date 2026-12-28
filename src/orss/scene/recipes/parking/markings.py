"""The road paint of a site."""

import math

import numpy as np

from orss.scene.recipes._common import (
    Document,
    Materials,
    curve,
    stream,
    xy,
)
from orss.scene.recipes._parking import (
    CarParkParams,
    paint_arrow,
    paint_segment,
)
from orss.scene.recipes.parking.boxes import markings_layers
from orss.scene.recipes.parking.geometry import (
    Polygon,
    add,
    left_of,
    unit,
)
from orss.scene.recipes.parking.site import Bay, Site


def wheelchair(bay: Bay) -> list[Document]:
    """The symbol, read from the aisle."""
    theta = math.radians(bay.axis_deg)
    up = (math.cos(theta), math.sin(theta))
    right = (up[1], -up[0])
    start = add(bay.centre, up, -bay.length_m / 2)

    def at(u: float, v: float) -> list[float]:
        return xy(*add(add(start, right, u), up, v + 1.6))

    return [
        {"type": "arc", "center_m": at(-0.05, -0.25), "radius_m": 0.36,
         "start_deg": round((110.0 + bay.axis_deg - 90.0) % 360.0, 3), "sweep_deg": 290.0,
         "width_m": 0.1},
        {"type": "arc", "center_m": at(-0.08, 0.6), "radius_m": 0.07, "width_m": 0.14},
        {"type": "polyline",
         "points_m": [at(-0.08, 0.44), at(-0.02, -0.1), at(0.28, -0.1), at(0.42, -0.45)],
         "width_m": 0.12},
        {"type": "segment", "start_m": at(-0.04, 0.2), "end_m": at(0.28, 0.2), "width_m": 0.1},
    ]  # fmt: skip


def bay_lines(site: Site, bays: tuple[Bay, ...] | None = None) -> list[Document]:
    """Both sides of every bay and, where rows meet back to back or the lot ends, its far
    end; a parallel bay has its ends and its road side. A line two bays share is drawn once."""
    seen: set[tuple[tuple[float, float], ...]] = set()
    out = []
    for bay in site.bays if bays is None else bays:
        p = bay.polygon
        edges = [(p[1], p[2]), (p[3], p[0])]
        if bay.kind == "parallel":
            edges.append((p[0], p[1]))
        for a, b in edges:
            key = tuple(
                sorted(((round(a[0], 1), round(a[1], 1)), (round(b[0], 1), round(b[1], 1))))
            )
            if key not in seen:
                seen.add(key)
                out.append(paint_segment(a, b))
    return out


def _bay_line_layers(site: Site, white: str, left: float) -> list[Document]:
    """The bay lines, each section of a large lot with its own share of paint left."""
    if not site.zones:
        return markings_layers("bay_lines", white, bay_lines(site), left)
    # in three strengths, not one for each section: the checker counts every layer's time
    strengths: dict[float, list[Bay]] = {}
    for bay, number in zip(site.bays, site.bay_zones, strict=True):
        factor = site.zones[number].paint if number >= 0 else 1.0
        factor = 0.75 if factor < 0.85 else (1.1 if factor > 1.0 else 0.95)
        strengths.setdefault(factor, []).append(bay)
    out = []
    for number, (factor, bays) in enumerate(sorted(strengths.items()), start=1):
        kept = round(min(1.0, max(0.17, left * factor)), 4)
        out += markings_layers(f"bay_lines_{number}", white, bay_lines(site, tuple(bays)), kept)
    return out


def zebra(crossing: Polygon) -> list[Document]:
    """The stripes of a zebra crossing: each as long as the crossing is wide, lying along the
    traffic, 0.5 m broad with 0.5 m between (chosen). ``crossing`` is a rectangle whose first
    and third edges are its two ends."""
    a, b, c, d = crossing
    length = math.dist(a, d)
    count = max(1, int((length + 0.5) // 1.0))
    first = (length - (count - 1.0)) / 2
    out = []
    for k in range(count):
        share = (first + k) / length
        start = (a[0] + (d[0] - a[0]) * share, a[1] + (d[1] - a[1]) * share)
        end = (b[0] + (c[0] - b[0]) * share, b[1] + (c[1] - b[1]) * share)
        out.append(paint_segment(start, end, 0.5))
    return out


def paint_layers(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    left = params.paint_left
    if left is None:
        left = round(1.0 - curve(params.condition, 0.40, 0.75), 4)
    fade = round(curve(params.condition, 0.30, 0.75), 4)
    white = use.tone("line_paint", "white_paint", "asphalt_aged", fade)
    traffic = round(max(0.17, 1.0 - 1.3 * (1.0 - left)), 4)

    yellow: list[Document] = []
    for zone in site.hatches:
        a, b, c, d = zone
        length = math.dist(b, c)
        u, along = unit(b, c), unit(a, b)
        wide = math.dist(a, b)
        step = 0.3
        while step + wide < length:
            yellow.append(paint_segment(add(a, u, step), add(add(a, u, step + wide), along, wide)))
            step += 0.6
        yellow += [paint_segment(a, d), paint_segment(b, c)]
    yellow += [s for bay in site.bays if bay.kind == "accessible" for s in wheelchair(bay)]

    arrows: list[Document] = []
    for way in site.aisles:
        length = math.dist(way.a, way.b)
        if not way.one_way or length < 8.0:
            continue
        t = unit(way.a, way.b)
        heading = math.degrees(math.atan2(t[1], t[0])) % 360.0
        for share in np.arange(1, max(2, round(length / 25.0)) + 1):
            middle = add(way.a, t, length * float(share) / (max(2, round(length / 25.0)) + 1))
            arrows.append(paint_arrow(middle[0], middle[1], round(heading, 3)))
    if site.street is not None:
        street = site.street
        t = unit(street.a, street.b)
        first = float(stream(params.seed, "centre_line").uniform(0.0, 9.0))
        for s in np.arange(first, math.dist(street.a, street.b) - 3.0, 9.0):
            arrows.append(
                paint_segment(add(street.a, t, float(s)), add(street.a, t, float(s) + 3.0))
            )
        for road in site.roads:  # where a road meets the street: give way
            end = min(
                (road.a, road.b),
                key=lambda p: abs((p[0] - street.a[0]) * t[1] - (p[1] - street.a[1]) * t[0]),
            )
            if abs((end[0] - street.a[0]) * t[1] - (end[1] - street.a[1]) * t[0]) > 0.01:
                continue  # this road leaves the scene: there is nothing to give way to
            out = unit(road.b if end == road.a else road.a, end)
            line = add(end, out, -(street.width_m / 2 + 0.5))
            n = left_of(out)
            half = road.width_m / 2 - 0.2
            if abs(out[0] * t[0] + out[1] * t[1]) < 0.5:
                arrows.append(paint_segment(add(line, n, -half), add(line, n, half), 0.3))

    drains = []
    rng = stream(params.seed, "lot_drains")
    for way in site.aisles:
        t = unit(way.a, way.b)
        n = left_of(t)
        side = (way.width_m / 2 - 0.45) * (1.0 if rng.random() < 0.5 else -1.0)
        step = float(rng.uniform(14.0, 30.0))
        for s in np.arange(float(rng.uniform(0.15, 0.85)) * step, math.dist(way.a, way.b), step):
            at = add(add(way.a, t, float(s)), n, side)
            drains.append(paint_segment(add(at, t, -0.22), add(at, t, 0.22), 0.3))

    for q in site.marked:  # the three sides that are not on the lane
        yellow += [paint_segment(a, b, 0.14) for a, b in ((q[1], q[2]), (q[2], q[3]), (q[3], q[0]))]
    crossings = [s for q in site.crossings for s in zebra(q)]

    return [
        *_bay_line_layers(site, white, left),
        *(markings_layers("crossings", white, crossings, left) if crossings else []),
        # the paint is named even where no bay needs it: the documents' hashes stay
        *markings_layers("accessible_marks", use("yellow_paint"), yellow, left),
        *markings_layers("aisle_marks", white, arrows, traffic),
        # cast iron grates: dark
        *markings_layers("drains", use("sealant"), drains, 1.0),
    ]
