"""The texture of asphalt along driving aisles that run in any direction.

Every car park layout uses these, so that their asphalt looks alike. A surface holds at most
32 layers with different names, so each function takes all the aisles of a surface at once and
returns one layer per effect. The amounts follow the aerial photographs of docs/recipes.md
where that says so; the others are chosen.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np

from orss.scene.recipes._common import Document, Materials, Point, curve, mm, pick, xy
from orss.scene.spec.surfaces import MAX_LINES

Line = tuple[Point, Point]
"""The two ends of a straight centre line, ``(east, north)`` in metres."""

Streams = Callable[[str], np.random.Generator]
"""A generator for each effect by its name, so that changing one leaves the others alone."""

BROKEN = 0.25
"""Share of a crack's length that is missing (the field's default)."""
_CRACK_AREA = 0.71
"""Area of a crack field over width times its nominal length: its cracks taper to their ends,
and their widths vary. Measured on the field (0.66 to 0.72 for spacings of 0.8 to 6 m)."""
_STRIP_M = 3.0
"""Width of one pass of the paving machine (chosen)."""
# Bands drawn out along the driving direction, 5 to 8 times as long as wide, as the aerial
# photographs of docs/recipes.md show. The share of the area and the strength are chosen.
_BAND_WIDTH_M = 1.2
_BAND_LENGTH_M = (6.0, 9.6)
_BAND_SHARE = 0.35
_BAND_STRENGTH = 0.75
_ROUND_SHARE = 0.35
"""How much of the binder's soft variation is left round; the bands carry the rest."""
_TONE_SCALES_M = [6.0, 2.5, 1.2]
"""The sizes of the binder's uneven ageing: most of it shows within a few metres, as the soft
mottling on the aerial photographs does (docs/recipes.md)."""


def paler(use: Materials, ageing: float) -> str:
    """Asphalt polished by wheels."""
    if use.measured:
        return use("asphalt_aged")
    return use.tone("asphalt_polished", "asphalt_dark", "asphalt_aged", ageing, 1.15)


def darker(use: Materials, ageing: float) -> str:
    """Asphalt richer in binder."""
    if use.measured:
        return use("asphalt_dark")
    return use.tone("asphalt_binder", "asphalt_dark", "asphalt_aged", ageing, 0.87)


def crack_shade(use: Materials, ageing: float) -> str:
    """The shaded inside of a crack."""
    return use.tone("crack_shade", "asphalt_dark", "asphalt_aged", ageing, 0.7)


def tone_brightness(condition: float) -> Document:
    """The ``brightness`` of the asphalt's base: its round, soft unevenness."""
    return {
        "cv": round(_ROUND_SHARE * curve(condition, 0.07, 0.085, new=0.062), 4),
        "scales_m": _TONE_SCALES_M,
    }


def _frame(line: Line) -> tuple[float, float, float, float, float]:
    """The line's unit direction ``(ux, uy)``, its ends along it and its offset across it."""
    (ax, ay), (bx, by) = line
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    return ux, uy, ax * ux + ay * uy, bx * ux + by * uy, ay * ux - ax * uy


def _at(ux: float, uy: float, along: float, across: float) -> list[float]:
    return xy(along * ux - across * uy, along * uy + across * ux)


def _strips(centre_lines: Sequence[Line], width_m: float) -> list[list[list[float]]]:
    """Middle lines of every second paving pass within ``width_m`` of each centre line."""
    out = []
    for line in centre_lines:
        ux, uy, start, end, middle = _frame(line)
        low = middle - width_m / 2
        for k in range(int(width_m / (2 * _STRIP_M)) + 1):
            across = low + _STRIP_M * (2 * k + 0.5)
            if across < low + width_m:
                out.append([_at(ux, uy, start - 1.0, across), _at(ux, uy, end + 1.0, across)])
    return out[:MAX_LINES]


def _bands(
    centre_lines: Sequence[Line], width_m: float, rng: np.random.Generator
) -> list[list[list[float]]]:
    """Short lines along the aisles, scattered within ``width_m`` of them: the middles of bands
    of binder and dust that rolling and traffic have drawn out in the driving direction."""
    out: list[list[list[float]]] = []
    for line in centre_lines:
        ux, uy, start, end, middle = _frame(line)
        area = (end - start) * width_m
        count = int(area * _BAND_SHARE / (_BAND_WIDTH_M * sum(_BAND_LENGTH_M) / 2))
        count = min(count, MAX_LINES - len(out))
        along = rng.uniform(start, end, count)
        across = rng.uniform(middle - width_m / 2, middle + width_m / 2, count)
        half = rng.uniform(*_BAND_LENGTH_M, count) / 2
        rise = half * np.tan(np.radians(rng.normal(0.0, 1.5, count)))
        out += [
            [_at(ux, uy, a - h, b - r), _at(ux, uy, a + h, b + r)]
            for a, b, h, r in zip(along, across, half, rise, strict=True)
        ]
    return out


def paving_layers(
    centre_lines: Sequence[Line],
    width_m: float,
    condition: float,
    streams: Streams,
    use: Materials,
    *,
    ageing: float,
) -> list[Document]:
    """Paving strips and soft bands of paler and darker binder along the centre lines, over
    ``width_m`` across each. They are there from the first day."""
    strips: Document = {
        "type": "paths", "name": "paving_strips", "material": paler(use, ageing),
        "polylines_m": _strips(centre_lines, width_m), "width_m": _STRIP_M, "softness_m": 0.5,
        "strength": round(curve(condition, 0.28, 0.24, new=0.24), 4), "ragged_m": 0.0,
        "patchiness": 0.0,
    }  # fmt: skip
    layers = [strips]
    for tone, material in (("pale", paler(use, ageing)), ("dark", darker(use, ageing))):
        bands = _bands(centre_lines, width_m, streams(f"bands_{tone}"))
        if bands:
            layers.append(
                {"type": "paths", "name": f"bands_{tone}", "material": material,
                 "polylines_m": bands, "width_m": _BAND_WIDTH_M, "softness_m": 0.6,
                 "strength": _BAND_STRENGTH, "ragged_m": 0.0, "patchiness": 0.0, "fade_m": 1.0}
            )  # fmt: skip
    return layers


def lane_lines(centre_lines: Sequence[Line], width_m: float) -> list[list[list[float]]]:
    """The middles of the two driving lanes of each aisle of width ``width_m``."""
    out = []
    for line in centre_lines:
        ux, uy, start, end, middle = _frame(line)
        for across in (middle - width_m / 4, middle + width_m / 4):
            out.append([_at(ux, uy, start, across), _at(ux, uy, end, across)])
    return out


def traffic_layers(
    lanes: list[list[list[float]]],
    centres: list[list[list[float]]],
    width_m: float,
    condition: float,
    use: Materials,
    *,
    ageing: float,
    tyre_tracks: float | None = None,
    dirt: float | None = None,
) -> list[Document]:
    """What wheels leave: tyre tracks along ``lanes`` (polylines), a paler middle of each aisle
    along ``centres``, a drip line, and grime in the tracks of a neglected lot. ``width_m`` is
    the aisle's. ``tyre_tracks`` overrides their strength; a given ``dirt`` leaves the grime
    out."""
    layers: list[Document] = []
    # The materials are listed whether or not their layers are, in this order.
    pale, oil, grime = paler(use, ageing), use("oil"), use("grime")
    tracks = pick(tyre_tracks, condition, 0.2, 0.3)
    if tracks > 0:
        layers.append(
            {"type": "paths", "name": "tyre_tracks", "material": pale,
             "polylines_m": lanes, "width_m": 0.6, "gauge_m": 1.6, "softness_m": 0.6,
             "strength": tracks, "patchiness": 0.5, "vary": 0.7, "wander_m": 0.2}
        )  # fmt: skip
        layers.append(
            {"type": "paths", "name": "pale_aisles", "material": pale,
             "polylines_m": centres, "width_m": mm(width_m * 0.6), "softness_m": 2.0,
             "strength": min(1.0, 2 * tracks), "patchiness": 0.6}
        )  # fmt: skip
    drips = round(curve(condition, 0.08, 0.2), 4)
    if drips > 0:
        layers.append(
            {"type": "paths", "name": "drip_line", "material": oil, "polylines_m": lanes,
             "width_m": 0.3, "softness_m": 0.6, "strength": drips, "patchiness": 0.9}
        )  # fmt: skip
    # Dust bound by drips gathers where the wheels run, once a lot is no longer swept (chosen).
    trails = round(max(0.0, curve(condition, 0.0, 0.3)), 4) if dirt is None else 0.0
    if trails > 0:
        layers.append(
            {"type": "paths", "name": "track_grime", "material": grime,
             "polylines_m": lanes, "width_m": 0.35, "gauge_m": 1.6, "softness_m": 0.5,
             "strength": trails, "patchiness": 0.8, "vary": 0.8}
        )  # fmt: skip
    return layers


def crack_layers(
    condition: float,
    use: Materials,
    *,
    ageing: float,
    fatigue_lanes: list[list[list[float]]],
    crack_m_per_m2: float | None = None,
    sealed_share: float | None = None,
    rotation_deg: float = 0.0,
) -> list[Document]:
    """Narrow cracks, sealed and open, along and across ``rotation_deg`` (from east), and on a
    neglected lot fatigue cracking along ``fatigue_lanes``."""
    layers: list[Document] = []
    length = pick(crack_m_per_m2, condition, 0.25, 1.0)
    share = sealed_share
    if share is None:
        share = 0.5 if condition <= 0.5 else round(0.5 - 0.6 * (condition - 0.5), 4)
    for name, material, part, width in (
        ("cracks_sealed", use("sealant"), share, 0.022),
        ("cracks", crack_shade(use, ageing), 1.0 - share,
         curve(condition, 0.005, 0.012, new=0.005)),
    ):  # fmt: skip
        wanted = length * part
        if wanted >= 0.002:
            layers.append(
                {"type": "cracks", "name": name, "material": material,
                 "spacing_m": mm(min(2 * (1 - BROKEN) * _CRACK_AREA / wanted, 1000.0)),
                 "width_m": mm(width),
                 "broken": BROKEN, "rotation_deg": rotation_deg, "jagged_m": 0.02}
            )  # fmt: skip
    fatigue = round(max(0.0, curve(condition, 0.0, 0.3)), 4)
    if crack_m_per_m2 is None and fatigue > 0:
        layers.append(
            {"type": "cracks", "name": "fatigue", "material": crack_shade(use, ageing),
             "pattern": "block", "spacing_m": 0.3, "width_m": 0.008, "area_fraction": fatigue,
             "masks": [{"type": "near_polyline", "polylines_m": fatigue_lanes,
                        "distance_m": 1.2, "fade_m": 0.4}]}
        )  # fmt: skip
    return layers


def aisle_layers(
    centre_lines: Sequence[Line],
    width_m: float,
    condition: float,
    streams: Streams,
    use: Materials,
    *,
    ageing: float,
) -> list[Document]:
    """All of the above for aisles of one width: strips, bands, tracks and narrow cracks that
    follow ``centre_lines``. The cracks are kept to the aisles and turned as the first line.
    The base under them takes :func:`tone_brightness`."""
    ux, uy = _frame(centre_lines[0])[:2]
    centres = [[xy(*a), xy(*b)] for a, b in centre_lines]
    lanes = lane_lines(centre_lines, width_m)
    cracks = crack_layers(
        condition, use, ageing=ageing, fatigue_lanes=lanes,
        rotation_deg=round(math.degrees(math.atan2(uy, ux)), 3),
    )  # fmt: skip
    near = [{"type": "near_polyline", "polylines_m": centres, "distance_m": width_m / 2}]
    for layer in cracks:
        layer.setdefault("masks", near)
    return [
        *paving_layers(centre_lines, width_m, condition, streams, use, ageing=ageing),
        *traffic_layers(lanes, centres, width_m, condition, use, ageing=ageing),
        *cracks,
    ]
