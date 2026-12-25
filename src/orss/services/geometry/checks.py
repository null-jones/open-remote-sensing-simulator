"""Layout mistakes that validation cannot see: warnings about where things are.

All heights are above the ground plane (z = 0). Every threshold is a module constant.
Occlusion is not considered, and a mesh is judged by its oriented bounding box.
"""

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from orss.errors import InvalidInstrumentParameterError, RenderError
from orss.geo import TerrainSurface
from orss.instrument import blur_from_sensor
from orss.instrument.spec.models import SensorSpec
from orss.scene.copies import Expansion
from orss.scene.footprints import contains
from orss.scene.placement import GROUND_CONTACT_M, Placement, footprint, seat_scene
from orss.scene.scatter import Bounds, Tables, expand_copies
from orss.scene.spec.models import SceneSpec, TableLayout, TerrainGround
from orss.scene.spec.surfaces import InsideAreasMask, LayeredMaterial
from orss.scene.surface.areas import InsideAreas
from orss.scene.terrain import coarse_shoulder, resolution_statement
from orss.services.geometry.camera import Camera, azimuth_deg
from orss.services.geometry.instances import (
    CYLINDER,
    MESH,
    POLYGON,
    SPHERE,
    Instances,
    instances_of,
    seated,
)
from orss.services.geometry.models import (
    GeometryProblem,
    GeometryReport,
    ObjectCounts,
    SceneExtent,
)
from orss.services.geometry.pairs import depths, flat, footprint_of, meeting_footprints, near_pairs
from orss.services.geometry.sun import sun_angles
from orss.services.specs.acquisition import EffectiveAcquisition, effective_acquisition

__all__ = ["check_geometry"]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

CONTACT_TOLERANCE_M = 0.05
"""Objects this close are touching."""
BURIED_M = 0.02
BURIED_FRACTION = 0.02
"""Below ground: deeper than the larger of 2 cm and 2% of the object's height."""
FLOATING_M = 0.1
FLOATING_FRACTION = 0.02
"""Floating: a gap over the larger of 10 cm and 2% of the height, with nothing touching that
reaches the ground."""
OVERLAP_M = 0.05
OVERLAP_FRACTION = 0.1
MESH_OVERLAP_FRACTION = 0.25
"""Overlapping: reaching into each other by more than the larger of 5 cm and 10% (25% where a
mesh's bounding box stands for it) of the smaller object's smallest side."""
OVERLAP_AREA_M2 = 0.5
"""Extruded polygons are judged by the ground they cover: overlapping when their heights share
more than 5 cm and their footprints more than this area, or the overlap fraction above of the
smaller footprint if that is less. A shared wall covers no area."""
SEATED_FRACTION = 0.2
"""Not overlapping: the upper object sits into the lower by at most 20% of its height."""
COPLANAR_M = 5e-4
"""A flat object closer to the ground than this z-fights with it."""
MIN_PIXELS = 1.0
SCENE_MUCH_LARGER = 5.0
"""Objects span more than this many times the footprint's longer side."""
SCENE_MUCH_SMALLER = 50.0
"""Objects span less than one part in this of the footprint's shorter side."""
STEEP_DEG = 30.0
"""Terrain steeper than this stretches what is painted on it by more than 15%."""
UNEVEN_M = 0.5
"""On terrain, an object with a side farther than this above or below the ground is said."""
SHADOW_COVER = 0.9
"""A shadow that crosses this share of the image (and reaches past it) goes right across."""
_EXAMPLES = 3
_NAMED = 10
_FLAGGED = 2000

_VEGETATION = frozenset(
    {"tree", "trees", "canopy", "crown", "vegetation", "shrub", "bush", "foliage"}
)
_ON_POSTS = frozenset({"solar", "pv"})
"""Solar panels stand on posts that scenes leave out."""
POST_HEIGHT_M = 3.0
_AIRBORNE = frozenset(
    {"aircraft", "airplane", "aeroplane", "drone", "uav", "helicopter", "bird", "cloud", "balloon"}
)


def _n(value: float) -> str:
    """A number for a message: two decimals at most, more for small values."""
    if value == 0:
        return "0"
    digits = max(2, 1 - math.floor(math.log10(abs(value))))
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _at(point: Sequence[float] | FloatArray) -> str:
    return f"(east {_n(float(point[0]))}, north {_n(float(point[1]))})"


def _plural(count: int, word: str = "object") -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


@dataclass
class _Found:
    problems: list[GeometryProblem]
    flagged: dict[str, list[str]]
    """Thing to the codes of the problems that name it."""
    tabled: frozenset[str] = frozenset()
    """Things placed by a row of a table: they are moved there, not in the document."""

    def add(
        self,
        code: str,
        headline: str,
        names: Sequence[str],
        examples: Sequence[str],
        fix: str,
        count: int | None = None,
        lines: Sequence[tuple[str, tuple[str, ...]]] = (),
    ) -> None:
        total = len(names) if count is None else count
        more = f"; and {total - len(examples)} more" if total > len(examples) > 0 else ""
        shown = f": {'; '.join(examples)}{more}" if examples else ""
        self.problems.append(
            GeometryProblem(
                code=code,
                message=f"{headline}{shown}. {fix}",
                count=total,
                objects=tuple(names[:_NAMED]),
                lines=tuple(lines[:_NAMED]),
            )
        )
        for name in names:
            if name not in self.flagged and len(self.flagged) >= _FLAGGED:
                continue
            codes = self.flagged.setdefault(name, [])
            if code not in codes:
                codes.append(code)


def _kinds(classes: Sequence[str], words: frozenset[str]) -> BoolArray:
    found = {c: bool(words & set(re.split(r"[_.\-]", c))) for c in set(classes)}
    return np.array([found[c] for c in classes], dtype=bool)


def _by_thing(items: Instances) -> tuple[list[str], NDArray[np.intp], NDArray[np.intp]]:
    """The things in order, the thing number of every object and the first object of each."""
    numbers: dict[str, int] = {}
    code = np.array([numbers.setdefault(t, len(numbers)) for t in items.things], dtype=np.intp)
    first = np.unique(code, return_index=True)[1]
    return list(numbers), code, first


def _all_parts(code: NDArray[np.intp], count: int, values: BoolArray) -> BoolArray:
    """Whether ``values`` holds for every part of each thing."""
    found = np.ones(count, dtype=bool)
    np.logical_and.at(found, code, values)
    return found


def _grounded(items: Instances, wet: NDArray[np.bool_], level_m: float) -> BoolArray:
    """Objects that reach the ground, or the water they are over."""
    base = np.where(wet, level_m, 0.0)
    low, high = items.low[:, 2] - base, items.high[:, 2] - base
    return np.asarray(low <= np.maximum(FLOATING_M, FLOATING_FRACTION * (high - low)))


def _plants_apart(items: Instances, wet: NDArray[np.bool_], level_m: float) -> BoolArray:
    """Plants whose pairs with one another can report nothing: two plants are never said to
    overlap, and two that stand on the ground do not carry each other. An outline is left in,
    as its pairs use up work that the report speaks of."""
    skip = _kinds(items.classes, _VEGETATION) & _grounded(items, wet, level_m)
    skip[list(items.outlines)] = False
    return np.asarray(skip)


def _label(items: Instances, k: int) -> str:
    thing, name = items.things[k], items.names[k]
    return name if thing == name else f"{thing} (part {name})"


def _things(items: Instances, indices: Sequence[int] | NDArray[np.intp]) -> list[str]:
    """The things these objects are part of, each once, in order."""
    return list(dict.fromkeys(items.things[int(k)] for k in indices))


def _each(names: Sequence[str], words: str) -> list[tuple[str, tuple[str, ...]]]:
    """A line ``<name> <words>`` for each of the first few things."""
    return [(f"{name} {words}", (name,)) for name in names[:_NAMED]]


def _over_water(items: Instances, scene: SceneSpec) -> NDArray[np.bool_]:
    """Objects with water under any of their footprint. Their ground is the water's surface,
    at ``level_m``."""
    water = scene.water
    if water is None:
        return np.zeros(len(items), bool)
    if water.outline is None:
        return np.ones(len(items), bool)
    # imported here: most checks have no water
    from orss.render.water_document import over_water

    outline = InsideAreas([(a.outer_m, a.holes_m) for a in water.outline.areas])
    out = np.zeros(len(items), bool)
    for k in range(len(items)):
        footprint = footprint_of(items, k)
        last = np.flatnonzero(footprint.following != np.arange(len(footprint.points)) + 1)
        out[k] = over_water(np.split(footprint.points, last[:-1] + 1), outline)
    return out


def _on_painted_water(items: Instances, scene: SceneSpec) -> NDArray[np.bool_]:
    """Objects whose middle is on ground painted as water.

    A scene may draw water as an opaque ground: a layer of the ground's surface with
    ``semantic_class: water``, as the container terminal's harbour is. What floats there has its
    hull below z = 0 on purpose. Only layers with hard outlines that cover fully are read, in
    their order, so that a later quay or road over the water is not water.
    """
    out = np.zeros(len(items), bool)
    surface = scene.materials.get(scene.ground.material)
    if not isinstance(surface, LayeredMaterial):
        return out
    middles = items.center[:, :2]
    for layer in surface.layers:
        masks: Sequence[object] = getattr(layer, "masks", ())
        if getattr(layer, "coverage", None) != 1.0 or len(masks) != 1:
            continue
        mask = masks[0]
        if not isinstance(mask, InsideAreasMask) or mask.invert:
            continue
        area = InsideAreas(
            [(a.outer_m, a.holes_m) for a in mask.areas],
            [(line.points_m, line.width_m) for line in mask.lines],
        )
        out[area.evaluate(middles) > 0] = layer.semantic_class == "water"
    return out


def _below_ground(
    items: Instances,
    z_of: Mapping[str, float],
    found: _Found,
    wet: NDArray[np.bool_],
    level_m: float,
    afloat: NDArray[np.bool_],
) -> None:
    """``wet`` objects are over water at ``level_m``: the water is their ground. ``afloat``
    ones are on ground painted as water: part of them may be below it."""
    # heights above what is under each object
    base = np.where(wet, level_m, 0.0)
    low, high = items.low[:, 2] - base, items.high[:, 2] - base
    height = high - low
    patch = flat(items)
    coplanar = np.flatnonzero(patch & (np.abs(low) < COPLANAR_M) & (np.abs(high) < COPLANAR_M))
    if len(coplanar):
        found.add(
            "coplanar_with_ground",
            f"{_plural(len(_things(items, coplanar)))} flat on the ground at exactly the same "
            "height, which renders as speckle",
            _things(items, coplanar),
            [_label(items, k) for k in coplanar[:_EXAMPLES]],
            "Lift painted patches to translation_m z = 0.01",
            lines=_each(_things(items, coplanar), "lies in the ground's surface"),
        )
    sunk = np.flatnonzero(wet & (high <= 1e-6) & (low < -COPLANAR_M))
    if len(sunk):
        found.add(
            "under_water",
            f"{_plural(len(_things(items, sunk)))} wholly under the water (level "
            f"{_n(level_m)} m), which a run refuses",
            _things(items, sunk),
            [
                f"{_label(items, k)} at {_at(items.center[k])} reaches up to "
                f"{_n(items.high[k, 2])} m"
                for k in sunk[:_EXAMPLES]
            ],
            "Raise them above the water, move them outside its outline, or remove them",
            lines=_each(_things(items, sunk), "is under the water"),
        )
    tolerance = np.maximum(BURIED_M, BURIED_FRACTION * height)
    wholly = (high <= BURIED_M) & (low < -BURIED_M) & ~wet
    partly = (low < -tolerance) & ~wholly & ~wet & ~afloat
    for code, chosen, words, short in (
        (
            "below_ground",
            wholly,
            "entirely below the ground (z = 0), so not visible",
            "is below the ground",
        ),
        (
            "partly_below_ground",
            partly,
            "partly below the ground (z = 0)",
            "is partly below the ground",
        ),
    ):
        indices = np.flatnonzero(chosen)
        if not len(indices):
            continue
        indices = indices[np.argsort(low[indices], kind="stable")]
        examples = []
        for k in indices[:_EXAMPLES]:
            name = items.names[k]
            z = z_of[name]
            said = (
                f"{_label(items, k)} at {_at(items.center[k])} reaches {_n(-low[k])} m below; "
                f"for it to stand on the ground use translation_m z = {_n(z - low[k])} "
                f"(now {_n(z)})"
            )
            if items.kind[k] != POLYGON:
                said += f", half its height of {_n(height[k])} m for a centred shape"
            examples.append(said)
        found.add(
            code,
            f"{_plural(len(_things(items, indices)))} {words}",
            _things(items, indices),
            examples,
            (
                "An extruded polygon starts base_m above its origin"
                if (items.kind[indices] == POLYGON).all()
                else "Primitives are centred on their origin: a box stands on the ground at "
                "z = height / 2"
            ),
            lines=_each(_things(items, indices), short),
        )


def _floating(
    items: Instances,
    i: NDArray[np.intp],
    j: NDArray[np.intp],
    found: _Found,
    touching: BoolArray,
    wet: NDArray[np.bool_],
    level_m: float,
) -> None:
    """``wet`` objects are over water at ``level_m``: they hang if they are clear of it."""
    count = len(items)
    base = np.where(wet, level_m, 0.0)
    low, high = items.low[:, 2] - base, items.high[:, 2] - base
    height = high - low
    grounded = _grounded(items, wet, level_m)
    graph = coo_matrix(
        (np.ones(int(touching.sum())), (i[touching], j[touching])), shape=(count, count)
    )
    _, group = connected_components(graph, directed=False)
    held = np.zeros(count, dtype=bool)
    np.logical_or.at(held, group, grounded)
    adrift = ~held[group]
    if not adrift.any():
        return
    # What is under each object: the highest top below its bottom among those it stands over.
    under = np.zeros(count)
    top = items.high[:, 2]
    for a, b in ((i, j), (j, i)):
        below = top[b] <= items.low[a, 2] + CONTACT_TOLERANCE_M
        np.maximum.at(under, a[below], top[b[below]] - base[a[below]])
    gap = low - under
    exempt = (
        _kinds(items.classes, _AIRBORNE)
        | (_kinds(items.classes, _VEGETATION) & (gap <= height))
        | (_kinds(items.classes, _ON_POSTS) & (gap <= POST_HEIGHT_M))
    )
    # A group floats unless all of it is meant to; its lowest member names it.
    order = np.flatnonzero(adrift)
    order = order[np.lexsort((low[order], group[order]))]
    firsts = order[np.r_[True, group[order][1:] != group[order][:-1]]]
    meant = np.ones(count, dtype=bool)
    np.logical_and.at(meant, group[order], exempt[order])
    firsts = firsts[~meant[group[firsts]]]
    if not len(firsts):
        return
    firsts = firsts[np.argsort(-gap[firsts], kind="stable")]
    members = np.flatnonzero(adrift & ~meant[group])
    sizes = np.bincount(group[members], minlength=count)
    examples = []
    for k in firsts[:_EXAMPLES]:
        bare = "the water" if wet[k] else "the ground"
        over = bare if under[k] <= 0 else "what is under it"
        others = sizes[group[k]] - 1
        carried = f" (with {_plural(int(others), 'other object')} on it)" if others else ""
        examples.append(
            f"{_label(items, k)} at {_at(items.center[k])} hangs {_n(gap[k])} m above {over}"
            f"{carried}; lower its translation_m z by {_n(gap[k])}"
        )
    names = _things(items, [*firsts, *members])
    found.add(
        "floating",
        f"{_plural(len(names))} not touching the ground or anything that reaches it",
        names,
        examples,
        "A centred shape stands on the ground at z = height / 2; ignore this for something "
        "meant to be in the air",
        lines=[
            (f"{items.things[k]} hangs {_n(gap[k])} m in the air", (items.things[k],))
            for k in firsts[:_NAMED]
        ],
    )


def _overlapping(
    items: Instances,
    i: NDArray[np.intp],
    j: NDArray[np.intp],
    reach: FloatArray,
    shared: FloatArray,
    found: _Found,
) -> None:
    patch = flat(items)
    size = 2 * items.half
    volume = np.prod(size, axis=1)
    smaller = np.where(volume[i] <= volume[j], i, j)
    meshes = (items.kind[i] == MESH) | (items.kind[j] == MESH)
    share = np.where(meshes, MESH_OVERLAP_FRACTION, OVERLAP_FRACTION)
    limit = np.maximum(OVERLAP_M, share * size[smaller].min(axis=1))
    things = np.array(items.things, dtype=object)
    deep = reach > limit
    outlined = np.flatnonzero(~np.isnan(shared))
    touched = outlined[shared[outlined] > 0]
    ground = np.zeros(len(items))
    for k in np.union1d(i[touched], j[touched]).tolist():
        ground[k] = footprint_of(items, k).area_m2
    smallest = np.minimum(OVERLAP_AREA_M2, share * np.minimum(ground[i], ground[j]))
    deep[outlined] = (reach[outlined] > OVERLAP_M) & (
        shared[outlined] > np.where(shared[outlined] > 0, smallest[outlined], 0.0)
    )
    bad = deep & ~patch[i] & ~patch[j] & (things[i] != things[j]).astype(bool)
    low, high = items.low[:, 2], items.high[:, 2]
    higher = np.where(items.center[i, 2] >= items.center[j, 2], i, j)
    lower = np.where(higher == i, j, i)
    seated = (
        (items.center[higher, 2] > items.center[lower, 2])
        & (high[higher] > high[lower])
        & (high[lower] - low[higher] <= SEATED_FRACTION * (high - low)[higher])
    )
    green = _kinds(items.classes, _VEGETATION)
    bad &= ~seated & ~(green[i] & green[j])
    chosen = np.flatnonzero(bad)
    if not len(chosen):
        return
    chosen = chosen[np.argsort(-reach[chosen], kind="stable")]
    # One entry for each pair of things, however many of their parts meet; deepest first.
    pairs: dict[tuple[str, str], list[int]] = {}
    for k in chosen.tolist():
        a, b = sorted((items.things[i[k]], items.things[j[k]]))
        pairs.setdefault((a, b), []).append(k)
    bulk: dict[str, float] = {}
    for thing, amount in zip(items.things, volume.tolist(), strict=True):
        bulk[thing] = bulk.get(thing, 0.0) + amount
    examples = []
    for (first, second), found_pairs in list(pairs.items())[:_EXAMPLES]:
        # The smaller thing is the one to move.
        mover, other = (second, first) if bulk[second] <= bulk[first] else (first, second)
        parts = [
            (int(i[k]), int(j[k])) if items.things[i[k]] == mover else (int(j[k]), int(i[k]))
            for k in found_pairs
        ]
        deepest = found_pairs[0]
        examples.append(
            _how_to_part(
                items,
                mover,
                other,
                parts,
                float(reach[deepest]),
                float(shared[deepest]),
                in_table=mover in found.tabled,
            )
        )
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    found.add(
        "objects_overlap",
        f"{_plural(len(pairs), 'pair')} of objects overlap",
        names,
        examples,
        "Touching and stacking are fine. If two of these are parts of one thing (a hull and "
        "its bow), give both the same group, instance_id and semantic_class",
        count=len(pairs),
        lines=[(f"{a} overlaps {b}", (a, b)) for a, b in list(pairs)[:_NAMED]],
    )


def _how_to_part(
    items: Instances,
    mover: str,
    other: str,
    parts: Sequence[tuple[int, int]],
    reach: float,
    shared_m2: float = math.nan,
    in_table: bool = False,
) -> str:
    """Which to move, which way and how far, so that the meeting parts (``(mover's, other's)``)
    come apart. The distance separates their world-aligned boxes, so it is enough for turned
    shapes too."""
    low, high = items.low, items.high
    ways = []
    for axis, sign, word in ((0, 1, "east"), (0, -1, "west"), (1, 1, "north"), (1, -1, "south")):
        need = max(
            float(high[b, axis] - low[a, axis]) if sign > 0 else float(high[a, axis] - low[b, axis])
            for a, b in parts
        )
        ways.append((need, axis, sign, word))
    need, axis, sign, word = min(ways, key=lambda w: w[0])
    need = math.ceil(round(need * 100, 6)) / 100
    a, b = parts[0]
    grouped = sum(t == mover for t in items.things) > 1
    what = f"all parts of {mover}" if grouped else mover
    where = ""
    if not grouped:
        now = float(items.translation[a, axis])
        field = ("x_m", "y_m")[axis] if in_table else f"translation_m {'xy'[axis]}"
        where = f" ({field} {_n(now)} to {_n(now + sign * need)}{' in its table' * in_table})"
    top = float(high[b, 2] - low[a, 2])
    approx = " (approximate: mesh bounding box)" if MESH in (items.kind[a], items.kind[b]) else ""
    how = f"overlap by {_n(reach)} m{approx}"
    if not math.isnan(shared_m2):
        how = f"share {_n(shared_m2)} m2 of ground"
    return (
        f"{' and '.join(sorted((_label(items, a), _label(items, b))))} at "
        f"{_at(items.center[a])} {how}: move {what} {_n(need)} m {word}{where}, or raise it "
        f"{_n(top)} m to stand on {other}"
    )


def _camera_checks(items: Instances, camera: Camera, found: _Found) -> None:
    position = camera.position_m
    local = np.einsum("nji,nj->ni", items.rotation, position[None, :] - items.center)
    inside = np.all(np.abs(local) < items.half, axis=1)
    for k, outline in items.outlines.items():
        if k < len(inside):
            inside[k] &= contains(outline, position[None, :2])[0]
    offset = position[None, :] - items.center
    ball = (items.kind == SPHERE) & ~np.isnan(items.round_radius)
    inside[ball] = np.linalg.norm(offset[ball], axis=1) < items.round_radius[ball]
    drum = (items.kind == CYLINDER) & ~np.isnan(items.round_radius)
    inside[drum] &= np.hypot(offset[drum, 0], offset[drum, 1]) < items.round_radius[drum]
    height = _n(float(position[2]))
    chosen = np.flatnonzero(inside)
    if len(chosen):
        found.add(
            "camera_inside_object",
            f"the camera at {_at(position)}, height {height} m, is inside "
            f"{_plural(len(_things(items, chosen)))}",
            _things(items, chosen),
            [f"{_label(items, k)} (top {_n(items.high[k, 2])} m)" for k in chosen[:_EXAMPLES]],
            "Raise the sensor's altitude_m above it or move the object",
            lines=[(f"camera inside {n}", (n,)) for n in _things(items, chosen)[:_NAMED]],
        )
    above = np.flatnonzero((items.high[:, 2] >= position[2]) & ~inside)
    if len(above):
        above = above[np.argsort(-items.high[above, 2], kind="stable")]
        top = float(items.high[above[0], 2])
        found.add(
            "object_above_camera",
            f"the camera is {height} m above the ground, below the top of "
            f"{_plural(len(_things(items, above)))}",
            _things(items, above),
            [
                f"{_label(items, k)} at {_at(items.center[k])} reaches {_n(items.high[k, 2])} m"
                for k in above[:_EXAMPLES]
            ],
            f"Set sensor_altitude_m (or platform.altitude_m) well above {_n(top)}",
            lines=_each(_things(items, above), "reaches above the camera"),
        )


@dataclass(frozen=True)
class _View:
    inside: BoolArray
    outside: BoolArray
    pixels: FloatArray
    """Longer side of each object's outline in the image, pixels; NaN if partly behind."""


def _view_of(corners: FloatArray, camera: Camera) -> _View:
    uv, depth = camera.project(corners)
    behind = (depth <= 0).all(axis=1)
    crossing = (depth <= 0).any(axis=1) & ~behind
    uv = np.where(np.isnan(uv), 0.0, uv)
    low, high = uv.min(axis=1), uv.max(axis=1)
    size = np.array([camera.columns, camera.rows], dtype=np.float64)
    outside = behind | (~crossing & (np.any(high <= 0, axis=1) | np.any(low >= size, axis=1)))
    inside = (
        ~crossing & ~outside & np.all(low >= -1e-6, axis=1) & np.all(high <= size + 1e-6, axis=1)
    )
    pixels = np.where(crossing | behind, np.nan, (high - low).max(axis=1, initial=0.0))
    return _View(inside, outside, pixels)


def _visibility(
    items: Instances,
    camera: Camera,
    view: _View,
    entry_of: Sequence[str | None],
    found: _Found,
    mapped: bool = False,
) -> None:
    """``mapped``: the scene is built from a map, and is meant to reach outside the image."""
    footprint = camera.footprint()
    where = ""
    if footprint is not None:
        east = [p[0] for p in footprint]
        north = [p[1] for p in footprint]
        where = (
            f"the image covers east {_n(min(east))} to {_n(max(east))} m, north "
            f"{_n(min(north))} to {_n(max(north))} m"
        )
    # A thing is out of the image when all of it is; small when all of it is.
    names, code, first_of = _by_thing(items)
    out = _all_parts(code, len(names), view.outside)
    if out.all():
        middle = (items.low.min(axis=0) + items.high.max(axis=0)) / 2
        found.add(
            "nothing_in_view",
            f"none of the {_plural(len(names))} is in the image; "
            f"{where or 'the camera sees past them'}, and the objects are centred at {_at(middle)}",
            names,
            [],
            f"Set acquisition.scene_centre_offset_m to [{_n(middle[0])}, {_n(middle[1])}] or "
            "move the objects",
            lines=[("nothing is in the image", ())],
        )
        return
    lost = out.copy()
    # Scattered context may spill past the image; it is a mistake when most of it does.
    entries = np.array([entry_of[k] or "" for k in first_of.tolist()])
    for entry in set(entries[lost].tolist()) - {""}:
        of_entry = entries == entry
        if out[of_entry].mean() <= 0.5:
            lost &= ~of_entry
    chosen = np.flatnonzero(lost)
    if len(chosen):
        # A scene much larger than the image is meant to reach outside it: say how many,
        # and mark none.
        larger = mapped or _spans_far(items, camera)
        found.add(
            "out_of_view",
            f"{_plural(len(chosen))} entirely outside the image ({where})",
            [] if larger else [names[k] for k in chosen],
            [f"{names[k]} at {_at(items.center[first_of[k]])}" for k in chosen[:_EXAMPLES]],
            "Move them inside, raise the altitude or widen the view, or move the image with "
            "acquisition.scene_centre_offset_m",
            count=len(chosen),
            lines=() if larger else _each([names[k] for k in chosen], "is outside the image"),
        )
    biggest = np.full(len(names), -np.inf)
    with np.errstate(invalid="ignore"):  # numpy warns of the NaN on Linux, not on macOS
        np.maximum.at(biggest, code, view.pixels)  # NaN: partly behind
    small = np.flatnonzero(~out & (biggest < MIN_PIXELS))
    if len(small):
        small = small[np.argsort(biggest[small], kind="stable")]
        sizes = 2 * items.extent
        first = first_of[small].tolist()
        found.add(
            "smaller_than_a_pixel",
            f"{_plural(len(small))} smaller than one pixel (nadir GSD {_n(camera.nadir_gsd_m)} m)",
            [names[k] for k in small],
            [
                f"{names[k]} ({_n(sizes[p, 0])} x {_n(sizes[p, 1])} x {_n(sizes[p, 2])} m, "
                f"{_n(biggest[k])} pixel across)"
                for k, p in list(zip(small, first, strict=True))[:_EXAMPLES]
            ],
            "Use a finer GSD (lower altitude, longer focal length) or larger objects, or expect "
            "them only as part of mixed pixels",
            lines=_each([names[k] for k in small], "is smaller than a pixel"),
        )


def _spans_far(items: Instances, camera: Camera) -> bool:
    footprint = camera.footprint()
    if footprint is None:
        return False
    image = np.ptp(np.array(footprint), axis=0)
    objects = items.high[:, :2].max(axis=0) - items.low[:, :2].min(axis=0)
    return bool(objects.max() > SCENE_MUCH_LARGER * image.max())


def _scale(items: Instances, camera: Camera, found: _Found) -> None:
    footprint = camera.footprint()
    if footprint is None:
        return
    points = np.array(footprint)
    image = points.max(axis=0) - points.min(axis=0)
    objects = items.high[:, :2].max(axis=0) - items.low[:, :2].min(axis=0)
    span = float(objects.max())
    text = f"{_n(float(objects[0]))} x {_n(float(objects[1]))} m"
    frame = f"{_n(float(image[0]))} x {_n(float(image[1]))} m"
    if span > SCENE_MUCH_LARGER * image.max():
        found.add(
            "scene_much_larger_than_image",
            f"the objects span {text} but the image covers only {frame}",
            [],
            [],
            "Fly higher or use a coarser GSD to see more, or make the scene smaller",
            count=len(set(items.things)),
            lines=[("objects spread far beyond the image", ())],
        )
    elif span * SCENE_MUCH_SMALLER < image.min():
        found.add(
            "scene_much_smaller_than_image",
            f"the objects span only {text} of an image covering {frame}",
            [],
            [],
            "Fly lower or use a finer GSD, or check the object sizes and positions are in metres",
            count=len(set(items.things)),
            lines=[("objects fill very little of the image", ())],
        )


def _shadows(
    items: Instances, corners: FloatArray, camera: Camera, sun: tuple[float, float], found: _Found
) -> None:
    zenith, azimuth = sun
    footprint = camera.footprint()
    if footprint is None or not 0 < zenith < 90:
        return
    away = math.radians(azimuth + 180)
    fall = np.array([math.sin(away), math.cos(away)])
    cross = np.array([-fall[1], fall[0]])
    image = np.array(footprint)
    near, far = float((image @ fall).min()), float((image @ fall).max())
    left, right = float((image @ cross).min()), float((image @ cross).max())
    stretch = math.tan(math.radians(zenith))
    length = np.maximum(items.high[:, 2], 0.0) * stretch
    start = (corners[:, :, :2] @ fall).min(axis=1)
    side = corners[:, :, :2] @ cross
    covered = np.minimum(start + length, far) - np.maximum(start, near)
    chosen = np.flatnonzero(
        (covered >= SHADOW_COVER * (far - near))
        & (side.max(axis=1) > left)
        & (side.min(axis=1) < right)
    )
    if not len(chosen):
        return
    found.add(
        "shadow_across_image",
        f"with the sun {_n(90 - zenith)} degrees above the horizon, "
        f"{_plural(len(_things(items, chosen)))} cast a shadow right across the image "
        f"({_n(far - near)} m that way)",
        _things(items, chosen),
        [
            f"{_label(items, k)} (top {_n(items.high[k, 2])} m) casts {_n(length[k])} m towards "
            f"azimuth {_n(azimuth_deg(fall[0], fall[1]))}"
            for k in chosen[:_EXAMPLES]
        ],
        "Raise the sun (smaller solar_zenith_deg or another time_utc) or lower the object",
        lines=_each(_things(items, chosen), "shades right across the image"),
    )


def check_geometry(
    scene: SceneSpec | Expansion,
    *,
    sensor: SensorSpec | None = None,
    acquisition: EffectiveAcquisition | None = None,
    mesh_bounds: Mapping[str, Bounds] | None = None,
    scatter_ids: Collection[str] = (),
    terrain: TerrainSurface | None = None,
    tables: Tables | None = None,
    table_ids: Collection[str] = (),
) -> GeometryReport:
    """Layout warnings for a scene, and with a ``sensor`` for what its camera sees.

    Args:
        scene: a valid scene. Scatter entries are expanded here; to check an already expanded
            scene (or its :class:`~orss.scene.copies.Expansion`), name its entries in
            ``scatter_ids``.
        sensor: the camera. Without it only the scene is checked.
        acquisition: the run's effective sun, view and altitude; default: the documents'.
        mesh_bounds: extent of each mesh path (see
            :func:`orss.services.specs.crosscheck.read_mesh_extents`). Objects with a mesh
            that is missing from it are left out, and the report says so.
        scatter_ids: scatter entries already expanded into ``scene``.
        tables: the rows of each table entry that is not expanded yet (see
            :func:`orss.services.specs.tables.read_tables`).
        table_ids: the table entries among ``scatter_ids``.

    Returns:
        Counts, the extent of the objects and the problems (:data:`CONTACT_TOLERANCE_M` and the
        other constants of this module are the thresholds). Band coverage of materials is not
        repeated here: ``validate_run_documents`` already checks it.

    Raises:
        SpecValidationError: a scatter entry cannot be placed.
    """
    meshes = mesh_bounds or {}
    if isinstance(scene, Expansion):
        expansion = scene
    elif scene.scatter:
        scatter_ids = tuple(scene.scatter)
        table_ids = tuple(
            name for name, e in scene.scatter.items() if isinstance(e.layout, TableLayout)
        )
        heights = None if terrain is None else terrain.heights
        expansion = expand_copies(scene, meshes, tables, heights)
    else:
        expansion = Expansion.of(scene)
    scene = expansion.written  # for the ground, the water and the provenance
    items = instances_of(expansion, meshes)
    # A copy is ``<entry>-<number or row id>``, and neither of those holds a '-'.
    tabled = frozenset(table_ids)
    found = _Found([], {}, frozenset(n for n in expansion.names if n.rpartition("-")[0] in tabled))
    notes: list[str] = []
    missing = len(expansion) - len(items)
    if missing:
        notes.append(f"{_plural(missing)} with a mesh of unknown size not checked")
    if np.any(items.kind == MESH):
        notes.append("meshes are judged by their oriented bounding box, so approximately")

    on_terrain = isinstance(scene.ground, TerrainGround)
    seats: dict[str, Placement] = {}
    if terrain is not None:
        seats = seat_scene(expansion, terrain, meshes)
        _terrain_checks(expansion, items, terrain, seats, meshes, found)
        notes.extend(
            f"ground.graded.{i} cuts up to {cut:.1f} m and fills up to {fill:.1f} m"
            for i, (cut, fill) in enumerate(terrain.earthworks_m)
        )
    elif on_terrain:
        notes.append(
            "the elevation file was not read: heights are above the ground, and what stands "
            "on the terrain and what the camera sees of it are not checked"
        )
    camera = None
    if sensor is not None:
        acquisition = acquisition or effective_acquisition(None, scene, sensor)
        if terrain is not None or not on_terrain:
            camera = replace(Camera.of(sensor, acquisition), terrain=terrain)
    if camera is not None and terrain is not None:
        # a caller may give terrain of its own to a scene whose ground names no file
        ground = scene.ground
        elevation = "the terrain given"
        if isinstance(ground, TerrainGround):
            elevation = ground.elevation.path
        camera = _camera_over(camera, terrain, elevation, found, notes)
    sun = None
    if acquisition is not None:
        sun = sun_angles(acquisition)
    if sun is not None and sun[0] >= 90:
        found.add(
            "sun_below_horizon",
            f"the sun is below the horizon (zenith {_n(sun[0])} degrees), so the image is dark",
            [],
            [],
            "Choose a time_utc in daylight at the place, or give solar angles",
            count=0,
            lines=[("sun below the horizon", ())],
        )
    # a blurred run renders pixels around the frame, and they have to see ground as well
    traced = None if camera is None or sensor is None else _traced(camera, sensor)
    if camera is not None and traced is not None and traced.footprint() is None:
        past = _past_terrain(traced, terrain) if terrain is not None else None
        if past is not None:
            found.add(
                "frame_past_terrain",
                past_terrain_message(*past),
                [],
                [],
                PAST_TERRAIN_REMEDY,
                count=0,
                lines=[(f"frame past the {past[1]} edge", ())],
            )
        else:
            found.add(
                "horizon_in_view",
                "part of the image looks above the horizon (view zenith "
                f"{_n(camera.view_zenith_deg)} degrees), so the footprint is unbounded",
                [],
                [],
                "Reduce view_zenith_deg or narrow the field of view",
                count=0,
                lines=[("horizon in the image", ())],
            )

    if camera is not None and scene.water is not None and scene.water.level_m != 0:
        level = scene.water.level_m
        above = camera.altitude_m - level
        if above > 0:
            notes.append(
                f"pixel sizes and the footprint are those at z = 0; on the water, at level_m = "
                f"{_n(level)} m, pixels at nadir are "
                f"{_n(camera.nadir_gsd_m * above / camera.altitude_m)} m, not "
                f"{_n(camera.nadir_gsd_m)} m"
            )

    total = len(items)
    things = len(set(items.things))
    counts = ObjectCounts(total=things)
    extent = None
    if camera is not None:
        counts = ObjectCounts(total=things, in_view=0, partly_in_view=0, out_of_view=0)
    if total:
        low, high = items.low.min(axis=0), items.high.max(axis=0)
        extent = SceneExtent(min_m=tuple(low.tolist()), max_m=tuple(high.tolist()))
        z_of = dict(zip(items.names, items.translation[:, 2].tolist(), strict=True))
        wet = _over_water(items, scene)
        level_m = 0.0 if scene.water is None else scene.water.level_m
        _below_ground(items, z_of, found, wet, level_m, _on_painted_water(items, scene))
        apart = _plants_apart(items, wet, level_m)
        i, j, looked = near_pairs(items, CONTACT_TOLERANCE_M, apart)
        if looked < total:
            notes.append(
                f"objects are piled so thickly that overlaps and floating were checked only for "
                f"the first {looked} of {total}"
            )
        reach = depths(items, i, j, CONTACT_TOLERANCE_M)
        sub = items if looked == total else _head(items, looked)
        i, j, reach, shared, unjudged = meeting_footprints(sub, i, j, reach, CONTACT_TOLERANCE_M)
        if unjudged:
            notes.append(
                f"outlines are piled so thickly or are so complex that {unjudged} pairs of "
                "neighbouring objects were not checked for overlap: simplify the outlines"
            )
        _floating(sub, i, j, found, reach >= -CONTACT_TOLERANCE_M, wet[: len(sub)], level_m)
        _overlapping(sub, i, j, reach, shared, found)
        if camera is not None:
            if terrain is not None:
                items = seated(items, seats)
            _camera_checks(items, camera, found)
            corners = items.corners()
            view = _view_of(corners, camera)
            whole, code, _ = _by_thing(items)
            within = _all_parts(code, len(whole), view.inside)
            without = _all_parts(code, len(whole), view.outside)
            inside, outside = int(within.sum()), int(without.sum())
            partly = [whole[k] for k in np.flatnonzero(~within & ~without).tolist()]
            counts = ObjectCounts(
                total=things,
                in_view=inside,
                partly_in_view=len(partly),
                out_of_view=outside,
                partly_in_view_names=tuple(partly[:_NAMED]),
            )
            entries = set(scatter_ids)
            entry_of = (
                [head if (head := n.rpartition("-")[0]) in entries else None for n in items.names]
                if scatter_ids
                else [None] * total
            )
            mapped = scene.provenance is not None
            _visibility(items, camera, view, entry_of, found, mapped)
            if not view.outside.all():
                _scale(items, camera, found)
            if sun is not None and terrain is None:
                _shadows(items, corners, camera, sun, found)
    return GeometryReport(
        counts=counts,
        extent=extent,
        problems=tuple(found.problems),
        notes=tuple(notes),
        flagged=tuple(found.flagged),
        flagged_codes={name: tuple(codes) for name, codes in found.flagged.items()},
    )


def past_terrain_message(beyond_m: float, side: str) -> str:
    """What to say of a frame that sees ``beyond_m`` metres past the ``side`` of the ground, in
    the terms of the documents."""
    return (
        f"the frame reaches up to {beyond_m:.0f} m past the {side} side of the ground the "
        "elevation file holds"
    )


PAST_TERRAIN_REMEDY = (
    "Use a smaller view_zenith_deg or a narrower field of view, lower altitude_m, move "
    "acquisition.scene_centre_offset_m inwards, or use an elevation file that reaches farther"
)


def _traced(camera: Camera, sensor: SensorSpec) -> Camera:
    """``camera`` with the margin of pixels a run of ``sensor`` renders around the frame."""
    try:
        blur = blur_from_sensor(
            sensor,
            image_gsd_m=camera.nadir_gsd_m,
            full_gsd_m=camera.nadir_gsd_m,
            altitude_m=camera.altitude_m,
        )
    except InvalidInstrumentParameterError:
        return camera  # planning the run refuses it, with the field
    margin = blur.margin(camera.rows, camera.columns)
    return replace(camera, rows=camera.rows + 2 * margin, columns=camera.columns + 2 * margin)


def _past_terrain(camera: Camera, terrain: TerrainSurface) -> tuple[float, str] | None:
    """How far the frame sees past the terrain and on which side; ``None`` if it does not, or
    looks at the horizon."""
    # imported here: most checks need no tracer
    from orss.render.camera import Camera as RenderCamera
    from orss.render.renderer import frame_overhang
    from orss.render.terrain import TerrainMesh

    x, y = camera.target_m
    render = RenderCamera(
        camera.rows,
        camera.columns,
        camera.nadir_gsd_m,
        camera.altitude_m,
        camera.view_zenith_deg,
        camera.view_azimuth_deg,
        heading_deg=camera.image_top_azimuth_deg,
        target_m=(x, y, float(terrain.height(x, y))),
        projection="perspective",
        level=camera.level,
    )
    try:
        return frame_overhang(render, TerrainMesh(terrain, np.asarray(render.target_m)))
    except RenderError:  # the horizon
        return None


def _uneven(
    scene: Expansion,
    seats: Mapping[str, Placement],
    meshes: Mapping[str, Bounds],
    buried: frozenset[str],
    found: _Found,
) -> None:
    """Objects that keep their shape on ground too uneven for them: one side hangs above it or
    cuts into it by more than :data:`UNEVEN_M`. A thing already said to be ``buried`` is not
    also said to sink."""
    reach: dict[str, tuple[float, float]] = {}  # thing -> (gap below it, depth into it)
    for name, seat in seats.items():
        if seat.seat not in ("lowest", "centre"):
            continue  # tilted, draped and plinthed objects follow the ground by design
        obj = scene.objects[name]
        base = footprint(name, obj, meshes).base_m
        if base > GROUND_CONTACT_M:
            continue  # raised on purpose; `floating` judges it
        bottom = float(seat.pivot[2]) + base
        thing = obj.group or name
        gap, depth = reach.get(thing, (0.0, 0.0))
        reach[thing] = (
            max(gap, bottom - seat.ground_low_m),
            max(depth, seat.ground_high_m - bottom),
        )
    for code, side, one, many, which in (
        (
            "floats_over_terrain",
            0,
            "hangs above the ground on one side",
            "hang above the ground on one side",
            "floats {0} m above the ground on its low side",
        ),
        (
            "sinks_into_terrain",
            1,
            "cuts into the ground on one side",
            "cut into the ground on one side",
            "sinks {0} m into the ground on its high side",
        ),
    ):
        names = [
            t
            for t, far in reach.items()
            if far[side] > UNEVEN_M and not (code == "sinks_into_terrain" and t in buried)
        ]
        if not names:
            continue
        names.sort(key=lambda t: -reach[t][side])
        lines = [f"{t} {which.format(_n(reach[t][side]))}" for t in names]
        found.add(
            code,
            f"{_plural(len(names))} {one if len(names) == 1 else many} by more than {UNEVEN_M:g} m",
            names,
            lines[:_EXAMPLES],
            "Move it to gentler ground, give it seat: plinth, drape or tilt, or level the "
            "ground under it with ground.graded",
            lines=[(line, (t,)) for t, line in zip(names, lines, strict=True)][:_NAMED],
        )


def _terrain_checks(
    scene: Expansion,
    items: Instances,
    terrain: TerrainSurface,
    seats: Mapping[str, Placement],
    meshes: Mapping[str, Bounds],
    found: _Found,
) -> None:
    """Objects that the slope buries, and ground too steep for what is painted on it."""
    deepest: dict[str, tuple[float, str]] = {}  # thing -> (ground above its top, in words)
    for name, seat in seats.items():
        if seat.seat in ("lowest", "plinth") and seat.ground_high_m > seat.pivot[2] + seat.top_m:
            thing = scene.objects[name].group or name
            rise = seat.ground_high_m - float(seat.pivot[2])
            over = rise - seat.top_m
            if thing not in deepest or over > deepest[thing][0]:
                words = f"{name} (top at {_n(seat.top_m)} m, ground rises {_n(rise)} m)"
                deepest[thing] = (over, words)
    buried = sorted(deepest, key=lambda thing: -deepest[thing][0])
    if buried:
        found.add(
            "buried_by_slope",
            "the ground under an object rises above its top",
            buried,
            [deepest[thing][1] for thing in buried[:_EXAMPLES]],
            "Make it taller, move it to gentler ground or split it into shorter parts",
        )
    _uneven(scene, seats, meshes, frozenset(buried), found)
    if not len(items):
        return
    low, high = items.low.min(axis=0), items.high.max(axis=0)
    x, y = np.meshgrid(*(np.linspace(low[i], high[i], 100) for i in (0, 1)))
    covered = np.isfinite(terrain.height(x, y, outside_nan=True))
    share = float(np.mean(terrain.slope_aspect(x[covered], y[covered])[0] > STEEP_DEG))
    if share > 0:
        found.add(
            "steep_terrain",
            f"{_n(100 * share)}% of the ground around the objects is steeper than "
            f"{STEEP_DEG:g} degrees, where what is painted on it stretches by more than 15%",
            [],
            [],
            "Surfaces and markings are given in plan and look stretched there",
            count=0,
        )


def _camera_over(
    camera: Camera, terrain: TerrainSurface, elevation: str, found: _Found, notes: list[str]
) -> Camera | None:
    """The camera, or ``None`` with the problem that keeps it from seeing the terrain."""
    if np.isnan(terrain.height(*camera.target_m, outside_nan=True)):
        found.add(
            "camera_target_off_terrain",
            f"the camera looks at {_at(camera.target_m)}, which the elevation file does not cover",
            [],
            [],
            "Move the scene centre or use an elevation file that covers it",
            count=0,
        )
        return None
    position = camera.position_m
    height = float(position[2])
    beneath = float(terrain.height(position[0], position[1], outside_nan=True))
    if height <= beneath:
        found.add(
            "camera_below_terrain",
            f"the camera, at z {_n(height)} m, is not above the ground beneath it, {_n(beneath)} m",
            [],
            [],
            "Raise the sensor's altitude, which is above the ground at the point looked at",
            count=0,
        )
        return None
    if (shoulder := coarse_shoulder(terrain)) is not None:
        notes.append(shoulder)
    notes.append(resolution_statement(terrain, elevation, camera.nadir_gsd_m))
    return camera


def _head(items: Instances, count: int) -> Instances:
    return Instances(
        items.names[:count],
        items.classes[:count],
        items.kind[:count],
        items.center[:count],
        items.rotation[:count],
        items.half[:count],
        items.extent[:count],
        items.round_radius[:count],
        items.things[:count],
        items.translation[:count],
        {k: v for k, v in items.outlines.items() if k < count},
    )
