"""Layout mistakes that validation cannot see: warnings about where things are.

All heights are above the ground plane (z = 0). Every threshold is a module constant.
Occlusion is not considered, and a mesh is judged by its oriented bounding box.
"""

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from orss.instrument.spec.models import SensorSpec
from orss.scene.scatter import Bounds, expand_scatter
from orss.scene.spec.models import SceneSpec
from orss.services.geometry.camera import Camera, azimuth_deg
from orss.services.geometry.instances import CYLINDER, MESH, SPHERE, Instances, instances_of
from orss.services.geometry.models import (
    GeometryProblem,
    GeometryReport,
    ObjectCounts,
    SceneExtent,
)
from orss.services.geometry.pairs import depths, flat, near_pairs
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
SEATED_FRACTION = 0.2
"""Not overlapping: the upper object sits into the lower by at most 20% of its height."""
COPLANAR_M = 5e-4
"""A flat object closer to the ground than this z-fights with it."""
MIN_PIXELS = 1.0
SCENE_MUCH_LARGER = 5.0
"""Objects span more than this many times the footprint's longer side."""
SCENE_MUCH_SMALLER = 50.0
"""Objects span less than one part in this of the footprint's shorter side."""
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
    flagged: dict[str, None]

    def add(
        self,
        code: str,
        headline: str,
        names: Sequence[str],
        examples: Sequence[str],
        fix: str,
        count: int | None = None,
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
            )
        )
        for name in names:
            if len(self.flagged) >= _FLAGGED:
                break
            self.flagged[name] = None


def _kinds(classes: Sequence[str], words: frozenset[str]) -> BoolArray:
    return np.array([bool(words & set(re.split(r"[_.\-]", c))) for c in classes], dtype=bool)


def _below_ground(items: Instances, z_of: Mapping[str, float], found: _Found) -> None:
    low, high = items.low[:, 2], items.high[:, 2]
    height = high - low
    patch = flat(items)
    coplanar = np.flatnonzero(patch & (np.abs(low) < COPLANAR_M) & (np.abs(high) < COPLANAR_M))
    if len(coplanar):
        found.add(
            "coplanar_with_ground",
            f"{_plural(len(coplanar))} flat on the ground at exactly the same height, which "
            "renders as speckle",
            [items.names[k] for k in coplanar],
            [items.names[k] for k in coplanar[:_EXAMPLES]],
            "Lift painted patches to translation_m z = 0.01",
        )
    tolerance = np.maximum(BURIED_M, BURIED_FRACTION * height)
    wholly = (high <= BURIED_M) & (low < -BURIED_M)
    partly = (low < -tolerance) & ~wholly
    for code, chosen, words in (
        ("below_ground", wholly, "entirely below the ground (z = 0), so not visible"),
        ("partly_below_ground", partly, "partly below the ground (z = 0)"),
    ):
        indices = np.flatnonzero(chosen)
        if not len(indices):
            continue
        indices = indices[np.argsort(low[indices], kind="stable")]
        examples = []
        for k in indices[:_EXAMPLES]:
            name = items.names[k]
            z = z_of[name]
            examples.append(
                f"{name} at {_at(items.center[k])} reaches {_n(-low[k])} m below; for it to "
                f"stand on the ground use translation_m z = {_n(z - low[k])} (now {_n(z)}), "
                f"half its height of {_n(height[k])} m for a centred shape"
            )
        found.add(
            code,
            f"{_plural(len(indices))} {words}",
            [items.names[k] for k in indices],
            examples,
            "Primitives are centred on their origin: a box stands on the ground at z = height / 2",
        )


def _floating(
    items: Instances, i: NDArray[np.intp], j: NDArray[np.intp], found: _Found, touching: BoolArray
) -> None:
    count = len(items)
    low, high = items.low[:, 2], items.high[:, 2]
    height = high - low
    grounded = low <= np.maximum(FLOATING_M, FLOATING_FRACTION * height)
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
    for a, b in ((i, j), (j, i)):
        below = high[b] <= low[a] + CONTACT_TOLERANCE_M
        np.maximum.at(under, a[below], high[b[below]])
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
        over = "the ground" if under[k] <= 0 else "what is under it"
        others = sizes[group[k]] - 1
        carried = f" (with {_plural(int(others), 'other object')} on it)" if others else ""
        examples.append(
            f"{items.names[k]} at {_at(items.center[k])} hangs {_n(gap[k])} m above {over}"
            f"{carried}; lower its translation_m z by {_n(gap[k])}"
        )
    names = [items.names[k] for k in firsts]
    names += [items.names[k] for k in members if k not in set(firsts.tolist())]
    found.add(
        "floating",
        f"{_plural(len(members))} not touching the ground or anything that reaches it",
        names,
        examples,
        "A centred shape stands on the ground at z = height / 2; ignore this for something "
        "meant to be in the air",
        count=len(members),
    )


def _overlapping(
    items: Instances, i: NDArray[np.intp], j: NDArray[np.intp], reach: FloatArray, found: _Found
) -> None:
    patch = flat(items)
    size = 2 * items.half
    volume = np.prod(size, axis=1)
    smaller = np.where(volume[i] <= volume[j], i, j)
    meshes = (items.kind[i] == MESH) | (items.kind[j] == MESH)
    share = np.where(meshes, MESH_OVERLAP_FRACTION, OVERLAP_FRACTION)
    limit = np.maximum(OVERLAP_M, share * size[smaller].min(axis=1))
    bad = (reach > limit) & ~patch[i] & ~patch[j]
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
    examples = []
    for k in chosen[:_EXAMPLES]:
        a, b = int(i[k]), int(j[k])
        approx = " (approximate: mesh bounding box)" if meshes[k] else ""
        examples.append(
            f"{items.names[a]} and {items.names[b]} at {_at(items.center[a])} reach "
            f"{_n(reach[k])} m into each other{approx}; move one {_n(reach[k])} m away or on top"
        )
    names = list(dict.fromkeys(items.names[x] for k in chosen for x in (i[k], j[k])))
    found.add(
        "objects_overlap",
        f"{_plural(len(chosen), 'pair')} of objects overlap",
        names,
        examples,
        "Touching and stacking are fine; ignore this if they are parts of one thing",
        count=len(chosen),
    )


def _camera_checks(items: Instances, camera: Camera, found: _Found) -> None:
    position = camera.position_m
    local = np.einsum("nji,nj->ni", items.rotation, position[None, :] - items.center)
    inside = np.all(np.abs(local) < items.half, axis=1)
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
            f"the camera at {_at(position)}, height {height} m, is inside {_plural(len(chosen))}",
            [items.names[k] for k in chosen],
            [f"{items.names[k]} (top {_n(items.high[k, 2])} m)" for k in chosen[:_EXAMPLES]],
            "Raise the sensor's altitude_m above it or move the object",
        )
    above = np.flatnonzero((items.high[:, 2] >= position[2]) & ~inside)
    if len(above):
        above = above[np.argsort(-items.high[above, 2], kind="stable")]
        top = float(items.high[above[0], 2])
        found.add(
            "object_above_camera",
            f"the camera is {height} m above the ground, below the top of {_plural(len(above))}",
            [items.names[k] for k in above],
            [
                f"{items.names[k]} at {_at(items.center[k])} reaches {_n(items.high[k, 2])} m"
                for k in above[:_EXAMPLES]
            ],
            f"Set sensor_altitude_m (or platform.altitude_m) well above {_n(top)}",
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
    items: Instances, camera: Camera, view: _View, entry_of: Sequence[str | None], found: _Found
) -> None:
    footprint = camera.footprint()
    where = ""
    if footprint is not None:
        east = [p[0] for p in footprint]
        north = [p[1] for p in footprint]
        where = (
            f"the image covers east {_n(min(east))} to {_n(max(east))} m, north "
            f"{_n(min(north))} to {_n(max(north))} m"
        )
    if view.outside.all():
        middle = (items.low.min(axis=0) + items.high.max(axis=0)) / 2
        found.add(
            "nothing_in_view",
            f"none of the {_plural(len(items))} is in the image; "
            f"{where or 'the camera sees past them'}, and the objects are centred at {_at(middle)}",
            list(items.names),
            [],
            f"Set acquisition.scene_centre_offset_m to [{_n(middle[0])}, {_n(middle[1])}] or "
            "move the objects",
        )
        return
    lost = view.outside.copy()
    # Scattered context may spill past the image; it is a mistake when most of it does.
    entries = np.array([e or "" for e in entry_of])
    for entry in set(entries[lost].tolist()) - {""}:
        of_entry = entries == entry
        if view.outside[of_entry].mean() <= 0.5:
            lost &= ~of_entry
    chosen = np.flatnonzero(lost)
    if len(chosen):
        found.add(
            "out_of_view",
            f"{_plural(len(chosen))} entirely outside the image ({where})",
            [items.names[k] for k in chosen],
            [f"{items.names[k]} at {_at(items.center[k])}" for k in chosen[:_EXAMPLES]],
            "Move them inside, raise the altitude or widen the view, or move the image with "
            "acquisition.scene_centre_offset_m",
        )
    small = np.flatnonzero(~view.outside & (view.pixels < MIN_PIXELS))
    if len(small):
        small = small[np.argsort(view.pixels[small], kind="stable")]
        sizes = 2 * items.extent
        found.add(
            "smaller_than_a_pixel",
            f"{_plural(len(small))} smaller than one pixel (nadir GSD {_n(camera.nadir_gsd_m)} m)",
            [items.names[k] for k in small],
            [
                f"{items.names[k]} ({_n(sizes[k, 0])} x {_n(sizes[k, 1])} x {_n(sizes[k, 2])} m, "
                f"{_n(view.pixels[k])} pixel across)"
                for k in small[:_EXAMPLES]
            ],
            "Use a finer GSD (lower altitude, longer focal length) or larger objects, or expect "
            "them only as part of mixed pixels",
        )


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
            count=len(items),
        )
    elif span * SCENE_MUCH_SMALLER < image.min():
        found.add(
            "scene_much_smaller_than_image",
            f"the objects span only {text} of an image covering {frame}",
            [],
            [],
            "Fly lower or use a finer GSD, or check the object sizes and positions are in metres",
            count=len(items),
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
        f"with the sun {_n(90 - zenith)} degrees above the horizon, {_plural(len(chosen))} "
        f"cast a shadow right across the image ({_n(far - near)} m that way)",
        [items.names[k] for k in chosen],
        [
            f"{items.names[k]} (top {_n(items.high[k, 2])} m) casts {_n(length[k])} m towards "
            f"azimuth {_n(azimuth_deg(fall[0], fall[1]))}"
            for k in chosen[:_EXAMPLES]
        ],
        "Raise the sun (smaller solar_zenith_deg or another time_utc) or lower the object",
    )


def check_geometry(
    scene: SceneSpec,
    *,
    sensor: SensorSpec | None = None,
    acquisition: EffectiveAcquisition | None = None,
    mesh_bounds: Mapping[str, Bounds] | None = None,
    scatter_ids: Collection[str] = (),
) -> GeometryReport:
    """Layout warnings for a scene, and with a ``sensor`` for what its camera sees.

    Args:
        scene: a valid scene. Scatter entries are expanded here; to check an already expanded
            scene, name its entries in ``scatter_ids``.
        sensor: the camera. Without it only the scene is checked.
        acquisition: the run's effective sun, view and altitude; default: the documents'.
        mesh_bounds: extent of each mesh path (see
            :func:`orss.services.specs.crosscheck.read_mesh_extents`). Objects with a mesh
            that is missing from it are left out, and the report says so.
        scatter_ids: scatter entries already expanded into ``scene``.

    Returns:
        Counts, the extent of the objects and the problems (:data:`CONTACT_TOLERANCE_M` and the
        other constants of this module are the thresholds). Band coverage of materials is not
        repeated here: ``validate_run_documents`` already checks it.

    Raises:
        SpecValidationError: a scatter entry cannot be placed.
    """
    meshes = mesh_bounds or {}
    if scene.scatter:
        scatter_ids = tuple(scene.scatter)
        scene = expand_scatter(scene, meshes)
    items = instances_of(scene, meshes)
    found = _Found([], {})
    notes: list[str] = []
    missing = len(scene.objects) - len(items)
    if missing:
        notes.append(f"{_plural(missing)} with a mesh of unknown size not checked")
    if np.any(items.kind == MESH):
        notes.append("meshes are judged by their oriented bounding box, so approximately")

    camera = None
    if sensor is not None:
        acquisition = acquisition or effective_acquisition(None, scene, sensor)
        camera = Camera.of(sensor, acquisition)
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
        )
    if camera is not None and camera.footprint() is None:
        found.add(
            "horizon_in_view",
            f"part of the image looks above the horizon (view zenith "
            f"{_n(camera.view_zenith_deg)} degrees), so the footprint is unbounded",
            [],
            [],
            "Reduce view_zenith_deg or narrow the field of view",
            count=0,
        )

    total = len(items)
    counts = ObjectCounts(total=total)
    extent = None
    if camera is not None:
        counts = ObjectCounts(total=total, in_view=0, partly_in_view=0, out_of_view=0)
    if total:
        low, high = items.low.min(axis=0), items.high.max(axis=0)
        extent = SceneExtent(min_m=tuple(low.tolist()), max_m=tuple(high.tolist()))
        z_of = {n: scene.objects[n].transform.translation_m[2] for n in items.names}
        _below_ground(items, z_of, found)
        i, j, looked = near_pairs(items, CONTACT_TOLERANCE_M)
        if looked < total:
            notes.append(
                f"objects are piled so thickly that overlaps and floating were checked only for "
                f"the first {looked} of {total}"
            )
        reach = depths(items, i, j, CONTACT_TOLERANCE_M)
        sub = items if looked == total else _head(items, looked)
        _floating(sub, i, j, found, reach >= -CONTACT_TOLERANCE_M)
        _overlapping(sub, i, j, reach, found)
        if camera is not None:
            _camera_checks(items, camera, found)
            corners = items.corners()
            view = _view_of(corners, camera)
            inside, outside = int(view.inside.sum()), int(view.outside.sum())
            counts = ObjectCounts(
                total=total,
                in_view=inside,
                partly_in_view=total - inside - outside,
                out_of_view=outside,
            )
            entry_of = (
                [
                    head if (head := n.rpartition("-")[0]) in set(scatter_ids) else None
                    for n in items.names
                ]
                if scatter_ids
                else [None] * total
            )
            _visibility(items, camera, view, entry_of, found)
            if not view.outside.all():
                _scale(items, camera, found)
            if sun is not None:
                _shadows(items, corners, camera, sun, found)
    return GeometryReport(
        counts=counts,
        extent=extent,
        problems=tuple(found.problems),
        notes=tuple(notes),
        flagged=tuple(found.flagged),
    )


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
    )
