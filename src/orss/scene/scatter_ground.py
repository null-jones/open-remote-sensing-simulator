"""Where the ground's layers let scattered copies stand (``on`` and ``not_on``).

``on`` and ``not_on`` name layers of the ground's material. A layer *shows* at a point where
its coverage (strength, softness and fades included) is at least :data:`SHOWS_AT` and no higher
area layer (``blend``, ``noise``, ``ramp``, ``patches``, ``paths``) covers as much. Cracks,
markings and spots are drawn on the ground and hide nothing: they do not change what ground it
is, so a point on one is judged by the area layer under it too. ``on`` is met by a point on any
of its layers, drawn or area; ``not_on`` refuses a point on any of its layers. Where no layer
shows, the base does; it has no name, so it is allowed unless ``on`` is given.

A higher area layer masked by the classes of objects (``near_objects``) hides what is under it
around the listed objects. Scattered copies are not counted: they are placed after the ground is
judged. The entry gets a warning that says so.

A copy is allowed only if **what of it stands on the ground** (:mod:`orss.scene.contact`) is
all allowed. That outline is looked at in
points at most :data:`SAMPLE_M` apart (farther only for footprints above
``MAX_SAMPLES * SAMPLE_M**2``), its edge included; a strip of other ground narrower than that
can pass between them.

Looking is charged in estimated time: the points looked at, times what
:mod:`orss.scene.spec.surface_cost` estimates for each layer evaluated there, speculative looks
included, against the :class:`Meter` of the caller.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np
import numpy.typing as npt
from numpy.typing import NDArray

from orss.errors import InvalidSurfaceParameterError
from orss.geo import HeightGrid
from orss.scene.layered import layer_field
from orss.scene.spec.models import (
    Box,
    Cylinder,
    Plane,
    SceneObject,
    SceneSpec,
    Sphere,
)
from orss.scene.spec.surface_cost import PER_ITEM, PER_LAYER, crowding, work
from orss.scene.spec.surfaces import (
    BlendLayer,
    CracksLayer,
    Layer,
    LayeredMaterial,
    MarkingsLayer,
    Mask,
    NearFootprintsMask,
    NearObjectsMask,
    NoiseLayer,
    OfLayerMask,
    PatchesLayer,
    PathsLayer,
    RampLayer,
    SpotsLayer,
)
from orss.scene.surface import CoverageField
from orss.scene.surface.fields import spread_peak
from orss.specs.base import Problem
from orss.specs.codes import IssueCode, Severity

__all__ = [
    "MAX_SAMPLES",
    "SAMPLE_M",
    "SHOWS_AT",
    "BudgetSpentError",
    "GroundRule",
    "Meter",
    "footprint_points",
    "ground_rules",
]

SHOWS_AT = 0.5
"""A layer is at a point where its coverage is at least this."""

SAMPLE_M = 0.25
"""The footprint of a copy is looked at in points no farther apart than this, metres."""
MAX_SAMPLES = 4000
"""About the most points of one footprint; larger ones are looked at more coarsely."""
_CHUNK = 200_000
"""About the most points looked at in one go."""
_POINT_NS = 50
"""What laying out a point costs beside the layers, ns."""
_CALL_POINTS = 1000
"""Each evaluation of a layer is charged as this many points beside its own: what a call costs
whatever it looks at."""


class BudgetSpentError(Exception):
    """The :class:`Meter` ran out."""


class Meter(Protocol):
    ground_ns: int
    """Estimated time left for looking at the ground, nanoseconds."""


def _never(layer: Layer) -> list[tuple[str, str]]:
    """Why a layer's coverage can never reach :data:`SHOWS_AT`: ``(field, reason)``; empty if
    it can, or if only its pattern could tell."""
    half = SHOWS_AT

    def below(field: str, value: object, most: float) -> list[tuple[str, str]]:
        return [
            (
                field,
                f"is {value}, so it covers at most {most:.2g}, never {half}; give at least {half}",
            )
        ]

    def none(field: str) -> list[tuple[str, str]]:
        return [(field, "is 0, so the layer covers 0 everywhere")]

    if isinstance(layer, BlendLayer | RampLayer):
        if layer.coverage == 0.0:
            return none("coverage")
        return below("coverage", layer.coverage, layer.coverage) if layer.coverage < half else []
    if isinstance(layer, NoiseLayer):
        if layer.coverage == 0.0:
            return none("coverage")
        if layer.strength < half:
            return below("strength", layer.strength, layer.strength)
        if layer.spread > 0.0 and layer.cluster is None and layer.modulation is None:
            most = layer.strength * spread_peak(layer.coverage, layer.spread)
            if most < half:
                return [
                    (
                        "spread",
                        f"is {layer.spread} at coverage {layer.coverage} and strength "
                        f"{layer.strength}, so it never covers more than {most:.2g}; lower spread "
                        "or raise coverage",
                    )
                ]
        return []
    if isinstance(layer, PathsLayer):
        return below("strength", layer.strength, layer.strength) if layer.strength < half else []
    if isinstance(layer, PatchesLayer | SpotsLayer):
        if layer.strength[1] < half:
            return below("strength", list(layer.strength), layer.strength[1])
        if layer.density_per_m2 == 0.0:
            return none("density_per_m2")
        if isinstance(layer, PatchesLayer):
            return none("coverage") if layer.coverage == 0.0 else []
        return none("share") if layer.share == 0.0 else []
    if isinstance(layer, CracksLayer):
        return none("area_fraction") if layer.area_fraction == 0.0 else []
    return []  # markings keep some paint however worn


def _circular(mask: Mask, surface: LayeredMaterial, scattered: frozenset[str]) -> list[str]:
    """The classes of scatter entries that a mask selects: the layer would depend on the
    copies it is to bound."""
    if isinstance(mask, OfLayerMask):
        return [
            name
            for inner in surface.layer_masks(mask.layer)
            for name in _circular(inner, surface, scattered)
        ]
    if isinstance(mask, NearObjectsMask):
        return sorted(scattered & set(mask.semantic_classes))
    return []


@lru_cache(maxsize=1024)
def _disc(across: int, around: int) -> NDArray[np.float64]:
    """Points over the unit disc, its centre first: a grid of ``across`` by ``across`` and
    ``around`` on the rim."""
    line = np.linspace(-1.0, 1.0, across)
    u, v = (a.ravel() for a in np.meshgrid(line, line))
    inside = u * u + v * v <= 1.0
    turn = np.linspace(0.0, 2.0 * math.pi, around, endpoint=False)
    rim = np.column_stack([np.cos(turn), np.sin(turn)])
    return np.concatenate([[[0.0, 0.0]], np.column_stack([u[inside], v[inside]]), rim])


@lru_cache(maxsize=1024)
def _square(columns: int, rows: int) -> NDArray[np.float64]:
    """Points over the square from -1 to 1, its centre first; one along a side of 1."""
    lines = [np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1) for n in (columns, rows)]
    u, v = (a.ravel() for a in np.meshgrid(*lines))
    return np.concatenate([[[0.0, 0.0]], np.column_stack([u, v])])


def _template(
    half_x: float, half_y: float, radius: float
) -> tuple[NDArray[np.float64], float, float]:
    """Sample points of a footprint as ``(unit, wide, deep)``: the points are
    ``unit * (wide, deep)`` in the footprint's own frame. The footprint is a disc (``radius``,
    half sides 0) or a rectangle (``radius`` 0)."""
    wide, deep = half_x + radius, half_y + radius
    if wide == 0.0 and deep == 0.0:
        return _square(1, 1)[:1], 0.0, 0.0
    step = max(
        SAMPLE_M,
        math.sqrt(4.0 * wide * deep / MAX_SAMPLES),
        2.0 * max(wide, deep) / MAX_SAMPLES,
    )
    columns, rows = (math.ceil(2.0 * half / step) + 1 if half else 1 for half in (wide, deep))
    if radius > 0.0:
        return _disc(columns, math.ceil(2.0 * math.pi * radius / step) + 8), wide, deep
    return _square(columns, rows), wide, deep


def footprint_points(
    x: float,
    y: float,
    half_x: float,
    half_y: float,
    radius: float,
    cos: float,
    sin: float,
) -> NDArray[np.float64]:
    """Points ``(n, 2)`` over a disc or a turned rectangle (half sides), its edge included,
    metres."""
    unit, wide, deep = _template(half_x, half_y, radius)
    return _turned(unit[:, 0] * wide, unit[:, 1] * deep, x, y, cos, sin)


def _turned(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    x: "float | NDArray[np.float64]",
    y: "float | NDArray[np.float64]",
    cos: "float | NDArray[np.float64]",
    sin: "float | NDArray[np.float64]",
) -> NDArray[np.float64]:
    """Points ``(n, 2)`` given in a footprint's frame, on the ground."""
    return np.column_stack([x + u * cos - v * sin, y + u * sin + v * cos])


@dataclass(frozen=True)
class _Seen:
    """A layer as a rule looks at it."""

    field: CoverageField
    allowed: bool | None
    """Named in ``on`` (true) or ``not_on`` (false); ``None``: it only hides those under it."""
    drawn: bool
    """Drawn on the ground (cracks, markings, spots): it hides nothing."""
    point_ns: int
    """Estimated time of one point, nanoseconds."""


@dataclass(frozen=True)
class GroundRule:
    """Where one entry's copies may stand."""

    layers: tuple[_Seen, ...]
    """The layers that matter, top first."""
    elsewhere: bool
    """Whether a copy may stand where none of :attr:`layers` of ``on`` shows."""

    def allows(self, feet: NDArray[np.float64], meter: Meter) -> NDArray[np.bool_]:
        """Whether each footprint is all allowed.

        ``feet`` is ``(n, 7)``: centre ``x``, ``y``, half sides, radius (metres), and the cosine
        and sine of the heading. The centre is looked at first, and the whole footprint only
        where it is allowed. The answer for one footprint does not depend on the others.

        Raises:
            BudgetSpentError: the meter ran out; it is charged before anything is evaluated.
        """
        ok = self._judge(feet[:, :2], np.arange(len(feet)), len(feet), meter)
        templates = {int(i): _template(*feet[i, 2:5].tolist()) for i in np.flatnonzero(ok)}
        chunk: list[int] = []
        size = 0
        for i, (unit, _, _) in templates.items():
            chunk.append(i)
            size += len(unit)
            if size >= _CHUNK:
                self._whole(feet, chunk, templates, ok, meter)
                chunk, size = [], 0
        if chunk:
            self._whole(feet, chunk, templates, ok, meter)
        return ok

    def _whole(
        self,
        feet: NDArray[np.float64],
        chunk: list[int],
        templates: dict[int, tuple[NDArray[np.float64], float, float]],
        ok: NDArray[np.bool_],
        meter: Meter,
    ) -> None:
        units = [templates[i][0] for i in chunk]
        lengths = [len(u) for u in units]
        unit = np.concatenate(units)
        u = unit[:, 0] * np.repeat([templates[i][1] for i in chunk], lengths)
        v = unit[:, 1] * np.repeat([templates[i][2] for i in chunk], lengths)
        x, y, cos, sin = (np.repeat(feet[chunk, k], lengths) for k in (0, 1, 5, 6))
        owners = np.repeat(np.arange(len(chunk)), lengths)
        ok[chunk] = self._judge(_turned(u, v, x, y, cos, sin), owners, len(chunk), meter)

    def _judge(
        self,
        points: NDArray[np.float64],
        owners: NDArray[np.int64],
        count: int,
        meter: Meter,
    ) -> NDArray[np.bool_]:
        """Which of ``count`` footprints have every one of their points allowed."""

        def charge(ns: int) -> None:
            meter.ground_ns -= ns
            if meter.ground_ns < 0:
                raise BudgetSpentError

        charge(_POINT_NS * len(points))
        ok = np.ones(count, dtype=np.bool_)
        met = np.full(len(points), self.elsewhere)  # by 'on', or there is no 'on'
        for layer in self.layers:
            if not len(points):
                break
            charge(layer.point_ns * (len(points) + _CALL_POINTS))
            covered = layer.field.evaluate(points) >= SHOWS_AT
            if layer.allowed is False:
                ok[owners[covered]] = False
            elif layer.allowed:
                met |= covered
            # the first area layer that shows ends the search; a drawn one does not
            shown = covered & (not layer.drawn)
            ok[owners[shown & ~met]] = False
            left = ~shown & ok[owners]
            points, owners, met = points[left], owners[left], met[left]
        ok[owners[~met]] = False
        return ok


class _Unread:
    """Stands for a layer whose terrain mask cannot be built where no file is opened."""

    def evaluate(self, points_m: npt.ArrayLike) -> NDArray[np.float64]:
        raise AssertionError("an unread layer is never evaluated")


def ground_rules(
    scene: SceneSpec, heights: HeightGrid | None = None, *, document_only: bool = False
) -> tuple[dict[str, GroundRule], list[Problem]]:
    """The rule of every scatter entry with ``on`` or ``not_on``, and what is wrong with them
    (errors, without rules then, and warnings).

    ``heights`` is the elevation grid, for layers with ``terrain`` masks or ``follow``. With
    ``document_only`` (a check of the document alone, which opens no file) such layers are not
    built, and then no rules are returned: the problems that need no file still are."""
    unread: list[int] = []
    material = scene.ground.material
    surface = scene.materials[material]
    named: dict[str, int] = {}
    if isinstance(surface, LayeredMaterial):
        named = {layer.name: i for i, layer in enumerate(surface.layers) if layer.name}
    scattered = frozenset(c.semantic_class for e in scene.scatter.values() for c in e.choices)
    fields: dict[int, CoverageField | list[str]] = {}

    def build(index: int) -> CoverageField | list[str]:
        """The field of a layer, its masks built from the listed objects, or why it cannot be."""
        if index not in fields:
            assert isinstance(surface, LayeredMaterial)  # noqa: S101 - it has named layers
            try:
                fields[index] = layer_field(scene, material, surface, index, heights)
            except InvalidSurfaceParameterError as exc:
                if exc.parameter == "terrain" and heights is None and document_only:
                    unread.append(index)
                    fields[index] = _Unread()
                    return fields[index]
                fields[index] = [f"materials.{material}.layers.{index}.masks cannot be used: {exc}"]
        return fields[index]

    def circular(index: int) -> list[tuple[int, list[str]]]:
        """The masks of a layer that select classes of scatter entries."""
        assert isinstance(surface, LayeredMaterial)  # noqa: S101 - it has named layers
        return [
            (k, names)
            for k, mask in enumerate(surface.layers[index].masks)
            if (names := _circular(mask, surface, scattered))
        ]

    def named_field(index: int) -> CoverageField | list[str]:
        """The field of a layer named in ``on`` or ``not_on``, or why it cannot bound copies."""
        assert isinstance(surface, LayeredMaterial)  # noqa: S101 - it has named layers
        where = f"materials.{material}.layers.{index}"
        faults = [f"{where}.{field} {why}" for field, why in _never(surface.layers[index])]
        faults += [
            f"{where}.masks.{k} selects {names}, which scatter entries place: the layer "
            "would depend on its own copies; use classes of listed objects only"
            for k, names in circular(index)
        ]
        return faults or build(index)

    rules: dict[str, GroundRule] = {}
    problems: list[Problem] = []
    for name, entry in scene.scatter.items():
        if entry.on is None and entry.not_on is None:
            continue
        wanted: dict[int, bool] = {}
        for key, layers in (("on", entry.on), ("not_on", entry.not_on)):
            for k, layer in enumerate(layers or ()):
                path = ("scatter", name, key, k)
                if layer not in named:
                    valid = (
                        f"name one of {sorted(named)}"
                        if named
                        else f"the ground's material {material!r} has no named layers: make it "
                        "layered and give the layers a 'name'"
                    )
                    problems.append(
                        Problem(
                            path,
                            IssueCode.UNKNOWN_REFERENCE,
                            f"{layer!r} is not a layer of the ground; {valid}",
                            layer,
                        )
                    )
                    continue
                found = named_field(named[layer])
                if isinstance(found, list):
                    problems.append(
                        Problem(
                            path,
                            IssueCode.INVALID_VALUE,
                            f"the layer {layer!r} cannot say where copies stand: "
                            f"{'; '.join(found)}",
                            layer,
                        )
                    )
                    continue
                wanted[named[layer]] = key == "on"
        if any(p.severity is Severity.ERROR for p in problems) or not wanted:
            continue
        assert isinstance(surface, LayeredMaterial)  # noqa: S101 - it has named layers
        key = "on" if entry.on is not None else "not_on"
        seen: list[_Seen] = []
        for index in range(len(surface.layers) - 1, min(wanted) - 1, -1):
            over = surface.layers[index]
            drawn = isinstance(over, CracksLayer | MarkingsLayer | SpotsLayer)
            if index not in wanted and (drawn or _never(over)):
                continue  # it hides nothing
            found = build(index)
            if isinstance(found, list):
                problems.append(
                    Problem(
                        ("scatter", name, key),
                        IssueCode.INVALID_VALUE,
                        f"the layer {over.name or index!r} lies over the named ones and cannot "
                        f"say where copies stand: {'; '.join(found)}",
                        over.name,
                    )
                )
                continue
            if index not in wanted and (selected := circular(index)):
                classes = sorted({c for _, names in selected for c in names})
                problems.append(
                    Problem(
                        ("scatter", name, key),
                        IssueCode.INVALID_VALUE,
                        f"the layer {over.name or index!r} (materials.{material}.layers.{index}) "
                        f"hides the ground around {classes}: only listed objects are counted, "
                        "not the copies that scatter entries place",
                        severity=Severity.WARNING,
                    )
                )
            seen.append(_Seen(found, wanted.get(index), drawn, _point_ns(over, surface, scene)))
        rules[name] = GroundRule(tuple(seen), entry.on is None)
    if any(p.severity is Severity.ERROR for p in problems):
        return {}, problems
    return ({} if unread else rules), problems


def _point_ns(layer: Layer, surface: LayeredMaterial, scene: SceneSpec) -> int:
    """Estimated time to evaluate a layer at one point, nanoseconds: seconds per million points
    of :mod:`orss.scene.spec.surface_cost`, and the outlines of ``near_objects``, which only
    the scene knows."""
    seconds = PER_LAYER + sum(work(layer, surface))
    masks = list(layer.masks)
    while masks:
        mask = masks.pop()
        if isinstance(mask, OfLayerMask):
            masks += surface.layer_masks(mask.layer)
        elif isinstance(mask, NearObjectsMask):
            boxes = []
            for obj in scene.objects.values():
                if obj.semantic_class in mask.semantic_classes:
                    reach = _reach_of(obj) + mask.distance_m
                    x, y = obj.transform.translation_m[:2]
                    boxes.append((x - reach, y - reach, x + reach, y + reach))
            seconds += PER_ITEM[NearFootprintsMask] * crowding(boxes)
    return max(1, round(1000 * seconds))


def _reach_of(obj: SceneObject) -> float:
    geometry, scale = obj.geometry, max(obj.transform.scale[:2])
    if isinstance(geometry, Box | Plane):
        return math.hypot(*geometry.size_m[:2]) / 2 * scale
    assert isinstance(geometry, Sphere | Cylinder)  # noqa: S101 - others build no mask
    return math.hypot(geometry.radius_m, geometry.radius_m) * scale
