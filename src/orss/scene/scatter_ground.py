"""Where the ground's layers let scattered copies stand (``on`` and ``not_on``).

``on`` and ``not_on`` name layers of the ground's material. A layer *shows* at a point where
its coverage (strength, softness and fades included) is at least :data:`SHOWS_AT` and no higher
area layer (``blend``, ``noise``, ``patches``, ``paths``) covers as much. Cracks, markings and
spots are drawn on the ground and hide nothing: they do not change what ground it is. Where no
layer shows, the base does; it has no name, so it is allowed unless ``on`` is given.

A copy is allowed only if **what of it stands on the ground** (:mod:`orss.scene.contact`) is
all allowed. That outline is looked at in
points at most :data:`SAMPLE_M` apart (farther only for footprints above
``MAX_SAMPLES * SAMPLE_M**2``), its edge included; a strip of other ground narrower than that
can pass between them.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from orss.errors import InvalidSurfaceParameterError
from orss.scene.layered import layer_field
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surfaces import (
    BlendLayer,
    CracksLayer,
    Layer,
    LayeredMaterial,
    MarkingsLayer,
    Mask,
    NearObjectsMask,
    NoiseLayer,
    OfLayerMask,
    PatchesLayer,
    PathsLayer,
    SpotsLayer,
)
from orss.scene.surface import CoverageField
from orss.scene.surface.fields import spread_peak
from orss.specs.base import Problem
from orss.specs.codes import IssueCode

__all__ = [
    "MAX_SAMPLES",
    "SAMPLE_M",
    "SHOWS_AT",
    "GroundRule",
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

    if isinstance(layer, BlendLayer):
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
    u, v = unit[:, 0] * wide, unit[:, 1] * deep
    return np.column_stack([x + u * cos - v * sin, y + u * sin + v * cos])


@dataclass(frozen=True)
class GroundRule:
    """Where one entry's copies may stand."""

    layers: tuple[tuple[CoverageField, bool], ...]
    """The layers that matter, top first: coverage, and whether a copy may stand on it."""
    elsewhere: bool
    """Whether a copy may stand where none of :attr:`layers` shows."""

    def allows(self, feet: NDArray[np.float64]) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
        """Whether each footprint is all allowed, and what looking at it cost (points).

        ``feet`` is ``(n, 7)``: centre ``x``, ``y``, half sides, radius (metres), and the cosine
        and sine of the heading. The centre is looked at first, and the whole footprint only
        where it is allowed. The answer for one footprint does not depend on the others.
        """
        ok = self._judge(feet[:, :2], np.arange(len(feet)), len(feet))
        cost = np.ones(len(feet), dtype=np.int64)
        templates = {int(i): _template(*feet[i, 2:5].tolist()) for i in np.flatnonzero(ok)}
        chunk: list[int] = []
        size = 0
        for i, (unit, _, _) in templates.items():
            chunk.append(i)
            size += len(unit)
            cost[i] += len(unit)
            if size >= _CHUNK:
                self._whole(feet, chunk, templates, ok)
                chunk, size = [], 0
        if chunk:
            self._whole(feet, chunk, templates, ok)
        return ok, cost

    def _whole(
        self,
        feet: NDArray[np.float64],
        chunk: list[int],
        templates: dict[int, tuple[NDArray[np.float64], float, float]],
        ok: NDArray[np.bool_],
    ) -> None:
        units = [templates[i][0] for i in chunk]
        lengths = [len(u) for u in units]
        unit = np.concatenate(units)
        u = unit[:, 0] * np.repeat([templates[i][1] for i in chunk], lengths)
        v = unit[:, 1] * np.repeat([templates[i][2] for i in chunk], lengths)
        x, y, cos, sin = (np.repeat(feet[chunk, k], lengths) for k in (0, 1, 5, 6))
        points = np.column_stack([x + u * cos - v * sin, y + u * sin + v * cos])
        owners = np.repeat(np.arange(len(chunk)), lengths)
        ok[chunk] = self._judge(points, owners, len(chunk))

    def _judge(
        self, points: NDArray[np.float64], owners: NDArray[np.int64], count: int
    ) -> NDArray[np.bool_]:
        """Which of ``count`` footprints have every one of their points allowed."""
        ok = np.ones(count, dtype=np.bool_)
        for field, allowed in self.layers:
            if not len(points):
                break
            covered = field.evaluate(points) >= SHOWS_AT
            if not allowed:
                ok[owners[covered]] = False
            left = ~covered & ok[owners]
            points, owners = points[left], owners[left]
        if not self.elsewhere:
            ok[owners] = False
        return ok


def ground_rules(scene: SceneSpec) -> tuple[dict[str, GroundRule], list[Problem]]:
    """The rule of every scatter entry with ``on`` or ``not_on``, or what is wrong with them."""
    material = scene.ground.material
    surface = scene.materials[material]
    named: dict[str, int] = {}
    if isinstance(surface, LayeredMaterial):
        named = {layer.name: i for i, layer in enumerate(surface.layers) if layer.name}
    scattered = frozenset(c.semantic_class for e in scene.scatter.values() for c in e.choices)
    fields: dict[int, CoverageField | list[str]] = {}

    def build(index: int) -> CoverageField | list[str]:
        """The field of a layer, or why it cannot bound copies."""
        if index not in fields:
            assert isinstance(surface, LayeredMaterial)  # noqa: S101 - it has named layers
            layer = surface.layers[index]
            where = f"materials.{material}.layers.{index}"
            faults = [f"{where}.{field} {why}" for field, why in _never(layer)]
            faults += [
                f"{where}.masks.{k} selects {names}, which scatter entries place: the layer "
                "would depend on its own copies; use classes of listed objects only"
                for k, mask in enumerate(layer.masks)
                if (names := _circular(mask, surface, scattered))
            ]
            if faults:
                fields[index] = faults
            else:
                try:
                    fields[index] = layer_field(scene, material, surface, index)
                except InvalidSurfaceParameterError as exc:
                    fields[index] = [f"{where}.masks cannot be used here: {exc}"]
        return fields[index]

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
                found = build(named[layer])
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
        if problems or not wanted:
            continue
        assert isinstance(surface, LayeredMaterial)  # noqa: S101 - it has named layers
        rules[name] = _rule(surface.layers, wanted, entry.on is not None, build)
    return rules, problems


def _rule(
    layers: Sequence[Layer],
    wanted: dict[int, bool],
    only_on: bool,
    build: Callable[[int], CoverageField | list[str]],
) -> GroundRule:
    """The rule for the layers ``wanted`` (index: allowed), with the layers that hide them."""
    found: list[tuple[CoverageField, bool]] = []
    for index in range(len(layers) - 1, min(wanted) - 1, -1):
        hides = not isinstance(layers[index], CracksLayer | MarkingsLayer | SpotsLayer)
        if index not in wanted and not hides:
            continue
        field = build(index)
        if isinstance(field, list):  # never covers, or depends on the copies
            continue
        found.append((field, wanted.get(index, not only_on)))
    return GroundRule(tuple(found), not only_on)
