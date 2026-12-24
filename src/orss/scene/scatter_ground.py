"""Where the ground's layers let scattered copies stand (``on`` and ``not_on``).

``on`` and ``not_on`` name layers of the ground's material. A named layer must have hard
edges, so that every point of the ground either has it or not. A layer *shows* at a point where
it covers it and no higher hard area layer (``blend``, ``noise``, ``patches``, ``paths``) does.
Cracks, markings and spots are drawn on the ground and hide nothing, nor do soft layers (wear,
stains, tints): they do not change what ground it is. Where no layer shows, the base does; it
has no name, so it is allowed unless ``on`` is given.

A copy is allowed only if its **whole footprint** is allowed. The footprint is looked at in
points at most :data:`SAMPLE_M` apart (farther only for footprints above
``MAX_SAMPLES * SAMPLE_M**2``), its edge included; a strip of other ground narrower than that
can pass between them.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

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
    NearEdgeMask,
    NearFootprintsMask,
    NearObjectsMask,
    NearPolylineMask,
    NoiseLayer,
    OfLayerMask,
    PatchesLayer,
    PathsLayer,
    SpotsLayer,
)
from orss.scene.surface import CoverageField
from orss.specs.base import Problem
from orss.specs.codes import IssueCode

__all__ = ["MAX_SAMPLES", "SAMPLE_M", "GroundRule", "footprint_points", "ground_rules"]

SAMPLE_M = 0.25
"""The footprint of a copy is looked at in points no farther apart than this, metres."""
MAX_SAMPLES = 4000
"""About the most points of one footprint; larger ones are looked at more coarsely."""
_CALL_COST = 200
"""What one evaluation of a layer costs, in distance comparisons, beside its points."""


def _soft(layer: Layer) -> list[tuple[str, str]]:
    """Why a layer's own coverage is not only 0 or 1: ``(field, what it must be)``."""
    found: list[tuple[str, str]] = []

    def need(field: str, ok: bool, wanted: str) -> None:
        if not ok:
            found.append((field, wanted))

    if isinstance(layer, BlendLayer):
        need("coverage", layer.coverage in (0.0, 1.0), "1")
    elif isinstance(layer, NoiseLayer):
        need("strength", layer.strength == 1.0, "1")
        if layer.coverage not in (0.0, 1.0):
            need("softness", layer.softness == 0.0 or layer.spread > 0.0, "0")
            need("spread", layer.spread == 0.0, "0")
    elif isinstance(layer, PatchesLayer):
        need("strength", layer.strength == (1.0, 1.0), "[1, 1]")
        need("edge_m", layer.edge_m == 0.0, "0")
    elif isinstance(layer, MarkingsLayer):
        need("wear", not layer.wear, "0")
        need("paint_left", layer.paint_left in (None, 1.0), "1, or left out")
    elif isinstance(layer, PathsLayer):
        need("softness_m", layer.softness_m == 0.0, "0")
        need("strength", layer.strength == 1.0, "1")
        need("patchiness", layer.patchiness == 0.0, "0")
        need("fade_m", layer.fade_m == 0.0, "0")
        need("vary", layer.vary == 0.0, "0")
    elif isinstance(layer, SpotsLayer):
        need("softness", layer.softness == 0.0, "0")
        need("strength", layer.strength == (1.0, 1.0), "[1, 1]")
        need("core", layer.core == 0.0, "0")
        need("edge_m", layer.edge_m == 0.0, "0")
        need("droplets", layer.droplets == 0, "0")
    else:
        assert isinstance(layer, CracksLayer)  # noqa: S101 - cracks are always hard
    return found


def _mask_faults(
    mask: Mask, surface: LayeredMaterial, scattered: frozenset[str]
) -> list[tuple[str, str]]:
    """Why a mask cannot bound a named layer: ``(field, what is wrong)``."""
    if isinstance(mask, OfLayerMask):
        return [
            ("layer", f"{mask.layer!r} has a mask that {why.removeprefix('must ')}")
            if why.startswith("must ")
            else ("layer", why)
            for inner in surface.layer_masks(mask.layer)
            for _, why in _mask_faults(inner, surface, scattered)
        ]
    if isinstance(mask, NearEdgeMask | NearPolylineMask):
        return [] if mask.fade_m == 0.0 else [("fade_m", "must be 0 (a hard edge)")]
    if isinstance(mask, NearFootprintsMask | NearObjectsMask):
        found = []
        if not (mask.fade_m == 0.0 or (mask.fade_m is None and mask.distance_m == 0.0)):
            found.append(("fade_m", "must be 0 (a hard edge)"))
        if isinstance(mask, NearObjectsMask) and scattered & set(mask.semantic_classes):
            names = sorted(scattered & set(mask.semantic_classes))
            found.append(
                (
                    "semantic_classes",
                    f"names {names}, which scatter entries place: the layer would depend on "
                    "its own copies; use classes of listed objects only",
                )
            )
        return found
    return []


def footprint_points(
    x: float,
    y: float,
    half_x: float,
    half_y: float,
    radius: float,
    cos: float,
    sin: float,
) -> NDArray[np.float64]:
    """Points ``(n, 2)`` over a rectangle (half sides, turned) grown by ``radius``, its edge
    included, metres."""
    wide, deep = half_x + radius, half_y + radius
    if wide == 0.0 and deep == 0.0:
        return np.array([[x, y]])
    step = max(
        SAMPLE_M,
        math.sqrt(4.0 * wide * deep / MAX_SAMPLES),
        2.0 * max(wide, deep) / MAX_SAMPLES,
    )
    across = [
        np.linspace(-half, half, math.ceil(2.0 * half / step) + 1) if half else np.zeros(1)
        for half in (wide, deep)
    ]
    u, v = (a.ravel() for a in np.meshgrid(*across))
    if radius > 0.0:
        inside = (
            np.hypot(np.maximum(np.abs(u) - half_x, 0), np.maximum(np.abs(v) - half_y, 0))
            <= radius
        )
        around = math.ceil(2.0 * math.pi * radius / step) + 8
        turn = np.linspace(0.0, 2.0 * math.pi, around, endpoint=False)
        a, b = np.cos(turn), np.sin(turn)
        u = np.concatenate([u[inside], np.copysign(half_x, a) + radius * a, [0.0]])
        v = np.concatenate([v[inside], np.copysign(half_y, b) + radius * b, [0.0]])
    return np.column_stack([x + u * cos - v * sin, y + u * sin + v * cos])


@dataclass(frozen=True)
class GroundRule:
    """Where one entry's copies may stand."""

    layers: tuple[tuple[CoverageField, bool], ...]
    """The layers that matter, top first: coverage, and whether a copy may stand on it."""
    elsewhere: bool
    """Whether a copy may stand where none of :attr:`layers` shows."""

    def allows(
        self,
        x: float,
        y: float,
        half_x: float,
        half_y: float,
        radius: float,
        cos: float,
        sin: float,
    ) -> tuple[bool, int]:
        """Whether the whole footprint is allowed, and what looking cost."""
        points = footprint_points(x, y, half_x, half_y, radius, cos, sin)
        cost = 0
        for field, allowed in self.layers:
            cost += _CALL_COST + len(points) // 2
            covered = field.evaluate(points) > 0.5
            if not allowed and covered.any():
                return False, cost
            points = points[~covered]
            if not len(points):
                return True, cost
        return self.elsewhere, cost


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
        """The field of a layer, or why it has no hard-edged one."""
        if index not in fields:
            assert isinstance(surface, LayeredMaterial)  # noqa: S101 - it has named layers
            layer = surface.layers[index]
            where = f"materials.{material}.layers.{index}"
            faults = [
                f"{where}.{field} must be {wanted}" for field, wanted in _soft(layer)
            ] + [
                f"{where}.masks.{k}.{field} {why}"
                for k, mask in enumerate(layer.masks)
                for field, why in _mask_faults(mask, surface, scattered)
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
                            f"the layer {layer!r} has soft edges or cannot be used here; only "
                            f"hard-edged layers can: {'; '.join(found)}",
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
        if isinstance(field, list):  # soft: it tints the ground and hides nothing
            continue
        found.append((field, wanted.get(index, not only_on)))
    return GroundRule(tuple(found), not only_on)
