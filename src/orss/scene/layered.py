"""Compile a scene's materials into what a renderer evaluates at each ray hit.

The interface
-------------
:func:`compile_scene` turns a valid :class:`~orss.scene.spec.SceneSpec` into a
:class:`CompiledScene`:

* ``materials``: every :class:`CompiledMaterial` of the scene, ordered and without repeats.
  A material is a spectrum (from the document) times a brightness ``factor``.
* ``surface(instance_id, slot=None)``: the :class:`CompiledSurface` of an object (0 is the
  ground). Its ``indices`` point into ``materials``.
* ``CompiledSurface.weights(points_m)``: for hit positions of shape ``(n, 2)`` (world x east,
  y north, metres) an array ``(len(indices), n)``: the area fraction of each of its materials.
  Values are from 0 to 1 and each column sums to 1 (within 1e-12).

A renderer picks material ``indices[k]`` with probability ``weights[k]``, independently of
wavelength, and multiplies its spectrum by ``factor``. The same weights are the abundances.
A plain material compiles to one row of ones.

Threads and processes
---------------------
Both objects are immutable. ``weights`` may be called from any number of threads at once:
indexes are built on first use, and two threads that build one at the same time get the same
result. Both objects can be pickled, and a document compiled again in another process gives
the same weights: all randomness comes from the scene's ``seed``, the surface's id and the
layers' names. Call ``weights`` with large batches (tens of thousands of points); the work
per point is much larger for tiny ones.
"""

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Self

import numpy as np
import numpy.typing as npt

from orss.errors import InvalidSurfaceParameterError
from orss.geo import HeightGrid
from orss.scene.scatter import expand_scatter
from orss.scene.smooth import reflectance_of
from orss.scene.spec.models import (
    ClassSpectrum,
    SceneObject,
    SceneSpec,
    SpectrumSource,
    slot_maps,
)
from orss.scene.spec.surface_checks import bay_lines
from orss.scene.spec.surfaces import (
    ArcStroke,
    ArrowStroke,
    BaysStroke,
    BlendLayer,
    BlendPart,
    Brightness,
    CracksLayer,
    CrossingStroke,
    InsideAreasMask,
    InsidePolygonMask,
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
    PolylineStroke,
    RampBase,
    RampLayer,
    RampStop,
    RectangleStroke,
    SegmentStroke,
    SpotsLayer,
    Stroke,
    TerrainFollow,
    TerrainMask,
)
from orss.scene.surface import (
    Arc,
    Arrow,
    BlockCracks,
    Cluster,
    CoverageField,
    Cracks,
    Crossing,
    Follow,
    Footprint,
    InsideAreas,
    InsidePolygon,
    Inverse,
    Markings,
    NearEdge,
    NearFootprints,
    NearPolyline,
    NoiseCover,
    Patches,
    Paths,
    Polyline,
    Product,
    Ramp,
    RectangleOutline,
    Segment,
    Spots,
    TerrainBand,
    TerrainFields,
    Uniform,
    Warp,
    blend_weights,
    derive_seed,
    layer_weights,
    uniform_noise,
    wear_for_paint_left,
)
from orss.specs.hashing import LAYER_IDENTITY, hashed_form

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class CompiledMaterial:
    """A spectrum of the document times a brightness factor.

    ``material_id`` is the id in the materials table, or ``class:<class>`` for a class named
    inside a layered surface; it is the material's label. ``spectrum`` may need resolving
    (library, class). ``factor`` multiplies the reflectance; the product must not exceed 1,
    which whoever resolves a library or class spectrum has to check.
    """

    material_id: str
    spectrum: SpectrumSource
    factor: float = 1.0


@dataclass(frozen=True)
class _Paint:
    """One or several materials filling a layer's coverage, with fixed or varying shares."""

    rows: tuple[int, ...]
    seed: int = 0
    scales_m: tuple[float, ...] = ()
    shares: tuple[float, ...] = ()
    sharpness: float = 0.0
    split: tuple["_Split | None", ...] = ()
    ramp: Ramp | None = None
    """Shares the parts out instead of a blend's noise."""

    def fill(self, points: FloatArray, cover: FloatArray, out: FloatArray) -> None:
        """Add ``cover`` (the layer's final weight) to the rows of ``out``."""
        if len(self.split) > 1 or any(self.split):
            here = np.flatnonzero(cover)  # the noise that shares it out is only needed there
            if len(here) < len(cover):
                some = np.zeros((len(out), len(here)))
                self._share(points[here], cover[here], some)
                out[:, here] += some
                return
        self._share(points, cover, out)

    def _share(self, points: FloatArray, cover: FloatArray, out: FloatArray) -> None:
        shares = None
        if self.ramp is not None:
            shares = self.ramp.weights(points)
        elif len(self.split) > 1:
            shares = blend_weights(
                points, len(self.split), self.seed, self.scales_m, self.shares, self.sharpness
            )
        row = 0
        found: dict[_Split, FloatArray] = {}  # the stops of a ramp may share one
        for number, split in enumerate(self.split):
            part = cover if shares is None else cover * shares[:, number]
            if split is None:
                out[self.rows[row]] += part
                row += 1
                continue
            if split not in found:
                found[split] = split.lighter(points)
            lighter = found[split]
            out[self.rows[row]] += part * (1.0 - lighter)
            out[self.rows[row + 1]] += part * lighter
            row += 2


@dataclass(frozen=True)
class _Split:
    seed: int
    scales_m: tuple[float, ...]
    ramp: Ramp | None = None
    """Read the noise where this ramp reads its own, stretched and bent with its patches."""

    def lighter(self, points: FloatArray) -> FloatArray:
        """The lighter share at the points."""
        at = points if self.ramp is None else self.ramp.positions(points)
        return uniform_noise(at, self.seed, self.scales_m)


def _is_seam_of(field: CoverageField, below: CoverageField) -> bool:
    return (
        isinstance(field, Patches)
        and isinstance(below, Patches)
        and field.seam_m > 0.0
        and field.edge_m == 0.0  # soft edges decide each grain: the seam is not inside
        and replace(field, seam_m=0.0) == below
    )


@dataclass(frozen=True)
class CompiledSurface:
    """The materials of one surface and where each is; see the module docstring.

    ``indices`` are positions in :attr:`CompiledScene.materials`.
    """

    indices: tuple[int, ...]
    layer_names: tuple[str, ...]
    _fields: tuple[CoverageField, ...]
    _paints: tuple[_Paint, ...]  # the base first, then one per field
    _dirt: float = 0.0
    _dirt_row: int = -1
    row_classes: tuple[str | None, ...] = ()
    """The label class of each of :attr:`indices`; ``None`` is that of the ground or object.
    A material may appear once for each class it is used under."""

    @property
    def has_ramp(self) -> bool:
        """Whether the base or a layer is a ramp."""
        return any(paint.ramp is not None for paint in self._paints)

    def dirt_apart(self) -> Self:
        """This dirty surface of a plain material with the dirt as a second entry even when it
        is made of that material (which :attr:`indices` otherwise lists once)."""
        return replace(
            self,
            indices=(self.indices[0], self.indices[-1]),
            row_classes=(self.row_classes[0], self.row_classes[-1]),
            _dirt_row=1,
        )

    def coverages(self, points_m: npt.ArrayLike) -> FloatArray:
        """Each layer's own coverage, ``(layers, n)``, before higher ones hide it."""
        points = np.asarray(points_m, dtype=np.float64)
        out = np.empty((len(self._fields), len(points)))
        for number, one in enumerate(self._fields):
            if number and _is_seam_of(one, self._fields[number - 1]):
                # A seam lies inside its patches: nowhere else needs looking.
                inside = out[number - 1] > 0.0
                out[number] = 0.0
                out[number, inside] = one.evaluate(points[inside])
            else:
                out[number] = one.evaluate(points)
        return out

    def _showing(self, points: FloatArray) -> FloatArray:
        """:meth:`coverages`, but 0 where a higher layer hides everything: from the top down,
        each layer is worked out only where something of it could still be seen."""
        out = np.zeros((len(self._fields), len(points)))
        left = np.arange(len(points))
        number = len(self._fields) - 1
        while number >= 0 and len(left):
            field = self._fields[number]
            seen = points[left]
            if number and _is_seam_of(field, self._fields[number - 1]):
                number -= 1
                below = self._fields[number].evaluate(seen)
                out[number, left] = below
                inside = below > 0.0
                seam = np.zeros(len(seen))
                seam[inside] = field.evaluate(seen[inside])
                out[number + 1, left] = seam
                left = left[(below < 1.0) & (seam < 1.0)]
            else:
                value = field.evaluate(seen)
                out[number, left] = value
                left = left[value < 1.0]
            number -= 1
        return out

    def weights(self, points_m: npt.ArrayLike) -> FloatArray:
        """The area fraction of each material of the surface, ``(len(indices), n)``."""
        points = np.asarray(points_m, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise InvalidSurfaceParameterError(
                "points_m", f"must have shape (n, 2), got {points.shape}"
            )
        by_layer = layer_weights(self._showing(points))
        out = np.zeros((len(self.indices), len(points)))
        for paint, cover in zip(self._paints, by_layer, strict=True):
            paint.fill(points, cover, out)
        if self._dirt_row >= 0:
            out *= 1.0 - self._dirt
            out[self._dirt_row] += self._dirt
        return out


@dataclass(frozen=True)
class CompiledScene:
    """Every material of a scene, and the surface of every object and slot."""

    materials: tuple[CompiledMaterial, ...]
    surfaces: tuple[CompiledSurface, ...]
    assignments: tuple[tuple[int, str | None, int], ...]
    """``(instance_id, slot, index into surfaces)``; slot ``None`` is the object's material.
    The objects of a group share an ``instance_id``, so it may appear with several surfaces."""
    object_assignments: tuple[tuple[str, str | None, int], ...] = ()
    """The same by object id (the ground is not an object)."""
    bottom: Mapping[str, int] = field(default_factory=dict)
    """Index into surfaces of each material that the water's bottom states."""

    @cached_property
    def _by_object(self) -> dict[tuple[str, str | None], int]:
        return {(name, slot): number for name, slot, number in self.object_assignments}

    @cached_property
    def _mixed(self) -> frozenset[int]:
        """Instances (groups) whose objects do not all have the same surfaces."""
        seen: dict[tuple[int, str | None], set[int]] = {}
        for instance, slot, number in self.assignments:
            seen.setdefault((instance, slot), set()).add(number)
        return frozenset(instance for (instance, _), found in seen.items() if len(found) > 1)

    @cached_property
    def _lookup(self) -> dict[tuple[int, str | None], int]:
        return {(instance, slot): number for instance, slot, number in self.assignments}

    def surface(
        self, instance_id: int, slot: str | None = None, *, object_id: str | None = None
    ) -> CompiledSurface:
        """The surface of an object (0: the ground); an unmapped slot uses the material.

        Give ``object_id`` for an object of a group, whose members may differ.

        Raises:
            InvalidSurfaceParameterError: there is no such instance or object, or
                ``object_id`` is needed and missing.
        """
        if object_id is not None:
            found = self._by_object.get((object_id, slot), self._by_object.get((object_id, None)))
        elif instance_id in self._mixed:
            raise InvalidSurfaceParameterError(
                "object_id",
                f"is needed: instance {instance_id!r} is a group whose objects differ in surface",
            )
        else:
            found = self._lookup.get((instance_id, slot), self._lookup.get((instance_id, None)))
        if found is None:
            raise InvalidSurfaceParameterError(
                "instance_id", f"must be an instance of the scene, got {instance_id!r}"
            )
        return self.surfaces[found]


def layer_seed(scene_seed: int, surface_id: str, key: str) -> int:
    """The seed of a layer: from the scene seed, the surface's id and the layer's stable key."""
    text = f"{scene_seed}\x00{surface_id}\x00{key}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def _identity(layer: Layer) -> dict[str, object]:
    # Fields added after the first format are left out while they say what a layer without them
    # said (orss.specs.hashing), so the pattern of an unnamed layer of an older document stays.
    form = hashed_form(layer, LAYER_IDENTITY, exclude={"brightness", "seed", "semantic_class"})
    # neither a label nor a variation of brightness moves a ramp's pattern, as for a layer; the
    # parts of a blend stay as they were hashed, so that old documents keep their patterns
    form.pop("follow", None)  # it moves the places on the ramp, not the noise
    for stop in form.get("stops", ()):
        stop.pop("semantic_class", None)
        stop.pop("brightness", None)
    return form


def _cluster(layer: Layer) -> Cluster | None:
    found = getattr(layer, "cluster", None)
    return None if found is None else Cluster(found.scale_m, found.contrast)


def _layer_keys(layers: Sequence[Layer]) -> Iterator[str]:
    """A name for each layer that does not depend on its position: its ``name``, else what it
    is (without brightness), numbered among layers that are identical."""
    seen: dict[str, int] = {}
    for layer in layers:
        if layer.name is not None:
            yield f"name:{layer.name}"
            continue
        content = _identity(layer)
        digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]
        number = seen.get(digest, 0)
        seen[digest] = number + 1
        yield f"{layer.type}:{digest}:{number}"


class _Table:
    """The materials of a scene, collected without repeats."""

    def __init__(self, scene: SceneSpec, heights: HeightGrid | None = None) -> None:
        self.scene = scene
        self.terrain = TerrainFields(heights)
        self.materials: list[CompiledMaterial] = []
        self._rows: dict[tuple[str, float], int] = {}

    def add(self, material: str | None, class_id: str | None, factor: float = 1.0) -> int:
        if material is not None:
            entry = self.scene.materials[material]
            assert not isinstance(entry, LayeredMaterial)  # noqa: S101 - scene model
            name, spectrum = material, reflectance_of(entry)
        else:
            assert class_id is not None  # noqa: S101 - checked by the scene model
            name = f"class:{class_id}"
            spectrum = _class_source(class_id)
        key = (name, factor)
        if key not in self._rows:
            self._rows[key] = len(self.materials)
            self.materials.append(CompiledMaterial(name, spectrum, factor))
        return self._rows[key]


class _Surface:
    """Collects the rows of one surface; ``rows`` of a paint index the surface's own list."""

    def __init__(self, table: _Table) -> None:
        self.table = table
        self.rows: list[tuple[int, str | None]] = []  # (material, label class)

    def row(
        self,
        material: str | None,
        class_id: str | None,
        factor: float = 1.0,
        label: str | None = None,
    ) -> int:
        row = (self.table.add(material, class_id, factor), label)
        if row not in self.rows:
            self.rows.append(row)
        return self.rows.index(row)

    def ramp(self, cover: RampBase | RampLayer, seed: int, label: str | None = None) -> _Paint:
        """The paint of a ramp: its stops, shared out by :class:`~orss.scene.surface.Ramp`."""
        total = sum(stop.share for stop in cover.stops)
        ramp = Ramp(
            derive_seed(seed, 800),
            tuple(stop.share / total for stop in cover.stops),
            cover.scales_m,
            cover.mix,
            cover.stretch,
            cover.direction_deg,
            tuple(
                ((area.outer_m, area.holes_m), area.from_place, area.to_place)
                for area in cover.areas
            ),
            follow=None
            if cover.follow is None
            else _follow(cover.follow, self.table.terrain, derive_seed(seed, 800), cover),
            warps=(Warp(cover.warp.amplitude_m, cover.warp.scale_m),) if cover.warp else (),
        )
        if cover.brightness is None:
            return replace(self.paint(cover.stops, seed, label=label), ramp=ramp)
        stops = [s.model_copy(update={"brightness": cover.brightness}) for s in cover.stops]
        paint = self.paint(stops, seed, label=label)
        shared = _Split(derive_seed(seed, 599), cover.brightness.scales_m, ramp)
        return replace(paint, ramp=ramp, split=(shared,) * len(stops))

    def paint(
        self,
        parts: Sequence[object],
        seed: int,
        scales_m: tuple[float, ...] = (),
        sharpness: float = 0.0,
        label: str | None = None,
    ) -> _Paint:
        rows: list[int] = []
        splits: list[_Split | None] = []
        shares: list[float] = []
        for number, part in enumerate(parts):
            material = getattr(part, "material", None)
            class_id = getattr(part, "class_id", None)
            brightness: Brightness | None = getattr(part, "brightness", None)
            own: float = getattr(part, "factor", None) or 1.0
            label_of_part: str | None = getattr(part, "semantic_class", None)
            used = label_of_part if isinstance(part, RampStop) and label_of_part else label
            if isinstance(part, BlendPart):
                shares.append(part.share)
            if brightness is None:
                rows.append(self.row(material, class_id, own, label=used))
                splits.append(None)
                continue
            spread = float(np.sqrt(3.0)) * brightness.cv
            rows.append(self.row(material, class_id, own * (1.0 - spread), used))
            rows.append(self.row(material, class_id, own * (1.0 + spread), used))
            splits.append(_Split(derive_seed(seed, 600 + number), brightness.scales_m))
        total = sum(shares)
        return _Paint(
            tuple(rows),
            seed,
            scales_m,
            tuple(s / total for s in shares),
            sharpness,
            tuple(splits),
        )


def _follow(
    spec: TerrainFollow, terrain: TerrainFields, seed: int, cover: RampBase | RampLayer
) -> Follow:
    quantity = terrain.quantity(spec.quantity)
    if not quantity.varies:
        raise InvalidSurfaceParameterError(
            "follow",
            f"the elevation model has the same {spec.quantity} everywhere (it is level, or one "
            "plane), so there is nothing to follow: remove 'follow', choose another quantity "
            "or use an elevation file with relief",
        )
    return Follow(quantity, spec.quantity, spec.strength, seed, cover.scales_m)


def _stroke(stroke: Stroke) -> list[object]:
    if isinstance(stroke, SegmentStroke):
        return [Segment(stroke.start_m, stroke.end_m, stroke.width_m)]
    if isinstance(stroke, PolylineStroke):
        return [Polyline(stroke.points_m, stroke.width_m)]
    if isinstance(stroke, ArcStroke):
        return [
            Arc(
                stroke.center_m,
                stroke.radius_m,
                stroke.start_deg,
                stroke.sweep_deg,
                stroke.width_m,
            )
        ]
    if isinstance(stroke, RectangleStroke):
        return [RectangleOutline(stroke.center_m, *stroke.size_m, stroke.rotation_deg,
                                 stroke.width_m)]  # fmt: skip
    if isinstance(stroke, ArrowStroke):
        return [
            Arrow(
                stroke.tail_m,
                stroke.rotation_deg,
                stroke.length_m,
                stroke.shaft_width_m,
                stroke.head_length_m,
                stroke.head_width_m,
            )
        ]
    if isinstance(stroke, CrossingStroke):
        return [
            Crossing(
                stroke.center_m,
                stroke.rotation_deg,
                stroke.span_m,
                stroke.length_m,
                stroke.stripe_m,
                stroke.gap_m,
            )
        ]
    assert isinstance(stroke, BaysStroke)  # noqa: S101 - the last kind
    return [Segment(a, b, stroke.width_m) for a, b in bay_lines(stroke)]


def _footprint(obj: SceneObject) -> Footprint:
    geometry, place = obj.geometry, obj.transform
    if geometry.type in ("mesh", "extruded_polygon"):
        raise InvalidSurfaceParameterError(
            "semantic_classes",
            "must select only box, plane, sphere or cylinder objects: the outlines of meshes "
            "and extruded polygons cannot be used here (use an 'inside_polygon' or "
            "'near_edge' mask)",
        )
    if geometry.type in ("box", "plane"):
        length, width = geometry.size_m[0], geometry.size_m[1]
    else:
        length = width = 2.0 * geometry.radius_m
    return Footprint(
        (place.translation_m[0], place.translation_m[1]),
        length * place.scale[0],
        width * place.scale[1],
        place.rotation_deg[2],
    )


def _mask(mask: Mask, scene: SceneSpec, terrain: TerrainFields) -> CoverageField:
    field: CoverageField
    if isinstance(mask, TerrainMask):
        field = TerrainBand(terrain.quantity(mask.quantity), mask.quantity, *mask.range)
    elif isinstance(mask, InsidePolygonMask):
        field = InsidePolygon(mask.polygon_m)
    elif isinstance(mask, InsideAreasMask):
        field = InsideAreas(
            tuple((area.outer_m, area.holes_m) for area in mask.areas),
            tuple((line.points_m, line.width_m) for line in mask.lines),
        )
    elif isinstance(mask, NearEdgeMask):
        field = NearEdge(mask.polygon_m, mask.distance_m, mask.inside_only, mask.fade_m)
    elif isinstance(mask, NearPolylineMask):
        field = NearPolyline(mask.polylines_m, mask.distance_m, mask.fade_m)
    elif isinstance(mask, NearFootprintsMask):
        outlines = tuple(
            Footprint(f.center_m, f.size_m[0], f.size_m[1], f.rotation_deg) for f in mask.footprints
        )
        field = NearFootprints(outlines, mask.distance_m, mask.fade_m)
    else:
        assert isinstance(mask, NearObjectsMask)  # noqa: S101 - the last kind
        chosen = tuple(
            _footprint(obj)
            for obj in scene.objects.values()
            if obj.semantic_class in mask.semantic_classes
        )
        field = NearFootprints(chosen, mask.distance_m, mask.fade_m)
    return Inverse(field) if mask.invert else field


def _masks(
    masks: Sequence[Mask], surface: LayeredMaterial, scene: SceneSpec, terrain: TerrainFields
) -> tuple[CoverageField, ...]:
    """The mask fields of a layer. ``of_layer`` stands for the masks it names, written here."""
    fields: list[CoverageField] = []
    for mask in masks:
        if not isinstance(mask, OfLayerMask):
            fields.append(_mask(mask, scene, terrain))
            continue
        named = _masks(surface.layer_masks(mask.layer), surface, scene, terrain)
        fields.extend((Inverse(Product(named)),) if mask.invert else named)
    return tuple(fields)


def _field(
    layer: Layer, seed: int, surface: LayeredMaterial, scene: SceneSpec, terrain: TerrainFields
) -> CoverageField:
    masks = _masks(layer.masks, surface, scene, terrain)
    field: CoverageField
    if isinstance(layer, NoiseLayer):
        warps = (Warp(layer.warp.amplitude_m, layer.warp.scale_m),) if layer.warp else ()
        # A mask scales the coverage locally, so that its soft edge stays patchy.
        amount = None if not masks else Product(masks)
        return NoiseCover(
            layer.coverage,
            seed,
            layer.scales_m,
            softness=layer.softness,
            warps=warps,
            amount=amount,
            cluster=_cluster(layer),
            strength=layer.strength,
            grain_m=layer.grain_m,
            spread=layer.spread,
            modulation=None
            if layer.modulation is None
            else Cluster(layer.modulation.scale_m, layer.modulation.contrast),
            stretch=layer.stretch,
            direction_deg=layer.direction_deg,
            offset_m=layer.offset_m,
        )
    if isinstance(layer, BlendLayer | RampLayer):
        field = Uniform(layer.coverage)
    elif isinstance(layer, PatchesLayer):
        field = _patches(layer, seed)
    elif isinstance(layer, CracksLayer):
        if layer.pattern == "block":
            assert layer.area_fraction is not None  # noqa: S101 - required by the model
            field = BlockCracks(seed, layer.spacing_m, layer.width_m, layer.area_fraction)
        else:
            field = Cracks(
                seed,
                layer.spacing_m,
                layer.width_m,
                layer.broken,
                layer.rotation_deg,
                layer.rotation_jitter_deg,
                layer.random_fraction,
                layer.jagged_m,
                layer.branching,
                _cluster(layer),
            )
    elif isinstance(layer, MarkingsLayer):
        strokes = tuple(part for stroke in layer.strokes for part in _stroke(stroke))
        wear = layer.wear or 0.0
        if layer.paint_left is not None:
            wear = wear_for_paint_left(layer.paint_left)
        field = Markings(strokes, wear, seed)  # type: ignore[arg-type]
    elif isinstance(layer, PathsLayer):
        field = Paths(
            seed,
            layer.polylines_m,
            layer.width_m,
            layer.softness_m,
            layer.strength,
            layer.gauge_m,
            layer.ragged_m,
            layer.patchiness,
            layer.fade_m,
            layer.vary,
            layer.wander_m,
        )
    else:
        assert isinstance(layer, SpotsLayer)  # noqa: S101 - the last kind
        field = Spots(
            seed,
            centres=layer.centers_m,
            density_per_m2=layer.density_per_m2,
            diameter_m=layer.diameter_m,
            strength=layer.strength,
            softness=layer.softness,
            irregularity=layer.irregularity,
            core=layer.core,
            droplets=layer.droplets,
            scatter_m=layer.scatter_m,
            presence=layer.share,
            cluster=_cluster(layer),
            edge_m=layer.edge_m,
        )
    return Product((*masks, field)) if masks else field


def layer_field(
    scene: SceneSpec,
    surface_id: str,
    surface: LayeredMaterial,
    index: int,
    heights: HeightGrid | None = None,
) -> CoverageField:
    """The coverage of layer ``index`` of a layered surface, as :func:`compile_scene` builds
    it (the same seed, the masks included, higher layers not).

    Raises:
        InvalidSurfaceParameterError: a mask cannot be built (``near_objects`` of a mesh, or a
            ``terrain`` mask without ``heights``).
    """
    layer = surface.layers[index]
    key = list(_layer_keys(surface.layers))[index]
    seed = layer.seed if layer.seed is not None else layer_seed(scene.seed, surface_id, key)
    return _field(layer, seed, surface, scene, TerrainFields(heights))


def _patches(layer: PatchesLayer, seed: int, seam_m: float = 0.0) -> Patches:
    return Patches(
        seed,
        coverage=layer.coverage,
        density_per_m2=layer.density_per_m2,
        size_m=layer.size_m,
        shape=layer.shape,
        aspect_min=layer.aspect_min,
        angle_deg=layer.rotation_deg,
        angle_jitter_deg=layer.rotation_jitter_deg,
        ragged_m=layer.ragged_m,
        seam_m=seam_m,
        cluster=_cluster(layer),
        strength=layer.strength,
        edge_m=layer.edge_m,
    )


def _layered(
    table: _Table, name: str, surface: LayeredMaterial, dirt: tuple[object, float] | None
) -> CompiledSurface:
    collect = _Surface(table)
    seed = table.scene.seed
    base = surface.base
    base_seed = layer_seed(seed, name, "base")
    if isinstance(base, RampBase):
        paints = [collect.ramp(base, base_seed)]
    else:
        base_parts: Sequence[object] = base.blend if base.blend is not None else (base,)
        paints = [collect.paint(base_parts, base_seed, base.scales_m, base.sharpness)]
    fields: list[CoverageField] = []
    names: list[str] = []
    for layer, key in zip(surface.layers, _layer_keys(surface.layers), strict=True):
        own = layer.seed if layer.seed is not None else layer_seed(seed, name, key)
        fields.append(_field(layer, own, surface, table.scene, table.terrain))
        names.append(layer.name or layer.type)
        label = layer.semantic_class
        if isinstance(layer, BlendLayer):
            blend = collect.paint(layer.blend, own, layer.scales_m, layer.sharpness, label)
            paints.append(blend)
        elif isinstance(layer, RampLayer):
            paints.append(collect.ramp(layer, own, label))
        else:
            paints.append(collect.paint((layer,), own, label=label))
        if isinstance(layer, PatchesLayer) and layer.seam is not None:
            seam: CoverageField = _patches(layer, own, layer.seam.width_m)
            if layer.masks:
                seam = Product((*_masks(layer.masks, surface, table.scene, table.terrain), seam))
            fields.append(seam)
            names.append(f"{names[-1]}.seam")
            paints.append(collect.paint((layer.seam,), derive_seed(own, 700), label=label))
    return _finish(collect, names, fields, paints, dirt)


def _finish(
    collect: _Surface,
    names: list[str],
    fields: list[CoverageField],
    paints: list[_Paint],
    dirt: tuple[object, float] | None,
) -> CompiledSurface:
    amount, row = 0.0, -1
    if dirt is not None:
        part, amount = dirt
        row = collect.row(getattr(part, "material", None), getattr(part, "class_id", None))
    indices, classes = zip(*collect.rows, strict=True)
    return CompiledSurface(
        indices, tuple(names), tuple(fields), tuple(paints), amount, row, classes
    )


def brightness_use(
    scene: SceneSpec, material_id: str, factor: float
) -> tuple[tuple[str | int, ...], float]:
    """Where the document asks for ``material_id`` to be ``factor`` times as bright: the path
    of that part (``materials``, the surface, ``base`` or ``layers``, ...) and its ``cv``."""
    for name, surface in scene.materials.items():
        if not isinstance(surface, LayeredMaterial):
            continue
        for path, part in _parts(surface):
            brightness: Brightness | None = getattr(part, "brightness", None)
            if brightness is None and isinstance(part, RampStop):
                of = surface.base if path[0] == "base" else surface.layers[int(path[1])]
                brightness = getattr(of, "brightness", None)
            own = getattr(part, "material", None) or f"class:{getattr(part, 'class_id', None)}"
            if brightness is None or own != material_id:
                continue
            darker: float = getattr(part, "factor", None) or 1.0
            if abs(darker * (1.0 + float(np.sqrt(3.0)) * brightness.cv) - factor) < 1e-12:
                return ("materials", name, *path), brightness.cv
    raise InvalidSurfaceParameterError("material_id", f"is not brightened: {material_id!r}")


def used_spectra(
    scene: SceneSpec,
) -> tuple[tuple[str, ...], tuple[tuple[str, SpectrumSource, tuple[str | int, ...]], ...]]:
    """What an expanded scene draws: the ids of the plain materials in use (those of layered
    surfaces and dirt included, sorted), and ``(label, spectrum, path)`` for each class named
    inside a layered surface or as dirt."""
    drawn = {scene.ground.material, *_bottom(scene)}
    plain, inline = _walk(scene, drawn, scene.objects)
    return tuple(sorted(plain)), tuple((label, *found) for label, found in sorted(inline.items()))


def _bottom(scene: SceneSpec) -> tuple[str, ...]:
    """The materials of the water's bottom that are stated (else it is the ground's)."""
    if scene.water is None:
        return ()
    bottom = scene.water.bottom
    named = [bottom.material, *(z.material for z in bottom.zones), bottom.wall_material]
    return tuple(n for n in named if n is not None)


def class_spectra(scene: SceneSpec) -> dict[str, frozenset[str]]:
    """For each label class of an expanded scene, the ids and ``class:`` labels (as in
    :func:`used_spectra`) that its ground and objects draw."""
    classes = {o.semantic_class for o in scene.objects.values()} | {scene.ground.semantic_class}
    found = {}
    for label in sorted(classes):
        ground = set()
        if label == scene.ground.semantic_class:
            ground = {scene.ground.material, *_bottom(scene)}
        objects = {k: o for k, o in scene.objects.items() if o.semantic_class == label}
        plain, inline = _walk(scene, ground, objects)
        found[label] = frozenset(plain) | frozenset(inline)
    return found


def _walk(
    scene: SceneSpec, used: set[str], objects: Mapping[str, SceneObject]
) -> tuple[set[str], dict[str, tuple[SpectrumSource, tuple[str | int, ...]]]]:
    """The plain materials and inline class spectra drawn by ``used`` and ``objects``."""
    inline: dict[str, tuple[SpectrumSource, tuple[str | int, ...]]] = {}

    def add(part: object, path: tuple[str | int, ...]) -> None:
        material = getattr(part, "material", None)
        class_id = getattr(part, "class_id", None)
        if material is not None:
            used.add(material)
        elif class_id is not None:
            inline.setdefault(f"class:{class_id}", (_class_source(class_id), (*path, "class")))

    for key, obj in objects.items():
        used.update((obj.slots or {}).values())
        used.update(
            d.mix.material for d in slot_maps(scene, obj.detail).values() if d.mix is not None
        )
        if obj.material is not None:
            used.add(obj.material)
        if obj.plinth_material is not None:
            used.add(obj.plinth_material)
        if obj.dirt is not None:
            add(obj.dirt, ("objects", key, "dirt"))
    for name in sorted(used):
        surface = scene.materials[name]
        if not isinstance(surface, LayeredMaterial):
            continue
        for path, part in _parts(surface):
            add(part, ("materials", name, *path))
    return {n for n in used if not isinstance(scene.materials[n], LayeredMaterial)}, inline


def _class_source(class_id: str) -> ClassSpectrum:
    return ClassSpectrum.model_validate({"type": "class", "class": class_id, "draw": "per_scene"})


def _parts(surface: LayeredMaterial) -> Iterator[tuple[tuple[str | int, ...], object]]:
    """Every part of a layered surface that names a material, with its path in the surface."""
    base = surface.base
    if isinstance(base, RampBase):
        for i, stop in enumerate(base.stops):
            yield ("base", "stops", i), stop
    else:
        yield ("base",), base
        for i, part in enumerate(base.blend or ()):
            yield ("base", "blend", i), part
    for i, layer in enumerate(surface.layers):
        yield ("layers", i), layer
        for j, component in enumerate(getattr(layer, "blend", ())):
            yield ("layers", i, "blend", j), component
        for j, stop in enumerate(getattr(layer, "stops", ())):
            yield ("layers", i, "stops", j), stop
        if isinstance(layer, PatchesLayer) and layer.seam:
            yield ("layers", i, "seam"), layer.seam


def compile_scene(
    scene: SceneSpec,
    mesh_bounds: Mapping[str, tuple[object, object]] | None = None,
    heights: HeightGrid | None = None,
) -> CompiledScene:
    """The materials and surfaces of a valid scene.

    Scatter entries are expanded first (``mesh_bounds`` as for
    :func:`~orss.scene.scatter.expand_scatter`); pass an expanded scene to skip that.

    ``heights`` is the elevation grid of a terrain scene, needed only for ``follow`` and
    ``terrain`` masks (:attr:`orss.geo.TerrainSurface.heights`).
    """
    scene = expand_scatter(scene, mesh_bounds, heights=heights)  # type: ignore[arg-type]
    table = _Table(scene, heights)
    surfaces: list[CompiledSurface] = []
    built: dict[tuple[str, str | None, str | None, float], int] = {}

    def surface(material: str, obj: SceneObject | None) -> int:
        dirt = None if obj is None else obj.dirt
        key = (
            (material, None, None, 0.0)
            if dirt is None
            else (material, dirt.material, dirt.class_id, dirt.amount)
        )
        if key not in built:
            entry = scene.materials[material]
            mix = None if dirt is None else (dirt, dirt.amount)
            if isinstance(entry, LayeredMaterial):
                made = _layered(table, material, entry, mix)
            else:
                collect = _Surface(table)
                only = _Paint((collect.row(material, None),), split=(None,))
                made = _finish(collect, [], [], [only], mix)
            built[key] = len(surfaces)
            surfaces.append(made)
        return built[key]

    assignments: list[tuple[int, str | None, int]] = [
        (0, None, surface(scene.ground.material, None))
    ]
    by_object: list[tuple[str, str | None, int]] = []
    for name, obj in scene.objects.items():
        if obj.material is not None:
            by_object.append((name, None, surface(obj.material, obj)))
        for slot, material in sorted((obj.slots or {}).items()):
            by_object.append((name, slot, surface(material, obj)))
    assignments += [(scene.objects[n].instance_id, slot, number) for n, slot, number in by_object]
    # after the others, so that they keep their places
    bottom = {name: surface(name, None) for name in _bottom(scene)}
    return CompiledScene(
        tuple(table.materials), tuple(surfaces), tuple(assignments), tuple(by_object), bottom
    )
