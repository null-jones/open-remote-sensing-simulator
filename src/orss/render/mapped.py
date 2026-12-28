"""The material table's entry for a mesh slot with a map (``detail``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from orss.errors import RenderError
from orss.render.coat import is_coated, opaque_surface
from orss.render.detail import (
    MAX_UV,
    MIX_TABLE,
    MapFiles,
    brightness_factors,
    brightness_table,
    covered,
)
from orss.render.geometry import TriangleMesh
from orss.render.layered import SurfaceEntry
from orss.render.materials import Curve, Material, Mixture
from orss.scene.layered import CompiledMaterial, CompiledScene, CompiledSurface
from orss.scene.spec.models import GlassMaterial, MetalMaterial, SceneObject, SceneSpec, slot_maps
from orss.scene.spec.surfaces import LayeredMaterial
from orss.specs.issues import json_pointer

__all__ = ["CAP_SHARE_REPORTED", "MATT_MAPS_NOTE", "MappedSlots", "mixed_curve"]

#: share of a mapped slot's texels held back by the cap on a brightness map, above which a note
#: says so
CAP_SHARE_REPORTED = 0.01
MATT_MAPS_NOTE = (
    "surface maps are drawn as matt materials: windows and windscreens have no glint and do not "
    "change with view angle"
)


def mixed_curve(paint: Curve, dirt: Curve, amount: float) -> Curve:
    """``(1 - amount) paint + amount dirt`` per wavelength, unknown (NaN) where either
    spectrum with a share is.

    For opaque Lambertian materials in fixed shares, the radiance is linear in each bounce's
    reflectance and the choices at different bounces are independent, so reflecting with this
    mean gives the same expected radiance as choosing one of the two for each path, without
    the noise of choosing.
    """
    if amount <= 0:
        return paint
    if amount >= 1:
        return dirt
    key = f"mix:{paint.key}:{amount!r}:{dirt.key}"
    grids = [c.wavelength_nm for c in (paint, dirt) if c.wavelength_nm is not None]
    if not grids:
        return Curve(key, None, (1 - amount) * paint.values + amount * dirt.values)
    grid = np.unique(np.concatenate(grids))
    grid = grid[(grid >= max(g[0] for g in grids)) & (grid <= min(g[-1] for g in grids))]
    if not grid.size:  # no wavelength in common: unknown everywhere
        grid, values = grids[0], np.full(grids[0].shape, np.nan)
    else:
        values = (1 - amount) * paint.evaluate(grid) + amount * dirt.evaluate(grid)
    return Curve(key, grid, values)


@dataclass
class _Cap:
    """A brightness map that the cap holds back, and the texels of the slot it was seen on."""

    pointer: str
    name: str
    factors: np.ndarray  # as asked, per level
    peak: float  # the largest reflectance over all the spectrum was measured on
    counts: np.ndarray = field(default_factory=lambda: np.zeros(256, np.int64))
    seen: set[tuple[int, int]] = field(default_factory=set)  # (mesh, slot) counted

    def note(self) -> str | None:
        total = max(self.counts.sum(), 1)
        share = float(self.counts[self.factors * self.peak > 1].sum() / total)
        if share <= CAP_SHARE_REPORTED:
            return None
        held = np.minimum(self.factors, 1 / self.peak)
        asked = max((self.counts * self.factors).sum(), 1e-12)
        loss = 1 - float((self.counts * held).sum() / asked)
        return (
            f"{self.pointer}: on {share:.0%} of the slot's texels the brightness map is held "
            f"back so that {self.name!r} does not reflect more than it receives; at the "
            f"spectrum's brightest wavelength the slot's texels reflect {loss:.1%} less on "
            "average than the map asks for"
        )


class MappedSlots:
    """Makes the table entries of the mapped slots of one scene, one for each material that
    differs, and collects the notes on them. The lists and ``curves`` are the compiler's own
    and are added to."""

    def __init__(
        self,
        scene: SceneSpec,
        *,
        spectra: Callable[..., Curve],
        maps: MapFiles,
        layering: CompiledScene | None,
        classes: list[str],
        resolver: object,
        materials: list[Material],
        names: list[str | tuple[str, str]],
        entries: list[tuple[int, SurfaceEntry]],
        curves: dict[int, Curve],
        part: Callable[[CompiledMaterial, int], int],
    ) -> None:
        self.scene, self.spectra, self.maps = scene, spectra, maps
        self.layering, self.classes, self.resolver = layering, classes, resolver
        self.materials, self.names, self.entries = materials, names, entries
        self.curves, self.part = curves, part
        self._index: dict[tuple[object, ...], int] = {}
        self._uvs: dict[tuple[int, int], np.ndarray] = {}  # per (mesh, slot), checked
        self._caps: dict[int, _Cap] = {}  # by table entry
        self._matt = False
        self._coat_notes: list[str] = []

    def notes(self) -> list[str]:
        """What the user should be told about the entries made."""
        matt = [MATT_MAPS_NOTE] if self._matt else []
        return (
            matt
            + self._coat_notes
            + [n for cap in self._caps.values() if (n := cap.note()) is not None]
        )

    def _whole(self, curve: Curve) -> Curve:
        """``curve`` over all its spectrum was measured on, whatever the run asks for."""
        whole = getattr(self.resolver, "whole", None)
        return curve if whole is None else whole(curve)

    def _peak(
        self,
        own: Curve,
        used: Curve,
        dirt: tuple[CompiledMaterial, float] | None,
        instance_id: int,
    ) -> float:
        """The largest reflectance the brightness map multiplies, over the whole measured range
        of its spectra, so that a surface is drawn alike whatever wavelengths a run has.
        ``own`` is the slot's spectrum, ``used`` the one the run draws it with (dirt mixed in),
        ``dirt`` the dirt's material and share."""
        whole = self._whole(own)
        if dirt is not None:
            material, amount = dirt
            curve = self._whole(self.spectra(material.material_id, instance_id, material.spectrum))
            values = np.minimum(curve.values * material.factor, 1.0)
            whole = mixed_curve(whole, Curve(curve.key, curve.wavelength_nm, values), amount)
        # and the run's own values: an estimate across a gap may lie outside the measured ones
        both = np.concatenate([whole.values, used.values])
        return float(both[np.isfinite(both)].max(initial=0.0))

    def entry(
        self, obj: SceneObject, object_id: str, slot: str, name: str, mesh: TriangleMesh
    ) -> int:
        """The table entry of the slot ``slot`` of ``obj``, whose material is ``name``."""
        scene, maps, layering = self.scene, self.maps, self.layering
        detail = slot_maps(scene, obj.detail)[slot]
        where = ("objects", object_id, "detail", slot)

        def refuse(message: str, *more: str) -> RenderError:
            return RenderError(f"slot {slot!r}: {message}", pointer=json_pointer([*where, *more]))

        number = mesh.slots.index(slot)
        if mesh.uvs is None:
            raise refuse("a map needs a mesh with texture coordinates; this one has none")
        if (id(mesh), number) not in self._uvs:
            faces = mesh.face_slot == number
            if mesh.face_uv is not None and not mesh.face_uv[faces].all():
                raise refuse(
                    "a map needs texture coordinates on every face of the slot; some of the "
                    "file's primitives with this material have none"
                )
            uvs = mesh.uvs[faces]
            if not np.isfinite(uvs).all() or np.abs(uvs).max(initial=0.0) > MAX_UV:
                raise refuse(f"its texture coordinates must be finite and at most {MAX_UV:g}")
            self._uvs[id(mesh), number] = uvs

        levels, second = {}, None
        for kind, chosen in detail.maps():
            try:
                levels[kind] = maps.levels(chosen.path, chosen.sha256)
            except RenderError as exc:
                raise refuse(str(exc), kind, "map") from exc
        if detail.mix is not None:
            second = detail.mix.material

        names_used = (name, second) if second is not None else (name,)
        if any(isinstance(scene.materials[n], LayeredMaterial) for n in names_used):
            raise refuse("a map needs materials with a 'reflectance', not layered ones")
        if any(isinstance(scene.materials[n], GlassMaterial | MetalMaterial) for n in names_used):
            raise refuse("a map needs materials with a 'reflectance', not glass or metal")
        own = [self.spectra(n, obj.instance_id) for n in names_used]
        through = getattr(self.resolver, "transmittance", None)
        if through is not None and any(through(c) is not None for c in own):
            raise refuse("a leaf spectrum (with a transmittance) cannot be mapped")

        curves_used = own
        dirt: tuple[CompiledMaterial, float] | None = None
        dirt_entry: tuple[CompiledSurface, tuple[int, ...]] | None = None
        if obj.dirt is not None and layering is not None:
            # two rows even when the dirt is of the slot's material: under a mix it still
            # covers its share of the second one
            compiled = layering.surface(obj.instance_id, slot, object_id=object_id).dirt_apart()
            rows = tuple(
                self.part(layering.materials[i], obj.instance_id) for i in compiled.indices
            )
            dirt_entry = (compiled, rows)
            dirt = (layering.materials[compiled.indices[1]], obj.dirt.amount)
            curves_used = [mixed_curve(c, self.curves[rows[1]], dirt[1]) for c in own]

        key = (
            names_used,
            tuple(c.key for c in curves_used),
            tuple((kind, chosen.sha256) for kind, chosen in detail.maps()),
            None if detail.brightness is None else detail.brightness.max_change,
            None
            if dirt_entry is None
            else (dirt_entry[1], dirt_entry[0].row_classes, obj.dirt and obj.dirt.amount),
        )
        if key not in self._index:
            made: Material
            factor = None
            if detail.brightness is not None:  # of the slot's own material only
                limit, sha256 = detail.brightness.max_change, detail.brightness.map.sha256
                peak = self._peak(own[0], curves_used[0], dirt, obj.instance_id)
                factors = brightness_factors(limit)
                factor = maps.texture(sha256, brightness_table(limit, peak))
                if peak > 0 and factors.max() * peak > 1:
                    cap = _Cap(json_pointer(where), name, factors, peak)
                    self._caps[len(self.materials)] = cap
            if detail.mix is not None:
                weight = maps.texture(detail.mix.map.sha256, MIX_TABLE)
                made = Mixture(curves_used[0], curves_used[1], weight, factor)
                self._matt = True
                if is_coated(self.scene, name):
                    note = (
                        f"material {name!r}: slots with a map that mixes in a second material "
                        "are drawn without the coat"
                    )
                    if note not in self._coat_notes:
                        self._coat_notes.append(note)
            else:
                assert factor is not None  # noqa: S101
                cover = 0.0 if dirt is None else dirt[1]
                made = opaque_surface(
                    self.scene, name, curves_used[0], self._coat_notes, cover=cover, scale=factor
                )
            self._index[key] = len(self.materials)
            self.materials.append(made)
            self.names.append((name, second) if second is not None else name)
            if dirt_entry is not None:
                compiled, rows = dirt_entry
                labels = [-1 if c is None else self.classes.index(c) for c in compiled.row_classes]
                surface = SurfaceEntry(
                    compiled,
                    np.array(rows, np.int64),
                    np.array(labels, np.int64),
                    mixed=True,
                    under_map=True,
                )
                self.entries.append((self._index[key], surface))
        entry = self._index[key]
        if entry in self._caps and (id(mesh), number) not in self._caps[entry].seen:
            # over every mesh that uses the entry
            self._caps[entry].seen.add((id(mesh), number))
            shade = levels["brightness"]
            on = covered(self._uvs[id(mesh), number], shade.shape)
            self._caps[entry].counts += np.bincount(shade[on], minlength=256)
        return entry
