"""Scene documents compiled into what the renderer traces.

:func:`compile_scene` takes an expanded :class:`~orss.scene.spec.SceneSpec` (no ``scatter``)
and a run seed; spectra of ``class`` materials (and of ``library`` materials with several ids)
are drawn here, per instance or per scene, from the seed, the material id and the instance id
only, so that a draw does not depend on the other objects. :func:`build_scene` takes meshes and
materials directly, for what the document format cannot say yet (leaves, textures, gloss).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from orss.errors import OrssError, RenderError, SpecValidationError
from orss.materials.pack import MaterialPack
from orss.materials.runview import RunView
from orss.materials.sampling import SamplingOptions, draw_rows
from orss.materials.starter import load_starter_definition
from orss.render.geometry import (
    Geometry,
    Instance,
    TriangleMesh,
    box_mesh,
    cylinder_mesh,
    plane_mesh,
    sphere_mesh,
    transform_matrix,
)
from orss.render.layered import MAX_LAYERED_LABELS, LayeredSurfaces, SurfaceEntry
from orss.render.materials import (
    BiLambertian,
    Curve,
    Lambertian,
    Material,
    MaterialTable,
    Mixture,
    constant_curve,
)
from orss.render.meshio import load_mesh
from orss.scene.layered import CompiledMaterial, brightness_use
from orss.scene.layered import compile_scene as compile_surfaces
from orss.scene.spec.models import (
    Box,
    ClassSpectrum,
    ConstantSpectrum,
    Cylinder,
    LibrarySpectrum,
    Mesh,
    Plane,
    SceneObject,
    SceneSpec,
    SpectrumSource,
    Sphere,
    TabulatedSpectrum,
)
from orss.scene.spec.models import Material as DocumentMaterial
from orss.scene.spec.surfaces import LayeredMaterial
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue, json_pointer

__all__ = [
    "PackResolver",
    "RenderScene",
    "SceneLabels",
    "SpectrumResolver",
    "build_scene",
    "compile_scene",
]

_DRAW_STREAM = 0x5DEC
MAX_MESH_BYTES = 512 * 2**20


class SpectrumResolver(Protocol):
    """Where ``library`` and ``class`` spectra come from.

    A resolver may also have ``transmittance(reflectance: Curve) -> Curve | None``: the
    transmittance of the same leaf. Planes and meshes (thin surfaces) with such a spectrum are
    then rendered as two-sided leaves; solid primitives stay opaque.
    """

    def spectrum(self, spectrum_id: str) -> Curve:
        """The reflectance of a library id."""
        ...

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        """One reflectance drawn from a class or a pool ``branch.*``."""
        ...


class PackResolver:
    """Spectra from a material pack, drawn as its sampler does (datasets balanced).

    Args:
        pack: a :class:`~orss.materials.pack.MaterialPack` or a
            :class:`~orss.materials.runview.RunView` of one (the way to choose the run's grid,
            needed wavelengths and gap filling).
        transmittance: the pack (or view) of leaf transmittances, for two-sided leaves.
        pairs: ``{reflectance id: transmittance id}``; default the starter pack's.
        needed_nm: for a pack, the range a spectrum must be measured over, normally the
            run's. Left out, :func:`~orss.render.setup.renderer_for_run` sets it to what the
            sensor's bands need; used any other way the resolver then refuses to draw.
        fill: the explicit gap fill of :meth:`~orss.materials.pack.MaterialPack.for_run`.
        options: :class:`~orss.materials.sampling.SamplingOptions` of the class draws.

    A pool ``branch.*`` picks one of its classes with equal chance, then a spectrum.
    """

    def __init__(
        self,
        pack: object,
        *,
        transmittance: object | None = None,
        pairs: Mapping[str, str] | None = None,
        needed_nm: tuple[float, float] | None = None,
        fill: str | None = None,
        options: SamplingOptions | None = None,
    ) -> None:
        for source in (pack, transmittance):
            if source is not None and not isinstance(source, MaterialPack | RunView):
                raise RenderError("PackResolver needs a MaterialPack or a RunView")
        self._sources = (pack, transmittance)
        self._fill = fill
        self._views: tuple[RunView, RunView | None] | None = None
        if pairs is None:
            pairs = load_starter_definition().leaf_pairs() if transmittance is not None else {}
        self.pairs = dict(pairs)
        self.options = options or SamplingOptions()
        #: what was done to a spectrum that the user should know, by spectrum id
        self.issues: dict[str, str] = {}
        if needed_nm is not None or not any(isinstance(s, MaterialPack) for s in self._sources):
            self.bind(needed_nm)

    @property
    def bound(self) -> bool:
        """Whether the run's wavelength range is known."""
        return self._views is not None

    def bind(self, needed_nm: tuple[float, float] | None) -> None:
        """Make the views of the packs for spectra measured over ``needed_nm``."""

        def view(source: object) -> RunView:
            if isinstance(source, RunView):
                return source
            if not isinstance(source, MaterialPack) or needed_nm is None:
                raise RenderError("PackResolver needs needed_nm=(first, last) for a MaterialPack")
            return source.for_run(source.grid, [needed_nm], fill=self._fill)

        reflectance, through = self._sources
        self._views = (view(reflectance), None if through is None else view(through))

    def _view(self) -> tuple[RunView, RunView | None]:
        if self._views is None:
            raise RenderError(
                "PackResolver does not know the run's wavelengths: pass needed_nm=(first, "
                "last) in nm, or a RunView, or use renderer_for_run"
            )
        return self._views

    @property
    def view(self) -> RunView:
        """The reflectance spectra usable in this run."""
        return self._view()[0]

    @property
    def leaves(self) -> RunView | None:
        """The leaf transmittances usable in this run."""
        return self._view()[1]

    def _curve(self, view: RunView, spectrum_id: str, limit: np.ndarray | None = None) -> Curve:
        try:
            found = view.get(spectrum_id)
        except (KeyError, OrssError) as error:
            raise RenderError(
                f"spectrum {spectrum_id!r} is not in the pack, or is not measured over the "
                f"run's wavelengths: {error}"
            ) from error
        # measurement noise leaves some values slightly negative
        values = np.clip(np.array(found.values, np.float64), 0.0, 1.0)
        if limit is not None:
            excess = np.nan_to_num(values + limit) - 1.0
            if excess.max(initial=0.0) > 1e-6:
                worst = int(np.argmax(excess))
                self.issues[spectrum_id] = (
                    f"leaf transmittance {spectrum_id!r} and its reflectance sum to "
                    f"{1 + excess[worst]:.4f} at {view.grid.wavelength_nm[worst]:g} nm; the "
                    f"transmittance was lowered to 1 - reflectance where they exceed 1"
                )
                values = np.where(excess > 0, 1.0 - limit, values)
        return Curve(spectrum_id, view.grid.wavelength_nm, values)

    def spectrum(self, spectrum_id: str) -> Curve:
        """The reflectance of a library id."""
        return self._curve(self.view, spectrum_id)

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        """One reflectance of a class or pool."""
        if class_id.endswith(".*"):
            names = sorted(c for c in self.view.classes if c.startswith(class_id[:-1]))
            if not names:
                raise RenderError(f"the material pack has no class under {class_id!r}")
            class_id = names[int(rng.integers(len(names)))]
        row = int(draw_rows(self.view, class_id, rng, 1, self.options)[0])
        return self.spectrum(self.view.spectrum(row).record.spectrum_id)

    def transmittance(self, reflectance: Curve) -> Curve | None:
        """The transmittance measured on the same leaf, or ``None``."""
        paired = self.pairs.get(reflectance.key)
        if self.leaves is None or paired is None:
            return None
        limit = np.interp(
            self.leaves.grid.wavelength_nm,
            reflectance.wavelength_nm if reflectance.wavelength_nm is not None else [0.0],
            np.nan_to_num(reflectance.values),
        )
        return self._curve(self.leaves, paired, limit)


@dataclass(frozen=True)
class SceneLabels:
    """What the numbers in the truth layers stand for."""

    materials: tuple[str, ...]  # material_id values and the abundance axis
    classes: tuple[str, ...]  # class_id values and the class abundance axis
    instances: dict[int, str]  # instance_id -> object id (0 is the ground)
    spectra: tuple[str, ...]  # the spectrum behind each symbol


@dataclass(frozen=True, eq=False)
class RenderScene:
    """A compiled scene, independent of camera, sun and wavelengths."""

    meshes: tuple[TriangleMesh, ...]
    instances: tuple[Instance, ...]
    materials: MaterialTable
    material_name: np.ndarray  # index into labels.materials of each table entry
    second_name: np.ndarray  # that of a mixture's second component (else the same)
    ground_material: int
    ground_class: int
    labels: SceneLabels
    #: what was done to the inputs that the user should know
    issues: tuple[str, ...] = ()
    #: the layered surfaces behind some entries of the material table
    layered: LayeredSurfaces | None = None

    def geometry(self, origin_m: np.ndarray) -> Geometry:
        """The packed geometry relative to ``origin_m``."""
        return Geometry(self.meshes, self.instances, origin_m)


def build_scene(
    meshes: Sequence[TriangleMesh],
    instances: Sequence[Instance],
    materials: Sequence[Material],
    *,
    ground_material: int,
    ground_class: int = 0,
    material_names: Sequence[str | tuple[str, str]] | None = None,
    classes: Sequence[str] = ("ground",),
    instance_names: dict[int, str] | None = None,
) -> RenderScene:
    """A scene from parts. Materials with the same name share a truth label.

    A :class:`~orss.render.materials.Mixture` may be named by a pair: the abundance truth is
    then split between the two names by the weight at each point.
    """
    names = list(material_names or [f"material_{i}" for i in range(len(materials))])
    if len(names) != len(materials):
        raise RenderError("give one material name for each material")
    used = [m for i in instances for m in i.materials] + [ground_material]
    if min(used) < 0 or max(used) >= len(materials):
        raise RenderError("a material index is out of range")
    if max([i.class_index for i in instances] + [ground_class]) >= len(classes):
        raise RenderError("a class index is out of range")
    pairs = [(n, n) if isinstance(n, str) else n for n in names]
    for material, (first, second) in zip(materials, pairs, strict=True):
        if first != second and not isinstance(material, Mixture):
            raise RenderError("only a Mixture may have two names")
    labels = sorted({n for pair in pairs for n in pair})
    table = MaterialTable(list(materials))
    return RenderScene(
        tuple(meshes),
        tuple(instances),
        table,
        np.array([labels.index(a) for a, _ in pairs], np.int64),
        np.array([labels.index(b) for _, b in pairs], np.int64),
        ground_material,
        ground_class,
        SceneLabels(
            tuple(labels),
            tuple(classes),
            {0: "ground", **(instance_names or {})},
            tuple(c.key for c in table.curves),
        ),
    )


def _words(text: str) -> list[int]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]


class _Spectra:
    def __init__(self, scene: SceneSpec, seed: int, resolver: SpectrumResolver | None) -> None:
        self.scene, self.seed, self.resolver = scene, seed, resolver
        self.cache: dict[tuple[str, int], Curve] = {}

    def curve(self, material: str, instance_id: int, source: SpectrumSource | None = None) -> Curve:
        if source is None:
            entry = self.scene.materials[material]
            assert isinstance(entry, DocumentMaterial)  # noqa: S101 - layered ones go by part
            source = entry.reflectance
        drawn_per_instance = (
            isinstance(source, ClassSpectrum) and source.draw == "per_instance"
        ) or (isinstance(source, LibrarySpectrum) and len(source.spectrum_ids) > 1)
        if not drawn_per_instance:
            instance_id = -1
        key = (material, instance_id)
        if key not in self.cache:
            self.cache[key] = self._make(material, source, instance_id)
        return self.cache[key]

    def _make(self, material: str, source: object, instance_id: int) -> Curve:
        if isinstance(source, ConstantSpectrum):
            return constant_curve(source.value)
        if isinstance(source, TabulatedSpectrum):
            digest = hashlib.sha256(
                np.array([source.wavelength_nm, source.values], np.float64).tobytes()
            ).hexdigest()
            return Curve(
                f"table:{digest[:16]}",
                np.array(source.wavelength_nm),
                np.array(source.values),
            )
        if self.resolver is None:
            raise RenderError(
                f"material {material!r} needs spectra from a material pack: pass a resolver "
                "(for example PackResolver(pack)), or give a constant or tabulated reflectance"
            )
        entropy = [self.seed, _DRAW_STREAM, *_words(material), instance_id + 1]
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        if isinstance(source, ClassSpectrum):
            return self.resolver.draw(source.class_id, rng)
        if isinstance(source, LibrarySpectrum):
            chosen = source.spectrum_ids[int(rng.integers(len(source.spectrum_ids)))]
            return self.resolver.spectrum(chosen)
        raise RenderError(  # pragma: no cover - a new spectrum type in the scene spec
            f"material {material!r}: reflectance type {type(source).__name__} is not supported"
        )


def _has_layers(scene: SceneSpec) -> bool:
    """Whether anything the scene draws is a layered surface or has dirt."""
    used = {scene.ground.material}
    for obj in scene.objects.values():
        used.update((obj.slots or {}).values())
        if obj.material is not None:
            used.add(obj.material)
        if obj.dirt is not None:
            return True
    return any(isinstance(scene.materials[name], LayeredMaterial) for name in used)


def _mixed(paint: Curve, dirt: Curve, amount: float) -> Curve:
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


def _brightened(scene: SceneSpec, found: CompiledMaterial, curve: Curve) -> Curve:
    """``curve`` times the brightness factor, refused if that exceeds 1 anywhere."""
    values = curve.values * found.factor
    peak = float(np.nanmax(values, initial=0.0))
    if peak > 1.0 + 1e-9:
        where, cv = brightness_use(scene, found.material_id, found.factor)
        raise SpecValidationError(
            [
                Issue(
                    "scene",
                    json_pointer([*where, "brightness", "cv"]),
                    IssueCode.OUT_OF_RANGE,
                    f"material {found.material_id!r} in {_part_name(where)} of surface "
                    f"{where[1]!r} is made {found.factor:.3f} times brighter for brightness "
                    f"cv {cv}, which takes its reflectance to {peak:.3f}; it cannot exceed 1: "
                    f"lower cv to at most {_largest_cv(curve):.3f}",
                    cv,
                )
            ]
        )
    return Curve(f"{curve.key}*{found.factor!r}", curve.wavelength_nm, np.minimum(values, 1.0))


def _part_name(path: Sequence[str | int]) -> str:
    return "the base" if path[2] == "base" else f"layer {path[3]}"


def _largest_cv(curve: Curve) -> float:
    peak = float(np.nanmax(curve.values))
    return max((1.0 / peak - 1.0) / float(np.sqrt(3.0)), 0.0)


class _Assets:
    """Mesh files under the scene's directory, each read once."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = None if directory is None else Path(directory).resolve()
        self.meshes: dict[str, TriangleMesh] = {}

    def read(self, relative: str) -> bytes:
        if self.directory is None:
            raise RenderError(f"pass assets_dir: the scene refers to the file {relative!r}")
        path = (self.directory / relative).resolve()
        if not path.is_relative_to(self.directory):
            raise RenderError(f"{relative!r} leads outside the scene's directory")
        if not path.is_file():
            raise RenderError(f"there is no file {relative!r} in {self.directory}")
        if path.stat().st_size > MAX_MESH_BYTES:
            raise RenderError(f"{relative!r} is larger than {MAX_MESH_BYTES} bytes")
        return path.read_bytes()

    def mesh(self, relative: str) -> TriangleMesh:
        if relative not in self.meshes:
            parent = Path(relative).parent
            self.meshes[relative] = load_mesh(
                self.read(relative), relative, lambda name: self.read(str(parent / name))
            )
        return self.meshes[relative]


def compile_scene(
    scene: SceneSpec,
    *,
    seed: int = 0,
    resolver: SpectrumResolver | None = None,
    assets_dir: Path | None = None,
) -> RenderScene:
    """Compile an expanded scene document.

    ``assets_dir`` is the scene document's directory (for mesh files). Expand ``scatter``
    entries first (:func:`orss.services.specs.crosscheck.expand_scene`).
    """
    if scene.scatter:
        raise RenderError(
            "the scene has scatter entries: expand it first with "
            "orss.services.specs.crosscheck.expand_scene (or orss.scene.scatter.expand_scatter)"
        )
    spectra = _Spectra(scene, seed, resolver)
    assets = _Assets(assets_dir)
    classes = sorted(
        {o.semantic_class for o in scene.objects.values()} | {scene.ground.semantic_class}
    )
    meshes: list[TriangleMesh] = []
    mesh_index: dict[str, int] = {}
    materials: list[Material] = []
    names: list[str] = []
    material_index: dict[tuple[str, str, bool], int] = {}

    def material(name: str, instance_id: int, thin: bool = False) -> int:
        curve = spectra.curve(name, instance_id)
        paired = getattr(resolver, "transmittance", None) if thin else None
        through = None if paired is None else paired(curve)
        key = (name, curve.key, through is not None)
        if key not in material_index:
            material_index[key] = len(materials)
            materials.append(Lambertian(curve) if through is None else BiLambertian(curve, through))
            names.append(name)
        return material_index[key]

    def mesh(key: str, obj: SceneObject) -> int:
        if key not in mesh_index:
            mesh_index[key] = len(meshes)
            geometry = obj.geometry
            if isinstance(geometry, Box):
                meshes.append(box_mesh())
            elif isinstance(geometry, Plane):
                meshes.append(plane_mesh())
            elif isinstance(geometry, Sphere):
                meshes.append(sphere_mesh())
            elif isinstance(geometry, Cylinder):
                meshes.append(cylinder_mesh())
            else:
                meshes.append(assets.mesh(geometry.path))
        return mesh_index[key]

    layering = compile_surfaces(scene) if _has_layers(scene) else None
    marker_index: dict[tuple[int, tuple[int, ...]], int] = {}
    entries: list[tuple[int, SurfaceEntry]] = []  # (marker's table index, surface)

    curves: dict[int, Curve] = {}  # of the materials inside layered surfaces
    opaque: set[str] = set()  # leaf spectra on layered or dirty thin surfaces

    def part(found: CompiledMaterial, instance_id: int) -> int:
        """The table entry of one material of a layered surface: its spectrum times factor."""
        curve = spectra.curve(found.material_id, instance_id, found.spectrum)
        if found.factor != 1.0:
            curve = _brightened(scene, found, curve)
        key = (found.material_id, curve.key, False)
        if key not in material_index:
            material_index[key] = len(materials)
            curves[material_index[key]] = curve
            materials.append(Lambertian(curve))
            names.append(found.material_id)
        return material_index[key]

    def surface(
        name: str,
        instance_id: int,
        slot: str | None = None,
        thin: bool = False,
        dirty: bool = False,
        object_id: str | None = None,
    ) -> int:
        """The table entry for a material of the ground or of an object's slot: the material
        itself, or the marker of its layers and dirt."""
        if layering is None or not (dirty or isinstance(scene.materials[name], LayeredMaterial)):
            return material(name, instance_id, thin)  # a plain one, leaves included
        # by object: the members of a group share an instance id but not their surfaces
        compiled = layering.surface(instance_id, slot, object_id=object_id)
        rows = tuple(part(layering.materials[i], instance_id) for i in compiled.indices)
        through = getattr(resolver, "transmittance", None) if thin else None
        if through is not None and any(through(curves[row]) for row in rows):
            opaque.add(name)
        key = (id(compiled), rows)
        if key not in marker_index:
            marker_index[key] = len(materials)
            # dirt on a plain material is the same everywhere: mix the reflectances once
            # instead of picking paint or dirt path by path
            mixed = dirty and not isinstance(scene.materials[name], LayeredMaterial)
            table = materials[rows[0]]
            if mixed and len(rows) == 2:
                amount = float(compiled.weights(np.zeros((1, 2)))[1, 0])
                table = Lambertian(_mixed(curves[rows[0]], curves[rows[1]], amount))
            materials.append(table)
            names.append(names[rows[0]])
            entry = SurfaceEntry(compiled, np.array(rows, np.int64), mixed)
            entries.append((marker_index[key], entry))
        return marker_index[key]

    ground = surface(scene.ground.material, 0)
    instances: list[Instance] = []
    for object_id, obj in scene.objects.items():
        geometry = obj.geometry
        size = np.ones(3)
        key: str = geometry.type
        if isinstance(geometry, Box):
            size = np.array(geometry.size_m)
        elif isinstance(geometry, Plane):
            size = np.array([*geometry.size_m, 1.0])
        elif isinstance(geometry, Sphere):
            size = np.full(3, geometry.radius_m)
        elif isinstance(geometry, Cylinder):
            size = np.array([geometry.radius_m, geometry.radius_m, geometry.height_m])
        elif isinstance(geometry, Mesh):
            key = f"mesh:{geometry.path}"
        index = mesh(key, obj)
        t = obj.transform
        matrix = transform_matrix(t.translation_m, t.rotation_deg, t.scale)
        matrix[:, :3] *= size
        per_slot = []
        for slot in meshes[index].slots:
            chosen = (obj.slots or {}).get(slot) if slot is not None else None
            chosen = chosen or obj.material
            if chosen is None:
                what = "faces without a named material" if slot is None else f"slot {slot!r}"
                raise RenderError(f"object {object_id!r}: no material for its {what}")
            thin = isinstance(geometry, Plane | Mesh)
            dirty = obj.dirt is not None
            per_slot.append(surface(chosen, obj.instance_id, slot, thin, dirty, object_id))
        instances.append(
            Instance(
                index,
                matrix,
                tuple(per_slot),
                obj.instance_id,
                classes.index(obj.semantic_class),
            )
        )
    compiled = build_scene(
        meshes,
        instances,
        materials,
        ground_material=ground,
        ground_class=classes.index(scene.ground.semantic_class),
        material_names=names,
        classes=classes,
        instance_names={o.instance_id: k for k, o in scene.objects.items()},
    )
    if entries:
        if len(compiled.labels.materials) > MAX_LAYERED_LABELS:
            raise RenderError(
                f"the scene has {len(compiled.labels.materials)} material labels; with "
                f"layered surfaces or dirt at most {MAX_LAYERED_LABELS} are kept in the "
                "abundance truth: use fewer materials"
            )
        entry_of = np.full(len(materials), -1, np.int64)
        for number, (marker, _) in enumerate(entries):
            entry_of[marker] = number
        compiled = replace(
            compiled, layered=LayeredSurfaces(entry_of, tuple(e for _, e in entries))
        )
    noted: dict[str, str] = getattr(resolver, "issues", {})
    used = {curve.key for curve in compiled.materials.curves}
    issues = [noted[key] for key in sorted(used & set(noted))]
    issues += [
        f"material {name!r} has a leaf spectrum on a layered or dirty surface, which is drawn "
        "opaque: its transmittance is left out"
        for name in sorted(opaque)
    ]
    return replace(compiled, issues=tuple(issues))
