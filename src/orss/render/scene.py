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
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Protocol

import numpy as np

from orss.errors import OrssError, RenderError
from orss.materials.pack import MaterialPack
from orss.materials.runview import RunView
from orss.materials.sampling import SamplingOptions, draw_rows
from orss.materials.starter import load_starter_definition
from orss.render.assets import AssetFiles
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
from orss.render.intersect import MAX_FLATTENED_TRIANGLES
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
    Sphere,
    TabulatedSpectrum,
)
from orss.scene.spec.surfaces import LayeredMaterial
from orss.specs.issues import json_pointer

__all__ = [
    "PackResolver",
    "RenderScene",
    "SceneLabels",
    "SpectrumResolver",
    "build_scene",
    "compile_scene",
]

_DRAW_STREAM = 0x5DEC
#: farthest a sphere's facets may lie from the sphere when the pixel size is not given
SPHERE_ERROR_M = 0.005
#: farthest the facets lie, as a fraction of the radius, by subdivision level
SPHERE_RADIUS_ERROR = (0.146, 0.0379, 0.0096, 0.0024, 0.0006, 0.00015)
#: a mesh vertex farther than this from the origin is reported
FAR_VERTEX_M = 1.0e6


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
    #: ``{path relative to the scene's directory: SHA-256}`` of the bytes compiled
    files: Mapping[str, str] = field(default_factory=dict)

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

    def curve(self, material: str, instance_id: int) -> Curve:
        entry = self.scene.materials[material]
        if isinstance(entry, LayeredMaterial):
            raise RenderError(
                f"material {material!r} is a layered surface, which this renderer does not "
                "draw yet; give it one reflectance",
                pointer=json_pointer(["materials", material]),
            )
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


def sphere_level(radius_m: float, gsd_m: float | None = None) -> int:
    """How finely to divide the icosahedron for a sphere of ``radius_m``.

    The coarsest level whose facets stay within :data:`SPHERE_ERROR_M` (or a tenth of the
    pixel, with ``gsd_m``) of the sphere, between levels 2 (320 triangles, 0.95 per cent of the
    radius) and 5 (20480 triangles, 0.015 per cent). The facets' area equals the sphere's.
    """
    tolerance = SPHERE_ERROR_M if gsd_m is None else 0.1 * gsd_m
    for level in (2, 3, 4):
        if SPHERE_RADIUS_ERROR[level] * radius_m <= tolerance:
            return level
    return 5


def compile_scene(
    scene: SceneSpec,
    *,
    seed: int = 0,
    resolver: SpectrumResolver | None = None,
    assets_dir: Path | None = None,
    gsd_m: float | None = None,
) -> RenderScene:
    """Compile an expanded scene document.

    ``assets_dir`` is the scene document's directory (for mesh files). Expand ``scatter``
    entries first (:func:`orss.services.specs.crosscheck.expand_scene`). ``gsd_m``, the pixel
    on the ground, sets how finely spheres are divided (:func:`sphere_level`).

    The scene's ``files`` records what was read, ``issues`` what the user should be told.

    Raises:
        RenderError: something the renderer does not do, a file it cannot use, or more
            triangles than it can hold; ``pointer`` names the place in the document.
    """
    if scene.scatter:
        raise RenderError(
            "the scene has scatter entries: expand it first with "
            "orss.services.specs.crosscheck.expand_scene (or orss.scene.scatter.expand_scatter)"
        )
    spectra = _Spectra(scene, seed, resolver)
    assets = AssetFiles(assets_dir)
    loaded: dict[str, TriangleMesh] = {}
    notes: list[str] = []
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

    def read_mesh(object_id: str, path: str) -> TriangleMesh:
        if path not in loaded:
            parent = PurePosixPath(path).parent
            try:
                loaded[path] = load_mesh(
                    assets.read(path), path, lambda name: assets.read(str(parent / name))
                )
            except RenderError as exc:
                where = json_pointer(["objects", object_id, "geometry", "path"])
                raise RenderError(str(exc), pointer=where) from exc
        return loaded[path]

    def mesh(key: str, object_id: str, obj: SceneObject, level: int) -> int:
        if key not in mesh_index:
            mesh_index[key] = len(meshes)
            geometry = obj.geometry
            if isinstance(geometry, Box):
                meshes.append(box_mesh())
            elif isinstance(geometry, Plane):
                meshes.append(plane_mesh())
            elif isinstance(geometry, Sphere):
                meshes.append(sphere_mesh(level))
            elif isinstance(geometry, Cylinder):
                meshes.append(cylinder_mesh())
            else:
                meshes.append(read_mesh(object_id, geometry.path))
        return mesh_index[key]

    ground = material(scene.ground.material, 0)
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
        level = 0
        if isinstance(geometry, Sphere):
            level = sphere_level(geometry.radius_m * max(obj.transform.scale), gsd_m)
            key = f"sphere:{level}"
        index = mesh(key, object_id, obj, level)
        t = obj.transform
        matrix = transform_matrix(t.translation_m, t.rotation_deg, t.scale)
        matrix[:, :3] *= size
        if isinstance(geometry, Mesh):
            placed = meshes[index].vertices @ matrix[:, :3].T + matrix[:, 3]
            furthest = float(np.abs(placed).max())
            if furthest > FAR_VERTEX_M:
                notes.append(
                    f"{json_pointer(['objects', object_id, 'geometry', 'path'])}: a vertex lies "
                    f"{furthest:.3g} m from the scene's origin; check the mesh's units"
                )
        per_slot = []
        for slot in meshes[index].slots:
            chosen = (obj.slots or {}).get(slot) if slot is not None else None
            chosen = chosen or obj.material
            if chosen is None:
                what = "faces without a named material" if slot is None else f"slot {slot!r}"
                raise RenderError(f"object {object_id!r}: no material for its {what}")
            thin = isinstance(geometry, Plane | Mesh)
            per_slot.append(material(chosen, obj.instance_id, thin))
        instances.append(
            Instance(
                index,
                matrix,
                tuple(per_slot),
                obj.instance_id,
                classes.index(obj.semantic_class),
            )
        )
    triangles = sum(len(meshes[i.mesh].faces) for i in instances)
    if triangles > MAX_FLATTENED_TRIANGLES:
        raise RenderError(
            f"the objects add up to {triangles} triangles; the renderer holds at most "
            f"{MAX_FLATTENED_TRIANGLES}. Use fewer objects or meshes with fewer triangles",
            pointer="/objects",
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
    noted: dict[str, str] = getattr(resolver, "issues", {})
    used = {curve.key for curve in compiled.materials.curves}
    notes += [noted[key] for key in sorted(used & set(noted))]
    return replace(compiled, issues=tuple(notes), files=dict(assets.digests))
