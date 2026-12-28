"""Scene documents compiled into what the renderer traces.

:func:`compile_scene` takes an expanded :class:`~orss.scene.spec.SceneSpec` (no ``scatter``)
and a run seed; spectra of ``class`` materials (and of ``library`` materials with several ids)
are drawn here, per instance or per scene, from the seed, the material id and the instance id
only, so that a draw does not depend on the other objects. :func:`build_scene` takes meshes and
materials directly, for what the document format cannot say yet (leaves, textures, gloss).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Protocol

import numpy as np

from orss.errors import RenderError, SpecValidationError
from orss.geo import TerrainSurface
from orss.render import intersect
from orss.render.assets import AssetFiles
from orss.render.coat import opaque_surface
from orss.render.detail import MapFiles, texel_problem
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
from orss.render.mapped import MappedSlots
from orss.render.materials import (
    BiLambertian,
    Curve,
    Material,
    MaterialTable,
    Mixture,
    constant_curve,
)
from orss.render.meshio import load_mesh
from orss.render.water import Water, with_water
from orss.render.water_document import bottom_materials, check_above_water, compile_water
from orss.render.water_hulls import DryHulls, dry_hulls
from orss.scene.building import building_mesh
from orss.scene.drape import draped_mesh
from orss.scene.layered import CompiledMaterial, CompiledSurface, brightness_use
from orss.scene.layered import compile_scene as compile_surfaces
from orss.scene.placement import seat_scene
from orss.scene.plinth import plinth_mesh
from orss.scene.polygon import extrude, make_polygon
from orss.scene.smooth import specular_material
from orss.scene.spec.models import (
    Box,
    ClassSpectrum,
    ConstantSpectrum,
    Cylinder,
    ExtrudedPolygon,
    GlassMaterial,
    LibrarySpectrum,
    Mesh,
    MetalMaterial,
    Plane,
    SceneObject,
    SceneSpec,
    SpectrumSource,
    Sphere,
    TabulatedSpectrum,
    TerrainGround,
    slot_maps,
)
from orss.scene.spec.models import Material as DocumentMaterial
from orss.scene.spec.surfaces import LayeredMaterial
from orss.scene.surface.areas import InsideAreas
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue, json_pointer

__all__ = [
    "RenderScene",
    "SceneLabels",
    "SpectrumResolver",
    "build_scene",
    "compile_scene",
    "draw_spectrum",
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
    then rendered as two-sided leaves; solid primitives stay opaque. It may also have
    ``whole(reflectance: Curve) -> Curve``: the same spectrum over all it was measured on,
    whatever the run asks for, which is what caps a brightness map.
    """

    def spectrum(self, spectrum_id: str) -> Curve:
        """The reflectance of a library id."""
        ...

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        """One reflectance drawn from a class or a pool ``branch.*``."""
        ...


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
    #: ``{path relative to the scene's directory: SHA-256}`` of the bytes compiled
    files: Mapping[str, str] = field(default_factory=dict)
    #: the ground the objects were seated on, instead of the plane z = 0
    terrain: TerrainSurface | None = None
    #: a level water body over the plane (:func:`orss.render.water.with_water`)
    water: Water | None = None
    #: where floating things keep that water out (:mod:`orss.render.water_hulls`)
    dry: DryHulls | None = None

    def __post_init__(self) -> None:
        # a layer's material goes into surface_reflectance with its share alone, so a map on
        # it would change the radiance and not the label
        table = self.materials
        for number, entry in enumerate(self.layered.entries if self.layered else ()):
            if entry.under_map:
                continue  # the others of its materials are dirt
            for place, row in enumerate(entry.materials):
                maps = (
                    ("scale", table.scale_texture),
                    ("scale", table.tint_texture),
                    ("weight", table.mix_texture),
                )
                for what, ids in maps:
                    if ids[row] >= 0:
                        raise RenderError(
                            f"layered.entries[{number}].materials[{place}]: a {what} map is not "
                            "supported on the material of a layer; put the map on a slot with a "
                            "plain material"
                        )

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
    table = MaterialTable(list(materials), [first for first, _ in pairs])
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


def _per_instance(source: object) -> bool:
    return (isinstance(source, ClassSpectrum) and source.draw == "per_instance") or (
        isinstance(source, LibrarySpectrum) and len(source.spectrum_ids) > 1
    )


def draw_spectrum(
    material: str,
    source: object,
    *,
    seed: int = 0,
    resolver: SpectrumResolver | None = None,
    instance_id: int = -1,
) -> Curve:
    """The spectrum :func:`compile_scene` gives a material on an object, for code that must show
    or check the same one without compiling the scene.

    Args:
        material: the material's name (part of the random stream of a drawn spectrum).
        source: its ``reflectance``: constant, tabulated, ``class`` or ``library``.
        seed: the run's seed.
        resolver: gives ``class`` and ``library`` spectra.
        instance_id: the object's instance id, -1 for the ground. Only used when the
            spectrum is drawn per object (``draw: per_instance``, or several library ids).

    Returns:
        Reflectance (fraction) against wavelength (nm); constant sources have no wavelengths.

    Raises:
        RenderError: a ``class`` or ``library`` spectrum and no resolver.
    """
    if isinstance(source, ConstantSpectrum):
        return constant_curve(source.value)
    if isinstance(source, TabulatedSpectrum):
        digest = hashlib.sha256(
            np.array([source.wavelength_nm, source.values], np.float64).tobytes()
        ).hexdigest()
        return Curve(
            f"table:{digest[:16]}", np.array(source.wavelength_nm), np.array(source.values)
        )
    if resolver is None:
        raise RenderError(
            f"material {material!r} needs spectra from a material pack: pass a resolver "
            "(the run service does), or give a constant or tabulated reflectance"
        )
    drawn_for = instance_id if _per_instance(source) else -1
    entropy = [seed, _DRAW_STREAM, *_words(material), drawn_for + 1]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    if isinstance(source, ClassSpectrum):
        return resolver.draw(source.class_id, rng)
    if isinstance(source, LibrarySpectrum):
        chosen = source.spectrum_ids[int(rng.integers(len(source.spectrum_ids)))]
        return resolver.spectrum(chosen)
    raise RenderError(  # pragma: no cover - a new spectrum type in the scene spec
        f"material {material!r}: reflectance type {type(source).__name__} is not supported"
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
        return draw_spectrum(
            material, source, seed=self.seed, resolver=self.resolver, instance_id=instance_id
        )


def _has_layers(scene: SceneSpec) -> bool:
    """Whether anything the scene draws is a layered surface or has dirt."""
    used = {scene.ground.material, *bottom_materials(scene)}
    for obj in scene.objects.values():
        used.update((obj.slots or {}).values())
        used.update(m for m in (obj.material, obj.plinth_material) if m is not None)
        if obj.dirt is not None:
            return True
    return any(isinstance(scene.materials[name], LayeredMaterial) for name in used)


def _plinth_material(scene: SceneSpec, name: str) -> str:
    """The stated plinth material, else that of the object's walls; a part joined to a plinth by
    ``level_with`` or ``group`` without its own takes the one stated there."""
    obj = scene.objects[name]
    if obj.plinth_material is not None:
        return obj.plinth_material
    for other, item in scene.objects.items():
        joined = other == obj.level_with or (obj.group is not None and item.group == obj.group)
        if joined and item.plinth_material is not None:
            return item.plinth_material
    walls = (obj.slots or {}).get("walls") or obj.material
    assert walls is not None  # noqa: S101 - validation: material, or slots for every face
    return walls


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


def _map_uses(scene: SceneSpec) -> Iterator[tuple[str, str, str]]:
    """``(model, path, sha256)`` for every map of every object; the model is its mesh."""
    for obj in scene.objects.values():
        if not isinstance(obj.geometry, Mesh):
            continue
        for entry in slot_maps(scene, obj.detail).values():
            for _, chosen in entry.maps():
                yield obj.geometry.path, chosen.path, chosen.sha256


def prism_mesh(geometry: ExtrudedPolygon) -> TriangleMesh:
    """The mesh of an extruded polygon in its own frame, slots ``walls`` and ``roof``, and
    those its roof and facade add (:mod:`orss.scene.building`)."""
    if geometry.roof is not None or geometry.facade is not None:
        built = building_mesh(geometry)
        return TriangleMesh(
            built.vertices,
            built.faces,
            uvs=built.uvs_m,
            face_slot=built.face_slot,
            slots=built.slots,
        )
    prism = extrude(
        make_polygon(geometry.outer_m, geometry.holes_m), geometry.base_m, geometry.top_m
    )
    return TriangleMesh(
        prism.vertices,
        prism.faces,
        uvs=prism.uvs_m,
        face_slot=prism.face_slot,
        slots=("walls", "roof"),  # in the order of orss.scene.polygon.WALLS and ROOF
    )


def _floating(
    scene: SceneSpec, instances: Sequence[Instance]
) -> dict[str, list[tuple[int, np.ndarray]]]:
    """``{name: [(mesh, matrix)]}`` of the floating things: all objects of an ``instance_id``
    of which one floats, named by the group or the id of the first of them."""
    afloat = {obj.instance_id for obj in scene.objects.values() if obj.floating}
    found: dict[str, list[tuple[int, np.ndarray]]] = {}
    names: dict[int, str] = {}
    for (name, obj), instance in zip(scene.objects.items(), instances, strict=False):
        if obj.instance_id in afloat:
            thing = names.setdefault(obj.instance_id, obj.group or name)
            found.setdefault(thing, []).append((instance.mesh, instance.matrix))
    return found


def compile_scene(
    scene: SceneSpec,
    *,
    seed: int = 0,
    resolver: SpectrumResolver | None = None,
    assets_dir: Path | None = None,
    gsd_m: float | None = None,
    terrain: TerrainSurface | None = None,
) -> RenderScene:
    """Compile an expanded scene document.

    ``assets_dir`` is the scene document's directory (for mesh files). Expand ``scatter``
    entries first (:func:`orss.services.specs.crosscheck.expand_scene`). ``gsd_m``, the pixel
    on the ground, sets how finely spheres are divided (:func:`sphere_level`).

    A scene with terrain ground needs ``terrain``, from
    :func:`orss.scene.terrain.load_terrain`; its objects are seated on it
    (:func:`orss.scene.placement.seat_scene`) and the renderer takes the terrain from the
    compiled scene.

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
    if isinstance(scene.ground, TerrainGround) != (terrain is not None):
        raise RenderError(
            "a scene with terrain ground needs terrain=orss.scene.terrain.load_terrain(...), "
            "and a scene with flat ground takes none"
        )
    spectra = _Spectra(scene, seed, resolver)
    assets = AssetFiles(assets_dir)
    maps = MapFiles(assets)
    problem = texel_problem(assets, _map_uses(scene))
    if problem is not None:
        raise RenderError(problem, pointer="/objects")
    loaded: dict[str, TriangleMesh] = {}
    notes: list[str] = []
    heights = None if terrain is None else terrain.heights
    layering = compile_surfaces(scene, heights=heights) if _has_layers(scene) else None
    found = {o.semantic_class for o in scene.objects.values()} | {scene.ground.semantic_class}
    for compiled_surface in layering.surfaces if layering else ():
        found.update(c for c in compiled_surface.row_classes if c is not None)
    classes = sorted(found)
    meshes: list[TriangleMesh] = []
    mesh_index: dict[str, int] = {}
    materials: list[Material] = []
    names: list[str | tuple[str, str]] = []
    material_index: dict[tuple[str, str, bool], int] = {}

    def smooth(name: str) -> int | None:
        """The table entry of a material of glass or metal; None for any other."""
        entry = scene.materials.get(name)
        if not isinstance(entry, GlassMaterial | MetalMaterial):
            return None
        key = (name, "smooth", False)
        if key not in material_index:
            material_index[key] = len(materials)
            materials.append(specular_material(f"smooth:{name}", entry))
            names.append(name)
        return material_index[key]

    def facade_glass() -> int:
        """The table entry of the glass of ``facade.glass``."""
        key = ("", "facade_glass", False)
        if key not in material_index:
            name = "facade_glass"
            while name in scene.materials:
                name += "_"
            material_index[key] = len(materials)
            materials.append(specular_material(f"smooth:{name}", GlassMaterial(type="glass")))
            names.append(name)
        return material_index[key]

    def material(name: str, instance_id: int, thin: bool = False) -> int:
        found = smooth(name)
        if found is not None:
            return found
        curve = spectra.curve(name, instance_id)
        paired = getattr(resolver, "transmittance", None) if thin else None
        through = None if paired is None else paired(curve)
        key = (name, curve.key, through is not None)
        if key not in material_index:
            material_index[key] = len(materials)
            materials.append(
                opaque_surface(scene, name, curve, notes)
                if through is None
                else BiLambertian(curve, through)
            )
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
            elif isinstance(geometry, ExtrudedPolygon):
                meshes.append(prism_mesh(geometry))
            else:
                meshes.append(read_mesh(object_id, geometry.path))
        return mesh_index[key]

    marker_index: dict[tuple[int, tuple[int, ...]], int] = {}
    entries: list[tuple[int, SurfaceEntry]] = []  # (marker's table index, surface)

    curves: dict[int, Curve] = {}  # of the materials inside layered surfaces
    opaque: set[str] = set()  # leaf spectra on layered or dirty thin surfaces

    def part(found: CompiledMaterial, instance_id: int) -> int:
        """The table entry of one material of a layered surface: its spectrum times factor."""
        bare = smooth(found.material_id)
        if bare is not None:
            return bare
        curve = spectra.curve(found.material_id, instance_id, found.spectrum)
        if found.factor != 1.0:
            curve = _brightened(scene, found, curve)
        key = (found.material_id, curve.key, False)
        if key not in material_index:
            material_index[key] = len(materials)
            materials.append(opaque_surface(scene, found.material_id, curve, notes))
            names.append(found.material_id)
        # the entry may be one a plain use of the material made, which noted no curve
        curves[material_index[key]] = curve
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
        return surface_marker(name, compiled, instance_id, thin, dirty)

    def surface_marker(
        name: str, compiled: CompiledSurface, instance_id: int, thin: bool, dirty: bool
    ) -> int:
        """The marker of a layered or dirty surface."""
        assert layering is not None  # noqa: S101 - its surfaces
        rows = tuple(part(layering.materials[i], instance_id) for i in compiled.indices)
        through = getattr(resolver, "transmittance", None) if thin else None
        if through is not None and any(through(curves[row]) for row in rows if row in curves):
            opaque.add(name)
        key = (id(compiled), rows)
        if key not in marker_index:
            marker_index[key] = len(materials)
            # dirt on a plain material is the same everywhere: mix the reflectances once
            # instead of picking paint or dirt path by path
            mixed = dirty and not isinstance(scene.materials[name], LayeredMaterial)
            table = materials[rows[0]]
            if mixed and len(rows) == 2 and all(r in curves for r in rows):
                amount = float(compiled.weights(np.zeros((1, 2)))[1, 0])
                under = names[rows[0]]
                assert isinstance(under, str)  # noqa: S101 - a part has one material
                table = opaque_surface(
                    scene,
                    under,
                    curves[rows[0]],
                    notes,
                    cover=amount,
                    dirt=curves[rows[1]],
                )
            materials.append(table)
            names.append(names[rows[0]])
            labels = [-1 if c is None else classes.index(c) for c in compiled.row_classes]
            entry = SurfaceEntry(
                compiled, np.array(rows, np.int64), np.array(labels, np.int64), mixed
            )
            entries.append((marker_index[key], entry))
        return marker_index[key]

    mapped = MappedSlots(
        scene,
        spectra=spectra.curve,
        maps=maps,
        layering=layering,
        classes=classes,
        resolver=resolver,
        materials=materials,
        names=names,
        entries=entries,
        curves=curves,
        part=part,
    )
    ground = surface(scene.ground.material, 0)

    def bottom(name: str) -> int:
        """The table entry of a part of the water's bottom; layers as on the ground."""
        if name == scene.ground.material:
            return ground
        if layering is not None and name in layering.bottom:
            entry = scene.materials[name]
            if isinstance(entry, LayeredMaterial):
                found = layering.surfaces[layering.bottom[name]]
                return surface_marker(name, found, -1, False, False)
        return material(name, -1)

    floor = [bottom(name) for name in bottom_materials(scene)]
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
        elif isinstance(geometry, ExtrudedPolygon):
            key = f"polygon:{object_id}"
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
        detail = slot_maps(scene, obj.detail)
        unknown = sorted(set(detail) - set(meshes[index].slots))
        if unknown:
            raise RenderError(
                f"object {object_id!r}: the mesh has no material slot {unknown[0]!r}",
                pointer=json_pointer(["objects", object_id, "detail", unknown[0]]),
            )
        for slot in meshes[index].slots:
            chosen = (obj.slots or {}).get(slot) if slot is not None else None
            chosen = chosen or obj.material
            if chosen is None:
                what = "faces without a named material" if slot is None else f"slot {slot!r}"
                raise RenderError(f"object {object_id!r}: no material for its {what}")
            if (
                slot == "windows"
                and isinstance(geometry, ExtrudedPolygon)
                and geometry.facade is not None
                and geometry.facade.glass
            ):
                per_slot.append(facade_glass())
                continue
            if slot is not None and slot in detail:
                per_slot.append(mapped.entry(obj, object_id, slot, chosen, meshes[index]))
                continue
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
    if terrain is not None:
        bounds = {
            path: (tuple(m.vertices.min(axis=0)), tuple(m.vertices.max(axis=0)))
            for path, m in loaded.items()
        }
        seats = seat_scene(scene, terrain, bounds)
        instances = [
            replace(i, matrix=seats[name].apply(i.matrix))
            for name, i in zip(scene.objects, instances, strict=True)
        ]
        for number, (name, obj) in enumerate(scene.objects.items()):
            if seats[name].seat == "drape":
                meshes.append(draped_mesh(name, obj, terrain))
                instances[number] = replace(
                    instances[number], mesh=len(meshes) - 1, matrix=np.eye(3, 4)
                )
        plinths = []
        for instance, (name, obj) in zip(instances, scene.objects.items(), strict=True):
            if seats[name].seat != "plinth":
                continue
            base = plinth_mesh(name, obj, seats[name], bounds)
            if base is None:
                continue
            material_id = _plinth_material(scene, name)
            meshes.append(base)
            row = surface(material_id, obj.instance_id, "plinth", object_id=name)
            plinths.append(replace(instance, mesh=len(meshes) - 1, matrix=np.eye(3, 4),
                                   materials=(row,)))  # fmt: skip
        instances += plinths
    plan = intersect.plan_storage(
        [len(m.faces) for m in meshes],
        [i.mesh for i in instances],
        np.array([i.matrix[:, :3] for i in instances]).reshape(-1, 3, 3),
    )
    if plan.stored > intersect.MAX_STORED_TRIANGLES:
        raise RenderError(
            f"the objects need {plan.stored} triangles and placements to be stored "
            f"({plan.flat_triangles} triangles written out, {plan.shared_triangles} in repeated "
            f"meshes, {plan.placements} placements of those); the renderer holds at most "
            f"{intersect.MAX_STORED_TRIANGLES}. Use fewer different meshes, a coarser level of "
            "detail, or fewer objects",
            pointer="/objects",
        )
    dry, warnings = None, list[str]()
    if scene.water is not None:
        outline = None
        if scene.water.outline is not None:
            outline = InsideAreas([(a.outer_m, a.holes_m) for a in scene.water.outline.areas])
        things = _floating(scene, instances)
        dry, warnings = dry_hulls(meshes, things, scene.water.level_m, outline)
        check_above_water(
            scene.water,
            scene.objects,
            meshes,
            [(i.mesh, i.matrix) for i in instances[: len(scene.objects)]],
            dry,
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
    notes += mapped.notes()
    notes = list(dict.fromkeys(notes))  # one note however many slots it is about
    notes += [noted[key] for key in sorted(used & set(noted))]
    notes += [
        f"material {name!r} has a leaf spectrum on a layered or dirty surface, which is drawn "
        "opaque: its transmittance is left out"
        for name in sorted(opaque)
    ]
    files = dict(assets.digests)
    if terrain is not None and isinstance(scene.ground, TerrainGround):
        files[scene.ground.elevation.path] = terrain.source_sha256
    compiled = replace(compiled, issues=tuple(notes), files=files, terrain=terrain)
    if scene.water is None:
        return compiled
    compiled = replace(compiled, dry=dry, issues=(*compiled.issues, *warnings))
    return with_water(compiled, compile_water(scene.water, floor))
