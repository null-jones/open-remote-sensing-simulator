"""Scene documents compiled into what the renderer traces.

:func:`compile_scene` takes an expanded :class:`~orss.scene.spec.SceneSpec` (no ``scatter``)
and a run seed; spectra of ``class`` materials (and of ``library`` materials with several ids)
are drawn here, per instance or per scene, from the seed, the material id and the instance id
only, so that a draw does not depend on the other objects. :func:`build_scene` takes meshes and
materials directly, for what the document format cannot say yet (leaves, textures, gloss).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from orss.errors import RenderError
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
from orss.render.materials import Curve, Lambertian, Material, MaterialTable, constant_curve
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
    """Where ``library`` and ``class`` spectra come from."""

    def spectrum(self, spectrum_id: str) -> Curve:
        """The reflectance of a library id."""
        ...

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        """One reflectance drawn from a class or a pool ``branch.*``."""
        ...


class PackResolver:
    """Spectra from a :class:`~orss.materials.pack.MaterialPack`, drawn uniformly in a class."""

    def __init__(self, pack: object) -> None:
        self.pack = pack

    def spectrum(self, spectrum_id: str) -> Curve:
        entry = self.pack.get(spectrum_id)  # type: ignore[attr-defined]
        return Curve(
            f"pack:{spectrum_id}",
            entry.spectrum.grid.wavelength_nm,
            np.clip(entry.spectrum.values, 0.0, 1.0),
        )

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        pack = self.pack
        if class_id.endswith(".*"):
            names = [c for c in pack.classes if c.startswith(class_id[:-1])]  # type: ignore[attr-defined]
            members = sorted({m for c in names for m in pack.members(c)})  # type: ignore[attr-defined]
        else:
            members = list(pack.members(class_id))  # type: ignore[attr-defined]
        if not members:
            raise RenderError(f"the material pack has no spectrum of class {class_id!r}")
        return self.spectrum(members[int(rng.integers(len(members)))])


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
    ground_material: int
    ground_class: int
    labels: SceneLabels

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
    material_names: Sequence[str] | None = None,
    classes: Sequence[str] = ("ground",),
    instance_names: dict[int, str] | None = None,
) -> RenderScene:
    """A scene from parts. Materials with the same name share a truth label."""
    names = list(material_names or [f"material_{i}" for i in range(len(materials))])
    if len(names) != len(materials):
        raise RenderError("give one material name for each material")
    used = [m for i in instances for m in i.materials] + [ground_material]
    if min(used) < 0 or max(used) >= len(materials):
        raise RenderError("a material index is out of range")
    if max([i.class_index for i in instances] + [ground_class]) >= len(classes):
        raise RenderError("a class index is out of range")
    labels = sorted(set(names))
    table = MaterialTable(list(materials))
    return RenderScene(
        tuple(meshes),
        tuple(instances),
        table,
        np.array([labels.index(n) for n in names], np.int64),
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
        source = self.scene.materials[material].reflectance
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
    material_index: dict[tuple[str, str], int] = {}

    def material(name: str, instance_id: int) -> int:
        curve = spectra.curve(name, instance_id)
        key = (name, curve.key)
        if key not in material_index:
            material_index[key] = len(materials)
            materials.append(Lambertian(curve))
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
            per_slot.append(material(chosen, obj.instance_id))
        instances.append(
            Instance(
                index,
                matrix,
                tuple(per_slot),
                obj.instance_id,
                classes.index(obj.semantic_class),
            )
        )
    return build_scene(
        meshes,
        instances,
        materials,
        ground_material=ground,
        ground_class=classes.index(scene.ground.semantic_class),
        material_names=names,
        classes=classes,
        instance_names={o.instance_id: k for k, o in scene.objects.items()},
    )
