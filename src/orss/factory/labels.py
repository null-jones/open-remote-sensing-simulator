"""The fixed labels of a dataset, and the vehicle annotations of one chip.

A run numbers its classes and materials per scene. A dataset needs the same numbers in every
chip: :data:`CLASSES` and :data:`SURFACES`, with :data:`NO_LABEL` where nothing is known.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from orss.errors import OrssError
from orss.render.assets import AssetFiles
from orss.render.camera import Camera
from orss.render.geometry import (
    TriangleMesh,
    box_mesh,
    cylinder_mesh,
    plane_mesh,
    sphere_mesh,
    transform_matrix,
)
from orss.render.meshio import load_mesh
from orss.render.scene import prism_mesh
from orss.scene import paving
from orss.scene.spec.models import (
    Box,
    Cylinder,
    ExtrudedPolygon,
    Mesh,
    Plane,
    SceneSpec,
    Sphere,
)
from orss.truth.instances import Instances, instance_statistics

__all__ = [
    "CLASSES",
    "INSTANCE_CLASSES",
    "MIN_VISIBLE_PX",
    "NO_LABEL",
    "SURFACES",
    "Silhouette",
    "VehicleLabel",
    "class_map",
    "ground_classes",
    "silhouettes",
    "surface_abundance",
    "surface_map",
    "uncompressed_rle",
    "vehicle_labels",
]

CLASSES = (
    "ground",
    "vegetation",
    "vehicle",
    "building",
    "tree",
    "shrub",
    "kerb",
    "island",
    "pole",
    "bench",
    "water",
    "road",
    "soil",
    "container",
    "ship",
    "crane",
    "truck",
    "tank",
    "other_object",
)
"""Class ids of ``mask_class``: the position in this tuple. ``ground`` is hard ground that is
no road (quays, yards, car parks), ``vegetation`` is grass and crops, ``vehicle`` cars, vans and
fork-lifts, ``truck`` trucks and trailers, ``tree`` trees and hedges."""

#: scene classes that are one of :data:`CLASSES` under another name
_ALIASES = {
    "lamp": "pole",
    "fence": "other_object",
    "barrier": "other_object",
    "pallet": "other_object",
}

INSTANCE_CLASSES = ("vehicle", "container", "ship", "crane", "truck")
"""Classes whose objects are annotated one by one; COCO category ids are the positions + 1."""

SURFACES = (
    "asphalt",
    "concrete",
    "paint",
    "grass",
    "soil",
    "foliage",
    "roof",
    "other",
    "water",
    "container",
)
"""Surface ids of ``mask_surface`` and the order of the abundance layers. ``paint`` is the paint
of markings, ``container`` the paint of a container's shell. New ones go to the end, so that old
ids keep their meaning."""

NO_LABEL = 255
MIN_VISIBLE_PX = 20
"""Vehicles with fewer visible pixels are marked ``iscrowd``."""

_SUPERSAMPLE = 4
_CELL_KEY = 1 << 32  # more cells than any picture and its surroundings are high
_MIX = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F))  # odd, so reversible
# Material names without the ``illustrative_`` prefix of hand-drawn spectra and the ``matte_``
# prefix of glass drawn by a map. Cracks, their sealant and oil lie on the pavement and count as
# it; grime does on the ground only. Recipes derive names by these beginnings, too.
_SURFACE_OF = {
    "asphalt": ("asphalt", "crack", "sealant", "oil", "block_grime", "repair", "far_road"),
    "concrete": ("concrete", "concrete_new", "footway_concrete", "slab_darker", "slab_dirtier",
                 "coping", "joint", "far_paving"),
    "paint": ("line_paint", "white_paint", "yellow_paint"),
    "grass": ("lawn", "grass_lush", "grass_thin", "grass_dry", "grass_leaf", "grass_herb", "thatch",
              "turf_pale", "turf_dark", "far_lush_field", "far_pasture_field",
              "far_stubble_field", "straw"),
    "soil": ("soil", "dirt", "far_ploughed_field", "far_gravel", "rut"),
    "foliage": ("leaves", "needles", "weeds", "hedge", "hedge_light"),
    "roof": ("roof", "membrane"),
    "other": ("aluminium", "bark", "brick", "car_black", "car_blue", "car_brown", "car_dirt",
              "car_green", "car_grey", "car_red", "car_silver", "car_white", "car_yellow",
              "fabric", "galvanised", "glass", "litter", "metal", "plastic", "rubber",
              "side_window", "windscreen"),
    "water": ("water", "water_edge"),
}  # fmt: skip
_BEGINNINGS = {
    "asphalt": ("asphalt_", "crack_"),
    "roof": ("roof_", "house_roof_", "home_roof_", "far_roof_", "sheet_"),
    "foliage": ("plant_",),
    "other": ("wall_", "house_wall_", "home_wall_"),
    "container": ("box_",),  # painted containers
}
# the families of map scenes' drawn surfaces (orss.scene.paving); paving brick and setts are
# 'other', as brick is
_SURFACE_OF_FAMILY = {
    "asphalt": "asphalt", "concrete": "concrete", "concrete_paver": "concrete",
    "brick_paver": "other", "cobble": "other", "soil": "soil", "loam": "soil",
}  # fmt: skip
_SURFACE_INDEX = {m: SURFACES.index(s) for s, names in _SURFACE_OF.items() for m in names}
_SURFACE_INDEX["grime"] = SURFACES.index("asphalt")  # on the ground; see surface_abundance


def surface_index(material: str) -> int:
    """The place in :data:`SURFACES` of a recipe material.

    Raises:
        OrssError: a material the dataset has no surface group for.
    """
    name = material.removeprefix("illustrative_").removeprefix("matte_")
    name = name.removesuffix("_coated")  # body paint under a clear coat is that paint
    if (family := paving.family_of(name)) in _SURFACE_OF_FAMILY:
        return SURFACES.index(_SURFACE_OF_FAMILY[family])
    if name in _SURFACE_INDEX:
        return _SURFACE_INDEX[name]
    for surface, beginnings in _BEGINNINGS.items():
        if name.startswith(beginnings):
            return SURFACES.index(surface)
    raise OrssError(f"material {material!r} has no surface group; add it to orss.factory.labels")


def class_map(mask: NDArray[Any], names: Mapping[str, str]) -> NDArray[np.uint8]:
    """A run's ``class_mask`` with the ids of :data:`CLASSES`; ``names`` is the run's table of
    id to name. Pixels below 0 (nothing seen) become :data:`NO_LABEL`.

    Raises:
        OrssError: a class that is not in :data:`CLASSES`.
    """
    out = np.full(mask.shape, NO_LABEL, np.uint8)
    for key, scene_name in names.items():
        name = _ALIASES.get(scene_name, scene_name)
        if name not in CLASSES:
            raise OrssError(f"class {name!r} is not one of the dataset's: {', '.join(CLASSES)}")
        out[mask == int(key)] = CLASSES.index(name)
    return out


def surface_abundance(
    abundance: NDArray[Any],
    materials: list[str],
    ground: NDArray[np.bool_],
    *,
    others: bool = False,
) -> NDArray[np.float32]:
    """``(rows, columns, len(SURFACES))``: the run's abundances ``(rows, columns, materials)``
    summed by surface group (fractions of the pixel). Grime counts as asphalt in ``ground``
    pixels and as ``other`` on objects. With ``others`` a material without a group is
    ``other`` (a saved scene names its materials as it likes); else it is refused."""
    out = np.zeros((*abundance.shape[:2], len(SURFACES)), np.float32)
    for i, material in enumerate(materials):
        if material.removeprefix("illustrative_") == "grime":
            out[:, :, SURFACES.index("asphalt")] += np.where(ground, abundance[:, :, i], 0)
            out[:, :, SURFACES.index("other")] += np.where(ground, 0, abundance[:, :, i])
        else:
            try:
                group = surface_index(material)
            except OrssError:
                if not others:
                    raise
                group = SURFACES.index("other")
            out[:, :, group] += abundance[:, :, i]
    return out


def surface_map(grouped: NDArray[np.float32]) -> NDArray[np.uint8]:
    """The surface group with the largest share of each pixel (the first of equals), or
    :data:`NO_LABEL` where nothing is seen."""
    out = np.argmax(grouped, axis=2).astype(np.uint8)
    out[grouped.sum(axis=2) <= 0] = NO_LABEL
    return out


@dataclass(frozen=True)
class Silhouette:
    """An object as the camera would see it with nothing in front of it, in pixels (not whole
    numbers: covered area). ``inside_px`` is the part within the image."""

    full_px: float
    inside_px: float


def _mesh(scene: SceneSpec, name: str, files: AssetFiles, loaded: dict[str, TriangleMesh]) -> Any:
    geometry = scene.objects[name].geometry
    size = np.ones(3)
    if isinstance(geometry, Box):
        return box_mesh(), np.array(geometry.size_m)
    if isinstance(geometry, Plane):
        return plane_mesh(), np.array([*geometry.size_m, 1.0])
    if isinstance(geometry, Sphere):
        return sphere_mesh(3), np.full(3, geometry.radius_m)
    if isinstance(geometry, Cylinder):
        r = geometry.radius_m
        return cylinder_mesh(), np.array([r, r, geometry.height_m])
    if isinstance(geometry, ExtrudedPolygon):
        return prism_mesh(geometry), size
    assert isinstance(geometry, Mesh)  # noqa: S101 - the last kind
    path = geometry.path
    if path not in loaded:
        folder = path.rpartition("/")[0]
        loaded[path] = load_mesh(
            files.read(path),
            path,
            lambda other: files.read(f"{folder}/{other}" if folder else other),
        )
    return loaded[path], size


def _area(filled: NDArray[np.bool_]) -> NDArray[np.float32]:
    """The area each filled cell stands for. Filling a polygon takes the cells its edges pass
    through whole, about half a cell too much along the outline, so edge cells count half."""
    padded = np.pad(filled, 1)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return np.where(filled, np.where(inner, 1.0, 0.5), 0.0).astype(np.float32)


def _cargo_of(
    scene: SceneSpec,
    files: AssetFiles,
    loaded: dict[str, TriangleMesh],
    ship: str,
    containers: list[tuple[int, tuple[float, float]]],
) -> list[int]:
    """The instance ids of the containers that stand on the ship called ``ship``: their places
    lie within the ship's length and width."""
    mesh, size = _mesh(scene, ship, files, loaded)
    matrix = transform_matrix(
        scene.objects[ship].transform.translation_m,
        scene.objects[ship].transform.rotation_deg,
        scene.objects[ship].transform.scale,
    )
    matrix[:, :3] *= size
    placed = mesh.vertices @ matrix[:, :3].T + matrix[:, 3]
    angle = np.radians(scene.objects[ship].transform.rotation_deg[2])
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    hull = placed[:, :2] @ turn.T
    low, high = hull.min(axis=0), hull.max(axis=0)
    found = []
    for instance, place in containers:
        at = turn @ np.array(place)
        if np.all((at >= low) & (at <= high)):
            found.append(instance)
    return found


def _distinct(triangles: NDArray[np.float64]) -> NDArray[np.int64]:
    """The triangles ``(n, 3, 2)``, none below 0, at whole cells, one of each that agree (in any
    order of their corners), as ``(m, 6)`` of x, y per corner. Most triangles of a detailed
    model are far smaller than a cell. Pillow draws a triangle from the whole parts of its
    corners, so the silhouette is that of all of them, but for a cell on its edge where the
    order of the corners tips it (none in 267 objects of two trial chips)."""
    cells = np.floor(triangles).astype(np.int64)  # as Pillow takes them
    keys = np.sort(cells[:, :, 0] * _CELL_KEY + cells[:, :, 1], axis=1)
    # one number for the three corners; two different triangles meet in it once in 2**64 / n**2
    mixed = keys.astype(np.uint64)
    hashed = mixed[:, 0] * _MIX[0] ^ mixed[:, 1] * _MIX[1] ^ mixed[:, 2]
    _, first = np.unique(hashed, return_index=True)
    found: NDArray[np.int64] = cells[first].reshape(-1, 6)
    return found


def silhouettes(
    scene: SceneSpec,
    assets_dir: Path,
    camera: Camera,
    instance_ids: list[int],
    with_them: Mapping[int, list[int]] | None = None,
) -> dict[int, Silhouette]:
    """The unobstructed silhouette of each instance: its triangles, placed as the scene places
    them, projected and filled (at 4 times the resolution, over an area that holds all of
    them, also where it lies outside the image).

    ``with_them`` names, by instance, more instances whose triangles belong to its silhouette.
    """
    files = AssetFiles(assets_dir)
    loaded: dict[str, TriangleMesh] = {}
    out = {}
    named: dict[int, list[tuple[str, Any]]] = {}
    for name, obj in scene.objects.items():
        if obj.instance_id is not None:
            named.setdefault(obj.instance_id, []).append((name, obj))
    for wanted in instance_ids:
        polygons = []
        together = [wanted, *((with_them or {}).get(wanted, []))]
        for name, obj in [entry for number in together for entry in named.get(number, [])]:
            mesh, size = _mesh(scene, name, files, loaded)
            t = obj.transform
            matrix = transform_matrix(t.translation_m, t.rotation_deg, t.scale)
            matrix[:, :3] *= size
            placed = mesh.vertices @ matrix[:, :3].T + matrix[:, 3]
            polygons.append(camera.project(placed)[0][mesh.faces])
        if not polygons:
            raise OrssError(f"the scene has no object with instance id {wanted}")
        triangles = np.concatenate(polygons) * _SUPERSAMPLE
        low = np.floor(triangles.min(axis=(0, 1))).astype(int)
        high = np.ceil(triangles.max(axis=(0, 1))).astype(int)
        canvas = Image.new("1", (int(high[0] - low[0]) + 1, int(high[1] - low[1]) + 1))
        draw = ImageDraw.Draw(canvas)
        for triangle in _distinct(triangles - low).tolist():
            draw.polygon(triangle, fill=1)
        covered = _area(np.asarray(canvas))
        x0, y0 = -low
        width, height = camera.cols * _SUPERSAMPLE, camera.rows * _SUPERSAMPLE
        inside = covered[max(y0, 0) : max(y0 + height, 0), max(x0, 0) : max(x0 + width, 0)]
        out[wanted] = Silhouette(
            float(covered.sum()) / _SUPERSAMPLE**2, float(inside.sum()) / _SUPERSAMPLE**2
        )
    return out


def ground_classes(
    classes: NDArray[np.uint8], surfaces: NDArray[np.uint8], ground: NDArray[np.bool_]
) -> NDArray[np.uint8]:
    """``classes`` with the ground object's pixels classed by what they show, not by what the
    recipe calls its ground: ``vegetation`` where the surface group (:func:`surface_map`) is
    grass or foliage, else ``ground``; ``water``, ``road`` and ``soil``, which a surface cannot
    tell, stay as the scene has them. Pixels of other objects and :data:`NO_LABEL` stay."""
    plants = np.isin(surfaces, [SURFACES.index("grass"), SURFACES.index("foliage")])
    kept = [CLASSES.index(c) for c in ("water", "road", "soil")]
    chosen = ground & (classes != NO_LABEL) & ~np.isin(classes, kept)
    out = classes.copy()
    out[chosen & plants] = CLASSES.index("vegetation")
    out[chosen & ~plants] = CLASSES.index("ground")
    return out


def uncompressed_rle(mask: NDArray[np.bool_]) -> dict[str, list[int]]:
    """COCO's uncompressed run lengths: column by column, starting with a run of zeros."""
    flat = np.concatenate([[False], mask.ravel(order="F")])
    changes = np.flatnonzero(np.diff(flat)) if flat.size > 1 else np.array([], int)
    edges = np.concatenate([[0], changes, [mask.size]])
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": np.diff(edges).tolist()}


@dataclass(frozen=True)
class VehicleLabel:
    """One object of :data:`INSTANCE_CLASSES` that the chip shows. ``visible_fraction`` is the
    visible pixels over the whole unobstructed silhouette, so it falls with cover by other objects
    and with the image edge; ``inside_fraction`` is the part of that silhouette within the image.
    A ship's silhouette and visible pixels include the containers that stand on it, which are
    part of what it carries, not cover; its box, mask and ``visible_px`` are its own pixels."""

    instance_id: int
    name: str
    bbox: tuple[int, int, int, int]
    segmentation: Mapping[str, list[int]]
    visible_px: int
    visible_fraction: float
    inside_fraction: float
    truncated: bool
    iscrowd: bool
    category: str = "vehicle"


def vehicle_labels(
    instance_mask: NDArray[Any],
    scene: SceneSpec,
    assets_dir: Path,
    camera: Camera,
    seen_instances: Instances | None = None,
) -> list[VehicleLabel]:
    """The objects of :data:`INSTANCE_CLASSES` (vehicles, trucks, containers, ships and cranes)
    with at least one visible pixel, by instance id. Objects outside the image, or wholly hidden,
    are not listed.

    ``seen_instances`` is :func:`~orss.truth.instances.instance_statistics` of the mask, if the
    caller has it already."""
    stats = instance_statistics(instance_mask) if seen_instances is None else seen_instances
    named = {
        obj.instance_id: name
        for name, obj in scene.objects.items()
        if obj.semantic_class in INSTANCE_CLASSES
    }
    present = [i for i in stats.ids.tolist() if i in named]
    files, loaded = AssetFiles(assets_dir), dict[str, TriangleMesh]()
    ships = [i for i in present if scene.objects[named[i]].semantic_class == "ship"]
    containers = [
        (o.instance_id, o.transform.translation_m[:2])
        for o in (scene.objects.values() if ships else ())
        if o.semantic_class == "container" and o.instance_id is not None
    ]
    cargo = {i: _cargo_of(scene, files, loaded, named[i], containers) for i in ships}
    found = silhouettes(scene, assets_dir, camera, present, cargo)
    out = []
    for instance in present:
        place = stats.place(instance)
        assert place is not None  # noqa: S101 - present are those seen
        x, y, w, h = stats.boxes[place].tolist()
        count = int(stats.counts[place])
        # a ship's own cargo is not cover: what shows of the ship and its boxes together
        seen = count + stats.pixels(cargo.get(instance, ()))
        whole = found[instance]
        inside = min(whole.inside_px / whole.full_px, 1.0)
        out.append(
            VehicleLabel(
                instance,
                named[instance],
                (x, y, w, h),
                stats.rle(place),
                count,
                round(min(seen / whole.full_px, 1.0), 4),
                round(inside, 4),
                inside < _WHOLE,
                count < MIN_VISIBLE_PX,
                scene.objects[named[instance]].semantic_class,
            )
        )
    return out


_WHOLE = 0.995
