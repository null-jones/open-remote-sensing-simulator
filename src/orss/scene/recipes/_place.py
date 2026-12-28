"""Placing a library's assets in a recipe's scene."""

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from orss.errors import InvalidRecipeParameterError, ModelsMissingError, RenderError
from orss.scene.recipes import roof_input
from orss.scene.recipes._common import FOLIAGE, Document, Materials, mm, stream
from orss.scene.recipes._roofs import roof_areas, roof_surface
from orss.scene.recipes.assets import Asset, AssetLibrary, MapFile, used_assets

_CLASS_ROLES = {
    "glass.windscreen": "windscreen",
    "glass.window": "glass",
    "polymer.rubber_tyre": "rubber",
    "polymer.pvc": "plastic",
    "metal.bare_aluminium": "aluminium",
    "metal.galvanised_steel": "galvanised",
    "metal.weathered_steel": "metal",
    "fabric.polyester": "fabric",
    "vegetation.leaf_broadleaf": "leaves",
    "vegetation.leaf_needle": "needles",
    "vegetation.leaf_grass": "grass_thin",
    "vegetation.bark": "bark",
    "concrete": "concrete",
    "wall.brick": "brick",
    "wall.concrete": "concrete",
    "wall.render": "concrete",
    "wall.timber_cladding": "bark",
    "wall.glass_curtain": "glass",
    "roof.bitumen_membrane": "membrane",
    "roof.metal_sheet": "galvanised",
    "roof.asphalt_shingle": "roof",
    "roof.clay_tile": "brick",
    "pavement.concrete_aged": "concrete",
    "rock.generic": "concrete",
    "fabric.cotton": "fabric",
    "paint.container": "car_white",
}
PAINT_VARIANTS = "paint.automotive.*"


def role_of(material_class: str, category: str = "") -> str:
    """The recipe's material for a material class of a manifest; bare metal if unknown. The
    windows of vehicles are tinted, those of anything else clear."""
    if category == "vehicles" and material_class.startswith("glass.window"):
        return "side_window"
    if material_class.startswith("paint.automotive."):
        colour = material_class.rsplit(".", 1)[1]
        return f"car_{colour}"
    for prefix, role in _CLASS_ROLES.items():
        if material_class == prefix or material_class.startswith(prefix + "."):
            return role
    return "metal"


_ROOF_CLASSES: Mapping[str, Literal["membrane", "metal"]] = {
    "roof.bitumen_membrane": "membrane",
    "roof.metal_sheet": "metal",
}


def roof_materials(
    asset: Asset,
    pixel_m: float,
    use: Materials,
    position: tuple[float, float, float],
    seed: int,
) -> dict[str, tuple[list[str], Document]]:
    """Procedural surfaces for an asset's roof slots that have no map, placed for an object at
    ``position`` with no turn: ``{material id: (slot names, surface)}``. A mesh that cannot be
    read, or a roof with no area large enough, keeps its plain material."""
    wanted: dict[Literal["membrane", "metal"], list[str]] = {}
    for slot in asset.slots:
        kind = _ROOF_CLASSES.get(slot.material_class)
        if kind and not (use.maps and slot.maps is not None):  # a map wins over the layers
            wanted.setdefault(kind, []).append(slot.name)
    if not wanted:
        return {}
    level = asset.level_for(pixel_m)
    path = asset.levels[level].path
    if asset.published and not path.is_file():
        if level not in asset.roofs:  # too large for the index to carry
            raise ModelsMissingError([asset.id], "to write this scene (its roof is read)")
        mesh = roof_input.decode(asset.roofs[level])
    else:
        try:
            read = roof_input.from_mesh(path.read_bytes(), path.name)
        except (OSError, RenderError):
            return {}
        if read is None:
            return {}
        mesh = read
    out = {}
    for kind, names in wanted.items():
        index = [i for i, name in enumerate(mesh.slots) if name in names]
        chosen = np.isin(mesh.face_slot, index)
        areas = roof_areas(mesh.vertices, mesh.faces[chosen], position, sloped=kind == "metal")
        if not areas:
            continue
        centres = mesh.vertices[mesh.faces[~chosen]].mean(axis=1)
        others = np.concatenate([centres, mesh.above]) + np.asarray(position)
        high = others[others[:, 2] > min(a.height_m for a in areas) + 0.4]
        units = sorted({(round(x / 3) * 3.0, round(y / 3) * 3.0) for x, y, _ in high})
        picked = stream(seed, "roof.units").permutation(len(units))[:8]
        out[f"{kind}_roof_surface"] = (
            names,
            roof_surface(kind, use, areas, seed, [units[i] for i in picked]),
        )
    return out


def mesh_object(
    asset: Asset,
    pixel_m: float,
    use: Materials,
    position: tuple[float, float, float],
    heading_deg: float,
    label: str,
    *,
    paint: str | None = None,
    scale: float = 1.0,
) -> Document:
    """A scene object for one asset. ``paint`` is the material role of the slots whose manifest
    allows any car paint; every other slot takes the material of its class."""
    slots = {}
    for slot in asset.slots:
        painted = paint is not None and PAINT_VARIANTS in slot.variants
        role = paint if painted and paint else role_of(slot.material_class, asset.draws_as)
        if painted and paint:
            slots[slot.name] = use.car_paint(role)
        else:
            slots[slot.name] = use.foliage(role) if role in FOLIAGE else use(role)
    transform: Document = {
        "translation_m": [mm(position[0]), mm(position[1]), mm(position[2])],
        "rotation_deg": [0.0, 0.0, round(heading_deg % 360.0, 2)],
    }
    if scale != 1.0:
        transform["scale"] = [round(scale, 3)] * 3
    entry: Document = {
        "geometry": {"type": "mesh", "path": asset.mesh_path(asset.level_for(pixel_m))},
        "transform": transform,
        "slots": slots,
        "semantic_class": label,
    }
    if use.maps and asset.missing_maps:
        raise InvalidRecipeParameterError(
            "maps",
            f"the library's asset {asset.id!r} lacks {', '.join(asset.missing_maps)}; get the "
            f"model from {asset.source_url or 'its source (see its ATTRIBUTION.md)'} and run "
            f"'orss-assets import <file> --spec imports/{asset.id}.yaml' in the asset "
            "repository, or give maps=false",
        )
    if use.maps and _maps_of(asset, use):
        entry["detail"] = asset.id
    return entry


def _maps_of(asset: Asset, use: Materials) -> Document:
    """The asset's set in the document's ``details``, made once for each model. This is the
    one place where a library's maps enter a scene."""
    if asset.id in use.details:
        return use.details[asset.id]

    def _named_map(chosen: MapFile) -> Document:
        digest, path = asset.map_reference(chosen, use.map_max_side)
        return {"path": path, "sha256": digest}

    found: Document = {}
    for slot in asset.slots:
        if slot.maps is None:
            continue
        maps = slot.maps
        item: Document = {}
        if use.glazed(role_of(slot.material_class, asset.draws_as)):
            continue  # glass reflects by its optical constants: nothing to map
        if maps.mix is not None:
            material = use.matte(role_of(maps.mix_class))
            item["mix"] = {"material": material, "map": _named_map(maps.mix)}
        if maps.brightness is not None:
            item["brightness"] = {"max_change": maps.limit, "map": _named_map(maps.brightness)}
        found[slot.name] = item
    if found:
        use.details[asset.id] = found
    return found


def _named(asset_id: str, name: str) -> bool:
    """Whether the words of ``name`` are whole words of the id, in a row: ``tree`` is in
    ``broadleaf_tree_small`` and not in ``street_lamp``."""
    return f"_{name}_" in f"_{asset_id}_"


def matching(
    library: AssetLibrary | None, pixel_m: float, category: str, *names: str
) -> list[Asset]:
    """The assets of ``category`` named by one of ``names`` whose shape suits the pixel."""
    if library is None:
        return []
    return [
        asset
        for asset_id, asset in sorted(library.assets.items())
        if asset.draws_as == category
        and (asset.kind in names if asset.plays else any(_named(asset_id, n) for n in names))
        and asset.suits(pixel_m)
    ]


NO_LIBRARY = "No asset library was used"
"""How the description of a document written without one begins its note on shapes."""


def shapes_note(library: AssetLibrary | None, *, plants: bool = True) -> str:
    """What the document says about its objects. ``plants``: trees are among them."""
    if library is None:
        if not plants:
            return f"{NO_LIBRARY}: vehicles are simple shapes and there are no trees."
        return f"{NO_LIBRARY}: vehicles and trees are simple shapes."
    return (
        "Mesh files and their surface maps lie beside this document in assets/; 'details: none' "
        "draws the scene without the maps. Sources are in the references."
    )


def stretch_note(
    objects: Mapping[str, Mapping[str, Any]], library: AssetLibrary | None, pixel_m: float
) -> list[str]:
    """A line naming the assets used at a finer pixel than their manifest says, if any."""
    if library is None:
        return []
    names = [a.id for a in used_assets({"objects": objects}, library).values()]
    below = sorted({i for i in names if library.assets[i].stretched(pixel_m)})
    if not below:
        return []
    return [f"Note: at {pixel_m} m these are used below their finest_pixel_m: {', '.join(below)}."]


def metadata(
    name: str, text: str, objects: Mapping[str, Mapping[str, Any]], library: AssetLibrary | None
) -> Document:
    """The document's metadata, with the attribution of the assets as references."""
    out: Document = {"name": name, "description": text}
    lines = [] if library is None else references(objects, library)
    if lines:
        out["references"] = lines
    return out


def references(objects: Mapping[str, Mapping[str, Any]], library: AssetLibrary) -> list[str]:
    """The attribution of every asset the objects use, one line each."""
    ids = sorted({a.id for a in used_assets({"objects": objects}, library).values()})
    lines = [library.assets[i].reference() for i in ids]
    if len(lines) > 50:  # the document holds 50 references
        lines = [*lines[:49], f"and {len(lines) - 49} more: see assets/*/*/ATTRIBUTION.md"]
    return lines


def road_label(asset: str) -> str:
    """The semantic class of a road or yard vehicle by its asset id: trucks and trailers apart
    from cars, vans, pickups and fork-lifts."""
    return "truck" if asset.startswith(("truck_", "trailer_")) else "vehicle"
