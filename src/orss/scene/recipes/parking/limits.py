"""Keeping a scene inside what the renderer holds."""

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes._common import Document
from orss.scene.recipes.assets import Asset, AssetLibrary

MAX_TRIANGLES = 20_000_000
"""Triangles over all objects, counting every instance (``render.intersect``)."""


def within_triangles(objects: dict[str, Document], library: AssetLibrary | None) -> int:
    """Swap meshes for their coarser level, the heaviest first, until the scene fits; returns
    how many triangles the objects then have (by the manifests' counts).

    Raises:
        InvalidRecipeParameterError: the coarsest levels are still over the limit.
    """
    if library is None:
        return 0
    paths = {
        asset.mesh_path(level): (asset, level)
        for asset in library.assets.values()
        for level in asset.levels
    }
    meshes: dict[str, list[Document]] = {}
    for entry in objects.values():
        path = entry["geometry"].get("path")
        if path in paths:
            meshes.setdefault(path, []).append(entry)

    def held(path: str) -> int:
        asset, level = paths[path]
        return asset.levels[level].triangles * len(meshes[path])

    total = sum(held(path) for path in meshes)
    for path in sorted(meshes, key=lambda p: (-held(p), p)):
        if total <= MAX_TRIANGLES:
            break
        asset, level = paths[path]
        coarse = _coarser(asset, level)
        if coarse is None:
            continue
        total -= held(path) - asset.levels[coarse].triangles * len(meshes[path])
        for entry in meshes[path]:
            entry["geometry"]["path"] = asset.mesh_path(coarse)
    if total > MAX_TRIANGLES:
        raise InvalidRecipeParameterError(
            "bays", f"the models add up to {total} triangles, over {MAX_TRIANGLES}: ask for "
            "fewer bays or a lower occupancy"
        )  # fmt: skip
    return total


def _coarser(asset: Asset, level: str) -> str | None:
    if level != "L1" or "L0" not in asset.levels:
        return None
    return "L0" if asset.levels["L0"].triangles < asset.levels["L1"].triangles else None
