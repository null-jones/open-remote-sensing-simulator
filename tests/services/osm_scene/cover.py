"""Cover counted from above on a built scene: its expanded copies over its painted ground."""

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from orss.render.meshio import load_mesh
from orss.scene.scatter import expand_scatter
from orss.scene.spec.models import SceneSpec
from orss.services.osm_scene import BuiltScene, geometry
from orss.services.osm_scene.unmapped import Raster

Bounds = tuple[tuple[float, float, float], tuple[float, float, float]]
_LEAFY = ("tree", "shrub")


@lru_cache(maxsize=16)
def _mesh(path: str) -> tuple[npt.NDArray[np.float64], Bounds]:
    """Points spread over the triangles of a mesh, seen from above, and its bounds."""
    mesh = load_mesh(Path(path).read_bytes(), Path(path).name)
    corners = mesh.vertices[mesh.faces]
    area = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    rng = np.random.default_rng(1)
    chosen = rng.choice(len(corners), 400_000, p=area / area.sum())
    u, v = rng.random((2, len(chosen)))
    root = np.sqrt(u)
    points = (
        (1 - root)[:, None] * corners[chosen, 0]
        + (root * (1 - v))[:, None] * corners[chosen, 1]
        + (root * v)[:, None] * corners[chosen, 2]
    )
    bounds = (tuple(mesh.vertices.min(0).tolist()), tuple(mesh.vertices.max(0).tolist()))
    return points[:, :2], bounds  # type: ignore[return-value]


def expanded(built: BuiltScene, root: Path | None = None) -> dict[str, Any]:
    """Every object of the scene, scatter copies included, by name. ``root`` is the asset
    library the meshes are read from."""
    scene = SceneSpec.model_validate(built.document)
    bounds = {}
    if root is not None:
        for entry in built.document.get("scatter", {}).values():
            for choice in entry["choices"]:
                if choice["geometry"]["type"] == "mesh":
                    path = choice["geometry"]["path"]
                    bounds[path] = _mesh(str(_file(root, path)))[1]
    return dict(expand_scatter(scene, bounds).objects)


def _file(root: Path, path: str) -> Path:
    _, category, asset, name = path.split("/")
    return root / category / asset.split(".")[0] / "third_party" / name


def crowns(built: BuiltScene, raster: Raster, root: Path | None = None) -> npt.NDArray[np.bool_]:
    """The cells under a tree, shrub or hedge."""
    found = np.zeros((raster.rows, raster.columns), bool)
    for entry in expanded(built, root).values():
        if entry.semantic_class not in _LEAFY:
            continue
        shape = entry.geometry
        if shape.type == "extruded_polygon":
            i, j, cells = raster.polygon([shape.outer_m])
            found[i, j] |= cells
            continue
        x, y, _ = entry.transform.translation_m
        scale = entry.transform.scale[0]
        if shape.type == "sphere":
            radius = shape.radius_m * scale
            i, j, gx, gy = raster.window((x - radius, y - radius, x + radius, y + radius))
            found[i, j] |= np.hypot(gx - x, gy - y) <= radius
        elif shape.type == "mesh":
            assert root is not None
            points = _mesh(str(_file(root, shape.path)))[0] * scale
            turn = math.radians(entry.transform.rotation_deg[2])
            c, s = math.cos(turn), math.sin(turn)
            px = x + c * points[:, 0] - s * points[:, 1]
            py = y + s * points[:, 0] + c * points[:, 1]
            column = np.floor((px - raster.x0) / raster.cell_m).astype(np.int64)
            row = np.floor((py - raster.y0) / raster.cell_m).astype(np.int64)
            keep = (column >= 0) & (column < raster.columns) & (row >= 0) & (row < raster.rows)
            found[row[keep], column[keep]] = True
    return found


def green(built: BuiltScene, raster: Raster, root: Path | None = None) -> npt.NDArray[np.float64]:
    """Vegetation seen from above, 0 to 1 a cell: painted lawn and pasture by their share of the
    mix, the floor of a wood not counted, and what grows above."""
    share = np.zeros((raster.rows, raster.columns))
    grass = {"lawn", "pasture"}
    for layer in built.document["materials"]["ground_surface"]["layers"]:
        if layer["name"].startswith("wood"):
            value = 0.0
        elif layer.get("blend"):
            value = sum(p["share"] for p in layer["blend"] if p["material"] in grass)
        elif layer.get("material") in grass or layer["type"] in ("cracks", "patches"):
            if layer["type"] in ("cracks", "patches"):
                continue
            value = 1.0
        else:
            value = 0.0
        for mask in layer["masks"]:
            found = [
                raster.polygon([a["outer_m"], *a.get("holes_m", [])]) for a in mask.get("areas", [])
            ]
            for line in mask.get("lines", []):
                found += raster.line(line["points_m"], line["width_m"])
            for i, j, cells in found:
                share[i, j][cells] = value
    share[crowns(built, raster, root)] = 1.0
    return share


def inside(raster: Raster, rect: tuple[float, float, float, float]) -> npt.NDArray[np.bool_]:
    found = np.zeros((raster.rows, raster.columns), bool)
    i, j, gx, gy = raster.window(rect)
    found[i, j] = (gx >= rect[0]) & (gx <= rect[2]) & (gy >= rect[1]) & (gy <= rect[3])
    return found


__all__ = ["crowns", "expanded", "geometry", "green", "inside"]
