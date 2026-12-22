"""Triangle meshes for the view: the renderer's primitives and its reader of mesh files.

Meshes are in the scene's frame convention (x east, y north, z up), counter-clockwise seen from
the front. Both come from :mod:`orss.render`, so the view draws the geometry the simulator
traces: unit shapes sized by the node's scale, and files read under the renderer's path rules and
size limits.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError
from orss.render.assets import AssetFiles
from orss.render.geometry import TriangleMesh, box_mesh, cylinder_mesh, plane_mesh, sphere_mesh
from orss.render.meshio import load_mesh
from orss.render.scene import prism_mesh
from orss.scene.spec.models import ExtrudedPolygon

__all__ = [
    "CutOut",
    "MeshLoader",
    "SimpleMesh",
    "ViewMesh",
    "extruded",
    "file_mesh_loader",
    "primitive",
]

FloatArray = NDArray[np.float64]

MAX_MASK_PX = 1024
"""Longest side of an alpha mask sent to the view; larger ones are thinned."""


@dataclass(frozen=True)
class CutOut:
    """An alpha mask: the surface exists where ``alpha >= cutoff``; ``alpha`` is ``(h, w)``
    uint8 with its first row at v = 1."""

    alpha: NDArray[np.uint8]
    cutoff: float = 0.5


class ViewMesh(Protocol):
    """A mesh in its own frame: the fields of the renderer's triangle mesh."""

    @property
    def vertices(self) -> FloatArray:
        """``(nv, 3)`` positions."""
        ...

    @property
    def faces(self) -> NDArray[np.int64]:
        """``(nf, 3)`` vertex indices."""
        ...

    @property
    def uvs(self) -> FloatArray | None:
        """``(nf, 3, 2)`` of each corner, u right and v up."""
        ...

    @property
    def face_slot(self) -> NDArray[np.int64] | None:
        """``(nf,)`` index into ``slots``."""
        ...

    @property
    def slots(self) -> tuple[str | None, ...]:
        """Material slot names of the file."""
        ...

    @property
    def masks(self) -> Sequence[CutOut]:
        """Alpha masks."""
        ...

    @property
    def face_mask(self) -> NDArray[np.int64] | None:
        """``(nf,)`` index into ``masks``, -1 for opaque."""
        ...


MeshLoader = Callable[[str], ViewMesh]
"""Reads the mesh at a path as the scene writes it. Raises an ``OrssError`` if it cannot."""


@dataclass(frozen=True)
class SimpleMesh:
    """A :class:`ViewMesh` of plain arrays."""

    vertices: FloatArray
    faces: NDArray[np.int64]
    uvs: FloatArray | None = None
    face_slot: NDArray[np.int64] | None = None
    slots: tuple[str | None, ...] = (None,)
    masks: tuple[CutOut, ...] = ()
    face_mask: NDArray[np.int64] | None = None
    normals: FloatArray | None = None
    """``(nf, 3, 3)`` smooth normal of each corner; ``None`` shades flat."""


def _from_render(mesh: TriangleMesh) -> SimpleMesh:
    masks = []
    for mask in mesh.masks:
        step = max(1, -(-max(mask.alpha.values.shape) // MAX_MASK_PX))
        alpha = np.round(np.clip(mask.alpha.values[::step, ::step], 0, 1) * 255)
        masks.append(CutOut(alpha.astype(np.uint8), float(mask.cutoff)))
    return SimpleMesh(
        mesh.vertices,
        mesh.faces,
        mesh.uvs,
        mesh.face_slot,
        mesh.slots,
        tuple(masks),
        mesh.face_mask,
        mesh.normals,
    )


def primitive(kind: str, level: int = 3) -> SimpleMesh:
    """The renderer's unit mesh of ``box``, ``plane``, ``sphere`` or ``cylinder``; ``level``
    is how finely a sphere is divided."""
    if kind == "box":
        return _from_render(box_mesh())
    if kind == "plane":
        return _from_render(plane_mesh())
    if kind == "sphere":
        return _from_render(sphere_mesh(level))
    if kind == "cylinder":
        return _from_render(cylinder_mesh())
    raise ValueError(f"no primitive {kind!r}")


def extruded(geometry: ExtrudedPolygon) -> SimpleMesh:
    """The renderer's mesh of an extruded polygon, in metres, slots ``walls`` and ``roof``."""
    return _from_render(prism_mesh(geometry))


def file_mesh_loader(directory: Path) -> MeshLoader:
    """Reads the mesh files of a scene document that lies in ``directory``.

    The returned loader raises :class:`~orss.errors.RenderError`, whose message names what is
    wrong, for a file the renderer would refuse.
    """
    assets = AssetFiles(directory)

    def load(path: str) -> ViewMesh:
        parent = PurePosixPath(path).parent
        try:
            data = assets.read(path)
        except RenderError as error:
            raise RenderError(f"{path}: {error}") from error
        return _from_render(load_mesh(data, path, lambda name: assets.read(str(parent / name))))

    return load
