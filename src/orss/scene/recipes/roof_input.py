"""What a recipe reads from a building's mesh for its roof: the mesh itself, or the small part of
it that the published index carries (WP-2.14k). Both give the same surfaces: the recipe uses
only the corners of the roof's triangles and, of the other faces, where those higher than a roof
are."""

import base64
import zlib
from dataclasses import dataclass

import numpy as np

from orss.scene.recipes.model_index import RoofInput

MAX_ENCODED_BYTES = 100_000
"""A level whose roof input is longer is left out of the index (chosen): its model is fetched
before such a scene is written."""
_MAX_DECODED_BYTES = 8 * 1024 * 1024
_ROOF_PREFIX = "roof."


@dataclass(frozen=True)
class RoofMesh:
    """Triangles with their slots, and ``above``: centres of further faces, ``(n, 3)``."""

    vertices: np.ndarray
    faces: np.ndarray
    face_slot: np.ndarray
    slots: tuple[str, ...]
    above: np.ndarray


def from_mesh(data: bytes, name: str) -> RoofMesh | None:
    """The whole mesh of a file; ``None`` if it names no slot per face.

    Raises:
        RenderError: the file is not a mesh that can be read.
    """
    from orss.render.meshio import load_mesh  # imports the renderer's types

    mesh = load_mesh(data, name)
    if mesh.face_slot is None:
        return None
    return RoofMesh(
        mesh.vertices,
        mesh.faces,
        mesh.face_slot,
        tuple(s or "" for s in mesh.slots),
        np.zeros((0, 3)),
    )


def _pack(values: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(values.tobytes(), 9)).decode("ascii")


def _unpack(text: str, dtype: str) -> np.ndarray:
    unpacker = zlib.decompressobj()
    raw = unpacker.decompress(base64.b64decode(text, validate=True), _MAX_DECODED_BYTES)
    if unpacker.unconsumed_tail:
        raise ValueError("a roof input is too large")
    return np.frombuffer(raw, dtype=dtype)


def encode(mesh: RoofMesh, roof_slots: tuple[str, ...]) -> RoofInput | None:
    """The part of ``mesh`` that the slots ``roof_slots`` need, or ``None`` if it is too large
    or its corners are not exact ``float32`` numbers."""
    names = tuple(s for s in mesh.slots if s in roof_slots)
    of_slot = np.full(len(mesh.slots), -1)
    for number, name in enumerate(names):
        of_slot[mesh.slots.index(name)] = number
    slot = of_slot[mesh.face_slot]
    roof = slot >= 0
    corners = mesh.vertices[mesh.faces[roof]]
    if not corners.size or not np.array_equal(corners.astype("<f4"), corners):
        return None
    centres = mesh.vertices[mesh.faces[~roof]].mean(axis=1)
    # only centres higher than a roof count, and only where they are, so the highest of each
    centres = centres[centres[:, 2] > corners[:, :, 2].min() + 0.4]
    centres = centres[np.lexsort((centres[:, 2], centres[:, 1], centres[:, 0]))]
    if len(centres):
        last = np.append(np.any(centres[1:, :2] != centres[:-1, :2], axis=1), True)
        centres = centres[last]
    found = RoofInput(
        slots=names,
        triangles=_pack(corners.astype("<f4")),
        triangle_slot=_pack(slot[roof].astype("u1")),
        above=_pack(centres.astype("<f8")),
    )
    size = len(found.triangles) + len(found.triangle_slot) + len(found.above)
    return found if size <= MAX_ENCODED_BYTES else None


def decode(held: RoofInput) -> RoofMesh:
    """The mesh of the index's roof input."""
    corners = _unpack(held.triangles, "<f4").astype(np.float64).reshape(-1, 3)
    faces = np.arange(len(corners)).reshape(-1, 3)
    return RoofMesh(
        corners,
        faces,
        _unpack(held.triangle_slot, "u1").astype(np.int64),
        held.slots,
        _unpack(held.above, "<f8").reshape(-1, 3),
    )


def is_roof_class(material_class: str) -> bool:
    return material_class.startswith(_ROOF_PREFIX)
