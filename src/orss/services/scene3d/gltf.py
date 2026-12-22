"""A small writer of binary glTF 2.0 (GLB), with ``EXT_mesh_gpu_instancing``.

Callers give positions in the scene's frame (x east, y north, z up, metres, relative to a local
origin of their choice). glTF is y up, so everything is turned by ``(x, y, z) -> (x, z, -y)``: a
proper rotation, which keeps handedness and winding. East is +x, up is +y and north is -z.
"""

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["GlbBuilder", "Primitive", "quaternion", "to_gltf"]

FloatArray = NDArray[np.float64]

#: (x east, y north, z up) to glTF (x, y up, z): rows of the rotation.
_TURN = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_FLOAT, _UINT32 = 5126, 5125
_ARRAY, _ELEMENTS = 34962, 34963


def to_gltf(points: FloatArray) -> FloatArray:
    """``(n, 3)`` scene-frame vectors in glTF axes."""
    return np.asarray(np.asarray(points, dtype=np.float64) @ _TURN.T, dtype=np.float64)


def quaternion(rotations: FloatArray) -> FloatArray:
    """``(n, 4)`` quaternions ``(x, y, z, w)`` of ``(n, 3, 3)`` rotation matrices."""
    r = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
    d = np.stack([r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]], 1)
    trace = d.sum(1)
    squared = np.stack(
        [1 + trace, 1 + 2 * d[:, 0] - trace, 1 + 2 * d[:, 1] - trace, 1 + 2 * d[:, 2] - trace], 1
    )
    largest = np.argmax(squared, axis=1)
    out = np.empty((len(r), 4))  # (w, x, y, z)
    off = {
        (0, 1): r[:, 2, 1] - r[:, 1, 2],
        (0, 2): r[:, 0, 2] - r[:, 2, 0],
        (0, 3): r[:, 1, 0] - r[:, 0, 1],
        (1, 2): r[:, 0, 1] + r[:, 1, 0],
        (1, 3): r[:, 0, 2] + r[:, 2, 0],
        (2, 3): r[:, 1, 2] + r[:, 2, 1],
    }
    for k in range(4):
        chosen = largest == k
        root = np.sqrt(np.maximum(squared[chosen, k], 0.0))
        for j in range(4):
            if j == k:
                out[chosen, j] = root / 2
            else:
                out[chosen, j] = off[(min(j, k), max(j, k))][chosen] / (2 * root)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return np.asarray(out[:, [1, 2, 3, 0]], dtype=np.float64)


def _turned(rotations: FloatArray) -> FloatArray:
    return np.asarray(_TURN @ rotations @ _TURN.T, dtype=np.float64)


@dataclass(frozen=True)
class Primitive:
    """Triangles of one material. ``positions`` and ``normals`` are in the scene's axes,
    ``uvs`` have v up."""

    positions: FloatArray
    indices: NDArray[np.integer[Any]]
    material: int
    uvs: FloatArray | None = None
    normals: FloatArray | None = None


class GlbBuilder:
    """Collects materials, meshes and nodes and writes them as one GLB."""

    def __init__(self) -> None:
        self._chunks: list[bytes] = []
        self._length = 0
        self._views: list[dict[str, Any]] = []
        self._accessors: list[dict[str, Any]] = []
        self._materials: list[dict[str, Any]] = []
        self._shared: dict[tuple[int, ...], tuple[dict[str, Any], Primitive]] = {}
        self._meshes: list[dict[str, Any]] = []
        self._nodes: list[dict[str, Any]] = []
        self._images: list[dict[str, Any]] = []
        self._textures: list[dict[str, Any]] = []
        self._instanced = False
        self._same: dict[tuple[bytes, str, int], int] = {}

    def _view(self, data: bytes, target: int | None = None) -> int:
        view: dict[str, Any] = {"buffer": 0, "byteOffset": self._length, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        padded = data + b"\0" * (-len(data) % 4)
        self._chunks.append(padded)
        self._length += len(padded)
        self._views.append(view)
        return len(self._views) - 1

    def _accessor(
        self, values: NDArray[Any], kind: str, component: int, target: int | None, bounds: bool
    ) -> int:
        dtype = np.float32 if component == _FLOAT else np.uint32
        array = np.ascontiguousarray(values, dtype=dtype)
        # Meshes that differ only in material share their geometry.
        key = (hashlib.sha256(array.tobytes()).digest(), kind, component)
        if key in self._same:
            return self._same[key]
        accessor: dict[str, Any] = {
            "bufferView": self._view(array.tobytes(), target),
            "componentType": component,
            "count": len(array),
            "type": kind,
        }
        if bounds:
            accessor["min"] = [float(v) for v in array.min(axis=0)]
            accessor["max"] = [float(v) for v in array.max(axis=0)]
        self._accessors.append(accessor)
        self._same[key] = len(self._accessors) - 1
        return self._same[key]

    def texture(self, png: bytes, *, repeat: bool = False) -> int:
        """An image texture of PNG bytes."""
        self._images.append({"bufferView": self._view(png), "mimeType": "image/png"})
        self._textures.append({"source": len(self._images) - 1, "sampler": 1 if repeat else 0})
        return len(self._textures) - 1

    def material(
        self,
        name: str,
        rgba: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
        *,
        texture: int | None = None,
        double_sided: bool = False,
        alpha_mode: str = "OPAQUE",
        cutoff: float | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> int:
        """A matte material; ``rgba`` is linear, as glTF's base colour factor is."""
        pbr: dict[str, Any] = {
            "baseColorFactor": [round(float(v), 6) for v in rgba],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
        }
        if texture is not None:
            pbr["baseColorTexture"] = {"index": texture}
        material: dict[str, Any] = {"name": name, "pbrMetallicRoughness": pbr}
        if double_sided:
            material["doubleSided"] = True
        if alpha_mode != "OPAQUE":
            material["alphaMode"] = alpha_mode
        if cutoff is not None:
            material["alphaCutoff"] = cutoff
        if extras:
            material["extras"] = dict(extras)
        self._materials.append(material)
        return len(self._materials) - 1

    def mesh(self, primitives: Sequence[Primitive]) -> int:
        out = []
        for p in primitives:
            out.append({**self._geometry(p), "material": p.material})
        self._meshes.append({"primitives": out})
        return len(self._meshes) - 1

    def _geometry(self, p: Primitive) -> dict[str, Any]:
        """The accessors of a primitive's arrays. Primitives made of the same arrays share
        them, so that a model in several colours is held once."""
        key = (id(p.positions), id(p.indices), id(p.normals), id(p.uvs))
        if key not in self._shared:
            attributes = {
                "POSITION": self._accessor(to_gltf(p.positions), "VEC3", _FLOAT, _ARRAY, True)
            }
            if p.normals is not None:
                attributes["NORMAL"] = self._accessor(
                    to_gltf(p.normals), "VEC3", _FLOAT, _ARRAY, False
                )
            if p.uvs is not None:
                flipped = np.column_stack([p.uvs[:, 0], 1.0 - p.uvs[:, 1]])
                attributes["TEXCOORD_0"] = self._accessor(flipped, "VEC2", _FLOAT, _ARRAY, False)
            indices = self._accessor(p.indices.reshape(-1), "SCALAR", _UINT32, _ELEMENTS, False)
            # the primitive is kept so that the ids of its arrays stay theirs
            self._shared[key] = ({"attributes": attributes, "indices": indices}, p)
        return self._shared[key][0]

    def node(
        self,
        name: str,
        mesh: int,
        translation: FloatArray,
        rotation: FloatArray,
        scale: FloatArray,
        extras: Mapping[str, Any],
    ) -> None:
        """One placed copy: scale, then rotate (a scene-frame matrix), then translate."""
        swapped = np.asarray(scale, dtype=np.float64)[[0, 2, 1]]
        self._nodes.append(
            {
                "name": name,
                "mesh": mesh,
                "translation": [float(v) for v in to_gltf(translation)],
                "rotation": [float(v) for v in quaternion(_turned(rotation))[0]],
                "scale": [float(v) for v in swapped],
                "extras": dict(extras),
            }
        )

    def instances(
        self,
        name: str,
        mesh: int,
        translations: FloatArray,
        rotations: FloatArray,
        scales: FloatArray,
        extras: Mapping[str, Any],
    ) -> None:
        """Many copies of one mesh, as ``EXT_mesh_gpu_instancing``."""
        self._instanced = True
        attributes = {
            "TRANSLATION": self._accessor(to_gltf(translations), "VEC3", _FLOAT, None, False),
            "ROTATION": self._accessor(quaternion(_turned(rotations)), "VEC4", _FLOAT, None, False),
            "SCALE": self._accessor(scales[:, [0, 2, 1]], "VEC3", _FLOAT, None, False),
        }
        self._nodes.append(
            {
                "name": name,
                "mesh": mesh,
                "extensions": {"EXT_mesh_gpu_instancing": {"attributes": attributes}},
                "extras": dict(extras),
            }
        )

    def to_bytes(self, extras: Mapping[str, Any]) -> bytes:
        document: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "ORSS scene view", "extras": dict(extras)},
            "scene": 0,
            "scenes": [{"nodes": list(range(len(self._nodes)))}],
            "nodes": self._nodes,
            "meshes": self._meshes,
            "materials": self._materials,
            "accessors": self._accessors,
            "bufferViews": self._views,
            "buffers": [{"byteLength": self._length}],
        }
        if self._images:
            document["images"] = self._images
            document["textures"] = self._textures
            document["samplers"] = [
                {"magFilter": 9729, "minFilter": 9987, "wrapS": wrap, "wrapT": wrap}
                for wrap in (33071, 10497)
            ]
        if self._instanced:
            document["extensionsUsed"] = ["EXT_mesh_gpu_instancing"]
            document["extensionsRequired"] = ["EXT_mesh_gpu_instancing"]
        text = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
        text += b" " * (-len(text) % 4)
        body = b"".join(self._chunks)
        total = 12 + 8 + len(text) + 8 + len(body)
        return b"".join(
            [
                struct.pack("<4sII", b"glTF", 2, total),
                struct.pack("<I4s", len(text), b"JSON"),
                text,
                struct.pack("<I4s", len(body), b"BIN\0"),
                body,
            ]
        )
