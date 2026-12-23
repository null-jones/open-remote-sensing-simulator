"""Mesh files (OBJ, PLY, glTF 2.0) as :class:`~orss.render.geometry.TriangleMesh`.

Coordinates of OBJ and PLY are taken as z up; glTF is y up by its specification and mapped
``(x, y, z) -> (x, -z, y)``, as in :mod:`orss.scene.mesh_slots`. Material slots are OBJ
``usemtl`` names and glTF material names. Surface appearance comes from the scene document,
never from the file, except the cut-out of a glTF material with ``alphaMode: MASK``, which is
part of the shape. Mesh files are untrusted input: referenced files must lie inside the mesh's
own directory.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Callable
from typing import Any, ClassVar
from urllib.parse import unquote

import numpy as np

from orss.errors import RenderError
from orss.render.geometry import AlphaMask, TriangleMesh
from orss.render.materials import Texture
from orss.specs.base import suffix_extension

__all__ = ["load_mesh"]

MAX_TRIANGLES = 20_000_000
#: longest side of a cut-out texture, and the most texels a mesh file may have them decode to
MAX_IMAGE_SIDE = 4096
MAX_MASK_TEXELS = 4 * MAX_IMAGE_SIDE**2
#: largest byteStride glTF 2.0 allows
MAX_STRIDE = 252
HARMLESS_EXTENSIONS = frozenset(
    {"KHR_materials_unlit", "KHR_materials_emissive_strength", "KHR_materials_specular",
     "KHR_materials_ior", "KHR_materials_clearcoat", "KHR_materials_transmission"}
)  # fmt: skip
"""glTF extensions that only change how a surface looks, which the scene document decides."""
ReadFile = Callable[[str], bytes]
"""Reads a file named relative to the mesh's directory."""


def load_mesh(data: bytes, path: str, read: ReadFile | None = None) -> TriangleMesh:
    """The mesh in ``data``, read from ``path`` (which decides the format).

    ``read`` fetches the files a glTF document refers to; without it only embedded data works.
    Raises :class:`~orss.errors.RenderError` for a file that cannot be used.
    """
    extension = suffix_extension(path)
    loaders = {".obj": _obj, ".ply": _ply, ".gltf": _gltf, ".glb": _glb}
    loader = loaders.get(extension)
    if loader is None:
        raise RenderError(f"{path}: mesh files must be .obj, .ply, .gltf or .glb")
    try:
        mesh: TriangleMesh = loader(data, read)
    except RenderError as exc:
        raise RenderError(f"{path}: {exc}") from exc
    except MemoryError:
        raise
    except Exception as exc:  # parsers of untrusted files fail in many ways
        what = f"{type(exc).__name__}: {str(exc)[:200]}"
        raise RenderError(f"{path}: is not a readable {extension[1:]} mesh ({what})") from exc
    return mesh


def _index(text: str, count: int) -> int:
    i = int(text)
    i = i - 1 if i > 0 else count + i
    if not 0 <= i < count:
        raise RenderError(f"refers to element {text} of {count}")
    return i


def _obj(data: bytes, read: ReadFile | None) -> TriangleMesh:
    vertices: list[list[float]] = []
    uvs: list[list[float]] = []
    normals: list[list[float]] = []
    faces: list[list[int]] = []
    face_uv: list[list[int]] = []
    face_normal: list[list[int]] = []
    face_slot: list[int] = []
    slots: dict[str | None, int] = {}
    current: str | None = None
    for line in data.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "v":
            vertices.append([float(x) for x in parts[1:4]])
        elif kind == "vt":
            uvs.append([float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0])
        elif kind == "vn":
            normals.append([float(x) for x in parts[1:4]])
        elif kind == "usemtl":
            current = line.split(maxsplit=1)[1].strip() if len(parts) > 1 else None
        elif kind == "f":
            corners = [p.split("/") for p in parts[1:]]
            if len(corners) < 3:
                raise RenderError("has a face with fewer than three corners")
            v = [_index(c[0], len(vertices)) for c in corners]
            t = [_index(c[1], len(uvs)) if len(c) > 1 and c[1] else -1 for c in corners]
            n = [_index(c[2], len(normals)) if len(c) > 2 and c[2] else -1 for c in corners]
            slot = slots.setdefault(current, len(slots))
            for i in range(1, len(corners) - 1):
                faces.append([v[0], v[i], v[i + 1]])
                face_uv.append([t[0], t[i], t[i + 1]])
                face_normal.append([n[0], n[i], n[i + 1]])
                face_slot.append(slot)
            if len(faces) > MAX_TRIANGLES:
                raise RenderError(f"has more than {MAX_TRIANGLES} triangles")
    if not faces:
        raise RenderError("has no faces")
    points = np.array(vertices, np.float64)
    tri = np.array(faces, np.int64)
    corner_normals = None
    fn = np.array(face_normal)
    if (fn >= 0).all():
        corner_normals = _normalised(np.array(normals, np.float64)[fn])
    corner_uv = None
    ft = np.array(face_uv)
    if (ft >= 0).all():
        corner_uv = np.array(uvs, np.float64)[ft]
    return TriangleMesh(
        points, tri, corner_normals, corner_uv, np.array(face_slot), tuple(slots) or (None,)
    )


def _normalised(normals: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    out: np.ndarray = normals / np.where(length > 0, length, 1.0)
    return out


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}  # fmt: skip


def _ply(data: bytes, read: ReadFile | None) -> TriangleMesh:
    header, found, body = data.partition(b"end_header")
    body = body[body.find(b"\n") + 1 :]
    lines = [line.split() for line in header.decode("ascii", "replace").splitlines()]
    if not found or not lines or lines[0] != ["ply"]:
        raise RenderError("is not a PLY file")
    form = next(line[1] for line in lines if line[:1] == ["format"])
    elements: list[tuple[str, int, list[list[str]]]] = []
    for line in lines:
        if line[:1] == ["element"]:
            elements.append((line[1], int(line[2]), []))
        elif line[:1] == ["property"]:
            elements[-1][2].append(line[1:])
    order = {"ascii": "", "binary_little_endian": "<", "binary_big_endian": ">"}[form]
    tokens = iter(body.split()) if form == "ascii" else None
    offset = 0
    columns: dict[str, np.ndarray] = {}
    polygons: list[list[int]] = []
    for name, count, properties in elements:
        if not 0 <= count <= 4 * MAX_TRIANGLES:
            raise RenderError("has too many elements")
        is_list = any(p[0] == "list" for p in properties)
        if not is_list:
            if tokens is not None:
                table = np.array(
                    [[float(next(tokens)) for _ in properties] for _ in range(count)]
                ).reshape(count, len(properties))
                values = {p[1]: table[:, i] for i, p in enumerate(properties)}
            else:
                dtype = np.dtype([(p[1], order + _PLY_TYPES[p[0]]) for p in properties])
                raw = np.frombuffer(body, dtype=dtype, count=count, offset=offset)
                offset += dtype.itemsize * count
                values = {p[1]: raw[p[1]] for p in properties}
            if name == "vertex":
                columns = values
            continue
        for _ in range(count):
            for p in properties:
                if p[0] != "list":
                    if tokens is not None:
                        next(tokens)
                    else:
                        offset += np.dtype(_PLY_TYPES[p[0]]).itemsize
                    continue
                if tokens is not None:
                    n = int(next(tokens))
                    items = [int(float(next(tokens))) for _ in range(n)]
                else:
                    n_type = np.dtype(order + _PLY_TYPES[p[1]])
                    n = int(np.frombuffer(body, n_type, 1, offset)[0])
                    offset += n_type.itemsize
                    if n < 0:
                        raise RenderError("has a list of negative length")
                    item = np.dtype(order + _PLY_TYPES[p[2]])
                    items = np.frombuffer(body, item, n, offset).tolist()
                    offset += item.itemsize * n
                if name == "face" and p[3] in ("vertex_indices", "vertex_index"):
                    polygons.append(items)
    if not columns or not polygons:
        raise RenderError("needs vertex and face elements")
    points = np.stack([columns[a] for a in "xyz"], axis=1).astype(np.float64)
    faces = np.array(
        [[p[0], p[i], p[i + 1]] for p in polygons for i in range(1, len(p) - 1)], np.int64
    )
    if faces.size and (faces.min() < 0 or faces.max() >= len(points)):
        raise RenderError("has a vertex index out of range")
    normals = None
    if all(a in columns for a in ("nx", "ny", "nz")):
        normals = _normalised(np.stack([columns[a] for a in ("nx", "ny", "nz")], 1))[faces]
    uvs = None
    for u, v in (("s", "t"), ("u", "v"), ("texture_u", "texture_v")):
        if u in columns and v in columns:
            uvs = np.stack([columns[u], columns[v]], axis=1).astype(np.float64)[faces]
            break
    return TriangleMesh(points, faces, normals, uvs)


def _glb(data: bytes, read: ReadFile | None) -> TriangleMesh:
    # 12-byte header, then chunks of (length, type, data) (glTF 2.0, section 4.4)
    if data[:4] != b"glTF" or data[16:20] != b"JSON":
        raise RenderError("is not a binary glTF 2.0 file")
    length = int.from_bytes(data[12:16], "little")
    text = data[20 : 20 + length]
    rest = data[20 + length :]
    binary = None
    if len(rest) >= 8 and rest[4:8] == b"BIN\x00":
        binary = rest[8 : 8 + int.from_bytes(rest[:4], "little")]
    return _Gltf(json.loads(text), binary, read).mesh()


def _gltf(data: bytes, read: ReadFile | None) -> TriangleMesh:
    return _Gltf(json.loads(data), None, read).mesh()


class _Gltf:
    TYPES: ClassVar[dict[int, str]] = {
        5120: "i1",
        5121: "u1",
        5122: "<i2",
        5123: "<u2",
        5125: "<u4",
        5126: "<f4",
    }
    WIDTH: ClassVar[dict[str, int]] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def __init__(
        self, document: dict[str, Any], binary: bytes | None, read: ReadFile | None
    ) -> None:
        self.doc, self.binary, self.read = document, binary, read
        self.buffers: dict[int, bytes] = {}
        self.masks: dict[int, AlphaMask] = {}
        self.alphas: dict[int, Texture] = {}  # per image: materials share it

    def uri(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            return base64.b64decode(uri.partition(",")[2])
        name = unquote(uri)
        parts = name.replace("\\\\", "/").split("/")
        if self.read is None or name.startswith("/") or ".." in parts or ":" in name:
            raise RenderError(f"refers to a file that may not be read: {uri[:80]!r}")
        return self.read(name)

    def entry(self, kind: str, index: object) -> Any:
        """``document[kind][index]``; a negative index would count from the end in Python."""
        items = self.doc.get(kind)
        at = _natural(index, f"an index into {kind}")
        if not isinstance(items, list) or at >= len(items):
            raise RenderError(f"refers to {kind}[{at}], which it does not have")
        return items[at]

    def buffer(self, index: int) -> bytes:
        if index not in self.buffers:
            uri = self.entry("buffers", index).get("uri")
            if uri is None:
                if self.binary is None:
                    raise RenderError("has a buffer without data")
                self.buffers[index] = self.binary
            else:
                self.buffers[index] = self.uri(uri)
        return self.buffers[index]

    def view(self, index: int) -> tuple[bytes, int | None]:
        view = self.entry("bufferViews", index)
        data = self.buffer(view["buffer"])
        start = _natural(view.get("byteOffset", 0), "a bufferView's byteOffset")
        length = _natural(view["byteLength"], "a bufferView's byteLength")
        if start + length > len(data):
            raise RenderError("has a bufferView that reaches past its buffer")
        stride = view.get("byteStride")
        if stride is not None:
            stride = _natural(stride, "a bufferView's byteStride")
            if not 4 <= stride <= MAX_STRIDE:
                raise RenderError(f"has a byteStride outside 4 to {MAX_STRIDE}: {stride}")
        return data[start : start + length], stride

    def accessor(self, index: int) -> np.ndarray:
        a = self.entry("accessors", index)
        if "sparse" in a or "bufferView" not in a:
            raise RenderError("uses sparse accessors, which are not supported")
        data, stride = self.view(a["bufferView"])
        kind = np.dtype(self.TYPES[a["componentType"]])
        width = self.WIDTH[a["type"]]
        count = _natural(a["count"], "an accessor's count")
        if not 0 < count <= 4 * MAX_TRIANGLES:
            raise RenderError("has an accessor of an impossible size")
        item = kind.itemsize * width
        stride = item if stride is None else stride
        start = _natural(a.get("byteOffset", 0), "an accessor's byteOffset")
        if stride < item:
            raise RenderError("has a byteStride smaller than its elements")
        if start + stride * (count - 1) + item > len(data):
            raise RenderError("has an accessor that reaches past its buffer")
        raw = np.frombuffer(data, np.uint8)
        # one byte column at a time: slicing cannot reach outside the buffer
        rows = np.empty((count, item), np.uint8)
        for k in range(item):
            rows[:, k] = raw[start + k : start + k + stride * (count - 1) + 1 : stride]
        values = rows.view(kind).reshape(count, width)
        if a.get("normalized"):
            return np.asarray(values / np.iinfo(kind).max, np.float64)
        return np.asarray(values)

    def mask(self, material: int) -> AlphaMask | None:
        entry = self.entry("materials", material)
        if entry.get("alphaMode") != "MASK":
            return None
        if material not in self.masks:
            texture = entry["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            source = self.entry("textures", texture)["source"]
            if source not in self.alphas:
                self.alphas[source] = self.alpha(self.entry("images", source))
            self.masks[material] = AlphaMask(self.alphas[source], entry.get("alphaCutoff", 0.5))
        return self.masks[material]

    def alpha(self, image: dict[str, Any]) -> Texture:
        """The alpha channel of a PNG or JPEG image, its size checked before it is decoded:
        a file of a few bytes can declare a picture of gigabytes."""
        from PIL import Image

        data = (
            self.uri(image["uri"]) if "uri" in image else bytes(self.view(image["bufferView"])[0])
        )
        too_large = (
            f"has a cut-out texture of more than {MAX_IMAGE_SIDE} pixels on a side; "
            "make the texture smaller"
        )
        try:
            # opening reads the header only
            picture = Image.open(io.BytesIO(data), formats=("PNG", "JPEG"))
        except Image.DecompressionBombError as exc:
            raise RenderError(too_large) from exc
        with picture:
            width, height = picture.size
            if max(width, height) > MAX_IMAGE_SIDE:
                raise RenderError(f"{too_large} (it declares {width} x {height})")
            decoded = sum(t.values.size for t in self.alphas.values())
            if decoded + width * height > MAX_MASK_TEXELS:
                raise RenderError(
                    f"has cut-out textures of more than {MAX_MASK_TEXELS} pixels together; "
                    "make them smaller or use fewer"
                )
            alpha = np.asarray(picture.convert("RGBA"))[..., 3]
        return Texture(np.asarray(alpha, np.float32) / np.float32(255.0))

    def mesh(self) -> TriangleMesh:
        from orss.scene.mesh_slots import MAX_NODES

        doc = self.doc
        required = set(doc.get("extensionsRequired", [])) - HARMLESS_EXTENSIONS
        if required:
            raise RenderError(
                f"requires the glTF extensions {sorted(required)}, which are not supported; "
                "export without them (no mesh or texture compression)"
            )
        nodes = doc.get("nodes", [])
        children = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
        if doc.get("scenes"):
            roots = self.entry("scenes", doc.get("scene", 0)).get("nodes", [])
        stack = [(i, np.eye(4)) for i in roots]
        placed: list[tuple[int, np.ndarray]] = []
        walked = 0
        while stack:
            index, parent = stack.pop()
            walked += 1
            if walked > MAX_NODES:
                raise RenderError("has too many nodes or a cycle")
            node = self.entry("nodes", index)
            matrix = parent @ _node_matrix(node)
            if "mesh" in node:
                placed.append((node["mesh"], matrix))
            stack.extend((child, matrix) for child in node.get("children", []))
        if not nodes:
            placed = [(i, np.eye(4)) for i in range(len(doc.get("meshes", [])))]

        parts: list[tuple[Any, ...]] = []
        slots: dict[str | None, int] = {}
        masks: list[AlphaMask] = []
        total_vertices, total_faces = 0, 0
        # to z up
        axes = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
        for mesh, matrix in placed:
            for primitive in self.entry("meshes", mesh)["primitives"]:
                if primitive.get("mode", 4) != 4:
                    raise RenderError("uses strips or fans; export plain triangles")
                attributes = primitive["attributes"]
                points = self.accessor(attributes["POSITION"]).astype(np.float64)
                linear = axes @ matrix[:3, :3]
                points = points @ linear.T + axes @ matrix[:3, 3]
                if "indices" in primitive:
                    faces = self.accessor(primitive["indices"]).astype(np.int64).reshape(-1, 3)
                else:
                    faces = np.arange(len(points)).reshape(-1, 3)
                if faces.min() < 0 or faces.max() >= len(points):
                    raise RenderError("has a vertex index out of range")
                mirrored = np.linalg.det(linear) < 0
                if mirrored:
                    faces = faces[:, ::-1]
                total_faces += len(faces)
                if total_faces > MAX_TRIANGLES:
                    raise RenderError(f"has more than {MAX_TRIANGLES} triangles")
                normals = None
                if "NORMAL" in attributes:
                    n = self.accessor(attributes["NORMAL"]).astype(np.float64)
                    normals = _normalised(n @ np.linalg.inv(linear))[faces]
                uvs = None
                if "TEXCOORD_0" in attributes:
                    uv = self.accessor(attributes["TEXCOORD_0"]).astype(np.float64)
                    uvs = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)[faces]
                material = primitive.get("material")
                name = None
                mask = -1
                if material is not None:
                    name = self.entry("materials", material).get("name") or None
                    found = self.mask(material)
                    if found is not None:
                        if uvs is None:
                            raise RenderError("has an alpha mask but no texture coordinates")
                        mask = len(masks)
                        masks.append(found)
                slot = slots.setdefault(name, len(slots))
                parts.append((points, faces + total_vertices, normals, uvs, slot, mask))
                total_vertices += len(points)
        if not parts:
            raise RenderError("has no triangles")
        smooth = all(p[2] is not None for p in parts)
        textured = any(p[3] is not None for p in parts)
        return TriangleMesh(
            np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]) if smooth else None,
            np.concatenate([np.zeros((len(p[1]), 3, 2)) if p[3] is None else p[3] for p in parts])
            if textured
            else None,
            np.concatenate([np.full(len(p[1]), p[4]) for p in parts]),
            tuple(slots),
            tuple(masks),
            np.concatenate([np.full(len(p[1]), p[5]) for p in parts]),
            None
            if not textured or all(p[3] is not None for p in parts)
            else np.concatenate([np.full(len(p[1]), p[3] is not None) for p in parts]),
        )


def _natural(value: object, what: str) -> int:
    """A JSON integer >= 0 (a negative offset or stride would reach outside the buffer)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RenderError(f"has {what} that is not a whole number >= 0: {str(value)[:40]}")
    return value


def _node_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], np.float64).reshape(4, 4).T  # column major
    x, y, z, w = (float(v) for v in node.get("rotation", (0, 0, 0, 1)))
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.asarray(node.get("scale", (1, 1, 1)), np.float64)
    matrix[:3, 3] = node.get("translation", (0, 0, 0))
    return matrix
