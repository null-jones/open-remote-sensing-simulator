"""Material slot names and extents of mesh files.

A slot is the name in an OBJ ``usemtl`` line or of a glTF material used by a
primitive. PLY has no named materials.

Extents are in the scene frame (z up). glTF is Y up by its specification and is
mapped as the asset repository does, ``(x, y, z) -> (x, -z, y)``; OBJ and PLY
coordinates are taken as z up. glTF extents come from the ``min`` and ``max``
of the position accessors under each node's transform, so buffers are not read.

Mesh files are untrusted: callers bound the bytes read, and the number of
slots is bounded here.
"""

import difflib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from orss.errors import MeshFormatError
from orss.scene.scatter import Bounds
from orss.scene.spec.models import MAX_SLOTS, Mesh, SceneSpec, slot_maps
from orss.specs.base import Problem, name_listing, suffix_extension
from orss.specs.codes import IssueCode, Severity

if TYPE_CHECKING:  # numpy is imported when an extent is read: the document checks stay light
    import numpy as np
    from numpy.typing import NDArray

__all__ = ["MeshFormatError", "MeshSlots", "read_mesh_bounds", "read_mesh_slots", "slot_problems"]

MAX_NODES = 100_000
"""Most glTF nodes walked for a mesh's extent."""


@dataclass(frozen=True, slots=True)
class MeshSlots:
    """Named material slots of a mesh, sorted, and whether some faces have no named material."""

    names: tuple[str, ...]
    unnamed: bool = False


def _obj_slots(data: bytes) -> MeshSlots:
    names: set[str] = set()
    current: str | None = None
    unnamed = False
    for line in data.decode("utf-8", "replace").splitlines():
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        if parts[0] == "usemtl":
            current = parts[1].strip() if len(parts) > 1 else None
        elif parts[0] == "f":
            if current is None:
                unnamed = True
            elif current not in names:
                names.add(current)
                if len(names) > MAX_SLOTS:
                    raise MeshFormatError(f"has more than {MAX_SLOTS} materials")
    return MeshSlots(tuple(sorted(names)), unnamed)


def _glb_json(data: bytes) -> bytes:
    # 12-byte header, then the first chunk: length, type 'JSON', data (glTF 2.0, 4.4).
    length = int.from_bytes(data[12:16], "little")
    if data[:4] != b"glTF" or data[16:20] != b"JSON" or 20 + length > len(data):
        raise MeshFormatError("is not a binary glTF 2.0 file")
    return data[20 : 20 + length]


def _gltf_slots(text: bytes) -> MeshSlots:
    try:
        document = json.loads(text)
        materials = document.get("materials", [])
        used: set[int | None] = {
            p.get("material") for m in document.get("meshes", []) for p in m["primitives"]
        }
        names: set[str] = set()
        unnamed = None in used
        for index in used - {None}:
            if type(index) is not int or index < 0:
                raise MeshFormatError("has a material index that is not a whole number")
            name = materials[index].get("name")
            if isinstance(name, str) and name:
                names.add(name)
            else:
                unnamed = True
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise MeshFormatError("is not a readable glTF document") from exc
    except RecursionError as exc:
        raise MeshFormatError("is nested too deeply") from exc
    if len(names) > MAX_SLOTS:
        raise MeshFormatError(f"has more than {MAX_SLOTS} materials")
    return MeshSlots(tuple(sorted(names)), unnamed)


def read_mesh_slots(data: bytes, path: str) -> MeshSlots:
    """The slots of the mesh file ``path`` whose contents are ``data``.

    Raises :class:`~orss.errors.MeshFormatError` for a file that cannot be read.
    """
    extension = suffix_extension(path)
    if extension == ".obj":
        return _obj_slots(data)
    if extension == ".gltf":
        return _gltf_slots(data)
    if extension == ".glb":
        return _gltf_slots(_glb_json(data))
    return MeshSlots((), unnamed=True)


#: the largest JSON chunk of a mesh that is read to count its triangles, bytes
_MAX_COUNTED_JSON = 64 * 2**20


def count_mesh_triangles(path: Path) -> int | None:
    """The triangles of the glTF mesh file ``path``, its nodes' repeats counted, from its JSON
    alone; None for another format or a file that cannot be read so."""
    extension = suffix_extension(path.name)
    try:
        if not path.is_file():
            return None
        with path.open("rb") as file:
            if extension == ".glb":
                head = file.read(20)
                length = int.from_bytes(head[12:16], "little")
                if length > _MAX_COUNTED_JSON:
                    return None
                text = _glb_json(head + file.read(length))
            elif extension == ".gltf":
                text = file.read(_MAX_COUNTED_JSON + 1)
                if len(text) > _MAX_COUNTED_JSON:
                    return None
            else:
                return None
        return _gltf_triangles(json.loads(text))
    except (OSError, MeshFormatError, ValueError, KeyError, IndexError, TypeError):
        return None
    except (AttributeError, OverflowError, RecursionError):
        return None


def _gltf_triangles(document: Mapping[str, Any]) -> int:
    meshes = []
    for mesh in document["meshes"]:
        count = 0
        for part in mesh["primitives"]:
            at = part.get("indices", part["attributes"]["POSITION"])
            vertices = int(document["accessors"][at]["count"])
            # mode 4 is separate triangles; 5 and 6 are a strip and a fan
            count += max(vertices - 2, 0) if part.get("mode", 4) in (5, 6) else vertices // 3
        meshes.append(count)
    nodes = [n for n in document.get("nodes", []) if "mesh" in n]
    return sum(meshes[n["mesh"]] for n in nodes) if nodes else sum(meshes)


def _bounds_of(points: "Iterable[Iterable[float]] | NDArray[np.float64]") -> Bounds:
    import numpy as np

    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 3:
        raise MeshFormatError("has no vertices")
    low, high = array.min(axis=0), array.max(axis=0)
    if not (np.isfinite(array).all() and max(np.abs(low).max(), np.abs(high).max()) <= 1e7):
        raise MeshFormatError("has coordinates that are not finite or beyond 10 000 km")
    return (
        (float(low[0]), float(low[1]), float(low[2])),
        (float(high[0]), float(high[1]), float(high[2])),
    )


def _obj_bounds(data: bytes) -> Bounds:
    low, high = [math.inf] * 3, [-math.inf] * 3
    for line in data.split(b"\n"):
        if not line.startswith((b"v ", b"v\t")):
            continue
        try:
            point = [float(v) for v in line.split()[1:4]]
        except ValueError:
            raise MeshFormatError("has a vertex that is not three numbers") from None
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise MeshFormatError("has a vertex that is not three finite numbers")
        low = [min(a, b) for a, b in zip(low, point, strict=True)]
        high = [max(a, b) for a, b in zip(high, point, strict=True)]
    return _bounds_of([low, high] if low[0] <= high[0] else [])


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}  # fmt: skip


def _ply_bounds(data: bytes) -> Bounds:
    import numpy as np

    header, found, body = data.partition(b"end_header")
    body = body[body.find(b"\n") + 1 :]
    lines = [line.split() for line in header.decode("ascii", "replace").splitlines()]
    if not found or not lines or lines[0] != ["ply"]:
        raise MeshFormatError("is not a PLY file")
    elements = [line for line in lines if line[:1] == ["element"]]
    try:
        form = next(line[1] for line in lines if line[:1] == ["format"])
        if elements[0][1] != "vertex":
            raise MeshFormatError("must list its vertex element first")
        count = int(elements[0][2])
        start = lines.index(elements[0]) + 1
        properties = []
        for line in lines[start:]:
            if line[:1] == ["element"]:
                break
            if line[:1] == ["property"]:
                properties.append((line[2], _PLY_TYPES[line[1]]))
        names = [name for name, _ in properties]
        columns = [names.index(axis) for axis in ("x", "y", "z")]
        if count < 1:
            raise MeshFormatError("has no vertices")
        if form == "ascii":
            rows = body.split(b"\n", count)[:count]
            points = [[float(row.split()[c]) for c in columns] for row in rows]
            if len(points) != count:
                raise MeshFormatError("ends before its last vertex")
            return _bounds_of(points)
        order = {"binary_little_endian": "<", "binary_big_endian": ">"}[form]
        dtype = np.dtype([(name, order + kind) for name, kind in properties])
        vertices = np.frombuffer(body, dtype=dtype, count=count)
        return _bounds_of(np.stack([vertices[axis] for axis in ("x", "y", "z")], axis=1))
    except MeshFormatError:
        raise
    except (ValueError, KeyError, IndexError, StopIteration, OverflowError) as exc:
        raise MeshFormatError("is not a readable PLY file") from exc


def _node_matrix(node: Mapping[str, Any]) -> "NDArray[np.float64]":
    import numpy as np

    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T  # column major
    x, y, z, w = (float(v) for v in node.get("rotation", (0, 0, 0, 1)))
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.asarray(node.get("scale", (1, 1, 1)), dtype=np.float64)
    matrix[:3, 3] = node.get("translation", (0, 0, 0))
    return matrix


def _gltf_bounds(text: bytes) -> Bounds:
    import numpy as np

    try:
        document = json.loads(text)
        nodes = document.get("nodes", [])
        children = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
        if document.get("scenes"):
            roots = document["scenes"][document.get("scene", 0)].get("nodes", [])
        stack = [(i, np.eye(4)) for i in roots]
        meshes: list[tuple[int, NDArray[np.float64]]] = []
        walked = 0
        while stack:
            index, parent = stack.pop()
            walked += 1
            if walked > MAX_NODES or type(index) is not int or index < 0:
                raise MeshFormatError("has too many nodes, a cycle or a bad node index")
            node = nodes[index]
            matrix = parent @ _node_matrix(node)
            if "mesh" in node:
                meshes.append((node["mesh"], matrix))
            stack.extend((child, matrix) for child in node.get("children", []))
        if not nodes:
            meshes = [(i, np.eye(4)) for i in range(len(document.get("meshes", [])))]
        points: list[NDArray[np.float64]] = []
        for mesh, matrix in meshes:
            for primitive in document["meshes"][mesh]["primitives"]:
                accessor = document["accessors"][primitive["attributes"]["POSITION"]]
                low, high = accessor["min"], accessor["max"]
                corners = np.array(
                    [
                        [x, y, z, 1.0]
                        for x in (low[0], high[0])
                        for y in (low[1], high[1])
                        for z in (low[2], high[2])
                    ],
                    dtype=np.float64,
                )
                points.append((corners @ matrix.T)[:, :3])
                if len(points) > MAX_NODES:
                    raise MeshFormatError("has too many primitives")
        stacked = np.concatenate(points) if points else np.empty((0, 3))
    except MeshFormatError:
        raise
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise MeshFormatError("is not a readable glTF document") from exc
    except RecursionError as exc:
        raise MeshFormatError("is nested too deeply") from exc
    return _bounds_of(np.stack([stacked[:, 0], -stacked[:, 2], stacked[:, 1]], axis=1))


def read_mesh_bounds(data: bytes, path: str) -> Bounds:
    """The bounding box of the mesh file ``path`` whose contents are ``data``, z up, metres.

    Raises :class:`~orss.errors.MeshFormatError` for a file that cannot be read.
    """
    extension = suffix_extension(path)
    if extension == ".obj":
        return _obj_bounds(data)
    if extension == ".gltf":
        return _gltf_bounds(data)
    if extension == ".glb":
        return _gltf_bounds(_glb_json(data))
    return _ply_bounds(data)


def _object_problems(
    path: tuple[str | int, ...],
    slots: Mapping[str, str],
    fallback: str | None,
    mesh: MeshSlots,
) -> list[Problem]:
    problems = []
    listing = name_listing(mesh.names) if mesh.names else "none: it names no materials"
    for slot in slots:
        if slot not in mesh.names:
            close = difflib.get_close_matches(slot[:64], mesh.names, n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            problems.append(
                Problem(
                    (*path, "slots", slot),
                    IssueCode.UNKNOWN_REFERENCE,
                    f"the mesh has no material slot {slot[:80]!r}; its slots are {listing}{hint}",
                    slot,
                )
            )
    unmapped = [n for n in mesh.names if n not in slots]
    if unmapped or mesh.unnamed:
        what = f"slots {name_listing(unmapped)}" if unmapped else "faces with no named material"
        if unmapped and mesh.unnamed:
            what += " and faces with no named material"
        outcome = (
            f"they use material {fallback!r}"
            if fallback is not None
            else "map them in 'slots' or give 'material' for them"
        )
        problems.append(
            Problem(
                (*path, "slots"),
                IssueCode.MISSING_DEPENDENCY,
                f"does not map {what} of the mesh; {outcome}",
                severity=Severity.WARNING if fallback is not None else Severity.ERROR,
            )
        )
    return problems


def slot_problems(scene: SceneSpec, meshes: Mapping[str, MeshSlots]) -> list[Problem]:
    """Unknown and unmapped slots of every object and scatter choice that gives ``slots``, and
    unknown slots of those that give ``detail``.

    ``meshes`` maps mesh paths as written in the scene to their slots; a path
    that is not in it is skipped.
    """
    surfaces: list[tuple[tuple[str | int, ...], object, Mapping[str, str] | None, str | None]] = [
        (("objects", k), o.geometry, o.slots, o.material) for k, o in scene.objects.items()
    ]
    surfaces += [
        (
            ("scatter", k, "choices", i),
            c.geometry,
            c.slots,
            c.materials[0].material if c.materials else c.material,
        )
        for k, entry in scene.scatter.items()
        for i, c in enumerate(entry.choices)
    ]
    problems: list[Problem] = []
    for path, geometry, slots, material in surfaces:
        if slots is not None and isinstance(geometry, Mesh) and geometry.path in meshes:
            problems += _object_problems(path, slots, material, meshes[geometry.path])
        if len(problems) > 1000:
            break
    mapped: list[tuple[tuple[str | int, ...], object, Mapping[str, object] | None]] = [
        (("objects", k), o.geometry, slot_maps(scene, o.detail)) for k, o in scene.objects.items()
    ]
    mapped += [
        (("scatter", k, "choices", i), c.geometry, slot_maps(scene, c.detail))
        for k, entry in scene.scatter.items()
        for i, c in enumerate(entry.choices)
    ]
    for path, geometry, detail in mapped:
        if not detail or not isinstance(geometry, Mesh) or geometry.path not in meshes:
            continue
        names = meshes[geometry.path].names
        for slot in detail:
            if slot not in names and len(problems) <= 1000:
                listing = name_listing(names) if names else "none: it names no materials"
                problems.append(
                    Problem(
                        (*path, "detail", slot),
                        IssueCode.UNKNOWN_REFERENCE,
                        f"the mesh has no material slot {slot[:80]!r}; its slots are {listing}",
                        slot,
                    )
                )
    return problems
