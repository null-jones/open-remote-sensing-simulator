"""The material slot names of a mesh file, and checking an object's ``slots`` against them.

A slot is the name in an OBJ ``usemtl`` line or of a glTF material used by a
primitive. PLY has no named materials. Only names are read; geometry is not
parsed. Mesh files are untrusted: callers bound the bytes read, and the number of
slots is bounded here.
"""

import difflib
import json
from collections.abc import Mapping
from dataclasses import dataclass

from orss.scene.spec.models import MAX_SLOTS, Mesh, SceneSpec
from orss.specs.base import Problem, name_listing, suffix_extension
from orss.specs.codes import IssueCode, Severity

__all__ = ["MeshFormatError", "MeshSlots", "read_mesh_slots", "slot_problems"]


class MeshFormatError(ValueError):
    """The mesh file cannot be read for its material names."""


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

    Raises :class:`MeshFormatError` for a file that cannot be read.
    """
    extension = suffix_extension(path)
    if extension == ".obj":
        return _obj_slots(data)
    if extension == ".gltf":
        return _gltf_slots(data)
    if extension == ".glb":
        # 12-byte header, then the first chunk: length, type 'JSON', data (glTF 2.0, 4.4).
        length = int.from_bytes(data[12:16], "little")
        if data[:4] != b"glTF" or data[16:20] != b"JSON" or 20 + length > len(data):
            raise MeshFormatError("is not a binary glTF 2.0 file")
        return _gltf_slots(data[20 : 20 + length])
    return MeshSlots((), unnamed=True)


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
    """Unknown and unmapped slots of every object and scatter choice that gives ``slots``.

    ``meshes`` maps mesh paths as written in the scene to their slots; a path
    that is not in it is skipped.
    """
    surfaces: list[tuple[tuple[str | int, ...], object, Mapping[str, str] | None, str | None]] = [
        (("objects", k), o.geometry, o.slots, o.material) for k, o in scene.objects.items()
    ]
    surfaces += [
        (("scatter", k, "choices", i), c.geometry, c.slots, c.material)
        for k, entry in scene.scatter.items()
        for i, c in enumerate(entry.choices)
    ]
    problems: list[Problem] = []
    for path, geometry, slots, material in surfaces:
        if slots is not None and isinstance(geometry, Mesh) and geometry.path in meshes:
            problems += _object_problems(path, slots, material, meshes[geometry.path])
        if len(problems) > 1000:
            break
    return problems
