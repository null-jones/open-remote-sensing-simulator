"""WP-1.16k: the triangles of a glTF mesh are counted from its header, as they are read."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from orss.render.geometry import box_mesh
from orss.render.meshio import load_mesh
from orss.scene.mesh_slots import count_mesh_triangles


def _document(count: int, mode: int | None, nodes: list[dict[str, int]]) -> dict[str, object]:
    part: dict[str, object] = {"attributes": {"POSITION": 0}}
    if mode is not None:
        part["mode"] = mode
    return {
        "accessors": [{"count": count}],
        "meshes": [{"primitives": [part]}],
        "nodes": nodes,
    }


def _glb(document: dict[str, object]) -> bytes:
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    chunk = struct.pack("<I4s", len(text), b"JSON") + text
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


@pytest.mark.parametrize(
    ("mode", "nodes", "triangles"),
    [
        (None, [], 4),
        (4, [{"mesh": 0}], 4),
        (4, [{"mesh": 0}, {"mesh": 0}, {}], 8),
        (5, [{"mesh": 0}], 10),
    ],
)
@pytest.mark.parametrize("suffix", [".glb", ".gltf"])
def test_wp116k_counting_follows_the_gltf_document(
    tmp_path: Path, mode: int | None, nodes: list[dict[str, int]], triangles: int, suffix: str
) -> None:
    """12 vertices are 4 separate triangles or a strip of 10; a mesh in two nodes is two."""
    document = _document(12, mode, nodes)
    path = tmp_path / f"m{suffix}"
    path.write_bytes(_glb(document) if suffix == ".glb" else json.dumps(document).encode())
    assert count_mesh_triangles(path) == triangles


@pytest.mark.parametrize(
    ("name", "content"),
    [("a.glb", bytes(64)), ("a.gltf", b"{}"), ("a.gltf", b"[1]"), ("a.obj", b"v 0 0 0")],
)
def test_wp116k_what_cannot_be_counted_is_none(tmp_path: Path, name: str, content: bytes) -> None:
    """WP-1.16k: it is then judged from its size."""
    (tmp_path / name).write_bytes(content)
    assert count_mesh_triangles(tmp_path / name) is None
    assert count_mesh_triangles(tmp_path / "absent.glb") is None


def test_wp116k_the_count_is_that_of_the_mesh_as_read(tmp_path: Path) -> None:
    """Against the loader itself, on a box of 12 triangles written as glTF."""
    box = box_mesh()
    positions = box.vertices.astype("<f4").tobytes()
    indices = box.faces.astype("<u4").tobytes()
    import base64

    document = {
        "asset": {"version": "2.0"},
        "buffers": [
            {
                "byteLength": len(positions) + len(indices),
                "uri": "data:application/octet-stream;base64,"
                + base64.b64encode(positions + indices).decode(),
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(box.vertices), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": box.faces.size, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
    }
    data = json.dumps(document).encode()
    path = tmp_path / "box.gltf"
    path.write_bytes(data)
    assert count_mesh_triangles(path) == len(load_mesh(data, "box.gltf").faces) == 12
