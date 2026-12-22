import base64
import io
import json
import zlib

import numpy as np
import pytest
from PIL import Image

from orss.errors import RenderError
from orss.render import meshio
from orss.render.meshio import load_mesh
from orss.scene.mesh_slots import read_mesh_bounds, read_mesh_slots

OBJ = b"""\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 2
usemtl paint
f 1/1/1 2/2/1 3/3/1
usemtl glazing
f -4/1/1 -2/3/1 -1/4/1
"""


def test_obj_slots_normals_and_texture_coordinates():
    mesh = load_mesh(OBJ, "a.obj")
    assert mesh.slots == ("paint", "glazing")
    assert mesh.face_slot.tolist() == [0, 1]
    assert set(mesh.slots) == set(read_mesh_slots(OBJ, "a.obj").names)
    np.testing.assert_allclose(mesh.normals, np.broadcast_to([0, 0, 1], (2, 3, 3)))
    np.testing.assert_allclose(mesh.uvs[1], [[0, 0], [1, 1], [0, 1]])


def test_obj_polygons_become_fans_and_are_flat_without_normals():
    mesh = load_mesh(b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n", "a.obj")
    assert mesh.faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert mesh.normals is None
    assert mesh.uvs is None
    assert mesh.slots == (None,)


PLY_HEADER = """ply
format {form} 1.0
element vertex 4
property float x
property float y
property float z
property float s
property float t
element face 1
property list uchar int vertex_indices
end_header
"""


@pytest.mark.parametrize("form", ["ascii", "binary_little_endian"])
def test_ply(form):
    points = [(0, 0, 0, 0, 0), (1, 0, 0, 1, 0), (1, 1, 0, 1, 1), (0, 1, 2, 0, 1)]
    header = PLY_HEADER.format(form=form).encode()
    if form == "ascii":
        body = "".join(" ".join(map(str, p)) + "\n" for p in points).encode() + b"4 0 1 2 3\n"
    else:
        body = np.array(points, "<f4").tobytes() + bytes([4]) + np.arange(4, dtype="<i4").tobytes()
    mesh = load_mesh(header + body, "a.ply")
    assert mesh.faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    np.testing.assert_allclose(mesh.vertices[3], [0, 1, 2])
    np.testing.assert_allclose(mesh.uvs[0, 2], [1, 1])


def _png(alpha: np.ndarray) -> bytes:
    rgba = np.full((*alpha.shape, 4), 200, np.uint8)
    rgba[..., 3] = alpha
    out = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(out, "PNG")
    return out.getvalue()


def glb(mask_alpha: np.ndarray | None = None, image: bytes | None = None, **extra) -> bytes:
    """A unit quad standing in glTF's xy plane (y up), placed by a translated, scaled node."""
    positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], "<f4")
    normals = np.tile(np.array([0, 0, 1], "<f4"), (4, 1))
    uvs = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], "<f4")  # glTF: v down
    indices = np.array([0, 1, 2, 0, 2, 3], "<u2")
    blobs = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes()]
    if mask_alpha is not None:
        image = _png(mask_alpha)
    if image is not None:
        blobs.append(image)
    views, binary = [], b""
    for blob in blobs:
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(blob)})
        binary += blob + b"\0" * (-len(blob) % 4)
    accessor = lambda view, kind, count, component=5126: {  # noqa: E731
        "bufferView": view, "type": kind, "count": count, "componentType": component,
        "min": [0, 0, 0], "max": [1, 1, 0],
    }  # fmt: skip
    material = {"name": "leaf"}
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"children": [1], "translation": [0, 0, -2]}, {"mesh": 0, "scale": [2, 3, 1]}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0}]}],
        "materials": [material],
        "accessors": [accessor(0, "VEC3", 4), accessor(1, "VEC3", 4), accessor(2, "VEC2", 4),
                      accessor(3, "SCALAR", 6, 5123)],
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
        **extra,
    }  # fmt: skip
    if image is not None:
        material["alphaMode"] = "MASK"
        material["pbrMetallicRoughness"] = {"baseColorTexture": {"index": 0}}
        document["textures"] = [{"source": 0}]
        document["images"] = [{"bufferView": 4, "mimeType": "image/png"}]
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    chunks = len(text).to_bytes(4, "little") + b"JSON" + text
    chunks += len(binary).to_bytes(4, "little") + b"BIN\0" + binary
    return b"glTF" + (2).to_bytes(4, "little") + (12 + len(chunks)).to_bytes(4, "little") + chunks


def test_glb_is_turned_z_up_with_node_transforms():
    data = glb()
    mesh = load_mesh(data, "a.glb")
    # (x, y, z) -> (x, -z, y): height is up, the node's -2 in glTF z goes 2 north
    np.testing.assert_allclose(mesh.vertices.min(axis=0), [0, 2, 0])
    np.testing.assert_allclose(mesh.vertices.max(axis=0), [2, 2, 3])
    np.testing.assert_allclose(mesh.normals[0, 0], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(mesh.uvs[0], [[0, 0], [1, 0], [1, 1]])
    assert mesh.slots == ("leaf",)
    assert not mesh.masks
    bounds = read_mesh_bounds(data, "a.glb")
    np.testing.assert_allclose(bounds, [mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)])


def test_glb_alpha_mask():
    mesh = load_mesh(glb(np.array([[255, 0]], np.uint8)), "a.glb")
    assert len(mesh.masks) == 1
    assert mesh.masks[0].cutoff == 0.5
    np.testing.assert_allclose(mesh.masks[0].alpha.values, [[1, 0]])
    assert mesh.face_mask.tolist() == [0, 0]


def declared_png(width: int, height: int) -> bytes:
    """A PNG of under 100 bytes whose header declares ``width`` by ``height``."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body)
        return len(body).to_bytes(4, "big") + kind + body + crc.to_bytes(4, "big")

    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 6, 0, 0, 0])
    pixels = zlib.compress(b"\0" * 16)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize(("width", "height"), [(4097, 1), (9000, 9000), (100_000, 100_000)])
def test_a_small_file_declaring_a_huge_cut_out_is_refused_before_decoding(
    width, height, monkeypatch
):
    def decoded(*_args, **_kwargs):
        raise AssertionError("the picture was decoded")

    monkeypatch.setattr(Image.Image, "convert", decoded)
    data = glb(image=declared_png(width, height))
    assert len(data) < 2000
    with pytest.raises(RenderError, match="more than 4096 pixels on a side"):
        load_mesh(data, "a.glb")


def test_cut_out_textures_have_a_total_limit(monkeypatch):
    monkeypatch.setattr(meshio, "MAX_MASK_TEXELS", 1)
    with pytest.raises(RenderError, match="pixels together"):
        load_mesh(glb(np.array([[255, 0]], np.uint8)), "a.glb")


def test_gltf_with_data_uri_and_external_buffer():
    data = glb()
    length = int.from_bytes(data[12:16], "little")
    document = json.loads(data[20 : 20 + length])
    binary = data[28 + length :]
    document["buffers"][0]["uri"] = (
        "data:application/octet-stream;base64," + base64.b64encode(binary).decode()
    )
    inline = load_mesh(json.dumps(document).encode(), "a.gltf")
    document["buffers"][0]["uri"] = "a.bin"
    text = json.dumps(document).encode()
    outside = load_mesh(text, "a.gltf", lambda name: binary)
    np.testing.assert_array_equal(inline.vertices, outside.vertices)
    for bad in ("../a.bin", "/etc/passwd", "http://x/a.bin"):
        document["buffers"][0]["uri"] = bad
        with pytest.raises(RenderError, match="may not be read"):
            load_mesh(json.dumps(document).encode(), "a.gltf", lambda name: binary)


@pytest.mark.parametrize(
    ("data", "path", "what"),
    [
        (b"", "a.stl", "must be"),
        (b"v 0 0 0\n", "a.obj", "no faces"),
        (b"v 0 0 0\nf 1 2 3\n", "a.obj", "element"),
        (b"v 0 0 0\nf 1 1\n", "a.obj", "fewer than three"),
        (b"not ply", "a.ply", "PLY"),
        (b"glTFxxxxxxxxxxxxxxxx", "a.glb", "binary glTF"),
        (b"{", "a.gltf", "not a readable"),
        (glb(extensionsRequired=["KHR_draco_mesh_compression"]), "a.glb", "draco"),
    ],
)
def test_refusals(data, path, what):
    with pytest.raises(RenderError, match=what):
        load_mesh(data, path)


@pytest.mark.parametrize(
    ("data", "name", "message"),
    [
        (b"", "a.stl", "must be"),
        (b"v 0 0 0\n", "a.obj", "no faces"),
        (b"v 0 0 0\nv 1 0 0\nf 1 2\n", "a.obj", "fewer than three"),
        (b"v 0 0 0\nf 1 2 3\n", "a.obj", "element 2 of 1"),
        (b"hello", "a.ply", "not a PLY"),
        (b"ply\nformat ascii 1.0\nend_header\n", "a.ply", "vertex and face"),
        (b"ply\nformat other 1.0\nend_header\n", "a.ply", "not a readable ply"),
        (b"glTF" + bytes(40), "a.glb", "binary glTF"),
        (b'{"extensionsRequired": ["KHR_draco_mesh_compression"]}', "a.gltf", "draco"),
        (b'{"asset": {}}', "a.gltf", "no triangles"),
        (b'{"nodes": [{"children": [1]}, {"children": [1]}]}', "a.gltf", "too many nodes"),
        (
            b'{"meshes": [{"primitives": [{"mode": 5, "attributes": {}}]}]}',
            "a.gltf",
            "plain triangles",
        ),
    ],
)
def test_unusable_files_are_refused_by_reason(data, name, message):
    with pytest.raises(RenderError, match=message):
        load_mesh(data, name)
