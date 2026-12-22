"""The one reader of a scene's files, and the limits compile_scene applies."""

import hashlib
import json

import numpy as np
import pytest
from tests.render.test_meshio import glb
from tests.render.test_scene import box, scene

from orss.errors import RenderError
from orss.render import assets as assets_module
from orss.render.assets import AssetFiles
from orss.render.geometry import sphere_mesh
from orss.render.scene import SPHERE_RADIUS_ERROR, compile_scene, sphere_level

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


def mesh_object(path, instance=1):
    return {**box(0, "grey", instance), "geometry": {"type": "mesh", "path": path}}


def sphere(radius_m, x=0.0, instance=1):
    return {**box(x, "grey", instance), "geometry": {"type": "sphere", "radius_m": radius_m}}


def external_gltf():
    """The test quad with its binary chunk in a .bin file beside the .gltf."""
    data = glb(np.full((4, 4), 255, np.uint8))
    length = int.from_bytes(data[12:16], "little")
    document = json.loads(data[20 : 20 + length])
    document["buffers"][0]["uri"] = "quad.bin"
    return json.dumps(document).encode(), data[28 + length :]


def test_every_file_used_is_recorded_with_the_hash_of_its_bytes(tmp_path):
    (tmp_path / "models").mkdir()
    document, binary = external_gltf()
    files = {"models/quad.gltf": document, "models/quad.bin": binary, "tri.obj": OBJ.encode()}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    objects = {"a": mesh_object("models/quad.gltf"), "b": mesh_object("tri.obj", 2)}
    compiled = compile_scene(scene(objects, {}), assets_dir=tmp_path)
    assert compiled.files == {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}


def test_a_file_is_read_once_so_the_hash_is_of_what_was_used(tmp_path):
    (tmp_path / "tri.obj").write_text(OBJ)
    files = AssetFiles(tmp_path)
    first = files.read("tri.obj")
    (tmp_path / "tri.obj").write_text("changed")
    assert files.read("tri.obj") == first
    assert files.digests == {"tri.obj": hashlib.sha256(first).hexdigest()}


@pytest.mark.parametrize(
    ("path", "why"),
    [("Tri.obj", "letter case|no file"), ("../tri.obj", "plain relative"), ("x.obj", "no file")],
)
def test_paths_follow_the_rule_of_the_planning_checks(tmp_path, path, why):
    (tmp_path / "tri.obj").write_text(OBJ)
    with pytest.raises(RenderError, match=why):
        AssetFiles(tmp_path).read(path)


def test_size_limits_per_file_and_per_scene(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).write_bytes(b"x" * 60)
    monkeypatch.setattr(assets_module, "MAX_MESH_BYTES", 50)
    with pytest.raises(RenderError, match="larger"):
        AssetFiles(tmp_path).read("a")
    monkeypatch.setattr(assets_module, "MAX_MESH_BYTES", 80)
    monkeypatch.setattr(assets_module, "MAX_TOTAL_MESH_BYTES", 100)
    files = AssetFiles(tmp_path)
    files.read("a")
    with pytest.raises(RenderError, match="larger"):
        files.read("b")


def test_a_bad_mesh_names_the_object(tmp_path):
    (tmp_path / "bad.ply").write_bytes(b"ply\nend_header\n")
    with pytest.raises(RenderError, match="readable") as failure:
        compile_scene(scene({"rock": mesh_object("bad.ply")}, {}), assets_dir=tmp_path)
    assert failure.value.pointer == "/objects/rock/geometry/path"
    assert failure.value.details == {"pointer": "/objects/rock/geometry/path"}


@pytest.mark.parametrize("radius_m", [0.05, 0.5, 2.0, 8.0, 100.0])
def test_sphere_facets_stay_within_the_stated_error(radius_m):
    level = sphere_level(radius_m)
    mesh = sphere_mesh(level)
    out = np.linalg.norm(mesh.vertices, axis=1).max() - 1
    corners = mesh.vertices[mesh.faces]
    midpoints = (corners + np.roll(corners, 1, axis=1)) / 2
    inside = 1 - min(np.linalg.norm(midpoints, axis=2).min(), 1)
    error = max(out, inside)
    assert error <= SPHERE_RADIUS_ERROR[level] * 1.01
    assert error * radius_m <= 0.005 * 1.01 or level == 5


def test_pixel_size_sets_the_sphere_detail():
    assert sphere_level(1.0, 10.0) == 2
    assert sphere_level(1.0, 0.01) == 4
    assert sphere_level(1.0, 0.001) == 5


def test_a_thousand_spheres_compile_and_too_many_triangles_name_objects(monkeypatch):
    objects = {f"s{i}": sphere(0.5, 2.0 * i, i + 1) for i in range(1000)}
    compiled = compile_scene(scene(objects, {}))
    total = sum(len(compiled.meshes[i.mesh].faces) for i in compiled.instances)
    assert total < 2_000_000
    monkeypatch.setattr("orss.render.scene.MAX_FLATTENED_TRIANGLES", 100_000)
    with pytest.raises(RenderError, match="triangles") as failure:
        compile_scene(scene(objects, {}))
    assert failure.value.pointer == "/objects"


def test_a_vertex_very_far_away_is_reported(tmp_path):
    (tmp_path / "far.obj").write_text("v 0 0 0\nv 1e30 0 0\nv 0 1 0\nf 1 2 3\n")
    compiled = compile_scene(scene({"a": mesh_object("far.obj")}, {}), assets_dir=tmp_path)
    (note,) = compiled.issues
    assert note.startswith("/objects/a/geometry/path")
    assert "units" in note


def test_layered_surfaces_are_refused_by_name():
    road = {"type": "layered", "base": {"material": "grey"}}
    document = scene({"a": box(0, "road")}, {"road": road})
    with pytest.raises(RenderError, match="layered") as failure:
        compile_scene(document)
    assert failure.value.pointer == "/materials/road"
