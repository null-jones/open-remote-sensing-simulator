"""WP-2.3b: materials, textures, meshes, limits."""

import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from view_helpers import Glb, box, scene_of

from orss.errors import OrssError, RenderError, ViewTooLargeError
from orss.scene.layered import compile_scene
from orss.scene.scatter import expand_scatter
from orss.scene.spec.models import SceneSpec
from orss.services.geometry.models import GeometryProblem, GeometryReport, ObjectCounts
from orss.services.projects import Workspace
from orss.services.recipes import asset_library, recipe_document, save_recipe
from orss.services.scene3d import build_view
from orss.services.scene3d import view as view_module
from orss.services.scene3d.colour import linear_to_srgb, reflectance_to_linear_rgb
from orss.services.scene3d.meshes import CutOut, SimpleMesh, file_mesh_loader, primitive
from orss.services.scene3d.view import view_of
from orss.services.specs.documents import check_text

RED = {"reflectance": {"type": "tabulated", "wavelength_nm": [350, 590, 610, 1100],
                       "values": [0.05, 0.05, 0.7, 0.7]}}  # fmt: skip
INFRARED = {
    "reflectance": {"type": "tabulated", "wavelength_nm": [900, 1100], "values": [0.4, 0.4]}
}
CLASS = {"reflectance": {"type": "class", "class": "paint.automotive.red"}}


def linear(channel: np.ndarray) -> np.ndarray:
    c = channel / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def material_of(glb: Glb, name: str) -> dict:
    for extras, mesh, _ in glb.copies():
        if extras["id"] == name:
            number = glb.json["meshes"][mesh]["primitives"][0]["material"]
            return glb.json["materials"][number]
    raise KeyError(name)


def draw(scene, **more):
    return view_of(scene, name="s", run=None, revision="r", mesh_bounds={}, **more)


def test_base_colour_is_the_materials_colour_in_linear_srgb() -> None:
    scene = scene_of(
        {"a": box(0, 0, 1, [1, 1, 2], 1), "b": box(3, 0, 1, [1, 1, 2], 2, material="red")},
        {"red": RED},
    )
    view = draw(scene)
    glb = Glb(view.glb)
    assert material_of(glb, "a")["pbrMetallicRoughness"]["baseColorFactor"] == [0.5, 0.5, 0.5, 1]
    wanted = reflectance_to_linear_rgb([350, 590, 610, 1100], [0.05, 0.05, 0.7, 0.7])
    assert wanted is not None
    found = material_of(glb, "b")["pbrMetallicRoughness"]["baseColorFactor"]
    assert found[:3] == pytest.approx(list(wanted), abs=1e-6)
    hexes = {o.id: o.colour for o in view.info.objects}
    assert hexes["a"] == "#bcbcbc"  # sRGB of linear 0.5
    assert view.info.ground.colour == "#595959"  # sRGB of linear 0.1


@pytest.mark.parametrize(
    ("material", "why"),
    [(CLASS, "not in the pack"), (INFRARED, "visible")],
)
def test_a_material_without_a_colour_shows_the_pattern_and_why(material: dict, why: str) -> None:
    scene = scene_of({"a": box(0, 0, 1, [1, 1, 2], 1, material="x")}, {"x": material})
    view = draw(scene, spectra=lambda material, instance_id: "not in the pack")
    (obj,) = view.info.objects
    assert obj.colour is None
    assert why in (obj.no_colour or "")
    glb = Glb(view.glb)
    drawn = material_of(glb, "a")
    assert why in drawn["extras"]["no_colour"]
    number = drawn["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    picture = np.array(Image.open(io.BytesIO(glb.image(glb.json["textures"][number]["source"]))))
    magenta = picture[0, 0]
    assert magenta[0] > 200
    assert magenta[2] > 200
    assert magenta[1] < 20
    assert any("magenta" in n for n in view.info.notes)


@pytest.mark.parametrize(
    "material", [CLASS, {"reflectance": {"type": "library", "spectrum_ids": ["a:b"]}}]
)
def test_a_measured_material_with_no_pack_is_a_placeholder_grey(material: dict) -> None:
    view = draw(scene_of({"a": box(0, 0, 1, [1, 1, 2], 1, material="x")}, {"x": material}))
    (obj,) = view.info.objects
    assert obj.colour is not None
    assert obj.colour[1:3] == obj.colour[3:5] == obj.colour[5:7]
    assert "material pack" in (obj.no_colour or "")
    assert view.info.material_notice is not None
    assert "textures" not in Glb(view.glb).json
    assert not any("magenta" in n for n in view.info.notes)


def test_a_spectrum_lookup_supplies_class_spectra() -> None:
    asked = []

    def lookup(material, instance_id):
        asked.append((material.material_id, instance_id))
        return [380, 780], [0.25, 0.25]

    scene = scene_of({"a": box(0, 0, 1, [1, 1, 2], 7, material="x")}, {"x": CLASS})
    (obj,) = draw(scene, spectra=lookup).info.objects
    assert obj.colour == "#898989"
    assert asked == [("x", 7)]


def layered_scene(**objects):
    materials = {
        "dark": {"reflectance": 0.05},
        "pale": {"reflectance": 0.6},
        "car_park": {
            "type": "layered",
            "area": {"type": "rectangle", "center_m": [5, 4], "size_m": [10, 8]},
            "base": {"material": "dark"},
            "layers": [
                {"type": "noise", "name": "n", "material": "pale", "coverage": 0.4,
                 "scales_m": [1.5]},
                {"type": "markings", "name": "m", "material": "paint",
                 "strokes": [{"type": "segment", "start_m": [1, 1], "end_m": [9, 1],
                              "width_m": 0.5}]},
            ],
        },
    }  # fmt: skip
    return scene_of(objects, materials, ground={"material": "car_park"}, seed=4)


def texture_of(glb: Glb, material_name: str) -> np.ndarray:
    (found,) = [m for m in glb.json["materials"] if m["name"] == material_name]
    number = found["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    png = glb.image(glb.json["textures"][number]["source"])
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def test_a_layered_grounds_mean_colour_is_the_abundance_weighted_mean() -> None:
    scene = layered_scene()
    view = draw(scene)
    glb = Glb(view.glb)
    (detail,) = [t for t in view.info.textures if t.target == "ground"]
    picture = linear(texture_of(glb, "surface:ground").astype(float))
    # The rectangle the texture covers, from the node that carries it.
    ground = glb.placed("ground")
    west, south = ground[:, :2].min(0)
    east, north = ground[:, :2].max(0)
    if len(view.info.textures) > 1:  # the first node of that name is the detail plate
        assert east - west < view.info.ground.extent_m[2] - view.info.ground.extent_m[0]
    assert detail.texel_cm == pytest.approx(100 * (east - west) / detail.width, rel=0.02, abs=0)

    compiled = compile_scene(scene)
    surface = compiled.surface(0)
    values = np.array([compiled.materials[i].spectrum.value for i in surface.indices])
    n = 900
    xs = west + (np.arange(n) + 0.5) / n * (east - west)
    ys = south + (np.arange(n) + 0.5) / n * (north - south)
    x, y = np.meshgrid(xs, ys)
    expected = values @ surface.weights(np.column_stack([x.ravel(), y.ravel()])).mean(axis=1)
    # 8-bit sRGB rounds by up to half a step; point sampling of the edges adds a little.
    assert picture.mean() == pytest.approx(expected, abs=0.004)
    assert picture.std() > 0.05  # it has features; it is not one flat colour


def test_north_is_the_top_row_of_the_texture_and_east_its_right() -> None:
    """The marking runs along the south side, y = 1: low in the picture, not high."""
    glb = Glb(draw(layered_scene()).glb)
    picture = linear(texture_of(glb, "surface:ground").astype(float))[..., 0]
    painted = np.abs(picture - 0.5) < 0.02
    rows = np.flatnonzero(painted.mean(axis=1) > 0.5)
    assert len(rows)
    assert rows.min() > picture.shape[0] / 2
    mesh = next(m for e, m, _ in glb.copies() if e["id"] == "ground")
    primitive_ = glb.json["meshes"][mesh]["primitives"][0]
    uv = glb.accessor(primitive_["attributes"]["TEXCOORD_0"])
    position = glb.accessor(primitive_["attributes"]["POSITION"])
    north_east = np.argmax(position[:, 0] - position[:, 2])
    assert uv[north_east].tolist() == [1.0, 0.0]  # glTF's v = 0 is the image's top row


def test_an_object_with_a_layered_surface_gets_its_own_texture() -> None:
    scene = layered_scene(
        roof=box(5, 4, 1, [6, 4, 2], 1, material="car_park"),
        roof_2=box(20, 4, 1, [6, 4, 2], 2, material="car_park"),
    )
    view = draw(scene)
    assert {t.target for t in view.info.textures} >= {"roof", "roof_2"}
    assert all(o.textured for o in view.info.objects)
    glb = Glb(view.glb)
    np.testing.assert_allclose(glb.placed("roof").max(0), [8, 6, 2], atol=1e-3)


def test_more_layered_objects_than_the_limit_show_their_mean_colour(monkeypatch) -> None:
    monkeypatch.setattr(view_module, "MAX_TEXTURED_OBJECTS", 1)
    scene = layered_scene(
        one=box(1, 1, 1, [1, 1, 1], 1, material="car_park"),
        two=box(5, 1, 1, [1, 1, 1], 2, material="car_park"),
    )
    view = draw(scene)
    assert [o.textured for o in view.info.objects] == [True, False]
    assert view.info.objects[1].colour is not None
    assert any("first 1 layered" in n for n in view.info.notes)


def test_dirt_mixes_its_colour_in_by_its_amount() -> None:
    scene = scene_of(
        {"a": box(0, 0, 1, [1, 1, 2], 1, dirt={"material": "mud", "amount": 0.5})},
        {"mud": {"reflectance": 0.1}},
    )
    (obj,) = draw(scene).info.objects
    expected = linear_to_srgb(np.array(0.5 * 0.5 + 0.5 * 0.1))
    assert obj.colour == "#" + f"{round(float(expected) * 255):02x}" * 3


MESH = {"geometry": {"type": "mesh", "path": "meshes/tree.glb"}, "material": "paint",
        "semantic_class": "tree", "instance_id": 1,
        "transform": {"translation_m": [3, 4, 0], "scale": [2, 2, 2]}}  # fmt: skip
BOUNDS = {"meshes/tree.glb": ((-1.0, -1.0, 0.0), (1.0, 1.0, 3.0))}


def test_without_a_mesh_reader_a_mesh_is_a_marked_bounding_box() -> None:
    scene = scene_of({"tree": MESH})
    view = view_of(scene, name="s", run=None, revision="r", mesh_bounds=BOUNDS)
    (obj,) = view.info.objects
    assert obj.drawn
    assert "not read" in (obj.note or "")
    glb = Glb(view.glb)
    points = glb.placed("tree")
    np.testing.assert_allclose(points.min(0), [1, 2, 0], atol=1e-3)
    np.testing.assert_allclose(points.max(0), [5, 6, 6], atol=1e-3)
    assert material_of(glb, "tree")["alphaMode"] == "BLEND"


def test_a_mesh_without_known_extent_is_listed_and_not_drawn() -> None:
    view = view_of(scene_of({"tree": MESH}), name="s", run=None, revision="r", mesh_bounds={})
    (obj,) = view.info.objects
    assert not obj.drawn
    assert obj.size_m is None
    assert obj.height_m is None
    assert "not drawn, size unknown (a pin marks the place): 1 object (tree)" in view.info.notes
    assert "Put a readable file at meshes/tree.glb" in (obj.note or "")


def leaf_tree() -> SimpleMesh:
    """A trunk (slot 'bark') and a leaf card (slot 'leaf') with a cut-out."""
    card = primitive("plane")
    trunk = primitive("box")
    vertices = np.concatenate([trunk.vertices, card.vertices + np.array([0, 0, 2])])
    faces = np.concatenate([trunk.faces, card.faces + len(trunk.vertices)])
    alpha = np.full((8, 8), 255, np.uint8)
    alpha[:4] = 0
    return SimpleMesh(
        vertices,
        faces,
        np.concatenate([np.zeros((len(trunk.faces), 3, 2)), card.uvs]),
        np.array([0] * len(trunk.faces) + [1] * len(card.faces)),
        ("bark", "leaf"),
        (CutOut(alpha, 0.4),),
        np.array([-1] * len(trunk.faces) + [0] * len(card.faces)),
    )


def test_a_mesh_reader_plugs_in_with_slots_two_sided_leaves_and_masks() -> None:
    tree = MESH | {"slots": {"leaf": "green"}}
    scene = scene_of({"tree": tree}, {"green": {"reflectance": 0.3}})
    view = view_of(
        scene, name="s", run=None, revision="r", mesh_bounds=BOUNDS, loader=lambda p: leaf_tree()
    )
    glb = Glb(view.glb)
    (mesh,) = [m for e, m, _ in glb.copies() if e["id"] == "tree"]
    bark, leaf = (
        glb.json["materials"][p["material"]] for p in glb.json["meshes"][mesh]["primitives"]
    )
    assert bark["doubleSided"]
    assert leaf["doubleSided"]
    assert leaf["alphaMode"] == "MASK"
    assert leaf["alphaCutoff"] == 0.4
    assert bark["pbrMetallicRoughness"]["baseColorFactor"][0] == 0.5
    assert leaf["pbrMetallicRoughness"]["baseColorFactor"][0] == pytest.approx(0.3)
    (obj,) = view.info.objects
    assert obj.note is None
    # scale 2: the trunk's unit box is 2 m, the card 4 m up.
    points = glb.placed("tree")
    np.testing.assert_allclose(points.max(0), [4, 5, 4], atol=1e-3)


def test_a_mesh_that_cannot_be_read_says_so_and_shows_its_box() -> None:
    def broken(path: str):
        raise OrssError("is not a readable glb mesh")

    view = view_of(
        scene_of({"tree": MESH}), name="s", run=None, revision="r", mesh_bounds=BOUNDS,
        loader=broken,
    )  # fmt: skip
    (obj,) = view.info.objects
    assert "not a readable" in (obj.note or "")


def test_geometry_check_failures_are_marked_on_the_objects_they_name() -> None:
    scene = scene_of({"sunk": box(0, 0, -3, [1, 1, 1], 1), "fine": box(9, 0, 0.5, [1, 1, 1], 2)})
    view = draw(scene)
    found = {o.id: o.problems for o in view.info.objects}
    assert found["sunk"]
    assert not found["fine"]
    (check,) = [c for c in view.info.checks if "sunk" in c.objects]
    assert check.text == "sunk is below the ground"
    assert check.more == 0
    assert "translation_m" in check.advice


def test_each_overlapping_pair_has_its_own_short_line() -> None:
    scene = scene_of({f"b{i}": box(i * 1.2, 0, 1, [2, 2, 2], i + 1) for i in range(14)})
    lines = draw(scene).info.checks
    pairs = [c for c in lines if " overlaps " in c.text]
    assert len(pairs) == 10  # the first few have a line ...
    assert all(len(c.objects) == 2 and c.text == " overlaps ".join(c.objects) for c in pairs)
    assert [c.more for c in pairs] == [0] * 9 + [13 - 10]  # ... and the last counts the rest


def test_too_many_triangles_are_refused_before_anything_is_baked(monkeypatch) -> None:
    monkeypatch.setattr(view_module, "MAX_TRIANGLES", 30)
    monkeypatch.setattr(view_module, "compile_scene", lambda *a: pytest.fail("work was done"))
    scene = scene_of({f"b{i}": box(i * 3, 0, 1, [1, 1, 1], i + 1) for i in range(5)})
    with pytest.raises(ViewTooLargeError, match="fewer"):
        draw(scene)


def test_too_many_bytes_are_refused(monkeypatch) -> None:
    monkeypatch.setattr(view_module, "MAX_GLB_BYTES", 100)
    with pytest.raises(ViewTooLargeError, match="smaller texture"):
        draw(scene_of({"a": box(0, 0, 1, [1, 1, 1], 1)}))


def test_the_texture_budget_bounds_the_points_evaluated(monkeypatch) -> None:
    monkeypatch.setattr(view_module, "MAX_BAKE_POINTS", 20_000)
    seen = []
    original = view_module._bake

    def bake(surface, colours, rect, width, height, samples, state=None):
        seen.append(width * height * samples * samples)
        return original(surface, colours, rect, width, height, samples)

    monkeypatch.setattr(view_module, "_bake", bake)
    view = draw(layered_scene())
    assert sum(seen[:-1]) <= 20_000  # the last is the mean colour's fixed 4096 samples
    assert all(t.width * t.height <= 20_000 for t in view.info.textures)


def test_the_same_scene_gives_the_same_bytes() -> None:
    assert draw(layered_scene()).glb == draw(layered_scene()).glb


def test_an_empty_scene_has_a_ground() -> None:
    view = draw(scene_of({}))
    assert view.info.objects == ()
    west, south, east, north = view.info.ground.extent_m
    assert east - west >= 20
    assert north - south >= 20


def test_scatter_must_be_expanded_first() -> None:
    scatter = {"c": {"count": 1, "region": {"type": "rectangle", "size_m": [9, 9]},
                     "choices": [{"geometry": {"type": "box", "size_m": [1, 1, 1]},
                                  "material": "paint", "semantic_class": "x"}]}}  # fmt: skip
    with pytest.raises(ValueError, match="expand"):
        draw(scene_of({}, scatter=scatter))
    assert expand_scatter(scene_of({}, scatter=scatter)).objects


TRIANGLE_OBJ = "usemtl leaf\nv 0 0 0\nv 1 0 0\nv 0 0 2\nvn 0 -1 0\nf 1//1 2//1 3//1\n"


def test_a_mesh_file_is_read_by_the_renderers_reader(tmp_path) -> None:
    """The geometry drawn is the renderer's: OBJ is z up, as it takes it."""
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "tree.obj").write_text(TRIANGLE_OBJ)
    tree = MESH | {"geometry": {"type": "mesh", "path": "meshes/tree.obj"}}
    bounds = {"meshes/tree.obj": ((0.0, 0.0, 0.0), (1.0, 0.0, 2.0))}
    view = view_of(
        scene_of({"tree": tree}), name="s", run=None, revision="r", mesh_bounds=bounds,
        loader=file_mesh_loader(tmp_path),
    )  # fmt: skip
    (obj,) = view.info.objects
    assert obj.note is None
    assert not obj.placeholder
    np.testing.assert_allclose(Glb(view.glb).placed("tree").max(0), [5, 4, 4], atol=1e-3)


@pytest.mark.parametrize("path", ["../outside.obj", "meshes/none.obj", "meshes/bad.glb"])
def test_a_mesh_file_that_the_renderer_would_refuse_is_refused_here(tmp_path, path: str) -> None:
    (tmp_path / "scenes" / "meshes").mkdir(parents=True)
    (tmp_path / "outside.obj").write_text(TRIANGLE_OBJ)
    (tmp_path / "scenes" / "meshes" / "bad.glb").write_bytes(b"glTF" + bytes(20))
    with pytest.raises(RenderError):
        file_mesh_loader(tmp_path / "scenes")(path)


def test_meshes_that_differ_only_in_material_share_their_geometry() -> None:
    scene = scene_of(
        {"a": box(0, 0, 1, [1, 1, 1], 1), "b": box(3, 0, 1, [1, 1, 1], 2, material="red")},
        {"red": RED},
    )
    glb = Glb(draw(scene).glb)
    positions = [
        glb.json["meshes"][mesh]["primitives"][0]["attributes"]["POSITION"]
        for extras, mesh, _ in glb.copies()
        if extras["id"] in ("a", "b")
    ]
    assert len(positions) == 2
    assert positions[0] == positions[1]


def grid(side: int) -> SimpleMesh:
    """A flat mesh of ``2 side**2`` triangles, 1 m square."""
    at = np.linspace(-0.5, 0.5, side + 1)
    x, y = np.meshgrid(at, at)
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    number = np.arange(x.size).reshape(x.shape)
    a, b, c, d = number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]
    faces = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((a, b, c), (a, c, d))]).astype(
        np.int64
    )
    return SimpleMesh(points, faces)


def models(*sizes_m: float, materials: tuple[str, ...] = ()) -> tuple:
    """Objects o1, o2, ... using the mesh file ``m.obj``, ``sizes_m`` across, side by side."""
    objects = {
        f"o{n}": {
            **box(20 * n, 0, 0, [1, 1, 1], n),
            "geometry": {"type": "mesh", "path": "m.obj"},
            "transform": {"translation_m": [20 * n, 0, 0], "scale": [size, size, size]},
            **({"material": materials[n - 1]} if materials else {}),
        }
        for n, size in enumerate(sizes_m, 1)
    }
    bounds = {"m.obj": (np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 0.0]))}
    scene = scene_of(objects, {"red": RED})
    return scene, {"mesh_bounds": bounds, "loader": lambda path: grid(10)}


def drawn_of(scene, how: dict):
    return view_of(scene, name="s", run=None, revision="r", **how)


def test_a_model_in_two_colours_is_held_once() -> None:
    """WP-2.3d: the limits count what the browser holds."""
    scene, how = models(1, 2, 3, materials=("paint", "red", "paint"))
    view = drawn_of(scene, how)
    glb = Glb(view.glb)
    positions = {
        p["attributes"]["POSITION"]
        for _, mesh, _ in glb.copies()
        for p in glb.json["meshes"][mesh]["primitives"]
        if glb.json["accessors"][p["indices"]]["count"] == 600
    }
    assert len(positions) == 1
    assert len(glb.json["meshes"]) >= 2  # two colours
    assert view.info.triangles >= 600
    assert view.info.stored_triangles < 250  # the model once (200) and the ground


@pytest.mark.parametrize(("limit", "value"), [("MAX_TRIANGLES", 500), ("MAX_GLB_BYTES", 0)])
def test_beyond_a_limit_the_smallest_are_boxes_and_the_rest_are_whole(
    monkeypatch: pytest.MonkeyPatch, limit: str, value: int
) -> None:
    """WP-2.3d: a scene is never refused for what boxes can stand in for."""
    scene, how = models(1, 3, 2)
    if limit == "MAX_GLB_BYTES":  # a model per object, so that bytes add up
        scene, how = models(1, 3)
        second = scene.objects["o2"]
        scene.objects["o2"] = second.model_copy(
            update={"geometry": second.geometry.model_copy(update={"path": "n.obj"})}
        )
        how["mesh_bounds"]["n.obj"] = how["mesh_bounds"]["m.obj"]
        how["loader"] = lambda path: grid(30 if path == "m.obj" else 29)  # distinct
        value = len(drawn_of(scene, how).glb) - 10_000  # one of the two models too many
    monkeypatch.setattr(view_module, limit, value)
    view = drawn_of(scene, how)
    simplified = {o.id for o in view.info.objects if o.simplified}
    assert simplified, view.info.triangles
    assert "o2" not in simplified  # the largest
    assert "o1" in simplified  # the smallest
    assert all(o.drawn and not o.placeholder for o in view.info.objects)
    assert any("shown as boxes" in n for n in view.info.notes)
    glb = Glb(view.glb)
    box_size = {o.id: o.size_m for o in view.info.objects}["o1"]
    assert np.ptp(glb.placed("o1"), axis=0)[:2] == pytest.approx(box_size[:2], abs=1e-3)


def test_a_limit_on_what_is_held_counts_a_repeated_model_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(view_module, "MAX_STORED_TRIANGLES", 250)
    view = drawn_of(*models(1, 2, 3, 4))
    assert not any(o.simplified for o in view.info.objects)


def test_files_well_beyond_the_limit_are_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(view_module, "MAX_STORED_TRIANGLES", 50)
    scene, how = models(2, 1)
    scene = scene.model_copy(deep=True)
    second = scene.objects["o2"]
    scene.objects["o2"] = second.model_copy(
        update={"geometry": second.geometry.model_copy(update={"path": "n.obj"})}
    )
    how["mesh_bounds"]["n.obj"] = how["mesh_bounds"]["m.obj"]
    read: list[str] = []

    def loader(path: str) -> SimpleMesh:
        read.append(path)
        return grid(10)

    view = drawn_of(scene, {**how, "loader": loader})
    assert read == ["m.obj"]
    assert all(o.simplified for o in view.info.objects)


@pytest.mark.parametrize("columns", [3, 6, 8])
def test_the_quick_vertex_join_gives_what_np_unique_gives(columns: int) -> None:
    """WP-2.3e: the joined mesh is identical."""
    rng = np.random.default_rng(np.random.SeedSequence([2, 3, 5, columns]))
    # few distinct values, so that rows repeat and share leading columns; both zeros
    values = np.array([-1.5, -0.0, 0.0, 0.25, 3.0, 1e-30], dtype=np.float32)
    rows = values[rng.integers(len(values), size=(5000, columns))]
    rows[2500:] = rows[:2500]
    wanted, inverse = np.unique(rows, axis=0, return_inverse=True)
    found, place = view_module._join(rows)
    assert np.array_equal(found, wanted)
    assert np.array_equal(place, inverse.reshape(-1))


def test_the_vertex_join_is_right_even_if_hashes_collide(monkeypatch: pytest.MonkeyPatch) -> None:
    real = np.unique

    def colliding(array, *args, **kwargs):
        return real(array % np.uint64(3) if array.dtype == np.uint64 else array, *args, **kwargs)

    rows = np.arange(30, dtype=np.float32).reshape(10, 3)[::-1].copy()
    monkeypatch.setattr(view_module.np, "unique", colliding)
    found, place = view_module._join(rows)
    assert np.array_equal(found, rows[::-1])
    assert np.array_equal(found[place], rows)


def test_the_coarse_first_picture_has_the_colours_of_the_full_one() -> None:
    """WP-2.3e: the refinement does not change how bright a surface looks."""
    car = {**box(5, 4, 0.5, [3, 2, 1], 1), "material": "car_park"}
    full = draw(layered_scene(car=car))
    coarse = draw(layered_scene(car=car), coarse=True)
    assert coarse.info.coarse
    assert not full.info.coarse
    assert coarse.info.revision == full.info.revision
    sizes = {t.target: (t.width, t.height) for t in full.info.textures}
    assert len(sizes) >= 2  # the ground and the object
    for texture in coarse.info.textures:
        wide, high = sizes[texture.target]
        assert texture.width <= wide // 3
        assert texture.height <= high // 3
        name = f"surface:{texture.target}"
        means = [
            linear(texture_of(Glb(v.glb), name).astype(float)).reshape(-1, 3).mean(axis=0)
            for v in (coarse, full)
        ]
        # 0.01 of linear reflectance: under 3 levels of sRGB in a surface of 0.2
        assert means[0] == pytest.approx(means[1], abs=0.01), texture.target


def test_a_scene_with_nothing_to_bake_has_no_coarse_view() -> None:
    assert not draw(scene_of({"a": box(0, 0, 1, [1, 1, 1], 1)}), coarse=True).info.coarse


def test_a_view_made_from_kept_textures_and_meshes_is_the_same(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.3e: the second build reads what the first one baked."""
    monkeypatch.setattr(view_module, "_KEPT_POINTS", 1)
    monkeypatch.setattr(view_module, "_KEPT_FACES", 1)
    car = {**box(5, 4, 0.5, [3, 2, 1], 1), "material": "car_park"}
    without = draw(layered_scene(car=car)).glb
    monkeypatch.setenv("ORSS_VIEW_CACHE", str(tmp_path))
    first = draw(layered_scene(car=car)).glb
    entries = sorted(p.name for p in tmp_path.iterdir())
    monkeypatch.setattr(view_module, "_baked", lambda *a: pytest.fail("baked again"))
    monkeypatch.setattr(view_module, "_joined", lambda *a: pytest.fail("joined again"))
    assert draw(layered_scene(car=car)).glb == first == without
    assert sorted(p.name for p in tmp_path.iterdir()) == entries
    assert len(entries) > 3


def test_a_changed_surface_or_mesh_never_shows_a_kept_one(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.3e: with a cache already filled, every change gives what a fresh build gives."""
    monkeypatch.setattr(view_module, "_KEPT_POINTS", 1)
    monkeypatch.setattr(view_module, "_KEPT_FACES", 1)

    def scene(change: str = ""):
        made = layered_scene(tree=MESH)
        data = made.model_dump(mode="json", exclude_defaults=False)
        park = data["materials"]["car_park"]
        noise, paint = park["layers"]
        if change == "coverage":
            noise["coverage"] = 0.55
        if change == "width":
            paint["strokes"][0]["width_m"] = 0.9
        if change == "area":
            park["area"]["size_m"] = [12, 8]
        if change == "colour":
            data["materials"]["pale"]["reflectance"] = 0.45
        if change == "seed":
            data["seed"] = 5
        return type(made).model_validate(data)

    def mesh(height: float):
        def load(path: str) -> SimpleMesh:
            vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, height]], float)
            faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
            return SimpleMesh(vertices, faces)

        return load

    def glb(change: str = "", height: float = 1.0) -> bytes:
        bounds = {MESH["geometry"]["path"]: ((0.0, 0.0, 0.0), (1.0, 1.0, height))}
        return view_of(
            scene(change), name="s", run=None, revision="r", mesh_bounds=bounds,
            loader=mesh(height),
        ).glb  # fmt: skip

    changes = [("", 1.5), *[(c, 1.0) for c in ("coverage", "width", "area", "colour", "seed")]]
    fresh = [glb(*c) for c in changes]
    monkeypatch.setenv("ORSS_VIEW_CACHE", str(tmp_path))
    before = glb()
    for change, expected in zip(changes, fresh, strict=True):
        assert expected != before, change  # the change can be seen at all
        assert glb(*change) == expected, change


BUILDER = """
import hashlib, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import test_view as t
from orss.services.scene3d import view
view._KEPT_POINTS = view._KEPT_FACES = 1
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
scene = t.layered_scene(car={**t.box(5, 4, 0.5, [3, 2, 1], 1), "material": "car_park"})
print(hashlib.sha256(t.draw(scene).glb).hexdigest())
"""


def test_two_servers_building_the_same_scene_leave_a_valid_cache(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.3e: both write the same entries at once; what stays is complete and right."""
    cache, go = tmp_path / "cache", tmp_path / "go"
    car = {**box(5, 4, 0.5, [3, 2, 1], 1), "material": "car_park"}
    expected = hashlib.sha256(draw(layered_scene(car=car)).glb).hexdigest()
    monkeypatch.setenv("ORSS_VIEW_CACHE", str(cache))
    here = str(Path(__file__).parent)
    running = [
        subprocess.Popen(
            [sys.executable, "-c", BUILDER, here, str(go)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    go.touch()
    for process in running:
        out, errors = process.communicate(timeout=120)
        assert process.returncode == 0, errors
        assert out.strip() == expected
    assert not list(cache.glob("*.tmp"))
    monkeypatch.setattr(view_module, "_KEPT_POINTS", 1)
    monkeypatch.setattr(view_module, "_KEPT_FACES", 1)
    monkeypatch.setattr(view_module, "_baked", lambda *a: pytest.fail("an entry is damaged"))
    monkeypatch.setattr(view_module, "_joined", lambda *a: pytest.fail("an entry is damaged"))
    assert hashlib.sha256(draw(layered_scene(car=car)).glb).hexdigest() == expected


def test_a_finding_about_the_whole_scene_counts_nothing_left_out() -> None:
    report = GeometryReport(
        counts=ObjectCounts(total=3),
        extent=None,
        problems=(
            GeometryProblem(
                code="scene_much_smaller_than_image",
                message="the objects span only a little. Fly lower",
                count=3,
                lines=(("objects fill very little of the image", ()),),
            ),
            GeometryProblem(code="old", message="made without lines: a, b. Fix", count=2,
                            objects=("a", "b")),
        ),
    )  # fmt: skip
    lines = view_module._check_lines(report)
    assert [(c.text, c.more) for c in lines] == [
        ("objects fill very little of the image", 0),
        ("made without lines", 0),
    ]


def car_park() -> tuple[SceneSpec, dict]:
    """The recipe's 40-bay car park of built-in shapes, with its worn surfaces."""
    text = recipe_document("car_park", {"bays": 40, "seed": 0}).text
    scene = check_text(text, kind="scene").spec
    assert isinstance(scene, SceneSpec)
    if scene.scatter:
        scene = expand_scatter(scene, {})
    return scene, {"mesh_bounds": {}}


def scattered() -> tuple[SceneSpec, dict]:
    """5,000 scattered objects: two models and two shapes in two materials each."""
    choices = [
        {"geometry": geometry, "material": material, "semantic_class": "plant"}
        for material in ("red", "dull")
        for geometry in (
            {"type": "mesh", "path": "m.obj"},
            {"type": "mesh", "path": "n.obj"},
            {"type": "box", "size_m": [1, 1, 1]},
            {"type": "sphere", "radius_m": 0.5},
        )
    ]
    scene = scene_of(
        {},
        {"red": RED, "dull": {"reflectance": 0.2}},
        scatter={
            "s": {
                "count": 5000,
                "region": {"type": "rectangle", "size_m": [400, 400]},
                "choices": choices,
                "min_spacing_m": 2.0,
            }
        },
        seed=3,
    )
    square = (np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 0.0]))
    bounds = {"m.obj": square, "n.obj": square}
    how = {"mesh_bounds": bounds, "loader": lambda path: grid(40 if path == "m.obj" else 20)}
    return expand_scatter(scene, bounds), how


def estimated(monkeypatch: pytest.MonkeyPatch, scene: SceneSpec, how: dict) -> tuple:
    """The view and the size of its GLB as estimated before it was written."""
    found: list[int] = []
    fit = view_module._fit_bytes

    def watched(*arguments):
        boxed, size = fit(*arguments)
        found.append(size)
        return boxed, size

    monkeypatch.setattr(view_module, "_fit_bytes", watched)
    view = drawn_of(scene, how)
    monkeypatch.setattr(view_module, "_fit_bytes", fit)
    return view, found[0]


@pytest.mark.parametrize("make", [car_park, scattered])
def test_the_size_estimate_is_close_to_the_written_size(
    monkeypatch: pytest.MonkeyPatch, make
) -> None:
    """WP-2.3e: never too low, at most 20 % too high; so nothing is a box without need."""
    scene, how = make()
    view, estimate = estimated(monkeypatch, scene, how)
    size = len(view.glb)
    assert size <= estimate <= 1.2 * size, (size, estimate)
    assert not any(o.simplified for o in view.info.objects)
    # a limit just above the estimate, so within 20 % of the real size: nothing is a box
    monkeypatch.setattr(view_module, "MAX_GLB_BYTES", estimate)
    assert not any(o.simplified for o in drawn_of(scene, how).info.objects)


def test_a_view_over_the_byte_limit_boxes_until_it_is_within(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, how = scattered()
    for name in list(scene.objects)[:40]:  # models of their own, so that boxing saves bytes
        obj = scene.objects[name]
        if obj.geometry.type == "mesh":
            path = f"{name}.obj"
            geometry = obj.geometry.model_copy(update={"path": path})
            scene.objects[name] = obj.model_copy(update={"geometry": geometry})
            how["mesh_bounds"][path] = how["mesh_bounds"]["m.obj"]
    sides: dict[str, int] = {}
    how["loader"] = lambda path: grid(sides.setdefault(path, 40 + len(sides)))  # all distinct
    size = len(drawn_of(scene, how).glb)
    limit = size - 1_000_000
    monkeypatch.setattr(view_module, "MAX_GLB_BYTES", limit)
    view = drawn_of(scene, how)
    assert any(o.simplified for o in view.info.objects)
    # within the limit, and no more boxed than that takes
    assert 0.8 * limit < len(view.glb) <= limit


@pytest.mark.external
def test_the_size_estimate_for_the_car_park_with_real_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # not ORSS_ASSET_LIBRARY, which every test starts without
    folder = os.environ.get("ORSS_TEST_ASSET_LIBRARY")
    if not folder:
        pytest.skip("set ORSS_TEST_ASSET_LIBRARY to the assets' folder")
    library = asset_library([folder])
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("p", "p", "")
    root = workspace.path("p")
    save_recipe(root, "park", "car_park", {"bays": 40, "seed": 0}, library=library)
    found: list[int] = []
    fit = view_module._fit_bytes

    def watched(*arguments):
        boxed, size = fit(*arguments)
        found.append(size)
        return boxed, size

    monkeypatch.setattr(view_module, "_fit_bytes", watched)
    view = build_view(root, scene="park")
    size = len(view.glb)
    assert size <= found[0] <= 1.2 * size, (size, found[0])
    assert not any(o.simplified for o in view.info.objects)
