"""Scene documents to renderable scenes: materials, slots, draws and files."""

import math

import numpy as np
import pytest
from tests.render.test_meshio import glb

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.materials import Curve
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import compile_scene, draw_spectrum
from orss.scene.spec import SceneSpec

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

WL = np.array([550.0, 560.0])


class Resolver:
    """Spectra made up for the test: a value drawn from the class."""

    def draw(self, class_id, rng):
        value = round(float(rng.random()), 6)
        return Curve(f"{class_id}:{value}", None, np.array([value]))

    def spectrum(self, spectrum_id):
        return Curve(spectrum_id, None, np.array([0.1 if spectrum_id.endswith("a") else 0.9]))


def scene(objects, materials, ground="grey"):
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
            "ground": {"material": ground, "semantic_class": "soil"},
            "materials": {"grey": {"reflectance": 0.5}, **materials},
            "objects": objects,
        }
    )


def box(x, material="paint", instance=1):
    return {
        "geometry": {"type": "box", "size_m": [1, 1, 1]},
        "transform": {"translation_m": [x, 0, 0.5]},
        "material": material,
        "semantic_class": "car",
        "instance_id": instance,
    }


def test_class_spectra_are_drawn_per_instance_from_the_seed_alone():
    paint = {"paint": {"reflectance": {"type": "class", "class": "paint.*"}}}
    two = scene({"a": box(-2), "b": box(2, instance=2)}, paint)
    one = scene({"b": box(2, instance=2)}, paint)
    first = compile_scene(two, seed=1, resolver=Resolver())
    again = compile_scene(two, seed=1, resolver=Resolver())
    assert first.labels.spectra == again.labels.spectra
    assert len({s for s in first.labels.spectra if s.startswith("paint")}) == 2
    alone = compile_scene(one, seed=1, resolver=Resolver())
    assert set(alone.labels.spectra) < set(first.labels.spectra)
    other = compile_scene(two, seed=2, resolver=Resolver())
    assert set(other.labels.spectra) != set(first.labels.spectra)
    assert first.labels.materials == ("grey", "paint")
    assert first.labels.classes == ("car", "soil")


def test_per_scene_draws_and_library_spectra():
    materials = {
        "paint": {"reflectance": {"type": "class", "class": "paint.*", "draw": "per_scene"}},
        "leaf": {"reflectance": {"type": "library", "spectrum_ids": ["x:a", "x:b"]}},
        "roof": {"reflectance": {"type": "library", "spectrum_ids": ["x:roof_a"]}},
    }
    objects = {f"o{i}": box(2 * i, "paint", i) for i in range(1, 4)}
    objects |= {f"l{i}": box(-2 * i, "leaf", 10 + i) for i in range(1, 30)}
    objects["r"] = box(20, "roof", 99)
    compiled = compile_scene(scene(objects, materials), resolver=Resolver())
    assert sum(s.startswith("paint") for s in compiled.labels.spectra) == 1
    assert {"x:a", "x:b", "x:roof_a"} <= set(compiled.labels.spectra)


def test_needs_a_resolver_and_an_expanded_scene(tmp_path):
    paint = {"paint": {"reflectance": {"type": "class", "class": "paint.*"}}}
    with pytest.raises(RenderError, match="resolver"):
        compile_scene(scene({"a": box(0)}, paint))
    mesh = {"a": {**box(0, "grey"), "geometry": {"type": "mesh", "path": "m.obj"}}}
    with pytest.raises(RenderError, match="assets_dir"):
        compile_scene(scene(mesh, {}))
    with pytest.raises(RenderError, match="no file"):
        compile_scene(scene(mesh, {}), assets_dir=tmp_path)
    (tmp_path / "outside.obj").write_text("v 0 0 0\n")
    inside = tmp_path / "scene"
    inside.mkdir()
    (inside / "m.obj").symlink_to(tmp_path / "outside.obj")
    with pytest.raises(RenderError, match="symbolic link"):
        compile_scene(scene(mesh, {}), assets_dir=inside)
    scattered = scene({}, {}).model_copy(update={"scatter": {"x": None}})
    with pytest.raises(RenderError, match="expand"):
        compile_scene(scattered)


def render(compiled, rows=20, cols=20, gsd=0.1, sun=(0.0, 0.0), **settings):
    camera = Camera(rows, cols, gsd, projection="orthographic", **settings.pop("camera", {}))
    renderer = Renderer(compiled, camera, *sun, settings=RenderSettings(**settings))
    (tile,) = renderer.tiles()
    return renderer, tile, tile.transfer(WL)


def test_mesh_slots_give_each_face_its_material(tmp_path):
    # two triangles of a 2 m square, split along the diagonal from south-west to north-east
    (tmp_path / "m.obj").write_text(
        "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\n"
        "usemtl paint\nf 1 2 3\nusemtl glass\nf 1 3 4\nusemtl other\nf 1 2 3\n"
    )
    obj = {
        "geometry": {"type": "mesh", "path": "m.obj"},
        "transform": {"translation_m": [0, 0, 1]},
        "slots": {"paint": "red", "glass": "dark"},
        "material": "red",
        "semantic_class": "car",
        "instance_id": 4,
    }
    materials = {"red": {"reflectance": 0.8}, "dark": {"reflectance": 0.1}}
    compiled = compile_scene(scene({"a": obj}, materials), assets_dir=tmp_path)
    renderer, tile, block = render(compiled, gsd=0.1)
    labels = renderer.labels
    south_east, north_west = (15, 15), (4, 4)
    assert block.k_sky[0][south_east][0] == pytest.approx(0.8, rel=1e-6, abs=0)
    assert block.k_sky[0][north_west][0] == pytest.approx(0.1, rel=1e-6, abs=0)
    assert labels.materials[tile.truth.material_id[north_west]] == "dark"
    assert tile.truth.instance_id[south_east] == 4
    assert labels.instances[4] == "a"
    del obj["material"]
    with pytest.raises(RenderError, match="slot 'other'"):
        compile_scene(scene({"a": obj}, materials), assets_dir=tmp_path)


def test_alpha_masked_card_lets_light_and_sight_through(tmp_path):
    # left half of the card is leaf, right half cut out; the card lies 3 m north, upright
    (tmp_path / "card.glb").write_bytes(glb(np.array([[255, 255, 0, 0]], np.uint8)))
    obj = {
        "geometry": {"type": "mesh", "path": "card.glb"},
        # glTF stands it upright; laid flat 1 m up it covers x -1..1, y -1.5..1.5
        "transform": {"translation_m": [-1, 1.5, -1], "rotation_deg": [90, 0, 0]},
        "material": "green",
        "semantic_class": "tree",
        "instance_id": 1,
    }
    compiled = compile_scene(
        scene({"a": obj}, {"green": {"reflectance": 0.9}}), assets_dir=tmp_path
    )
    low, high = compiled.geometry(np.zeros(3)).bounds()
    centre = (low + high) / 2
    assert high[2] - low[2] < 1e-9
    camera = {"target_m": (float(centre[0]), float(centre[1]), 0.0)}
    _renderer, tile, block = render(compiled, camera=camera, samples_per_pixel=16, max_depth=1)
    # columns 0..19 span 2 m east: the card's western half is solid, its eastern half holes
    west, east = (10, 4), (10, 15)
    assert tile.truth.height_m[west] == pytest.approx(1.0, abs=1e-5)
    assert tile.truth.height_m[east] == pytest.approx(0.0, abs=1e-5)
    assert tile.truth.instance_id[east] == 0
    # with the sun overhead the holes let it reach the ground
    assert tile.truth.shadow_fraction[east] == 0
    assert block.k_dir[east][0] == pytest.approx(0.5 / math.pi, rel=1e-5, abs=0)
    assert block.k_dir[west][0] == pytest.approx(0.9 / math.pi, rel=1e-5, abs=0)


def test_smooth_sphere_shades_like_a_sphere():
    ball = {
        "geometry": {"type": "sphere", "radius_m": 1.0},
        "transform": {"translation_m": [0, 0, 2]},
        "material": "grey",
        "semantic_class": "ball",
        "instance_id": 1,
    }
    black = {"black": {"reflectance": 0}}
    compiled = compile_scene(scene({"b": ball}, black, ground="black"))
    sun = (40.0, 90.0)
    _, tile, block = render(compiled, gsd=0.1, sun=sun, samples_per_pixel=256, max_depth=1)
    towards = np.array([math.sin(math.radians(40)), 0, math.cos(math.radians(40))])
    # pixel centres well inside the outline; the average over a pixel of the cosine of a sphere
    rows, cols = np.mgrid[0:20, 0:20]
    offset = np.linspace(0.05, 0.95, 19)
    u, v = np.meshgrid(offset, offset)
    x = (cols[..., None, None] + u - 10) * 0.1
    y = (10 - rows[..., None, None] - v) * 0.1
    r2 = x**2 + y**2
    normal = np.stack([x, y, np.sqrt(np.clip(1 - r2, 0, None))], axis=-1)
    expected = (np.clip(normal @ towards, 0, None) * 0.5 / math.pi).mean(axis=(-1, -2))
    inside = r2.max(axis=(-1, -2)) < 0.64
    np.testing.assert_allclose(block.k_dir[..., 0][inside], expected[inside], atol=2e-3)
    assert tile.truth.instance_id[10, 10] == 1


def test_draw_spectrum_gives_the_spectrum_the_compiled_scene_has():
    """The public draw is the compiler's: same seed, material and instance, same curve."""
    drawn = {"type": "class", "class": "soil.dry", "draw": "per_instance"}
    objects = {
        f"b{i}": box(2 * i, "m", i)
        for i in range(1, 4)
    }
    described = scene(objects, {"m": {"reflectance": drawn}})
    built = compile_scene(described, seed=7, resolver=Resolver())
    source = described.materials["m"].reflectance
    curves = [
        draw_spectrum("m", source, seed=7, resolver=Resolver(), instance_id=i) for i in range(1, 4)
    ]
    assert len({c.key for c in curves}) == 3
    compiled = {m.reflectance.key for m in built.materials.materials}
    assert {c.key for c in curves} <= compiled
    assert draw_spectrum("m", source, seed=8, resolver=Resolver(), instance_id=1).key != (
        curves[0].key
    )
    with pytest.raises(RenderError, match="material pack"):
        draw_spectrum("m", source, seed=7)
