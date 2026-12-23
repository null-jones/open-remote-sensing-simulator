"""WP-1.16d2: texture maps in the Rust loop, against the Python tracer."""

import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import curve, parts_scene, plane
from tests.render.rust_checks import assert_same_tiles
from tests.render.test_detail import HALF, named, png
from tests.render.test_detail import scene as detail_scene
from tests.render.test_layered import NOISE, layered
from tests.render.test_rust_loop import trace

from orss.render.camera import Camera
from orss.render.geometry import box_mesh, plane_mesh, sphere_mesh, transform_matrix
from orss.render.materials import Lambertian, Mixture, Texture, sample_texture
from orss.render.renderer import Tile
from orss.render.scene import RenderScene, compile_scene
from orss.scene.spec.models import SceneSpec


def looked_up(core: types.ModuleType, texture: Texture, uv: np.ndarray) -> np.ndarray:
    values = np.ascontiguousarray(texture.values, np.float32)
    if texture.table is not None:
        values = np.ascontiguousarray(texture.table[texture.values], np.float32)
    height, width = values.shape
    out = np.empty(len(uv), np.float32)
    core.texture_sample((height, width, []), values.ravel(), uv.ravel(), out)
    return out


def coordinates(height: int, width: int) -> np.ndarray:
    """Texel centres, texel edges, the ends of the range and beyond them on both sides, and
    large and tiny values."""
    u = np.concatenate([(np.arange(width) + 0.5) / width, np.arange(width + 1) / width])
    v = np.concatenate([(np.arange(height) + 0.5) / height, np.arange(height + 1) / height])
    out = [-7.25, -1.0, -1e-9, 0.0, 1e-30, -1e-30, 0.999999, 1.0, 1.000001, 2.5, 1234567.5]
    out += [-1234567.5, 3e7, -3e9, 4e12]
    u, v = np.concatenate([u, out]), np.concatenate([v, out])
    grid = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
    random = np.random.default_rng(5).uniform(-3, 4, (2000, 2))
    return np.concatenate([grid, random]).astype(np.float32)


@pytest.mark.parametrize(("height", "width"), [(1, 1), (1, 5), (4, 1), (3, 7), (64, 32)])
def test_the_look_up_has_the_same_bytes(core: types.ModuleType, height: int, width: int) -> None:
    """WP-1.16d2 equality, detail maps: bilinear, repeating, for float texels and 8-bit levels."""
    rng = np.random.default_rng(width)
    uv = coordinates(height, width)
    plain = Texture(rng.uniform(0.0, 2.0, (height, width)))
    assert looked_up(core, plain, uv).tobytes() == sample_texture(plain, uv).tobytes()
    levels = rng.integers(0, 256, (height, width), dtype=np.uint8)
    packed = Texture(levels, rng.uniform(0.0, 1.5, 256))
    assert looked_up(core, packed, uv).tobytes() == sample_texture(packed, uv).tobytes()


def test_what_is_not_a_map_is_an_error(core: types.ModuleType) -> None:
    out = np.empty(1, np.float32)
    uv = np.zeros(2, np.float32)
    for height, width, values in ((2, 2, [1.0]), (0, 0, []), (1, 1, [np.nan])):
        with pytest.raises(Exception, match="texture"):
            core.texture_sample((height, width, []), np.array(values, np.float32), uv, out)


def checker(height: int, width: int, low: float, high: float, seed: int) -> Texture:
    rng = np.random.default_rng(seed)
    return Texture(rng.uniform(low, high, (height, width)))


def levelled(seed: int) -> Texture:
    rng = np.random.default_rng(seed)
    levels = rng.integers(0, 256, (8, 8), dtype=np.uint8)
    return Texture(levels, np.linspace(0.3, 1.2, 256))


def mapped_scene() -> RenderScene:
    """Every kind of map, on ground, planes, boxes (with coordinates) and a sphere without."""
    ground = Lambertian(curve("ground", 0.15, 0.2, 0.25), checker(16, 16, 0.5, 1.5, 1))
    materials = [
        Lambertian(curve("shaded", 0.3, 0.4, 0.5), levelled(2)),
        Mixture(curve("a", 0.1, 0.2, 0.3), curve("b", 0.6, 0.5, 0.4), checker(9, 5, 0, 1, 3)),
        Mixture(curve("c", 0.2, 0.2, 0.2), curve("d", 0.05, 0.3, 0.5), 0.4, levelled(4)),
        Mixture(
            curve("e", 0.4, 0.3, 0.2),
            curve("f", 0.5, 0.6, 0.7),
            checker(1, 1, 0.3, 0.7, 5),
            checker(6, 6, 0.4, 1.4, 6),
        ),
    ]
    ball = sphere_mesh(2)
    assert not np.any(ball.uvs)  # a face without coordinates
    parts = [
        (*plane(1.6, 0.9, (30, 0, 0)), [0]),
        (*plane(1.4, 1.1, (0, 20, 45), (0.3, -0.4)), [1]),
        (box_mesh(), transform_matrix((1.0, 1.0, 0.5), (0, 0, 30)), [2]),
        (box_mesh(), transform_matrix((-1.0, -1.0, 0.5), (0, 0, 70)), [3]),
        (ball, transform_matrix((-1.0, 1.0, 0.6), scale=(0.6, 0.6, 0.6)), [0]),
        (plane_mesh(), transform_matrix((1.2, -1.0, 0.1), scale=(1.5, 1.5, 1.0)), [3]),
    ]
    return parts_scene(parts, materials, ground)


VARIANTS: dict[str, dict[str, Any]] = {
    "defaults": {},
    "noise estimate": {"noise_wavelength_nm": (550.0, 850.0), "samples_per_pixel": 32},
    "sixteen ways": {"shadow_splits": 16, "samples_per_pixel": 8},
    "no sky sampling, roulette at once": {"sky_sampling": False, "roulette_from": 0},
    "two tiles": {"tile_size": 13},
}


@pytest.mark.parametrize("variant", VARIANTS)
def test_mapped_scenes_match(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """WP-1.16d2 equality on a plain scene with maps, as d1."""
    kw = {"scene": mapped_scene(), "surface_reflectance": True, **VARIANTS[variant]}
    _, python = trace(monkeypatch, "python", **kw)
    made, rust = trace(monkeypatch, "rust", **kw)
    assert made.unsupported == ()
    assert_same_tiles(python, rust)


def test_the_maps_change_the_picture(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So the equality above is not of maps that are never looked up."""
    scene = mapped_scene()
    assert len(scene.materials.textures) == 6
    seen = {
        int(i) for i in np.unique(trace(monkeypatch, "rust", scene=scene)[1][0].truth.instance_id)
    }
    assert {0, 1, 2, 3, 4, 6} <= seen


def dirty_scene(tmp_path: Path, amount: float, *, layers: bool = False) -> RenderScene:
    """A quad with a mix and a brightness map and dirt over both; with ``layers`` the ground
    around it is layered, one layer with a class of its own."""
    levels = np.random.default_rng(7).integers(1, 256, (16, 16))
    shade = named(tmp_path, "shade.png", png(levels))
    entry = {"mix": "second", "brightness": 0.3, "shade": shade}
    dirt = {"material": "grime", "amount": amount}
    spec = detail_scene(tmp_path, png(HALF), entry, dirt=dirt)
    if layers:
        data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        data["materials"]["worn"] = layered(
            {**NOISE, "material": "second", "semantic_class": "road_marking"}, base="soil"
        )
        data["ground"]["material"] = "worn"
        spec = SceneSpec.model_validate(data)
    return compile_scene(spec, assets_dir=tmp_path)


def both_dirty(monkeypatch: pytest.MonkeyPatch, scene: RenderScene, gsd: float) -> list[Tile]:
    kw: dict[str, Any] = {"scene": scene, "surface_reflectance": True, "camera": Camera(8, 8, gsd)}
    _, python = trace(monkeypatch, "python", **kw)
    made, rust = trace(monkeypatch, "rust", **kw)
    assert made.unsupported == ()
    assert_same_tiles(python, rust)
    return rust


@pytest.mark.parametrize("amount", [0.25, 0.9])
def test_dirt_over_maps_matches(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, amount: float
) -> None:
    """WP-1.16d2 equality, maps under dirt (the marker is the mapped material itself)."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    scene = dirty_scene(tmp_path, amount)
    assert scene.layered is not None
    assert [e.under_map for e in scene.layered.entries] == [True]
    both_dirty(monkeypatch, scene, 0.5)


def test_layers_a_map_and_dirt_together_match(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """WP-1.16d2 equality with all three in one scene; needs no local data, so CI runs it."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    scene = dirty_scene(tmp_path, 0.3, layers=True)
    (tile,) = both_dirty(monkeypatch, scene, 0.75)  # the ground shows around the quad
    share = tile.truth.class_abundance[..., scene.labels.classes.index("road_marking")]
    assert share.max() > 0
