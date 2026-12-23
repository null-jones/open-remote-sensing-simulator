"""WP-1.16d2: texture maps in the Rust loop, against the Python tracer."""

import types
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, plane
from tests.render.test_rust_loop import agreement, symbols_by_key, trace

from orss import rust_core
from orss.render.geometry import box_mesh, plane_mesh, sphere_mesh, transform_matrix
from orss.render.materials import Lambertian, Mixture, Texture, sample_texture
from orss.render.renderer import Tile
from orss.render.scene import RenderScene


@pytest.fixture
def core(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    pytest.importorskip("orss_core", reason="orss-core is not installed")
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "rust")
    module = rust_core.module()
    assert module is not None
    return module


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


def same(python: list[Tile], rust: list[Tile]) -> None:
    for a, b in zip(python, rust, strict=True):
        assert agreement(a.histories, b.histories) >= 0.999
        assert symbols_by_key(a.histories) == symbols_by_key(b.histories)
        assert b.vertices_per_path == pytest.approx(a.vertices_per_path, rel=1e-3, abs=0)
        for name in ("material_abundance", "class_abundance", "shadow_fraction"):
            difference = np.abs(getattr(a.truth, name) - getattr(b.truth, name))
            assert difference.max() <= 1e-6, name
        np.testing.assert_allclose(
            b.surface_reflectance(WL), a.surface_reflectance(WL), rtol=0, atol=1e-6
        )
        if a.noise is not None:
            assert b.noise is not None
            for x, y in ((a.noise.k_dir, b.noise.k_dir), (a.noise.k_sky, b.noise.k_sky)):
                assert np.mean(np.abs(x - y) <= 1e-5 * np.abs(x) + 1e-9) >= 0.999


@pytest.mark.parametrize("variant", VARIANTS)
def test_mapped_scenes_match(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """WP-1.16d2 equality on a plain scene with maps, as d1."""
    kw = {"scene": mapped_scene(), "surface_reflectance": True, **VARIANTS[variant]}
    _, python = trace(monkeypatch, "python", **kw)
    made, rust = trace(monkeypatch, "rust", **kw)
    assert made.unsupported == ()
    same(python, rust)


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
