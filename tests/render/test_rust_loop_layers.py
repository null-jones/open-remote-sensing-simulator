"""WP-1.16d2: layered scenes in the Rust loop, against the Python tracer."""

import types
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, settings, small_camera
from tests.render.rust_checks import assert_same_tiles
from tests.render.test_layered import NOISE, compiled, document, layered
from tests.render.test_rust_loop import trace
from tests.render.test_rust_loop_maps import mapped_scene

from orss.errors import InvalidSurfaceParameterError, RenderError
from orss.render import rust_loop
from orss.render.layered import LayeredSurfaces
from orss.render.materials import LEAF, BiLambertian, MaterialTable, constant_curve
from orss.render.renderer import Renderer, Tile
from orss.render.scene import RenderScene


def scene(kind: str) -> RenderScene:
    """Ground with layers, and a wall that shades part of it."""
    moss = {"type": "noise", "material": "mid", "coverage": 0.3, "scales_m": [0.8]}
    mid = {"reflectance": 0.4}
    if kind == "noise":
        return compiled(document(layered(NOISE), wall="low"))
    if kind == "three materials on ground and wall":
        ground = layered(NOISE, moss)
        wall = layered(moss, base="high")
        return compiled(document(ground, wall="skin", mid=mid, skin=wall))
    if kind in ("the marker is the mixture", "layers and a mixture"):
        ground = layered(NOISE) if kind == "layers and a mixture" else {"reflectance": 0.2}
        doc = document(ground, wall="high")
        doc["objects"]["wall"]["dirt"] = {"material": "low", "amount": 0.3}
        return compiled(doc)
    assert kind == "a leaf among the layers"
    # a document draws leaves on layered surfaces as opaque, so the parts are put together here
    built = compiled(document(layered(NOISE), wall="low"))
    assert built.layered is not None
    (entry,) = built.layered.entries
    leaf = BiLambertian(constant_curve(0.1), constant_curve(0.45))
    table = MaterialTable([*built.materials.materials, leaf])
    rows = np.array([entry.materials[0], len(table.materials) - 1])
    surfaces = LayeredSurfaces(
        np.append(built.layered.entry_of, -1), (replace(entry, materials=rows),)
    )
    return replace(
        built,
        materials=table,
        layered=surfaces,
        material_name=np.append(built.material_name, built.material_name[entry.materials[1]]),
        second_name=np.append(built.second_name, built.second_name[entry.materials[1]]),
    )


SCENES = (
    "noise",
    "three materials on ground and wall",
    "the marker is the mixture",
    "layers and a mixture",
    "a leaf among the layers",
)
VARIANTS: dict[str, dict[str, Any]] = {
    "defaults": {},
    "noise estimate": {"noise_wavelength_nm": (550.0, 850.0), "samples_per_pixel": 32},
    "sixteen ways": {"shadow_splits": 16, "samples_per_pixel": 8},
    "no split, not a power of two": {"shadow_splits": 1, "samples_per_pixel": 13},
    "sub-nets, small batches": {
        "noise_sub_nets": True,
        "noise_wavelength_nm": (550.0,),
        "samples_per_batch": 5,
    },
    "two tiles": {"tile_size": 13},
}


def classed_scene() -> RenderScene:
    """Layers with classes of their own on the ground and on the wall."""
    marked = {**NOISE, "semantic_class": "road_marking"}
    grown = {**NOISE, "semantic_class": "lawn"}
    ground = layered(marked)
    return compiled(document(ground, wall="skin", skin=layered(grown, base="high")))


def both(monkeypatch: pytest.MonkeyPatch, kind: str, **kw: Any) -> tuple[list[Tile], list[Tile]]:
    kw = {"scene": scene(kind), "surface_reflectance": True, **kw}
    _, python = trace(monkeypatch, "python", **kw)
    made, rust = trace(monkeypatch, "rust", **kw)
    assert made.unsupported == ()
    return python, rust


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("kind", SCENES)
def test_layered_scenes_match(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, kind: str, variant: str
) -> None:
    """WP-1.16d2 equality, as d1: histories for at least 99.9 % of (pixel, history) pairs
    within 1e-5 relative, and the truth of the layers."""
    assert_same_tiles(*both(monkeypatch, kind, **VARIANTS[variant]))


def test_layers_with_their_own_class_match(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16d2 equality, the class truth of layers: the layer's share is taken from the
    class of the ground and of the object."""
    built = classed_scene()
    kw: dict[str, Any] = {"scene": built, "surface_reflectance": True}
    _, python = trace(monkeypatch, "python", **kw)
    _, rust = trace(monkeypatch, "rust", **kw)
    assert_same_tiles(python, rust)
    (tile,) = rust
    for name in ("road_marking", "lawn"):
        assert tile.truth.class_abundance[..., built.labels.classes.index(name)].max() > 0.5


def test_the_leaf_is_one(core: types.ModuleType) -> None:
    built = scene("a leaf among the layers")
    assert built.layered is not None
    (entry,) = built.layered.entries
    assert (built.materials.kind[entry.materials] == LEAF).any()


def test_the_scenes_do_what_they_are_for(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The layered test scenes have shadowed ground, more than one material in a pixel and,
    where a pick is made, a split camera hit."""
    for kind in SCENES:
        _, rust = both(monkeypatch, kind)
        (tile,) = rust
        assert 0 < tile.truth.shadow_fraction.mean() < 1
        abundance = tile.truth.material_abundance
        assert np.any(np.sum((abundance > 0.01) & (abundance < 0.99), axis=-1) > 1), kind
    built = scene("noise").layered
    assert built is not None
    assert built.picks
    mixed = scene("the marker is the mixture").layered
    assert mixed is not None
    assert not mixed.picks


@pytest.mark.parametrize("workers", [4, 8])
def test_layered_threads_give_the_same_bytes(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """One core on one machine gives the same bytes on 1, 4 and 8 threads."""
    kw: dict[str, Any] = {"scene": scene("noise"), "tile_size": 8}
    _, one = trace(monkeypatch, "rust", workers=1, **kw)
    _, many = trace(monkeypatch, "rust", workers=workers, **kw)
    for a, b in zip(one, many, strict=True):
        assert a.transfer(WL).k_dir.tobytes() == b.transfer(WL).k_dir.tobytes()
        assert a.transfer(WL).k_sky.tobytes() == b.transfer(WL).k_sky.tobytes()
        assert a.truth.material_abundance.tobytes() == b.truth.material_abundance.tobytes()


@pytest.mark.parametrize(
    ("what", "change", "message"),
    [
        ("fractions", lambda f, p: (f[:-1], p), "fractions"),
        ("negative", lambda f, p: (f - 1.0, p), "fractions"),
        ("not finite", lambda f, p: (f * np.nan, p), "fractions"),
        ("fifty times too much", lambda f, p: (f * 50, p), "add up to 1"),
        ("nothing", lambda f, p: (f * 0, p), "add up to 1"),
        ("huge", lambda f, p: (f * 1e308, p), "fractions"),
        ("another type", lambda f, p: (f.astype(np.float32), p), "does not take"),
        ("short picks", lambda f, p: (f, p[:-1]), "picked"),
        ("a row the surface has not", lambda f, p: (f, p + 1000), "picked"),
    ],
)
def test_a_wrong_answer_about_the_layers_is_an_error(
    core: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    what: str,
    change: Any,
    message: str,
) -> None:
    """The one hand-over is checked at the boundary."""
    real = rust_loop.answer_layers

    def wrong(*args: Any) -> Any:
        return change(*real(*args))

    monkeypatch.setattr(rust_loop, "answer_layers", wrong)
    with pytest.raises((RenderError, InvalidSurfaceParameterError), match=message):
        trace(monkeypatch, "rust", scene=scene("noise"))


def test_the_picks_in_pieces_give_the_same_bytes(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``answer_layers`` answers a few picks at a time; the pieces change nothing."""
    kw: dict[str, Any] = {
        "scene": scene("three materials on ground and wall"),
        "surface_reflectance": True,
        "shadow_splits": 16,
    }
    _, whole = trace(monkeypatch, "rust", **kw)
    asked: list[int] = []
    real = LayeredSurfaces.pick

    def pick(self: LayeredSurfaces, parts: Any, material: Any, u: Any) -> None:
        asked.append(len(material))
        real(self, parts, material, u)

    monkeypatch.setattr(LayeredSurfaces, "pick", pick)
    monkeypatch.setattr(rust_loop, "PICKS_AT_A_TIME", 97)
    _, pieces = trace(monkeypatch, "rust", **kw)
    assert max(asked) == 97
    assert len(asked) > 20
    for a, b in zip(whole, pieces, strict=True):
        for x, y in ((a.transfer(WL), b.transfer(WL)),):
            assert x.k_dir.tobytes() == y.k_dir.tobytes()
            assert x.k_sky.tobytes() == y.k_sky.tobytes()
        assert a.truth.material_abundance.tobytes() == b.truth.material_abundance.tobytes()
        assert a.surface_reflectance(WL).tobytes() == b.surface_reflectance(WL).tobytes()


def counted(monkeypatch: pytest.MonkeyPatch, built: RenderScene) -> tuple[int, int]:
    """(bytes the core's tile counted, most bytes of one fractions array) of one tile."""
    sizes: list[int] = []
    arrays: list[int] = []
    finish, answer = rust_loop._result, rust_loop.answer_layers

    def result(tile: Any, found: dict[str, Any], *rest: Any) -> Any:
        sizes.append(found["counted_bytes"])
        return finish(tile, found, *rest)

    def answered(*args: Any) -> Any:
        out = answer(*args)
        arrays.append(out[0].nbytes)
        return out

    with monkeypatch.context() as patch:
        patch.setattr(rust_loop, "_result", result)
        patch.setattr(rust_loop, "answer_layers", answered)
        trace(patch, "rust", scene=built, samples_per_pixel=4, shadow_splits=1, max_depth=1)
    return sizes[0], max(arrays)


def test_the_fractions_are_counted_in_the_tile_budget(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sixty materials that cover nothing change only the width of the fractions, so what the
    tile counts grows by the copies of them: the core's and the caller's, at least two."""
    names = {f"m{i}": {"reflectance": 0.4} for i in range(60)}
    bare = [{**NOISE, "material": name, "coverage": 0.0} for name in names]
    narrow = compiled(document(layered(NOISE)))
    wide = compiled(document(layered(NOISE, *bare), **names))
    base, array = counted(monkeypatch, narrow)
    more, wider = counted(monkeypatch, wide)
    assert wider > 20 * array
    assert more - base >= 1.8 * (wider - array)


def test_no_memory_for_the_layers_leaves_the_tile_to_python(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = scene("noise")
    _, python = trace(monkeypatch, "python", scene=built, surface_reflectance=True)

    def none_left(*args: Any) -> Any:
        raise MemoryError("no memory")

    monkeypatch.setattr(rust_loop, "answer_layers", none_left)
    made, found = trace(monkeypatch, "rust", scene=built, surface_reflectance=True)
    assert made.provenance()["tracer"]["tiles_left_to_python_for_memory"] == 1
    assert found[0].transfer(WL).k_sky.tobytes() == python[0].transfer(WL).k_sky.tobytes()


def test_the_size_of_the_scene_copy(core: types.ModuleType) -> None:
    """``scene_copy_bytes`` against the arrays that are copied into the core."""
    for built in (scene("noise"), mapped_scene()):
        camera_scene = Renderer(built, small_camera(4, 4), 40.0, 120.0, settings=settings())
        geometry = camera_scene._trace_scene.geometry
        tables = rust_loop.geometry_tables(geometry)
        images, rows = rust_loop.texture_rows(built.materials.textures)
        copied = sum(a.nbytes for a in tables.values()) + sum(a.nbytes for a in images)
        copied += sum(4 * len(row[3]) for row in rows)
        assert rust_loop.scene_copy_bytes(geometry, built.materials.textures) == copied
