"""WP-1.16d2: layered scenes in the Rust loop, against the Python tracer."""

import types
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL
from tests.render.test_layered import NOISE, compiled, document, layered
from tests.render.test_rust_loop import agreement, symbols_by_key, trace

from orss import rust_core
from orss.errors import InvalidSurfaceParameterError, RenderError
from orss.render import rust_loop
from orss.render.layered import LayeredSurfaces
from orss.render.materials import LEAF, BiLambertian, MaterialTable, constant_curve
from orss.render.renderer import Tile
from orss.render.scene import RenderScene


@pytest.fixture
def core(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    pytest.importorskip("orss_core", reason="orss-core is not installed")
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "rust")
    module = rust_core.module()
    assert module is not None
    return module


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
    python, rust = both(monkeypatch, kind, **VARIANTS[variant])
    for a, b in zip(python, rust, strict=True):
        assert agreement(a.histories, b.histories) >= 0.999
        one, two = symbols_by_key(a.histories), symbols_by_key(b.histories)
        assert one == two
        assert b.vertices_per_path == pytest.approx(a.vertices_per_path, rel=1e-3, abs=0)
        for name in ("material_id", "class_id", "instance_id"):
            assert np.mean(getattr(a.truth, name) == getattr(b.truth, name)) >= 0.999, name
        for name in ("material_abundance", "class_abundance", "shadow_fraction"):
            difference = np.abs(getattr(a.truth, name) - getattr(b.truth, name))
            assert difference.max() <= 1e-6, name
        np.testing.assert_allclose(
            b.surface_reflectance(WL), a.surface_reflectance(WL), rtol=0, atol=1e-6
        )
        assert (a.noise is None) == (b.noise is None)
        if a.noise is not None:
            for x, y in ((a.noise.k_dir, b.noise.k_dir), (a.noise.k_sky, b.noise.k_sky)):
                near = np.abs(x - y) <= 1e-5 * np.abs(x) + 1e-9
                assert np.mean(near | (np.isnan(x) & np.isnan(y))) >= 0.999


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
