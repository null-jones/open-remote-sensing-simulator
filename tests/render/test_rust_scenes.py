"""WP-1.16d3 (CR-4): every recipe and example is traced by the Rust loop, or is on a named list
with the reason, and the two loops agree on each that it traces.

The Python tracer is the oracle (ADR-0006). The tolerances are those of WP-1.16d1
(test_rust_loop.py). Spectra are made up (no material pack in CI) and there is no asset library.
The example that places published models runs only with ``ORSS_EXAMPLE_MODELS``.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
from tests.render import rust_scenes
from tests.render.render_helpers import WL, settings
from tests.render.test_rust_loop import agreement, bases, core, symbols_by_key

from orss import rust_core
from orss.render import rust_loop
from orss.render.camera import Camera
from orss.render.renderer import Renderer, Tile
from orss.render.scene import RenderScene

__all__ = ["core"]  # the fixture

SCENES = list(rust_scenes.scenes())


def _compiled(name: str) -> RenderScene:
    if rust_scenes.models_missing(name):
        pytest.skip(f"{rust_scenes.EXAMPLE_MODELS} is not set: the example places published models")
    return rust_scenes.compiled(name)


@pytest.mark.parametrize("name", SCENES)
def test_a_scene_outside_the_loop_is_on_the_list(name: str) -> None:
    """CR-4 (2): a scene that leaves the loop without being on the list fails, and so does one
    that is on it for a reason that no longer holds."""
    scene = _compiled(name)
    values = types.SimpleNamespace(samples_per_pixel=64)
    found = rust_loop.unsupported_features(scene, bases(), values)  # type: ignore[arg-type]
    assert tuple(found) == rust_scenes.NOT_IN_THE_LOOP.get(name, ())


def test_the_list_names_only_scenes_that_exist() -> None:
    """CR-4 (2)."""
    assert set(rust_scenes.NOT_IN_THE_LOOP) <= set(SCENES)
    assert all(rust_scenes.NOT_IN_THE_LOOP.values())


def test_the_table_of_rust_md_is_the_list() -> None:
    """CR-4 (3): ``python -m tests.render.rust_scenes --write`` brings it up to date."""
    page = rust_scenes.PAGE.read_text("utf-8")
    assert rust_scenes.written(page) == page


def _traced(
    monkeypatch: pytest.MonkeyPatch, choice: str, scene: RenderScene, camera: Camera
) -> tuple[str, list[Tile]]:
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, choice)
    values = settings(
        samples_per_pixel=8,
        seed=11,
        workers=1,
        surface_reflectance=True,
        noise_wavelength_nm=(550.0, 850.0),
    )
    made = Renderer(scene, camera, 40.0, 120.0, bases(), values)
    return made.tracer_name, list(made.tiles())


@pytest.mark.parametrize("name", [n for n in SCENES if n not in rust_scenes.NOT_IN_THE_LOOP])
def test_both_loops_give_the_same_radiance_labels_and_shares(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """CR-4 (1), (2): histories as in WP-1.16d1 (99.9 % within 1e-5 relative), labels equal on
    99.9 % of pixels, abundances, class shares and surface reflectance within 1e-6, radiance
    within 1e-5 (absolute 1e-7, as the histories) on 99.9 % of values."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    scene = _compiled(name)
    camera = Camera(32, 48, 0.5, view_zenith_deg=20.0)
    ran, python = _traced(monkeypatch, "python", scene, camera)
    ran, rust = _traced(monkeypatch, "rust", scene, camera)
    assert ran == "rust"
    for a, b in zip(python, rust, strict=True):
        assert agreement(a.histories, b.histories) >= 0.999
        one, two = symbols_by_key(a.histories), symbols_by_key(b.histories)
        shared = one.keys() & two.keys()
        assert len(shared) >= 0.999 * len(one.keys() | two.keys())
        assert all(one[k] == two[k] for k in shared)
        assert np.array_equal(a.missed, b.missed)
        for label in ("material_id", "class_id", "instance_id"):
            assert np.mean(getattr(a.truth, label) == getattr(b.truth, label)) >= 0.999, label
        for share in ("material_abundance", "class_abundance", "shadow_fraction"):
            assert np.abs(getattr(a.truth, share) - getattr(b.truth, share)).max() <= 1e-6, share
        np.testing.assert_allclose(b.truth.height_m, a.truth.height_m, atol=1e-5, rtol=1e-6)
        np.testing.assert_allclose(b.surface_reflectance(WL), a.surface_reflectance(WL), atol=1e-6)
        ta, tb = a.transfer(WL), b.transfer(WL)
        for x, y in ((ta.k_dir, tb.k_dir), (ta.k_sky, tb.k_sky)):
            assert np.mean(np.abs(x - y) <= 1e-5 * np.abs(x) + 1e-7) >= 0.999
            # no one-sided error: rounding cancels, so the mean of the signed differences is
            # far below one value's tolerance. At most 4e-8 of the largest value is measured;
            # 4e-7 is ten times that and still 25 times below what one value may differ by.
            signed = np.nan_to_num(y - x)
            assert abs(signed.mean()) <= 4e-7 * np.nanmax(np.abs(x))
        assert a.noise is not None
        assert b.noise is not None
        near = np.abs(a.noise.k_dir - b.noise.k_dir) <= 1e-5 * np.abs(a.noise.k_dir) + 1e-9
        assert np.mean(near | np.isnan(a.noise.k_dir)) >= 0.999
