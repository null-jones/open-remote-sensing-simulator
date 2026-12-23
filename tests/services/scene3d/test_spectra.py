"""Measured spectra in the 3D view: the colour is that of the spectrum the run's renderer draws."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack
from view_helpers import run_text, save

from orss.core import SpectralGrid
from orss.materials import MaterialPack
from orss.render.scene import compile_scene
from orss.services.geometry.run import check_project_run
from orss.services.projects import Workspace
from orss.services.run.materials import RunSpectra
from orss.services.scene3d import build_view, view_revision
from orss.services.scene3d.colour import linear_to_srgb, reflectance_to_linear_rgb
from orss.services.scene3d.spectra import VISIBLE_NM, PackSpectra, run_draws
from orss.services.specs.crosscheck import expand_scene
from orss.services.specs.documents import load_text

GRID = SpectralGrid(np.arange(380.0, 1001.0, 5.0))
EXAMPLES = Path(__file__).parents[3] / "examples"
LEVELS = (0.05, 0.1, 0.2, 0.3, 0.45, 0.6)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    workspace = Workspace(tmp_path / "w", create=True)
    workspace.create("p", "p", "")
    root = workspace.path("p")
    for kind, path in (
        ("sensor", "sensors/uav_multispectral.yaml"),
        ("atmosphere", "atmospheres/clear_continental.yaml"),
    ):
        save(root, kind, Path(path).stem, (EXAMPLES / path).read_text())
    return root


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    return make_pack(
        GRID,
        [Spec(np.full(GRID.size, v), class_name="soil.dry.loam") for v in LEVELS]
        + [Spec(np.where(GRID.wavelength_nm > 590, 0.6, 0.05), class_name="paint.automotive.red")],
    )


@pytest.fixture
def configured(pack: MaterialPack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = pack.save(tmp_path / "pack.parquet")
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(path))
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
    return path


@pytest.fixture
def unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)


def scene_of(source: str, count: int = 6) -> str:
    boxes = "".join(
        f"  b{i}: {{geometry: {{type: box, size_m: [1, 1, 1]}}, material: m, "
        f"semantic_class: c, instance_id: {i}, transform: {{translation_m: [{3 * i}, 0, 0.5]}}}}\n"
        for i in range(1, count + 1)
    )
    return (
        "kind: scene\nschema_version: 0\n"
        "sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 180}\n"
        "ground: {material: g}\n"
        f"objects:\n{boxes}materials:\n  g: {{reflectance: 0.2}}\n"
        f"  m: {{reflectance: {source}}}\n"
    )


def hex_of(values: np.ndarray) -> str:
    rgb = reflectance_to_linear_rgb(VISIBLE_NM, values)
    assert rgb is not None
    r, g, b = np.round(linear_to_srgb(rgb) * 255).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


PER_INSTANCE = "{type: class, class: soil.dry.loam, draw: per_instance}"


def test_each_object_has_the_colour_of_the_spectrum_the_run_draws_for_it(
    project: Path, pack: MaterialPack, configured: Path
) -> None:
    text = scene_of(PER_INSTANCE)
    save(project, "scene", "s", text)
    save(project, "run", "r", run_text("s"))
    info = build_view(project, run="r").info
    assert info.material_notice is None

    # The oracle: the renderer compiles the same scene with the run's seed and resolver.
    spec = expand_scene(load_text(text, kind="scene"), project)
    seed = load_text(run_text("s"), kind="run").seed
    resolver = RunSpectra(VISIBLE_NM, pack, [(450.0, 650.0)], lambda: None)
    compiled = compile_scene(spec, seed=seed, resolver=resolver)
    table = compiled.materials
    assert table.names is not None
    drawn = [m.reflectance for m, n in zip(table.materials, table.names, strict=True) if n == "m"]
    wanted = sorted(hex_of(np.interp(VISIBLE_NM, c.wavelength_nm, c.values)) for c in drawn)
    seen = [o.colour for o in info.objects]
    assert sorted(set(seen)) == sorted(set(wanted))
    assert len(set(seen)) > 1  # six objects over six levels do not all draw the same one


def test_a_library_spectrum_and_a_class_show_their_own_colour(
    project: Path, configured: Path
) -> None:
    save(project, "scene", "c", scene_of("{type: class, class: paint.automotive.red}", 1))
    info = build_view(project, scene="c").info
    red = info.objects[0].colour
    assert red is not None
    assert int(red[1:3], 16) > int(red[3:5], 16) + 80
    assert any("seed 0" in n for n in info.notes)
    save(project, "scene", "l", scene_of("{type: library, spectrum_ids: ['c1:s0005']}", 1))
    assert build_view(project, scene="l").info.objects[0].colour == hex_of(
        np.full(VISIBLE_NM.size, LEVELS[-1])
    )


def test_an_unknown_class_is_magenta_and_says_which(project: Path, configured: Path) -> None:
    save(project, "scene", "u", scene_of("{type: class, class: paint.automotive.green}", 1))
    o = build_view(project, scene="u").info.objects[0]
    assert o.colour is None
    assert o.no_colour is not None
    assert "paint.automotive.green" in o.no_colour


def test_without_a_pack_measured_materials_are_grey_and_one_banner_says_how(
    project: Path, unconfigured: None
) -> None:
    save(project, "scene", "s", scene_of(PER_INSTANCE))
    info = build_view(project, scene="s").info
    colours = {o.colour for o in info.objects}
    assert len(colours) == 1
    (grey,) = colours
    assert grey is not None
    assert grey[1:3] == grey[3:5] == grey[5:7]
    assert all(o.no_colour and "placeholder" in o.no_colour for o in info.objects)
    assert info.material_notice is not None
    assert "soil.dry.loam" in info.material_notice
    assert "material spectra" in info.material_notice
    assert "orss" not in info.material_notice.lower()
    assert not any("magenta" in n for n in info.notes)


def test_a_pack_that_cannot_be_read_says_why_and_the_revision_follows_the_setting(
    project: Path, unconfigured: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    save(project, "scene", "s", scene_of(PER_INSTANCE, 1))
    before = view_revision(project, scene="s")
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a pack")
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(broken))
    assert view_revision(project, scene="s") != before
    notice = build_view(project, scene="s").info.material_notice
    assert notice is not None
    assert "cannot be read" in notice


LAYERED = """kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 180}
ground: {material: lawn}
materials:
  lawn:
    type: layered
    base: {class: vegetation.leaf_grass}
    layers:
      - {type: patches, class: soil.dry.loam, coverage: 0.3, size_m: [0.5, 1]}
"""


def test_a_layered_surface_of_measured_classes_needs_no_magenta(
    project: Path, configured: Path
) -> None:
    save(project, "scene", "lawn", LAYERED)
    info = build_view(project, scene="lawn").info
    # The pack has no grass: that is a real error, said; with only soil it would be silent.
    assert info.ground.no_colour is not None
    assert "vegetation.leaf_grass" in info.ground.no_colour
    save(project, "scene", "lawn", LAYERED.replace("vegetation.leaf_grass", "paint.automotive.red"))
    fixed = build_view(project, scene="lawn").info
    assert fixed.ground.no_colour is None
    assert fixed.material_notice is None
    assert not any("magenta" in n for n in fixed.notes)


def test_a_layered_surface_without_a_pack_is_placeholder_greys_and_names_its_classes(
    project: Path, unconfigured: None
) -> None:
    save(project, "scene", "lawn", LAYERED)
    info = build_view(project, scene="lawn").info
    assert info.material_notice is not None
    assert "soil.dry.loam" in info.material_notice
    assert "vegetation.leaf_grass" in info.material_notice
    assert info.ground.colour is not None
    assert not any("magenta" in n for n in info.notes)


def short_pack() -> MaterialPack:
    """One soil unmeasured from 400 to 420 nm."""
    w = GRID.wavelength_nm
    values = np.where((w >= 400) & (w <= 420), np.nan, 0.3)
    return make_pack(GRID, [Spec(values, class_name="soil.dry.loam")])


@pytest.mark.parametrize("strict", [False, True])
def test_a_colour_from_estimated_visible_values_is_said_and_strict_refuses_it(
    project: Path, strict: bool
) -> None:
    save(project, "scene", "c", scene_of("{type: class, class: soil.dry.loam}", 1))
    lookup = PackSpectra(
        short_pack(), transfer_nm=GRID.wavelength_nm, needed_nm=[(800.0, 900.0)], strict=strict
    )
    info = build_view(project, scene="c", spectra=lookup).info
    said = [n for n in info.notes if "estimated in part of the visible" in n]
    if strict:
        # complete for the run, so drawn; not measured over the visible, so no colour
        assert info.objects[0].colour is None
        assert "not measured over the visible" in str(info.objects[0].no_colour)
        assert said == []
    else:
        assert info.objects[0].colour == hex_of(np.full(VISIBLE_NM.size, 0.3))
        (note,) = said
        assert note.endswith(": m")


def test_a_strict_view_draws_nothing_the_run_would_refuse(project: Path) -> None:
    save(project, "scene", "c", scene_of("{type: class, class: soil.dry.loam}", 1))
    for strict in (False, True):
        lookup = PackSpectra(short_pack(), needed_nm=[(405.0, 450.0)], strict=strict)
        o = build_view(project, scene="c", spectra=lookup).info.objects[0]
        assert (o.colour is None) == strict
        if strict:
            assert "no spectrum of class" in str(o.no_colour)


@pytest.mark.parametrize("strict", [False, True])
def test_the_view_of_a_run_takes_its_strict_spectra(project: Path, strict: bool) -> None:
    save(project, "scene", "s", scene_of(PER_INSTANCE, 1))
    save(project, "run", "r", run_text("s") + ("strict_spectra: true\n" if strict else ""))
    check = check_project_run(project, "r")
    assert run_draws(check.bundle)[3] is strict
