"""What a run says about glint (WP-1.15c). No scene document can make glass yet, so the
compiled scene's plate is replaced by a pane here."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.io import read_zarr
from orss.render.assembly import EnvironmentAccumulator
from orss.render.materials import MaterialTable, Specular, constant_curve
from orss.render.optical_constants import SODA_LIME_GLASS
from orss.render.scene import compile_scene
from orss.services.run import live, run_file
from orss.services.run import renderer as run_renderer
from orss.services.run.notes import glint_notes
from orss.services.run.pipeline import execute_run
from orss.services.run.plan import load_run, plan_run

from .conftest import RunWriter, plate_scene, sensor_document


def _glazed(*args: Any, **kwargs: Any) -> Any:
    scene = compile_scene(*args, **kwargs)
    table = scene.materials
    wavelength = np.arange(350.0, 2601.0, 5.0)
    glass = Specular.pane(
        "glass",
        SODA_LIME_GLASS,
        0.02,
        wavelength,
        thickness_mm=4.0,
        interior=constant_curve(0.05),
    )
    names = list(table.names or [])
    new = MaterialTable(
        [glass if name == "grey" else m for m, name in zip(table.materials, names, strict=True)],
        names,
    )
    labels = dataclasses.replace(scene.labels, spectra=tuple(c.key for c in new.curves))
    return dataclasses.replace(scene, materials=new, labels=labels)


def _mirrored_scene() -> dict[str, Any]:
    scene = plate_scene()
    # a nadir camera, so the sun has to be nearly overhead for the ground to glint
    scene["sun"]["solar_zenith_deg"] = 0.5
    return scene


def test_the_summary_and_notes_of_a_run_with_glass(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(_mirrored_scene(), sensor_document(pixels=16))
    report = run_file(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    glint = summary["glint"]
    assert glint["pixels"] == glint["of_pixels"] == 256
    assert glint["limb_darkening"] == "none"
    assert glint["caustic_alpha"] == 0.1
    # the run's Earth-Sun distance, not 1 AU
    assert glint["sun_angular_radius_deg"] == pytest.approx(0.2665, rel=0.02)
    adjacency = glint["adjacency"]
    assert adjacency["limit_sr"] == pytest.approx(1 / math.pi, rel=1e-5)
    assert adjacency["largest_removed_share"] > 0.9
    assert any("256 of 256 pixels glint" in note for note in summary["key_warnings"])
    assert any("256 of 256 pixels glint" in note for note in report.brief)
    product = read_zarr(tmp_path / "out" / summary["product"])
    assert product.provenance.extra["glint"]["pixels"] == 256


def test_a_run_without_glass_says_nothing_about_glint(write_run: RunWriter, tmp_path: Path) -> None:
    run_file(write_run(plate_scene(), sensor_document(pixels=16)), tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "glint" not in summary
    assert not any("glint" in note for note in summary["key_warnings"])


class _Sink:
    def __init__(self) -> None:
        self.pictures = 0
        self.lines: list[str] = []

    def publish_preview(self, image: bytes, state: str) -> None:
        self.pictures += 1

    def log(self, message: str) -> None:
        self.lines.append(message)


def test_the_live_picture_keeps_glints_out_of_the_surroundings_too(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    limits: list[float | None] = []

    class Spy(EnvironmentAccumulator):
        def __init__(self, shape: tuple[int, int], *, diffuse_limit: float | None = None) -> None:
            limits.append(diffuse_limit)
            super().__init__(shape, diffuse_limit=diffuse_limit)

    monkeypatch.setattr(live, "EnvironmentAccumulator", Spy)
    path = write_run(
        _mirrored_scene(), sensor_document(pixels=140), samples_per_pixel=64, name="live"
    )
    bundle, pack = load_run(path, None)
    sink = _Sink()
    execute_run(plan_run(bundle, path.parent, pack=pack), tmp_path / "out", live=sink)
    assert sink.pictures, sink.lines
    assert limits == [pytest.approx(1 / math.pi, rel=1e-5)]


def test_the_note_counts_saturated_pixels() -> None:
    record = {
        "pixels": 3,
        "of_pixels": 100,
        "saturated_pixels": 7,
        "caustic_alpha": None,
        "adjacency": None,
    }
    full, brief = glint_notes(record)
    assert "3 of 100 pixels glint" in full
    assert "saturated in 7 pixels" in full
    assert "saturated in 7 pixels" in brief
    assert "noise estimate" not in full
    assert "surroundings" not in full
