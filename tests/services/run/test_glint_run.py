"""What a run says about glint (WP-1.15c). No scene document can make glass yet, so the
compiled scene's plate is replaced by a pane here."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from orss.io import read_zarr
from orss.render.assembly import ClippedTransfer, EnvironmentAccumulator
from orss.render.materials import MaterialTable, Specular, constant_curve
from orss.render.optical_constants import SODA_LIME_GLASS
from orss.render.scene import compile_scene
from orss.services.run import live, run_file
from orss.services.run import renderer as run_renderer
from orss.services.run.execute import execute_run
from orss.services.run.notes import glint_notes
from orss.services.run.pipeline import _glint_record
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
    assert glint["sun_angular_radius_deg"] == pytest.approx(0.2665, abs=1e-4)
    adjacency = glint["adjacency"]
    assert adjacency["limit_sr"] == pytest.approx(1 / math.pi, rel=1e-5)
    assert adjacency["largest_removed_share"] > 0.9
    assert any("256 of 256 pixels glint" in note for note in summary["key_warnings"])
    assert any("256 of 256 pixels glint" in note for note in report.brief)
    product = read_zarr(tmp_path / "out" / summary["product"])
    assert product.provenance.extra["glint"]["pixels"] == 256


def test_the_disc_has_the_size_it_has_on_the_runs_date(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Early July, near aphelion: 1.0167 AU, so 0.2665 / 1.0167 = 0.2621 degrees."""
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(
        _mirrored_scene(),
        sensor_document(pixels=8),
        acquisition={
            "time_utc": "2024-07-05T12:00:00Z",
            "place": {"latitude_deg": 0, "longitude_deg": 0},
        },
        samples_per_pixel=4,
    )
    run_file(path, tmp_path / "out")
    glint = json.loads((tmp_path / "out" / "summary.json").read_text())["glint"]
    assert glint["sun_angular_radius_deg"] == pytest.approx(0.2621, abs=1e-4)


def test_with_given_surroundings_no_share_of_the_image_mean_is_reported(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(
        _mirrored_scene(),
        sensor_document(pixels=8),
        surroundings={"reflectance": 0.2, "name": "soil"},
        samples_per_pixel=4,
    )
    run_file(path, tmp_path / "out")
    glint = json.loads((tmp_path / "out" / "summary.json").read_text())["glint"]
    assert glint["pixels"] == 64
    assert glint["adjacency"] is None


def test_the_record_counts_pixels_that_glint_and_saturate_at_the_worst_wavelength() -> None:
    """Four pixels: 0 and 1 glint; 1 saturates in one band only, 2 saturates without
    glinting. So one pixel both glints and saturates."""
    saturated = np.zeros((2, 2, 3), bool)
    saturated[0, 1, 2] = True
    saturated[1, 0] = True
    clipped = ClippedTransfer(
        wavelength_nm=np.array([500.0, 600.0, 700.0]),
        pixels=2,
        removed_k_dir=np.array([1.0, 3.0, 2.0]),
        removed_share=np.array([0.1, 0.5, 0.2]),
        glinting=np.array([[True, True], [False, False]]),
    )
    plan = SimpleNamespace(surroundings=None, camera=SimpleNamespace(rows=2, columns=2))
    made = SimpleNamespace(
        clipped=clipped,
        spectral={"saturated": saturated},
        renderer=SimpleNamespace(provenance=lambda: {}),
    )
    record = _glint_record(plan, made)  # type: ignore[arg-type]
    assert record is not None
    assert record["saturated_pixels"] == 1
    assert record["adjacency"]["wavelength_nm"] == 600.0
    assert record["adjacency"]["removed_k_dir_sr"] == 3.0


def test_glinting_pixels_do_not_set_the_quicklooks_stretch(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pane covers a small square in the middle of a dim plate: it glints in a few per
    cent of the pixels, more than the 1 % the percentile ignores."""
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    scene = _mirrored_scene()
    scene["ground"] = {"material": "dim"}
    scene["materials"]["dim"] = {"reflectance": 0.1}
    scene["objects"] = {
        "pane": {
            "geometry": {"type": "plane", "size_m": [1.5, 1.5]},
            "transform": {"translation_m": [0, 0, 0.01]},
            "material": "grey",
            "semantic_class": "thing",
            "instance_id": 1,
        }
    }
    run_file(write_run(scene, sensor_document(pixels=16)), tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert 0 < summary["glint"]["pixels"] < 100
    stretch = summary["quicklook_stretch"]
    assert stretch["white"] == pytest.approx(0.4)  # the lowest white: the glints set nothing
    assert "without the glinting pixels" in stretch["description"]


def test_a_blurred_runs_glint_record_is_of_the_frame(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blurred run traces a margin around the frame; glint is counted in the frame alone."""
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    sensor = sensor_document(pixels=16)
    sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 1.0}
    path = write_run(_mirrored_scene(), sensor, samples_per_pixel=4, outputs=["radiance", "dn"])
    run_file(path, tmp_path / "out")
    glint = json.loads((tmp_path / "out" / "summary.json").read_text())["glint"]
    assert glint["pixels"] == glint["of_pixels"] == 256
    assert 0 <= glint["saturated_pixels"] <= 256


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

    def withdraw_preview(self) -> None:
        self.pictures = 0

    def preview_asked_age_s(self) -> float | None:
        return 0.0  # somebody is looking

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
        "saturated_pixels": 2,
        "caustic_alpha": None,
        "adjacency": None,
    }
    full, brief = glint_notes(record)
    assert "3 of 100 pixels glint" in full
    assert "Of these, 2 saturated the detector" in full
    assert "Of these, 2 saturated the detector" in brief
    assert "three times too low" in full
    assert "surroundings" not in full
    record["adjacency"] = {"largest_removed_share": 0.5, "beyond_sum_pixels": 2}
    assert "lower bound: 2 pixels" in glint_notes(record)[0]
