"""CR-1: what a run says about coated paint, and how it is estimated."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss.services.run import estimate as estimate_module
from orss.services.run import run_file

pytest.importorskip("embreex", reason="the 'render' extra is not installed")


def coated_scene() -> dict[str, Any]:
    scene = plate_scene()
    scene["sun"]["solar_zenith_deg"] = 0.5  # a nadir camera: the ground mirrors the sun
    for material in scene["materials"].values():
        material["coat"] = {}
    return scene


def test_cr1_1_a_run_with_coated_paint_says_what_a_coat_does(
    write_run: RunWriter, tmp_path: Path
) -> None:
    path = write_run(coated_scene(), sensor_document(pixels=8), samples_per_pixel=4)
    report = run_file(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    glint = summary["glint"]
    assert glint["coated"] is True
    assert glint["caustic_alpha"] == 0.1
    # plan: a scene with a coat keeps glints out of the surroundings' mean
    assert glint["adjacency"]["limit_sr"] == pytest.approx(1 / math.pi, rel=1e-5)
    text = " ".join(summary["warnings"] + summary["key_warnings"] + list(report.brief))
    assert "pixels glint" in text
    text = json.dumps(summary)
    assert "glass, metal or coated paint throws" in text
    assert "noise estimate is unreliable" in text
    assert "under a clear coat (normal reflectance 0.04, roughness 0.03)" in text


def test_cr1_1_the_estimate_counts_a_coat_as_glinting(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []
    real = estimate_module.first_pass_size

    def spy(rows: int, columns: int, spp: int, glint: bool) -> tuple[int, int, int]:
        seen.append(glint)
        return real(rows, columns, spp, glint)

    monkeypatch.setattr(estimate_module, "first_pass_size", spy)
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    from orss.services.run.plan import load_run

    bundle, _ = load_run(write_run(coated_scene(), sensor_document(pixels=8)))
    estimate_module.estimate_run(bundle)
    assert seen == [True]
