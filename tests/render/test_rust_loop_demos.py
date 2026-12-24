"""WP-1.16d2 on the demo scenes themselves: the same histories and truth from both loops.

Needs the OpenSpecLib release (``ORSS_OPENSPECLIB_DIR``); the worn car park also the asset
library (``ORSS_ASSET_LIBRARY``).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.render.test_rust_loop import agreement

from orss import rust_core
from orss.render.renderer import Renderer, Tile
from orss.services.run import pipeline, plan

pytestmark = [pytest.mark.external, pytest.mark.slow]

if not os.environ.get("ORSS_OPENSPECLIB_DIR"):
    pytest.skip("ORSS_OPENSPECLIB_DIR is not set", allow_module_level=True)
pytest.importorskip("orss_core", reason="orss-core is not installed")

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
RUN = """kind: run
schema_version: 0
metadata: {name: demo}
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
acquisition:
  time_utc: "2024-06-21T10:30:00Z"
  place: {latitude_deg: 51.5, longitude_deg: -0.1}
  view_zenith_deg: 10
  view_azimuth_deg: 90
  sensor_altitude_m: 400
  scene_centre_offset_m: [0, 0]
seed: 11
samples_per_pixel: 16
transfer_step_nm: 5
outputs: [radiance, surface_reflectance, abundance, shadow_fraction, height, instance_id,
          material_id, class_mask]
"""
SENSOR = """kind: sensor
schema_version: 0
metadata: {{name: demo camera}}
bands:
  type: list
  items:
    - {{id: green, name: Green, center_nm: 560, fwhm_nm: 30}}
    - {{id: nir, name: Near infrared, center_nm: 840, fwhm_nm: 40}}
camera: {{type: framing, focal_length_mm: 5.5, pixel_pitch_um: {pitch}, columns: 48, rows: 48}}
platform: {{altitude_m: 120}}
"""


def traced(
    monkeypatch: pytest.MonkeyPatch, work: Path, choice: str
) -> tuple[list[Renderer], list[Tile]]:
    """One run of ``work / run.yaml`` under ``ORSS_CORE=choice``: its renderers and tiles."""
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, choice)
    renderers: list[Renderer] = []
    tiles: list[Tile] = []
    inner = Renderer.trace_tile

    def keep(self: Renderer, block: Any, wavelength_nm: Any = None) -> Tile:
        renderers.append(self)
        tiles.append(inner(self, block))  # with its histories, which are compared
        return tiles[-1]

    with monkeypatch.context() as patch:
        patch.setattr(Renderer, "trace_tile", keep)
        patch.setattr(Renderer, "tiles_in_flight", lambda self, n_wavelengths=0: 1)
        bundle, pack = plan.load_run(work / "run.yaml")
        made = plan.plan_run(bundle, work, pack=pack, leaves=plan.open_leaves(None))
        pipeline.execute_run(made, work / f"out_{choice}")
    return renderers, tiles


def check(monkeypatch: pytest.MonkeyPatch, work: Path) -> None:
    _, python = traced(monkeypatch, work, "python")
    made, rust = traced(monkeypatch, work, "rust")
    assert {r.tracer_name for r in made} == {"rust"}, made[0].unsupported
    for a, b in zip(python, rust, strict=True):
        assert agreement(a.histories, b.histories) >= 0.999
        for name in ("material_id", "class_id", "instance_id"):
            assert np.mean(getattr(a.truth, name) == getattr(b.truth, name)) >= 0.999, name
        for name in ("material_abundance", "class_abundance", "shadow_fraction"):
            assert np.abs(getattr(a.truth, name) - getattr(b.truth, name)).max() <= 1e-6, name


def test_the_lawn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    shutil.copy(EXAMPLES / "scenes" / "lawn_worn.yaml", tmp_path / "scene.yaml")
    (tmp_path / "sensor.yaml").write_text(SENSOR.format(pitch=30.0 / 48 / 400 * 5500))
    (tmp_path / "run.yaml").write_text(RUN)
    check(monkeypatch, tmp_path)


@pytest.mark.skipif(
    not os.environ.get("ORSS_ASSET_LIBRARY"), reason="ORSS_ASSET_LIBRARY is not set"
)
def test_the_worn_car_park(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Layered ground, library vehicles and trees with their maps. It has no layer with a class
    of its own and no dirt over a mapped material: those are in the fast equality tests."""
    subprocess.run(
        [
            *(sys.executable, "-m", "orss", "scene", "new", "car-park", "--bays", "60"),
            *("--condition", "0.6", "--seed", "3", "--set", "pixel_m=0.1"),
            *("--out", str(tmp_path / "scene.yaml")),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (tmp_path / "sensor.yaml").write_text(SENSOR.format(pitch=60.0 / 48 / 400 * 5500))
    (tmp_path / "run.yaml").write_text(RUN)
    check(monkeypatch, tmp_path)
