"""Every shipped scene with every sensor the Studio's cards offer can be planned."""

import os
import shutil
from pathlib import Path

import pytest
import yaml

from orss.errors import SpecValidationError
from orss.services.car_park_example import save_car_park_example
from orss.services.projects import create_project
from orss.services.run.plan import open_materials, plan_run
from orss.services.specs.crosscheck import load_run_bundle

#: scene card -> the shipped run it starts from
SHIPPED = {
    "car_park_boxes": "car_park_demo.run.yaml",
    "orchard": "orchard.run.yaml",
    "flat_site": "flat_site_sentinel2.run.yaml",
}
#: what a sensor card writes into the run
SENSORS: dict[str, dict[str, str]] = {
    "drone": {"path": "sensors/uav_multispectral.yaml"},
    "spectrometer": {"path": "sensors/airborne_spectrometer.yaml"},
    "sentinel2a": {"preset": "sentinel2a_msi"},
    "landsat8": {"preset": "landsat8_oli"},
}
ASSET_LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY")


def _turned(run_file: Path, sensor: dict[str, str]) -> Path:
    """The run turned to a sensor, as choosing its card does."""
    run = yaml.safe_load(run_file.read_text())
    run["sensor"] = sensor
    run.pop("spectral_grid", None)
    (run.get("acquisition") or {}).pop("sensor_altitude_m", None)
    probe = run_file.parent / "probe.yaml"
    probe.write_text(yaml.safe_dump(run))
    return probe


@pytest.mark.external
@pytest.mark.skipif(
    not os.environ.get("ORSS_OPENSPECLIB_DIR"), reason="ORSS_OPENSPECLIB_DIR is not set"
)
def test_every_scene_card_can_be_planned_with_every_sensor_card(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plans and does not render; with the machine's asset library the realistic car park has
    its models, otherwise its stand-ins."""
    shipped = tmp_path / "examples"
    shutil.copytree(repo_root / "examples", shipped)
    if ASSET_LIBRARY:
        monkeypatch.setenv("ORSS_ASSET_LIBRARY", ASSET_LIBRARY)
    project = tmp_path / "project"
    create_project(project, "Example")
    save_car_park_example(project, author="test")
    shutil.copy(shipped / "sensors" / "airborne_spectrometer.yaml", project / "documents/sensors")
    runs = {name: shipped / file for name, file in SHIPPED.items()}
    runs["car_park_realistic"] = project / "documents" / "runs" / "car_park.yaml"
    pack = open_materials(None)
    failed = []
    for scene, run_file in runs.items():
        base = shipped if run_file.parent == shipped else project / "documents"
        for sensor, ref in SENSORS.items():
            turned = _turned(run_file, ref)
            if base != turned.parent:
                turned = turned.rename(base / "probe.yaml")
            for preview in (True, False):
                try:
                    plan_run(load_run_bundle(turned), base, pack=pack, preview=preview)
                except SpecValidationError as error:
                    failed.append(f"{scene} + {sensor} (preview={preview}): {error}")
    assert not failed, "\n".join(failed)
