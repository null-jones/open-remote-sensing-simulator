"""Small run bundles written to ``tmp_path``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

RunWriter = Callable[..., Path]

BANDS = [(450.0, 20.0), (550.0, 20.0), (850.0, 20.0)]


def band_list(bands: list[tuple[float, float]] = BANDS) -> dict[str, Any]:
    return {
        "type": "list",
        "items": [
            {"id": f"b{i}", "center_nm": c, "fwhm_nm": w} for i, (c, w) in enumerate(bands)
        ],
    }


def sensor_document(
    *,
    pixels: int = 32,
    gsd_m: float = 0.5,
    altitude_m: float = 500.0,
    view_zenith_deg: float = 0.0,
    view_azimuth_deg: float = 0.0,
    detector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "kind": "sensor",
        "schema_version": 0,
        "bands": band_list(),
        "camera": {"type": "gsd", "gsd_m": gsd_m, "swath_m": gsd_m * pixels},
        "platform": {
            "altitude_m": altitude_m,
            "view_zenith_deg": view_zenith_deg,
            "view_azimuth_deg": view_azimuth_deg,
        },
        "detector": detector or {"integration_time_s": 0.001},
        "optics": {"aperture_diameter_mm": 25.0, "transmission": 0.9},
    }


@pytest.fixture
def write_run(tmp_path: Path) -> RunWriter:
    """Write scene, sensor, atmosphere and run documents; returns the run file."""

    def write(
        scene: dict[str, Any],
        sensor: dict[str, Any] | None = None,
        *,
        atmosphere: str = "none",
        name: str = "case",
        **run: Any,
    ) -> Path:
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        documents = {"scene": scene, "sensor": sensor or sensor_document()}
        reference: dict[str, Any]
        if atmosphere == "none":
            documents["atmosphere"] = {
                "kind": "atmosphere",
                "schema_version": 0,
                "model": {"type": "none"},
            }
            reference = {"path": "atmosphere.yaml"}
        else:
            reference = {"preset": atmosphere}
        for key, document in documents.items():
            (directory / f"{key}.yaml").write_text(yaml.safe_dump(document))
        document = {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scene.yaml"},
            "sensor": {"path": "sensor.yaml"},
            "atmosphere": reference,
            "seed": 11,
            "samples_per_pixel": 16,
            **run,
        }
        path = directory / "case.run.yaml"
        path.write_text(yaml.safe_dump(document))
        return path

    return write


def plate_scene(reflectance: float = 0.3) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "grey"},
        "materials": {"grey": {"reflectance": reflectance}},
    }


def files_of(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }
