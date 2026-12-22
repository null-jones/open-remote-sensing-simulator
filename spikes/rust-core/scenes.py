"""The four scenes of the study, written as run documents into a work directory.

car_park_demo   examples/scenes/car_park_demo.yaml: 209 objects, plain materials
worn_car_park   the car-park recipe with library vehicles and trees, 27 layers on the ground
lawn            examples/scenes/lawn_worn.yaml: 12 layers, no objects of note
terrain         a synthetic hilly mesh of about 2 million triangles (no documents: the
                terrain branch is not merged), through ``Renderer`` directly
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = """kind: run
schema_version: 0
metadata: {{name: study {name}}}
scene: {{path: scenes/{file}}}
sensor: {{path: sensors/{tag}.yaml}}
atmosphere: {{preset: midlatitude_summer_clear}}
acquisition:
  time_utc: "2024-06-21T10:30:00Z"
  place: {{latitude_deg: 51.5, longitude_deg: -0.1}}
  view_zenith_deg: 10
  view_azimuth_deg: 90
  sensor_altitude_m: {altitude}
  scene_centre_offset_m: [0, 0]
seed: 11
samples_per_pixel: {spp}
transfer_step_nm: {step}
outputs: [radiance, toa_reflectance, surface_reflectance, abundance, shadow_fraction, height,
          instance_id, material_id, class_mask]
"""
SENSOR = """kind: sensor
schema_version: 0
metadata: {{name: study camera}}
bands: {bands}
camera: {{type: framing, focal_length_mm: 5.5, pixel_pitch_um: {pitch}, columns: {cols},
  rows: {rows}}}
platform: {{altitude_m: 120}}
"""
FIVE_BANDS = """
  type: list
  items:
    - {id: blue, name: Blue, center_nm: 475, fwhm_nm: 30}
    - {id: green, name: Green, center_nm: 560, fwhm_nm: 30}
    - {id: red, name: Red, center_nm: 670, fwhm_nm: 20}
    - {id: red_edge, name: Red edge, center_nm: 720, fwhm_nm: 10}
    - {id: nir, name: Near infrared, center_nm: 840, fwhm_nm: 40}"""
SPECTROMETER = "{type: regular, start_nm: 410, stop_nm: 1900, step_nm: 5, fwhm_nm: 6}"

#: ground seen across the frame's width, m
WIDTH_M = {"car_park_demo": 122.0, "worn_car_park": 60.0, "lawn": 30.0}


def library() -> Path:
    return Path(os.environ["ORSS_ASSET_LIBRARY"])


def scene_file(name: str, work: Path) -> Path:
    """The scene document of ``name`` inside ``work/scenes``, written once."""
    folder = work / "scenes"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{name}.yaml"
    if out.exists():
        return out
    if name == "worn_car_park":
        import subprocess
        import sys

        subprocess.run(  # noqa: S603
            [
                *(sys.executable, "-m", "orss", "scene", "new", "car-park", "--bays", "60"),
                *("--condition", "0.6", "--seed", "3", "--set", "pixel_m=0.1", "--out", str(out)),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return out
    source = {"car_park_demo": "car_park_demo", "lawn": "lawn_worn"}[name]
    shutil.copy(ROOT / "examples/scenes" / f"{source}.yaml", out)
    return out


def run_file(
    name: str, work: Path, rows: int, cols: int, spp: int, *, step_nm: float = 5.0,
    spectrometer: bool = False,
) -> Path:  # fmt: skip
    """A run document for ``rows`` by ``cols`` pixels over the same ground whatever the size."""
    scene_file(name, work)
    folder = work  # the scene and its meshes must lie under the run document, and links do not do
    (folder / "sensors").mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{rows}x{cols}_{spp}_{step_nm:g}_{int(spectrometer)}"
    altitude = 400.0
    pitch = WIDTH_M[name] / cols / altitude * 5500.0  # um, for a focal length of 5.5 mm
    bands = SPECTROMETER if spectrometer else FIVE_BANDS
    (folder / f"sensors/{tag}.yaml").write_text(
        SENSOR.format(bands=bands, pitch=pitch, cols=cols, rows=rows)
    )
    path = folder / f"{tag}.run.yaml"
    path.write_text(
        RUN.format(
            name=name, tag=tag, file=f"{name}.yaml", altitude=altitude, spp=spp, step=step_nm
        )
    )
    return path


def hilly_terrain(half_m: float = 2000.0, post_m: float = 4.0):
    """About ``2 (2 half / post)^2`` triangles of rolling hills, 120 m of relief."""
    from orss.geo import ElevationGrid, GridCrs, LocalFrame, build_terrain, to_utm

    frame = LocalFrame(45.0, -3.0)
    east, north = (float(v) for v in to_utm(45.0, -3.0, zone=30)[:2])
    k0 = 0.9996
    n = round(2 * half_m / post_m) + 1
    x = np.linspace(-half_m, half_m, n)
    gx, gy = np.meshgrid(x, -x)
    height = 40 * np.sin(gx / 310) * np.cos(gy / 270) + 15 * np.sin(gx / 60 + gy / 85)
    grid = ElevationGrid(
        elevation_m=500.0 + height,
        x_first=east - k0 * half_m,
        y_first=north + k0 * half_m,
        x_step=k0 * post_m,
        y_step=k0 * post_m,
        crs=GridCrs(32630, "WGS 84", 30, False),
        registration="point",
        vertical_datum="EGM2008",
        vertical_datum_from_file=True,
        sha256="0" * 64,
        window=(0, 0),
    )
    return build_terrain(grid, frame)
