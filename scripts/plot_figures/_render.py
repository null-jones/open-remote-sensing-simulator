"""Small renders for figures: a scene of library models, a camera looking straight down, a run."""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PLACE = "{latitude_deg: 51.5, longitude_deg: -0.1}"
"""London, as in the other figures."""


def sensor(pixel_m: float, columns: int, rows: int) -> str:
    """A made-up colour camera looking down, ``pixel_m`` on the ground."""
    return f"""
kind: sensor
schema_version: 0
metadata: {{name: An example colour camera}}
bands:
  type: list
  items:
    - {{id: blue, name: Blue, center_nm: 490, fwhm_nm: 60}}
    - {{id: green, name: Green, center_nm: 560, fwhm_nm: 40}}
    - {{id: red, name: Red, center_nm: 665, fwhm_nm: 40}}
camera: {{type: framing, focal_length_mm: 10, pixel_pitch_um: 5, columns: {columns}, rows: {rows}}}
platform: {{altitude_m: {pixel_m * 10 / 0.005:g}}}
"""


def run_text(outputs: str, *, hour: str = "10:30", samples: int = 32, seed: int = 11) -> str:
    return f"""
kind: run
schema_version: 0
metadata: {{name: Figure}}
scene: {{path: scene.yaml}}
sensor: {{path: sensor.yaml}}
atmosphere: {{preset: midlatitude_summer_clear}}
acquisition:
  time_utc: "2024-06-21T{hour}:00Z"
  place: {PLACE}
samples_per_pixel: {samples}
seed: {seed}
outputs: {outputs}
"""


@contextmanager
def car_park(recipe: dict[str, Any], keep: tuple[str, ...] = ()) -> Iterator[Path]:
    """A folder with ``scene.yaml``, a car park of library models. With ``keep``, a map of
    object names to where they stand: only those objects remain on the car park's paving."""
    import yaml

    from orss.scene.recipes.assets import install_assets
    from orss.services.find_data import use_data
    from orss.services.recipes import asset_library, recipe_document

    use_data()
    library = asset_library()
    if library is None:
        raise SystemExit("the 3D models are needed (orss data get models)")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as folder:
        here = Path(folder)
        scene = recipe_document("car_park", recipe, library)
        install_assets(scene.document, library, here)
        text = scene.text
        if keep:
            document = yaml.safe_load(text)
            objects = {name: document["objects"][name] for name in keep}
            meshes = [o["geometry"]["path"] for o in objects.values()]
            document["details"] = {
                asset: value
                for asset, value in document.get("details", {}).items()
                if any(f"/{asset}." in path for path in meshes)
            }
            document["objects"] = objects
            text = yaml.safe_dump(document, sort_keys=False)
        (here / "scene.yaml").write_text(text, "utf-8")
        yield here


def move(folder: Path, places: dict[str, tuple[float, float]]) -> None:
    """Put objects of the scene at these places, east and north in metres."""
    import yaml

    document = yaml.safe_load((folder / "scene.yaml").read_text("utf-8"))
    for name, (east, north) in places.items():
        translation = document["objects"][name]["transform"]["translation_m"]
        translation[0], translation[1] = east, north
    (folder / "scene.yaml").write_text(yaml.safe_dump(document, sort_keys=False), "utf-8")


def render(
    folder: Path, camera: str, run: str, layers: tuple[str, ...], *, preview: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The layers of one run (colour layers as red, green, blue) and its summary."""
    import numpy as np

    from orss.io import read_zarr
    from orss.services.run import run_file

    (folder / "sensor.yaml").write_text(camera, "utf-8")
    (folder / "figure.run.yaml").write_text(run, "utf-8")
    with tempfile.TemporaryDirectory(dir=folder) as out:
        run_file(folder / "figure.run.yaml", out, preview=preview, overwrite=True)
        summary = json.loads((Path(out) / "summary.json").read_text("utf-8"))
        with read_zarr(Path(out) / "product.zarr") as product:
            found = {name: np.asarray(product[name][:]) for name in layers}
    for name, values in found.items():
        if values.ndim == 3 and values.shape[2] == 3:
            found[name] = values[..., ::-1]
    return found, summary


def png(values: Any) -> str:
    """A base64 PNG of values from 0 to 1, grey or colour."""
    import numpy as np
    from PIL import Image

    buffer = io.BytesIO()
    shown = (np.clip(values, 0.0, 1.0) * 255).round().astype(np.uint8)
    Image.fromarray(shown).save(buffer, "PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def photo(radiance: Any, white: float) -> str:
    """Radiance as a picture: ``white`` and above is white, with the usual screen gamma."""
    import numpy as np

    return png(np.clip(radiance / white, 0.0, 1.0) ** (1 / 2.2))
