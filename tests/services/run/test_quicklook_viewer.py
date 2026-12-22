"""WP-2.3c: the viewer, given the stretch a run records, draws the run's quicklook.png."""

import io
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tests.services.run.conftest import RunWriter, band_list, plate_scene, sensor_document

from orss.services.products import describe_product, render_layer
from orss.services.projects import create_project
from orss.services.run import run_file


def test_the_recorded_stretch_reproduces_the_quicklook(
    write_run: RunWriter, tmp_path: Path
) -> None:
    scene = plate_scene(0.2)
    # a plate of another colour, so that swapped bands cannot give the same picture
    scene["materials"]["paint"] = {"reflectance": 0.6}
    scene["objects"] = {
        "plate": {
            "geometry": {"type": "box", "size_m": [3, 3, 0.1]},
            "transform": {"translation_m": [1, 1, 0.05]},
            "material": "paint",
            "semantic_class": "plate",
            "instance_id": 1,
        }
    }
    sensor = sensor_document(pixels=16)
    sensor["bands"] = band_list([(460.0, 20.0), (550.0, 20.0), (640.0, 20.0)])
    create_project(tmp_path / "project", "Quicklook")
    out = tmp_path / "project" / "outputs" / "job"
    run_file(write_run(scene, sensor), out)
    product = describe_product(tmp_path / "project", "job~product.zarr")
    stretch = product.provenance["extra"]["quicklook_stretch"]  # type: ignore[index, call-overload]
    assert list(stretch["bands"]) == [2, 1, 0]  # type: ignore[index, call-overload, arg-type]  # red first
    drawn = render_layer(
        tmp_path / "project",
        "job~product.zarr",
        "radiance",
        bands=tuple(stretch["bands"]),  # type: ignore[index, call-overload, arg-type]
        stretch=[(0.0, w) for w in stretch["radiance_white_w_m2_sr_nm"]],  # type: ignore[index, call-overload, union-attr]
        gamma=stretch["gamma"],  # type: ignore[index, call-overload, arg-type]
    )
    viewed = np.asarray(Image.open(io.BytesIO(drawn.png)).convert("RGB"), dtype=float)
    written = np.asarray(Image.open(out / "quicklook.png").convert("RGB"), dtype=float)
    assert viewed.shape == written.shape
    assert np.abs(viewed - written).max() <= 1.0  # rounding at a half level
    shutil.rmtree(out)
