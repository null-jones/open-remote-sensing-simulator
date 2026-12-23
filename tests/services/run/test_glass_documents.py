"""A run of a scene document with glass and bare metal."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.io import read_zarr
from orss.scene.smooth import reflectance_of
from orss.scene.spec.models import MetalMaterial
from orss.services.run import run_file

from .conftest import RunWriter, band_list, plate_scene, sensor_document


def _scene(metal: str) -> dict[str, Any]:
    scene = plate_scene()
    scene["materials"]["roof"] = {"type": "metal", "metal": metal}
    scene["objects"] = {
        "shed": {
            "geometry": {"type": "box", "size_m": [100.0, 100.0, 1.0]},
            "material": "roof",
            "instance_id": 1,
            "semantic_class": "building",
        }
    }
    return scene


def test_a_run_says_what_the_metal_is_and_whom_to_cite(
    write_run: RunWriter, tmp_path: Path
) -> None:
    path = write_run(
        _scene("aluminium"),
        sensor_document(pixels=8),
        outputs=["radiance", "surface_reflectance"],
        samples_per_pixel=4,
    )
    run_file(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["materials"]["roof"] == (
        "clean aluminium, roughness 0.2, from measured optical constants"
    )
    credit = (tmp_path / "out" / "ATTRIBUTION.md").read_text()
    assert "## Optical constants of glass and metals" in credit
    assert "- aluminium: A. D. Rakic" in credit
    product = read_zarr(tmp_path / "out" / summary["product"])
    layer = np.asarray(product["surface_reflectance"].load().data)
    bands = [450.0, 550.0, 850.0]
    spectrum = reflectance_of(MetalMaterial(type="metal", metal="aluminium"))
    want = np.interp(bands, spectrum.wavelength_nm, spectrum.values)
    # bands are narrow beside aluminium's features
    assert layer[4, 4] == pytest.approx(want, abs=0.01)


def test_a_band_outside_the_table_is_refused(write_run: RunWriter, tmp_path: Path) -> None:
    """Stainless steel was measured up to 2500 nm: nothing is extrapolated."""
    sensor = sensor_document(pixels=8)
    sensor["bands"] = band_list([(550.0, 20.0), (2550.0, 20.0)])
    path = write_run(_scene("stainless_steel"), sensor)
    with pytest.raises(
        SpecValidationError, match=r"(?s)stainless steel.*200|known from .* to 2500"
    ):
        run_file(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("material", "warned"),
    [({"type": "glass"}, True), ({"type": "metal", "metal": "aluminium"}, False)],
)
def test_glass_beside_matt_surfaces_is_said_to_throw_specks(
    write_run: RunWriter, tmp_path: Path, material: dict[str, Any], warned: bool
) -> None:
    scene = _scene("aluminium")
    scene["materials"]["roof"] = material
    path = write_run(scene, sensor_document(pixels=8), samples_per_pixel=4)
    run_file(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    said = "Glass throws rare bright single pixels on nearby surfaces"
    assert any(said in note for note in summary["key_warnings"]) is warned
