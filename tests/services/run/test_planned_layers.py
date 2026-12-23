"""WP-2.15: the layers counted when a run is planned are the layers it writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.scene.test_terrain_document import document, write_dem
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss.io import read_zarr
from orss.services.run import run_file
from orss.services.run.estimate import VIEW_LAYERS
from orss.services.run.product import product_layers
from orss.services.specs.crosscheck import load_run_bundle

EVERY_OUTPUT = [
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "material_id",
    "class_mask",
    "instance_id",
    "abundance",
    "shadow_fraction",
    "height",
    *VIEW_LAYERS,
]


def _check(run: Path, out: Path) -> set[str]:
    declared = product_layers(load_run_bundle(run))
    run_file(run, out, preview=False)
    with read_zarr(out / "product.zarr") as product:
        written = {n: (product[n].shape, product[n].dtype.itemsize) for n in product.names}
    assert {name: (shape, size) for name, shape, size in declared} == written
    assert len(declared) == len(written)
    return set(written)


@pytest.mark.parametrize("view_zenith_deg", [0.0, 25.0])
@pytest.mark.parametrize("terrain", [False, True], ids=["flat", "terrain"])
@pytest.mark.parametrize("outputs", [EVERY_OUTPUT, ["radiance", "height"]], ids=["all", "height"])
def test_planned_layers_are_the_written_ones(
    write_run: RunWriter,
    tmp_path: Path,
    terrain: bool,
    view_zenith_deg: float,
    outputs: list[str],
) -> None:
    scene: dict[str, Any] = plate_scene()
    if terrain:
        folder = tmp_path / "case"
        folder.mkdir()
        scene = document(write_dem(folder))
    sensor = sensor_document(view_zenith_deg=view_zenith_deg, view_azimuth_deg=90.0)
    run = write_run(scene, sensor, outputs=outputs, samples_per_pixel=8)
    written = _check(run, tmp_path / "out")
    assert ("ground_elevation" in written) == terrain
