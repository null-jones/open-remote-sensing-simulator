"""WP-2.17e, point 7: every shipped example runs from a fresh installation, whose spectra are
those of the starter pack that ``orss data get`` fetches.

The pack here is made up, with the ids and classes of the starter pack's definition, so that no
data is needed: what it proves is that no example asks for a spectrum or a class the starter pack
does not have. ``test_the_examples_with_the_fetched_spectra`` does it with the real files.
"""

import dataclasses
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from tests.materials.viewkit import Spec, make_pack

from orss.core import SpectralGrid
from orss.materials import MaterialPack
from orss.materials.parts import load_pack_folder
from orss.materials.starter import load_starter_definition
from orss.services.run import run_file
from orss.services.run.plan import spectra_issues
from orss.services.specs.crosscheck import load_run_bundle

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
RUNS = sorted(p.name.removesuffix(".run.yaml") for p in EXAMPLES.glob("*.run.yaml"))
CHANGED = ["car_park", "field_spectrometer"]


@pytest.fixture(scope="module")
def starter() -> MaterialPack:
    definition = load_starter_definition()
    wanted = sorted((i, name) for name, entry in definition.classes.items() for i in entry.ids)
    grid = SpectralGrid.regular(350.0, 2550.0, 5.0)
    made = make_pack(grid, [Spec([0.3] * grid.size, class_name=name) for _, name in wanted])
    records = [
        dataclasses.replace(record, spectrum_id=spectrum)
        for record, (spectrum, _) in zip(made.records, wanted, strict=True)
    ]
    values = np.full((len(records), grid.size), 0.3, dtype=np.float32)
    return MaterialPack(grid, values, records, made.metadata)


@pytest.mark.parametrize("name", RUNS)
def test_an_example_asks_only_for_what_the_starter_pack_has(
    name: str, starter: MaterialPack
) -> None:
    bundle = load_run_bundle(EXAMPLES / f"{name}.run.yaml")
    assert spectra_issues(bundle, pack=starter) == ()


def _tiny(name: str, folder: Path) -> Path:
    """The example with a camera of 24 x 24 pixels over its middle and 4 samples."""
    copy = folder / "examples"
    shutil.copytree(EXAMPLES, copy)
    run = copy / f"{name}.run.yaml"
    document = yaml.safe_load(run.read_text(encoding="utf-8"))
    document["samples_per_pixel"] = 4
    run.write_text(yaml.safe_dump(document), encoding="utf-8")
    sensor = copy / document["sensor"]["path"]
    camera = yaml.safe_load(sensor.read_text(encoding="utf-8"))
    camera["camera"].update(columns=24, rows=24)
    sensor.write_text(yaml.safe_dump(camera), encoding="utf-8")
    return run


@pytest.mark.slow
@pytest.mark.parametrize("name", CHANGED)
def test_a_changed_example_renders(name: str, starter: MaterialPack, tmp_path: Path) -> None:
    report = run_file(_tiny(name, tmp_path), tmp_path / "out", materials=starter)
    assert (report.output_dir / "product.zarr").is_dir()


@pytest.mark.external
@pytest.mark.parametrize("name", RUNS)
def test_the_examples_with_the_fetched_spectra(name: str) -> None:
    """``ORSS_TEST_DATA_PACKS`` names the folder of the data release's spectra files."""
    folder = os.environ.get("ORSS_TEST_DATA_PACKS")
    if not folder:
        pytest.skip("set ORSS_TEST_DATA_PACKS to the folder of the data release's files")
    bundle = load_run_bundle(EXAMPLES / f"{name}.run.yaml")
    assert spectra_issues(bundle, pack=load_pack_folder(folder)) == ()
