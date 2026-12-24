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
from tests.example_models import needs_models
from tests.materials.viewkit import Spec, make_pack

from orss.core import SpectralGrid
from orss.materials import MaterialPack
from orss.materials.parts import load_pack_folder
from orss.materials.starter import load_starter_definition
from orss.scene.recipes.assets import used_assets
from orss.scene.recipes.model_index import shipped_index
from orss.scene.recipes.published import published_library
from orss.scene.spec.models import SceneSpec
from orss.services.geometry import check_run_file
from orss.services.models import install_beside
from orss.services.run import run_file
from orss.services.run.plan import spectra_issues
from orss.services.specs.crosscheck import load_run_bundle
from orss.services.specs.documents import load_file

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
RUNS = sorted(p.name.removesuffix(".run.yaml") for p in EXAMPLES.glob("*.run.yaml"))
CHANGED = ["field_spectrometer"]  # car_park renders with fetched models, below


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
    if needs_models(name):
        scene = load_file(EXAMPLES / "scenes" / f"{name}.yaml")
        assert isinstance(scene, SceneSpec)
        assert not [m for m in scene.materials.values() if _named(m)]  # all typed in
        return
    bundle = load_run_bundle(EXAMPLES / f"{name}.run.yaml")
    assert spectra_issues(bundle, pack=starter) == ()


def _named(material: object) -> bool:
    """Whether a material takes its spectrum from a pack."""
    return getattr(getattr(material, "reflectance", None), "type", None) in ("class", "library")


def _tiny(name: str, folder: Path) -> Path:
    """The example with a camera of 24 x 24 pixels over its middle and 4 samples."""
    copy = folder / "examples"
    shutil.copytree(EXAMPLES, copy, ignore=shutil.ignore_patterns("assets"))
    run = copy / f"{name}.run.yaml"
    document = yaml.safe_load(run.read_text(encoding="utf-8"))
    document["samples_per_pixel"] = 4
    run.write_text(yaml.safe_dump(document), encoding="utf-8")
    sensor = copy / document["sensor"]["path"]
    camera = yaml.safe_load(sensor.read_text(encoding="utf-8"))
    camera["camera"].update(columns=24, rows=24)
    sensor.write_text(yaml.safe_dump(camera), encoding="utf-8")
    return run


def test_the_car_park_parks_models_that_one_command_fetches(tmp_path: Path) -> None:
    """Its cars are published models, each part of each painted, and nothing else."""
    scene = yaml.safe_load((EXAMPLES / "scenes" / "car_park.yaml").read_text(encoding="utf-8"))
    library = published_library(shipped_index(), tmp_path)
    used = used_assets(scene, library)
    choices = scene["scatter"]["cars"]["choices"]
    assert sorted(used) == sorted(c["geometry"]["path"] for c in choices)  # no unknown mesh
    for choice in choices:
        asset = used[choice["geometry"]["path"]]
        assert asset.published
        assert set(choice["slots"]) == {slot.name for slot in asset.slots}, asset.id


@pytest.mark.external
def test_the_car_park_checks_and_renders_with_its_models(
    starter: MaterialPack, tmp_path: Path
) -> None:
    """``ORSS_TEST_MODELS_CACHE`` names a folder of fetched published models."""
    cache = os.environ.get("ORSS_TEST_MODELS_CACHE")
    if not cache:
        pytest.skip("set ORSS_TEST_MODELS_CACHE to the folder of the fetched models")
    run = _tiny("car_park", tmp_path)
    library = published_library(shipped_index(), Path(cache))
    install_beside(run.parent / "scenes" / "car_park.yaml", library)
    whole = tmp_path / "whole"
    shutil.copytree(EXAMPLES, whole, ignore=shutil.ignore_patterns("assets"))
    install_beside(whole / "scenes" / "car_park.yaml", library)
    checked = check_run_file(whole / "car_park.run.yaml")
    assert checked.geometry.problems == ()
    assert checked.geometry.counts.out_of_view == 0
    report = run_file(run, tmp_path / "out", materials=starter)
    assert (report.output_dir / "product.zarr").is_dir()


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
