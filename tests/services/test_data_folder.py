"""WP-2.14n1: ORSS with a folder of data files, one of them taken out. Made-up spectra."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "materials"))
from partskit import pack_of

from orss.errors import SpecValidationError
from orss.materials import LEAVES_FILE
from orss.scene.catalog import MaterialCatalog, catalog_problems
from orss.scene.spec.models import ClassSpectrum, LibrarySpectrum
from orss.services.material_classes import pack_catalog
from orss.services.run.materials import RunSpectra
from orss.services.run.plan import materials_problem, open_leaves, open_materials


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    pack_of(tmp_path, "usgs_splib07").save(folder / "spectra.parquet")
    pack_of(tmp_path, "slum").save(folder / "spectra_slum.parquet")
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(folder))
    for name in ("ORSS_LEAF_PACK", "ORSS_OPENSPECLIB_DIR"):
        monkeypatch.delenv(name, raising=False)
    return folder


def _refusal(source: ClassSpectrum | LibrarySpectrum) -> str:
    pack = open_materials(None)
    run = RunSpectra(np.array([500.0, 600.0]), pack, [(500.0, 600.0)], lambda: None)
    with pytest.raises(SpecValidationError) as refused:
        run.check(source, "scene", "/materials/trunk/reflectance")
    return refused.value.issues[0].message


def test_orss_starts_with_a_file_missing(data: Path) -> None:
    assert materials_problem() is None
    pack = open_materials(None)
    assert pack is not None
    assert pack.absent_files == ("spectra_ecostress.parquet",)
    assert pack.classes == ("pavement.concrete", "soil.moist")


def test_a_class_of_the_missing_file_is_named(data: Path) -> None:
    message = _refusal(ClassSpectrum(type="class", **{"class": "vegetation.bark"}))
    assert "spectra_ecostress.parquet is not installed" in message
    assert "vegetation.bark, " in message or message.count("vegetation.bark") >= 2
    assert str(data) not in message  # no path of this machine


def test_a_spectrum_of_the_missing_file_is_explained(data: Path) -> None:
    source = LibrarySpectrum(type="library", spectrum_ids=("ecostress:s0",))
    assert "spectra_ecostress.parquet is not installed" in _refusal(source)


def test_checking_a_document_says_why_the_class_is_not_there(data: Path) -> None:
    pack = open_materials(None)
    assert pack is not None
    materials = {
        "bark": {"reflectance": {"type": "class", "class": "vegetation.bark"}},
        "lost": {"reflectance": {"type": "library", "spectrum_ids": ["ecostress:s0"]}},
    }
    catalog: MaterialCatalog = pack_catalog(pack)
    found = [p.message for p in catalog_problems({"materials": materials}, catalog)]
    assert found[0].startswith("material class 'vegetation.bark' has no spectrum here.")
    assert "soil.dry.loam" in found[0]
    assert "spectra_ecostress.parquet is not installed" in found[1]


def test_the_leaves_of_a_data_folder(data: Path, tmp_path: Path) -> None:
    assert open_leaves(None) is None  # no leaves.parquet: the run says it has none
    pack_of(tmp_path, "usgs_splib07").save(data / LEAVES_FILE)
    leaves = open_leaves(None)
    assert leaves is not None
    assert leaves.ids == ("usgs_splib07:s0", "usgs_splib07:s1")


def test_a_folder_with_no_spectra_is_a_problem(data: Path) -> None:
    for name in ("spectra.parquet", "spectra_slum.parquet"):
        (data / name).unlink()
    problem = materials_problem()
    assert problem is not None
    assert "holds none of" in problem
    assert str(data) not in problem
