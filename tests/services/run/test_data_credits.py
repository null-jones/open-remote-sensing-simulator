"""WP-2.14n3: a run names the measured sun and the gas table it used. Made-up data."""

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, plate_scene
from tests.services.run.test_gas_hook import transparent_table

from orss.atmosphere.gas import load_gas_table, save_gas_table
from orss.io import read_zarr
from orss.services import data_files
from orss.services.data_files import (
    ECOSTRESS_CREDIT,
    GAS_FILE,
    DataFile,
    gas_record,
    notice_of,
    sun_record,
)
from orss.services.run import run_file
from orss.services.run.credits import attribution_text


def spectrum(path: Path, level: float) -> Path:
    """A made-up flat sun over the whole of the made-up gas table."""
    wavelength = np.arange(200.0, 2700.0, 0.5)
    with h5py.File(path, "w") as file:
        file.create_dataset("Vacuum Wavelength", data=wavelength).attrs["units"] = "nm"
        data = file.create_dataset("SSI", data=np.full(wavelength.size, level))
        data.attrs["units"] = "W m-2 nm-1"
    return path


def _records(out: Path) -> list[dict[str, Any]]:
    product = read_zarr(out / "product.zarr")
    assert product.provenance is not None
    return list(product.provenance.to_dict()["extra"]["data_files"])


def _attribution(out: Path) -> str:
    path = out / "ATTRIBUTION.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _nothing_configured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("ORSS_GAS_TABLE", "ORSS_SOLAR_SPECTRUM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no data/solar below it


def _run(write_run: RunWriter, out: Path) -> None:
    run = write_run(plate_scene(), atmosphere="midlatitude_summer_clear", samples_per_pixel=2)
    run_file(run, out)


def test_a_run_with_table_and_sun_names_both(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sun = spectrum(tmp_path / "sun.nc", 1.5)
    table = tmp_path / "gas.npz"
    save_gas_table(replace(transparent_table(1e-27), source_terms=notice_of(GAS_FILE)), table)
    # the made-up file stands for the publisher's
    monkeypatch.setattr(data_files, "SUN_SHA256", _sha(sun))
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(sun))
    monkeypatch.setenv("ORSS_GAS_TABLE", str(table))
    out = tmp_path / "out"
    _run(write_run, out)
    found_sun, found_gas = _records(out)
    assert set(found_sun) == {
        "name", "version", "sha256", "sha256_of", "citation", "licence", "changes",
    }  # fmt: skip
    assert found_sun["version"] == found_gas["version"] == "data-v1"
    assert found_sun["sha256"] == _sha(sun)
    assert "10.1029/2022EA002637" in found_sun["citation"]
    assert found_sun["licence"].startswith("CC BY 4.0")
    assert found_gas["sha256"] == load_gas_table(table).content_sha256
    assert "10.1016/j.jqsrt.2026.109807" in found_gas["citation"]
    assert "10.5281/zenodo.5793207" in found_gas["citation"]
    text = _attribution(out)
    assert "## Data files" in text
    for record in (found_sun, found_gas):
        for value in record.values():
            assert value.rstrip(".") in text


def test_a_run_without_them_names_neither(write_run: RunWriter, tmp_path: Path) -> None:
    out = tmp_path / "out"
    _run(write_run, out)
    assert _records(out) == []
    assert "Data files" not in _attribution(out)


def test_the_same_data_from_another_place_give_the_same_record(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = []
    for place in ("packaged", "fetched"):
        folder = tmp_path / place
        folder.mkdir()
        save_gas_table(transparent_table(1e-27), folder / f"{place}.npz")
        monkeypatch.setenv("ORSS_GAS_TABLE", str(folder / f"{place}.npz"))
        monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(spectrum(folder / "sun.nc", 1.5)))
        out = tmp_path / f"out-{place}"
        _run(write_run, out)
        records.append(_records(out))
    assert records[0] == records[1]


def test_a_table_of_ones_own_is_described_from_its_own_metadata() -> None:
    table = replace(
        transparent_table(1e-27),
        source_terms="My lines, Someone 2030. HITRAN's terms on redistribution are unknown: "
        "do not commit or upload the line lists, the collision files or the table built "
        "from them.",
        provenance="built at home",
    )
    record = gas_record(table)
    assert record.citation == "My lines, Someone 2030."
    assert record.changes == "built at home"
    assert record.version == "format orss.gas-table 1"
    assert "data-v1" not in record.line()
    assert "ORSS publishes" not in record.line()
    assert "109807" not in record.line()


def test_a_sun_of_ones_own_is_not_given_the_publishers_credit() -> None:
    record = sun_record(f"measured, mine.txt; file sha256 {'a' * 64}", synthetic=False)
    assert record == DataFile(
        "measured, mine.txt",
        "not a file of an ORSS data release",
        "a" * 64,
        "ORSS does not know the source of this file: cite it as its publisher asks.",
        "not known to ORSS",
        "not known to ORSS; a run resamples the spectrum to its wavelengths",
    )
    assert sun_record("synthetic", synthetic=True) is None


def test_ecostress_spectra_carry_the_librarys_credit_line() -> None:
    notice = {"licence": "LicenseRef-ECOSTRESS-Terms", "notice": "N.", "citations": ["C."]}
    text = attribution_text([], [], [notice])
    assert f"Credit: {ECOSTRESS_CREDIT}." in text
    assert ECOSTRESS_CREDIT in notice_of("spectra_ecostress.parquet")
    other = attribution_text([], [], [notice | {"licence": "MPL-2.0"}])
    assert ECOSTRESS_CREDIT not in other
