"""WP-1.9c: a run takes the measured sun when there is one."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.services import solar
from orss.services.solar import open_solar


def spectrum(path: Path, level: float) -> Path:
    wavelength = np.arange(300.0, 2600.0, 0.5)
    with h5py.File(path, "w") as file:
        file.create_dataset("Vacuum Wavelength", data=wavelength).attrs["units"] = "nm"
        file.create_dataset("SSI", data=np.full(wavelength.size, level)).attrs["units"] = (
            "W m-2 nm-1"
        )
    return path


def test_named_default_and_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    named = spectrum(tmp_path / "s.nc", 1.5)
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(named))
    assert not open_solar().spectrum.is_synthetic
    monkeypatch.delenv("ORSS_SOLAR_SPECTRUM")
    monkeypatch.chdir(tmp_path)
    assert open_solar().spectrum.is_synthetic  # nothing in the default place
    (tmp_path / "data" / "solar").mkdir(parents=True)
    spectrum(tmp_path / solar.DEFAULT_SOLAR_PATH, 1.5)
    assert not open_solar().spectrum.is_synthetic
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", "synthetic")
    assert open_solar().spectrum.is_synthetic


def test_a_bad_file_is_refused_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(tmp_path / "none.nc"))
    with pytest.raises(SpecValidationError, match="ORSS_SOLAR_SPECTRUM"):
        open_solar()


def test_without_the_reader_the_default_file_is_left_with_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_SOLAR_SPECTRUM")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "solar").mkdir(parents=True)
    spectrum(tmp_path / solar.DEFAULT_SOLAR_PATH, 1.5)
    monkeypatch.setitem(__import__("sys").modules, "h5py", None)
    opened = open_solar()
    assert opened.spectrum.is_synthetic
    assert opened.note is not None
    assert "'solar' extra" in opened.note
