"""WP-1.9c: a run takes the measured sun when there is one."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.services.solar import open_solar

IN_DATA = "data/solar/hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"


def spectrum(path: Path, level: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    spectrum(tmp_path / IN_DATA, 1.5)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ORSS_SOLAR_SPECTRUM")
    # WP-2.14l AC5: no file is taken from the current directory
    assert open_solar().spectrum.is_synthetic
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", "synthetic")
    assert open_solar().spectrum.is_synthetic


def test_a_bad_file_is_refused_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(tmp_path / "none.nc"))
    with pytest.raises(SpecValidationError, match="ORSS_SOLAR_SPECTRUM"):
        open_solar()


def test_without_the_reader_a_named_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(spectrum(tmp_path / "s.nc", 1.5)))
    monkeypatch.setitem(__import__("sys").modules, "h5py", None)
    with pytest.raises(SpecValidationError, match="'solar' extra"):
        open_solar()
