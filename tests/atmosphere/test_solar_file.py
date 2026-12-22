"""WP-1.9c: the measured solar spectrum in NetCDF-4, treated as an untrusted file."""

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from orss.atmosphere.solar_file import load_solar_irradiance_netcdf
from orss.core import SpectralGrid
from orss.errors import SolarSpectrumFileError, SolarSpectrumFileNotFoundError

WAVELENGTH = np.arange(398.0, 412.0, 0.5)
IRRADIANCE = 1.0 + 0.5 * np.sin(WAVELENGTH)


def write(path: Path, change: Any = None) -> Path:
    with h5py.File(path, "w") as file:
        file.attrs["title"] = "Test spectrum"
        for name, values, units in (
            ("Vacuum Wavelength", WAVELENGTH, "nm"),
            ("SSI", IRRADIANCE, "W m-2 nm-1"),
        ):
            file.create_dataset(name, data=values, compression="gzip").attrs["units"] = units
        if change:
            change(file)
    return path


def test_the_two_variables_are_read_and_the_file_is_named_by_its_hash(tmp_path: Path) -> None:
    path = write(tmp_path / "s.nc")
    sun = load_solar_irradiance_netcdf(path)
    assert not sun.is_synthetic
    assert (
        sun.label == f"Test spectrum; file sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}"
    )
    # The bin around 405 nm, 404.5 to 405.5: mean of the straight lines between the samples.
    mean = sun.on_grid(SpectralGrid([405.0, 406.0])).values[0]
    at = dict(zip(WAVELENGTH, IRRADIANCE, strict=True))
    assert mean == pytest.approx(0.25 * at[404.5] + 0.5 * at[405.0] + 0.25 * at[405.5], rel=1e-12)


def replaced(name: str, **kwargs: Any) -> Any:
    def change(file: h5py.File) -> None:
        units = file[name].attrs["units"]
        del file[name]
        file.create_dataset(name, **kwargs).attrs["units"] = units

    return change


def missing(file: h5py.File) -> None:
    del file["SSI"]


def soft_link(file: h5py.File) -> None:
    file.move("SSI", "elsewhere")
    file["SSI"] = h5py.SoftLink("/elsewhere")


def external_link(file: h5py.File) -> None:
    del file["SSI"]
    file["SSI"] = h5py.ExternalLink("other.nc", "/SSI")


def wrong_units(file: h5py.File) -> None:
    file["SSI"].attrs["units"] = "mW m-2 nm-1"


def outside(file: h5py.File) -> None:
    del file["SSI"]
    data = file.create_dataset("SSI", shape=(28,), dtype="f8", external=[("raw.bin", 0, 28 * 8)])
    data.attrs["units"] = "W m-2 nm-1"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (missing, "no variable 'SSI'"),
        (soft_link, "a link to elsewhere"),
        (external_link, "a link to elsewhere"),
        (wrong_units, "must be in 'W m-2 nm-1'"),
        (outside, "stored outside the file"),
        (replaced("SSI", data=np.arange(28)), "floating-point"),
        (replaced("SSI", data=np.ones((28, 2))), "1-D"),
        (replaced("SSI", shape=(3_000_000,), dtype="f8", compression="gzip"), "3000000 values"),
        (replaced("SSI", data=np.ones(28), compression="lzf"), "filter"),
    ],
)
def test_a_file_that_is_not_as_expected_is_refused(
    tmp_path: Path, change: Any, message: str
) -> None:
    with pytest.raises(SolarSpectrumFileError, match=message):
        load_solar_irradiance_netcdf(write(tmp_path / "s.nc", change))


def test_missing_not_hdf5_too_large_and_no_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SolarSpectrumFileNotFoundError):
        load_solar_irradiance_netcdf(tmp_path / "none.nc")
    (tmp_path / "text.nc").write_text("not HDF5")
    with pytest.raises(SolarSpectrumFileError, match="not a readable"):
        load_solar_irradiance_netcdf(tmp_path / "text.nc")
    path = write(tmp_path / "s.nc")
    monkeypatch.setattr("orss.atmosphere.solar_file.MAX_SOLAR_NETCDF_BYTES", 100)
    with pytest.raises(SolarSpectrumFileError, match="larger than"):
        load_solar_irradiance_netcdf(path)
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(SolarSpectrumFileError, match="'solar' extra"):
        load_solar_irradiance_netcdf(path)


# A user's own copy; absent in CI. ORSS_TEST_SOLAR_FILE names one outside the default place.
REAL = Path(
    os.environ.get("ORSS_TEST_SOLAR_FILE", "")
    or Path(__file__).parents[2]
    / "data/solar/hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"
)


@pytest.mark.external
def test_the_real_spectrum_against_published_figures() -> None:
    """Line centres in vacuum: the air wavelengths of the Fraunhofer lines (Ca II K 393.366,
    H 396.847, H-alpha 656.281, Ca II 849.802, 854.209, 866.214 nm; the triplet from the NIST
    Handbook of Basic Atomic Spectroscopic Data) times the refractive index of standard air.
    Total: 202-2730 nm holds all but the 3 % or so of the total solar irradiance, 1361 W m-2
    (Kopp and Lean 2011, doi:10.1029/2010GL045777), that lies outside it."""
    if not REAL.is_file():
        pytest.skip(f"no solar spectrum at {REAL}")
    sun = load_solar_irradiance_netcdf(REAL)
    assert sun.spectrum is not None
    wavelength, value = sun.spectrum.grid.wavelength_nm, sun.spectrum.values
    for air_nm in (393.366, 396.847, 656.281, 849.802, 854.209, 866.214):
        vacuum = air_nm * (1.000276 if air_nm > 600 else 1.000283)
        near = np.abs(wavelength - vacuum) < 0.6
        deepest = wavelength[near][np.argmin(value[near])]
        assert deepest == pytest.approx(vacuum, abs=0.04), air_nm
        assert abs(deepest - air_nm) > 0.07, air_nm  # the air position would not do
    # Band irradiances of another solar spectrum (ChKur), Landsat 7 ETM+ bands as box means:
    # USGS, "Using the USGS Landsat Level-1 Data Product", W m-2 um-1. The two differ by the
    # known spread between solar spectra (a few percent) and the box response.
    for low, high, published in (
        (450, 515, 1970.0),
        (525, 605, 1842.0),
        (630, 690, 1547.0),
        (775, 900, 1044.0),
        (1550, 1750, 225.7),
        (2090, 2350, 82.06),
    ):
        band = (wavelength >= low) & (wavelength <= high)
        mean = np.trapezoid(value[band], wavelength[band]) / np.ptp(wavelength[band])
        assert 1000 * mean == pytest.approx(published, rel=0.04, abs=0), low
    total = float(np.trapezoid(value, wavelength))
    assert 0.965 * 1361 < total < 0.98 * 1361
