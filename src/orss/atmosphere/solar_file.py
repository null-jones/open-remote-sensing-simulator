"""Read a measured solar spectrum from a NetCDF-4 (HDF5) file: the TSIS-1 HSRS.

The file is not part of ORSS. Only two variables are read, ``Vacuum Wavelength`` (nm) and
``SSI`` (W m^-2 nm^-1 at 1 AU); ORSS wavelengths are vacuum ones (``docs/physics/spectral.md``),
so nothing is converted. The file is treated as untrusted: its size is bounded, only datasets
stored in the file itself under hard links are read, with their type, shape, units and filters
checked before any value is, and HDF5 filter plugins are never needed.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.solar_irradiance import SolarSpectrum, solar_irradiance_from_arrays
from orss.errors import SolarSpectrumFileError, SolarSpectrumFileNotFoundError

__all__ = ["MAX_SOLAR_NETCDF_BYTES", "load_solar_irradiance_netcdf"]

MAX_SOLAR_NETCDF_BYTES = 64 * 1024 * 1024
_MAX_SAMPLES = 2_000_000
_VARIABLES = (("Vacuum Wavelength", "nm"), ("SSI", "W m-2 nm-1"))
# HDF5's own filters (deflate, shuffle, fletcher32); any other would load a plugin.
_BUILTIN_FILTERS = {1, 2, 3}


class MissingHdf5Error(SolarSpectrumFileError):
    """The optional HDF5 reader is not installed."""


def _text(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return "".join(c for c in str(value) if c.isprintable()).strip()[:200]


def _variable(h5py: Any, file: Any, name: str, units: str, where: Path) -> NDArray[np.float64]:
    link = file.get(name, getlink=True)
    if link is None:
        raise SolarSpectrumFileError(f"{where} has no variable {name!r}")
    if not isinstance(link, h5py.HardLink):
        raise SolarSpectrumFileError(f"{where}: {name!r} is a link to elsewhere, not data")
    data = file[name]
    if not isinstance(data, h5py.Dataset) or data.dtype.kind != "f" or data.ndim != 1:
        raise SolarSpectrumFileError(f"{where}: {name!r} must be a 1-D floating-point variable")
    if not 2 <= data.size <= _MAX_SAMPLES:
        raise SolarSpectrumFileError(
            f"{where}: {name!r} has {data.size} values; 2 to {_MAX_SAMPLES} are accepted"
        )
    plist = data.id.get_create_plist()
    filters = {plist.get_filter(i)[0] for i in range(plist.get_nfilters())}
    if data.is_virtual or data.external is not None or not filters <= _BUILTIN_FILTERS:
        raise SolarSpectrumFileError(
            f"{where}: {name!r} is virtual, stored outside the file or uses a filter plugin"
        )
    found = _text(data.attrs.get("units", ""))
    if found != units:
        raise SolarSpectrumFileError(f"{where}: {name!r} must be in {units!r}, not {found!r}")
    return np.asarray(data[()], dtype=np.float64)


def load_solar_irradiance_netcdf(path: str | Path) -> SolarSpectrum:
    """The spectrum at 1 AU in ``path``, labelled with the file's title and SHA-256.

    Args:
        path: a NetCDF-4 file in the layout of the TSIS-1 Hybrid Solar Reference Spectrum
            (Coddington et al. 2021, doi:10.1029/2020GL091709; version 2:
            doi:10.25980/ta3f-7h90).

    Raises:
        SolarSpectrumFileNotFoundError: no such file.
        SolarSpectrumFileError: unreadable, too large, not that layout, or h5py (the
            ``solar`` extra) is not installed.
        InvalidSolarSpectrumError: the values are not a solar spectrum.
    """
    file = Path(path)
    if not file.is_file():
        raise SolarSpectrumFileNotFoundError(f"solar spectrum file not found: {file}")
    try:
        with file.open("rb") as handle:
            raw = handle.read(MAX_SOLAR_NETCDF_BYTES + 1)
    except OSError as exc:
        raise SolarSpectrumFileError(f"cannot read {file}: {exc}") from exc
    if len(raw) > MAX_SOLAR_NETCDF_BYTES:
        raise SolarSpectrumFileError(
            f"{file} is larger than the limit of {MAX_SOLAR_NETCDF_BYTES} bytes"
        )
    try:
        import h5py  # optional: the "solar" extra
    except ImportError as exc:
        raise MissingHdf5Error(
            f"reading {file} needs h5py: install the 'solar' extra "
            "(uv sync --inexact --extra solar)"
        ) from exc
    try:
        with h5py.File(io.BytesIO(raw), "r") as data:
            wavelength, irradiance = (
                _variable(h5py, data, name, units, file) for name, units in _VARIABLES
            )
            title = _text(data.attrs.get("title", "")) or file.name
    except SolarSpectrumFileError:
        raise
    except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
        raise SolarSpectrumFileError(f"{file} is not a readable NetCDF-4 file: {exc}") from exc
    label = f"{title}; file sha256 {hashlib.sha256(raw).hexdigest()}"
    return solar_irradiance_from_arrays(wavelength, irradiance, label=label)
