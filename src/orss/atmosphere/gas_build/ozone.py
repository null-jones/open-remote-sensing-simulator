"""Ozone cross-sections from the Serdyuchenko-Gorshelev measurements.

Data: A. Serdyuchenko, V. Gorshelev, M. Weber, J. P. Burrows, Zenodo record 5793207,
doi:10.5281/zenodo.5793207, CC BY 4.0; Gorshelev et al. 2014, Atmos. Meas. Tech. 7, 609,
doi:10.5194/amt-7-609-2014, and Serdyuchenko et al. 2014, Atmos. Meas. Tech. 7, 625,
doi:10.5194/amt-7-625-2014. The file is not fetched by ORSS: whoever has it puts it in an
``ozone`` directory beside that of the line lists (``data/ozone/``), under its own name, and the
build then includes ozone.

Layout, from the file's header: 45 header lines, stated as ``NUMBER OF HEADER LINES: 45``, then
one row per wavelength: **vacuum** wavelength in nm on a 0.01 nm grid (213.33 to 1100 nm), then
cm2 per molecule at 293 K down to 193 K in steps of 10 K. Total systematic uncertainty below 3 %.
The table's wavelengths are vacuum ones too, like the line positions (wavenumber = 1 / vacuum
wavelength), so nothing is converted.

**Noise and the long-wave end.** Where ozone hardly absorbs, single samples are noise around
zero, some negative; clipping each would bias means upwards. So a value is the mean of the
samples within 0.5 nm of the wavelength, and ozone is taken as zero from 1025 nm on: the
shortest wavelength at which a 1 nm mean at any of the 11 temperatures is negative is 1026 nm.
The values dropped give an optical depth below 3e-5 for 300 Dobson units.
The averaging is meant for 400 nm upwards; it smooths the fine structure of the Huggins bands
in the ultraviolet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from orss.errors import GasBuildError

__all__ = [
    "O3_FILE",
    "O3_SOURCE_TERMS",
    "O3_ZERO_FROM_NM",
    "OzoneData",
    "ozone_cross_section",
    "ozone_path",
    "read_ozone",
]

FloatArray = NDArray[np.float64]

O3_FILE = "SerdyuchenkoGorshelev5digits_latest.dat"
O3_SOURCE_TERMS = (
    "Ozone cross-sections: Serdyuchenko, Gorshelev, Weber and Burrows, "
    "doi:10.5281/zenodo.5793207, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); "
    "averaged over 1 nm, interpolated in temperature, zero from 1025 nm."
)
O3_ZERO_FROM_NM = 1025.0
_HALF_WIDTH_NM = 0.5
_TEMPERATURES_K = np.arange(193.0, 294.0, 10.0)


@dataclass(frozen=True)
class OzoneData:
    """``cross_section_cm2[t, w]`` at ``temperature_k[t]`` and ``wavelength_nm[w]`` (vacuum),
    both increasing."""

    wavelength_nm: FloatArray
    temperature_k: FloatArray
    cross_section_cm2: FloatArray


def ozone_path(lines_directory: Path) -> Path:
    """Where the ozone file is looked for: ``ozone/`` beside the line lists' directory."""
    return lines_directory.parent / "ozone" / O3_FILE


def read_ozone(path: Path) -> OzoneData:
    """Read the file in the layout of the module docstring, its values as they are, negative
    noise included.

    Raises:
        GasBuildError: unreadable, no header length, or not 12 increasing-wavelength columns.
    """
    header = None
    try:
        with path.open(encoding="latin-1") as handle:
            for _, line in zip(range(200), handle, strict=False):
                found = re.search(r"NUMBER OF HEADER LINES\s*:\s*(\d+)", line, re.IGNORECASE)
                if found:
                    header = int(found[1])
                    break
        if header is None:
            raise GasBuildError(f"{path} does not state its number of header lines")
        data = np.loadtxt(path, skiprows=header, ndmin=2, encoding="latin-1")
    except (OSError, ValueError) as exc:
        raise GasBuildError(f"cannot read the ozone file {path}: {exc}") from exc
    if (
        data.shape[0] < 2
        or data.shape[1] != 1 + _TEMPERATURES_K.size
        or not np.isfinite(data).all()
        or not (np.diff(data[:, 0]) > 0).all()
    ):
        raise GasBuildError(
            f"{path} must hold increasing wavelengths and {_TEMPERATURES_K.size} cross-sections "
            "per row"
        )
    values = data[:, :0:-1].T  # file order 293..193 K, ours increasing
    return OzoneData(data[:, 0], _TEMPERATURES_K, values)


def ozone_cross_section(
    data: OzoneData, wavenumber_cm1: FloatArray, temperature_k: FloatArray
) -> FloatArray:
    """``(n_states, n_wavenumbers)``, cm2 per molecule, at vacuum wavelengths
    ``1e7 / wavenumber``: the mean of the samples within 0.5 nm, linear in temperature between
    the measured 10 K steps, the end temperatures held outside 193 to 293 K. Zero from 1025 nm
    on and outside the measured wavelengths; a mean that is still negative is zero. No pressure
    dependence.
    """
    wavelength = 1e7 / wavenumber_cm1
    grid = data.wavelength_nm
    # A slack far below the file's 0.01 nm step, so that no sample on the edge turns on rounding.
    low = np.searchsorted(grid, wavelength - _HALF_WIDTH_NM - 1e-6, side="left")
    high = np.searchsorted(grid, wavelength + _HALF_WIDTH_NM + 1e-6, side="right")
    inside = (wavelength >= grid[0]) & (wavelength <= grid[-1]) & (wavelength < O3_ZERO_FROM_NM)
    inside &= high > low
    running = np.concatenate(
        [np.zeros((data.temperature_k.size, 1)), np.cumsum(data.cross_section_cm2, axis=1)],
        axis=1,
    )
    mean = (running[:, high] - running[:, low]) / np.maximum(high - low, 1)
    at_nodes = np.where(inside, np.maximum(mean, 0.0), 0.0)
    nodes = data.temperature_k
    t = np.clip(temperature_k, nodes[0], nodes[-1])
    upper = np.clip(np.searchsorted(nodes, t), 1, nodes.size - 1)
    share = ((t - nodes[upper - 1]) / (nodes[upper] - nodes[upper - 1]))[:, np.newaxis]
    return np.asarray((1 - share) * at_nodes[upper - 1] + share * at_nodes[upper])
