"""Ozone cross-sections from the Serdyuchenko-Gorshelev measurements.

Data: A. Serdyuchenko, V. Gorshelev, M. Weber, J. P. Burrows, Zenodo record 5793207,
doi:10.5281/zenodo.5793207, CC BY 4.0; described in Serdyuchenko et al. 2014, Atmos. Meas. Tech.
7, 625, doi:10.5194/amt-7-625-2014. The file is not fetched by ORSS: whoever has it puts it
beside the line lists under its own name, and the build then includes ozone.

Layout (as SASKTRAN2's converter of the same file reads it): a header whose length it states as
``NUMBER OF HEADER LINES: N``, then one row per wavelength: vacuum wavelength in nm, then the
cross-sections in cm2 per molecule at 293 K down to 193 K in steps of 10 K.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from orss.errors import GasBuildError

__all__ = ["O3_FILE", "O3_SOURCE_TERMS", "OzoneData", "ozone_cross_section", "read_ozone"]

FloatArray = NDArray[np.float64]

O3_FILE = "SerdyuchenkoGorshelev5digits_latest.dat"
O3_SOURCE_TERMS = (
    "Ozone cross-sections: Serdyuchenko, Gorshelev, Weber and Burrows, "
    "doi:10.5281/zenodo.5793207, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); "
    "resampled and interpolated in temperature."
)
_TEMPERATURES_K = np.arange(193.0, 294.0, 10.0)


@dataclass(frozen=True)
class OzoneData:
    """``cross_section_cm2[t, w]`` at ``temperature_k[t]`` and ``wavelength_nm[w]`` (vacuum),
    both increasing."""

    wavelength_nm: FloatArray
    temperature_k: FloatArray
    cross_section_cm2: FloatArray


def read_ozone(path: Path) -> OzoneData:
    """Read the file in the layout of the module docstring. Negative values (measurement noise
    where ozone hardly absorbs) become zero.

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
    values = np.maximum(data[:, :0:-1].T, 0.0)  # file order 293..193 K, ours increasing
    return OzoneData(data[:, 0], _TEMPERATURES_K, values)


def ozone_cross_section(
    data: OzoneData, wavenumber_cm1: FloatArray, temperature_k: FloatArray
) -> FloatArray:
    """``(n_states, n_wavenumbers)``, cm2 per molecule: linear in wavelength and in
    temperature, the end temperatures held outside 193 to 293 K, zero outside the measured
    wavelengths (213 to 1100 nm). No pressure dependence.
    """
    wavelength = 1e7 / wavenumber_cm1
    at_nodes = np.array(
        [
            np.interp(wavelength, data.wavelength_nm, row, left=0.0, right=0.0)
            for row in data.cross_section_cm2
        ]
    )
    nodes = data.temperature_k
    t = np.clip(temperature_k, nodes[0], nodes[-1])
    upper = np.clip(np.searchsorted(nodes, t), 1, nodes.size - 1)
    share = ((t - nodes[upper - 1]) / (nodes[upper] - nodes[upper - 1]))[:, np.newaxis]
    return np.asarray((1 - share) * at_nodes[upper - 1] + share * at_nodes[upper])
