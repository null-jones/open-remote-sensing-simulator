"""Which sun a run uses: a measured spectrum where one is to be found, else the synthetic one.

``ORSS_SOLAR_SPECTRUM`` (empty: none) names a file (the TSIS-1 HSRS NetCDF, or a two-column text
file, see
:func:`orss.atmosphere.solar_irradiance.load_solar_irradiance_text`), or ``synthetic``.
Without it, :data:`DEFAULT_SOLAR_PATH` under the working directory is used if it is there.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path

from orss.atmosphere.solar_file import MissingHdf5Error, load_solar_irradiance_netcdf
from orss.atmosphere.solar_irradiance import (
    SolarSpectrum,
    load_solar_irradiance_text,
    synthetic_solar_irradiance,
)
from orss.errors import AtmosphereError, SpecValidationError
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = ["DEFAULT_SOLAR_PATH", "SOLAR_VARIABLE", "OpenedSun", "open_solar"]

SOLAR_VARIABLE = "ORSS_SOLAR_SPECTRUM"
DEFAULT_SOLAR_PATH = Path(
    "data/solar/hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"
)


@dataclass(frozen=True)
class OpenedSun:
    spectrum: SolarSpectrum
    note: str | None = None
    """Why a spectrum that was there is not used."""


def _load(path: Path) -> SolarSpectrum:
    if path.suffix.lower() in (".nc", ".h5"):
        return load_solar_irradiance_netcdf(path)
    spectrum = load_solar_irradiance_text(path)
    # the file's checksum in the label, as for NetCDF: a run's records name the file by it
    with path.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    return replace(spectrum, label=f"{spectrum.label}; file sha256 {sha256}")


def _refusal(message: str) -> SpecValidationError:
    return SpecValidationError(
        [Issue("run", "", IssueCode.UNSUPPORTED_BY_BACKEND, message, severity=Severity.ERROR)]
    )


def open_solar() -> OpenedSun:
    """The run's sun at 1 AU.

    Raises:
        SpecValidationError: the file named, or found in the default place, cannot be read.
    """
    given = os.environ.get(SOLAR_VARIABLE, "").strip()
    if given.lower() == "synthetic" or (not given and SOLAR_VARIABLE in os.environ):
        return OpenedSun(synthetic_solar_irradiance())
    path = Path(given) if given else DEFAULT_SOLAR_PATH
    if not given and not path.is_file():
        return OpenedSun(synthetic_solar_irradiance())
    try:
        return OpenedSun(_load(path))
    except MissingHdf5Error as exc:
        if given:
            raise _refusal(f"{SOLAR_VARIABLE} = {given}: {exc}") from None
        return OpenedSun(synthetic_solar_irradiance(), f"the measured sun is not used: {exc}")
    except AtmosphereError as exc:
        named = f"{SOLAR_VARIABLE} = {given}" if given else str(path)
        raise _refusal(f"{named}: {exc}") from None
