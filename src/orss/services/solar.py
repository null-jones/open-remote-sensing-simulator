"""Which sun a run uses: the one ``ORSS_SOLAR_SPECTRUM`` names, else the synthetic one.

The variable names a file (the TSIS-1 HSRS NetCDF, or a two-column text file, see
:func:`orss.atmosphere.solar_irradiance.load_solar_irradiance_text`), or ``synthetic`` or
nothing. No file is looked for here: the commands and the server find one and name it
(:mod:`orss.services.find_data`), so that what they say is what is used.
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

__all__ = ["SOLAR_VARIABLE", "OpenedSun", "open_solar"]

SOLAR_VARIABLE = "ORSS_SOLAR_SPECTRUM"


@dataclass(frozen=True)
class OpenedSun:
    spectrum: SolarSpectrum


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
        SpecValidationError: the file named cannot be read.
    """
    given = os.environ.get(SOLAR_VARIABLE, "").strip()
    if not given or given.lower() == "synthetic":
        return OpenedSun(synthetic_solar_irradiance())
    try:
        return OpenedSun(_load(Path(given)))
    except (AtmosphereError, MissingHdf5Error) as exc:
        raise _refusal(f"{SOLAR_VARIABLE} = {given}: {exc}") from None
