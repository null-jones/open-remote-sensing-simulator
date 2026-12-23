"""The data files ORSS passes on (data release ``data-v1``) and the notice that goes with each.

The notices in ``notices/`` are the one text: the build script puts them beside the files,
and a run that used a file credits it from here (:func:`sun_record`, :func:`gas_record`). A
record says what the data are, never where the file came from: equal data give equal records.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from importlib.resources import files
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from orss.atmosphere.gas import GasTable

__all__ = [
    "DATA_VERSION",
    "ECOSTRESS_CREDIT",
    "GAS_FILE",
    "SUN_FILE",
    "SUN_SHA256",
    "DataFile",
    "gas_record",
    "notice_name",
    "notice_of",
    "sun_record",
]

DATA_VERSION: Final = "data-v1"
#: The files of the data release that hold spectra, and leaf transmittances (the names of
#: :mod:`orss.materials.parts`, repeated so that looking for them imports nothing heavy).
SPECTRA_FOUND: Final = ("spectra.parquet", "spectra_slum.parquet", "spectra_ecostress.parquet")
LEAVES_FOUND: Final = ("leaves.parquet",)
GAS_FILE: Final = "gas_table.npz"
SUN_FILE: Final = "hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"
#: of the publisher's file, which ORSS passes on unchanged
SUN_SHA256: Final = "7255573e45e41dda651a760188d5f4275dfb5139c76bc514a72ab3ae400e9bf4"


def notice_name(file: str) -> str:
    """The name of the notice beside the data file ``file``."""
    stem = "solar" if file == SUN_FILE else file.rpartition(".")[0]
    return f"{stem}.NOTICE.txt"


def notice_of(file: str) -> str:
    """The notice of the data file ``file``, as it lies beside it."""
    return (files("orss.services") / "notices" / notice_name(file)).read_text(encoding="utf-8")


#: the credit line the library's site prints, to go with the spectra and what is made from them
ECOSTRESS_CREDIT: Final = (
    "from the ECOSTRESS Spectral Library, by courtesy of the Jet Propulsion Laboratory"
)
_CC_BY = "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/"
_SUN_ARTICLE = (
    "O. M. Coddington et al., Earth and Space Science 10, e2022EA002637 (2023), "
    "https://doi.org/10.1029/2022EA002637."
)
_GAS_CITATION = (
    "Calculated by ORSS from HITRAN line parameters (Gordon et al. 2026, "
    "doi:10.1016/j.jqsrt.2026.109807) and collision-induced absorption (Terragni et al. 2025, "
    "doi:10.1016/j.jqsrt.2025.109631; Karman et al. 2019, doi:10.1016/j.icarus.2019.02.034), "
    "downloaded December 2026; ozone from Serdyuchenko et al., doi:10.5281/zenodo.5793207. "
    "Not endorsed by HITRAN."
)
#: longest text taken from a file's own metadata, characters
_MAX_TEXT = 2000
_FILE_SHA256 = re.compile(r"file sha256 ([0-9a-f]{64})")


@dataclass(frozen=True)
class DataFile:
    """The credit of one data file a run used.

    ``sha256`` is empty where it is not known; ``sha256_of`` says of what it is: ``"file"``,
    the bytes of the file (the sun), or ``"contents"``, the checksum a gas table records of its
    own arrays, which is not that of the file.
    """

    name: str
    version: str
    sha256: str
    citation: str
    licence: str
    changes: str
    sha256_of: Literal["file", "contents"] = "file"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    def line(self) -> str:
        """One line of text that says all of it."""
        sha = f", SHA-256 of the {self.sha256_of} {self.sha256}" if self.sha256 else ""
        return (
            f"{self.name} ({self.version}){sha}. {self.citation} Licence: {self.licence}. "
            f"Changes: {self.changes}."
        )


def _one_line(text: str) -> str:
    printable = "".join(c if c.isprintable() else " " for c in text)
    return " ".join(printable.split())[:_MAX_TEXT].rstrip(".")


def sun_record(label: str, synthetic: bool) -> DataFile | None:
    """The credit of the sun with the provenance ``label``; ``None`` for a synthetic sun,
    which is no data file."""
    if synthetic:
        return None
    found = _FILE_SHA256.search(label)
    sha256 = found[1] if found else ""
    if sha256 == SUN_SHA256:
        return DataFile(
            "TSIS-1 Hybrid Solar Reference Spectrum, version 2, 0.1 nm, file of 2022-11-30",
            DATA_VERSION,
            sha256,
            f"{_SUN_ARTICLE} Publisher: LASP, University of Colorado.",
            _CC_BY,
            "none to the file; a run resamples the spectrum to its wavelengths",
        )
    name = _one_line(label.split("; file sha256 ")[0])
    citation = "ORSS does not know the source of this file: cite it as its publisher asks."
    if "TSIS" in name:
        citation += f" For the TSIS-1 Hybrid Solar Reference Spectrum: {_SUN_ARTICLE}"
    return DataFile(
        name,
        "not a file of an ORSS data release",
        sha256,
        citation,
        "not known to ORSS",
        "not known to ORSS; a run resamples the spectrum to its wavelengths",
    )


def gas_record(table: GasTable) -> DataFile:
    """The credit of a gas table: ours, if it carries the notice of this data release, else
    what its own metadata say."""
    if table.source_terms.strip() == notice_of(GAS_FILE).strip():
        return DataFile(
            "Gas absorption table calculated by ORSS",
            DATA_VERSION,
            table.content_sha256,
            _GAS_CITATION,
            "HITRAN's web pages state no terms for calculated tables, and ORSS publishes this "
            f"one with this credit; the ozone part is under {_CC_BY}",
            "line profiles calculated and reduced to weighted wavelengths; collision-induced "
            "absorption added to O2; ozone averaged over 1 nm",
            "contents",
        )
    from orss.atmosphere.gas_build.lines import REDISTRIBUTION_NOTICE

    # advice to whoever built the table, not part of the credit of a picture
    said = table.source_terms.replace(REDISTRIBUTION_NOTICE, "")
    return DataFile(
        "Gas absorption table, not from an ORSS data release",
        "format orss.gas-table 1",
        table.content_sha256,
        _one_line(said) + ".",
        "as its sources say, see the citation",
        _one_line(table.provenance),
        "contents",
    )
