"""The data files ORSS passes on (data release ``data-v1``) and the notice that goes with each.

The notices in ``notices/`` are the one text: the build script puts them beside the files,
and a run that used a file credits it from here.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Final

__all__ = ["DATA_VERSION", "GAS_FILE", "SUN_FILE", "SUN_SHA256", "notice_name", "notice_of"]

DATA_VERSION: Final = "data-v1"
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
