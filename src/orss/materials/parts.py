"""The default pack as several files that ORSS reads as one.

The packaged spectra lie in separate files by source, so that a source can be left out without
rebuilding anything: the MPL-2.0 spectra of SLUM stay in a file of their own (MPL-2.0 is a
file-level licence), so do those of ECOSTRESS, and the rest are together. The transmittance of
the leaves is a file of its own. :func:`load_pack_folder` reads the files that are there and
:func:`merge_packs` makes one pack of them; with all of them it is equal to the pack the files
were cut from.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np

from orss.errors import MaterialPackFormatError, PackNotFoundError
from orss.materials._pack_schema import DERIVED_KEYS
from orss.materials.attributions import required_attributions
from orss.materials.pack import MaterialPack
from orss.materials.report import ExclusionReport

__all__ = [
    "LEAVES_FILE",
    "SPECTRA_FILES",
    "absent_classes",
    "absent_note",
    "load_pack_folder",
    "merge_packs",
]

#: File name of each part of the reflectance pack -> the collections whose spectra it holds.
SPECTRA_FILES: Final[dict[str, tuple[str, ...]]] = {
    "spectra.parquet": ("ecosis", "madlib", "usgs_splib07", "orss_synthetic"),
    "spectra_slum.parquet": ("slum",),
    "spectra_ecostress.parquet": ("ecostress",),
}
#: File name of the leaf transmittances.
LEAVES_FILE: Final = "leaves.parquet"

#: What must be the same in packs that are merged: they decide what a spectrum's values mean.
_SHARED: Final = (
    "selection",
    "required_coverage_nm",
    "licence_policy",
    "processing",
    "class_rules",
)


def merge_packs(packs: Sequence[MaterialPack]) -> MaterialPack:
    """One pack of the spectra of several, each from other collections.

    Spectra are sorted by id and sources by collection id, the counts of the class rules are
    summed, the exclusion reports are joined and the attributions are derived from the result,
    so the parts of a pack merge into a pack equal to it, whatever their order.

    Args:
        packs: at least one pack. All on one grid, built with the same selection, licence
            policy, processing options and class rules, with no collection in two of them.

    Raises:
        MaterialPackFormatError: the packs do not fit together.
    """
    if not packs:
        raise MaterialPackFormatError("there is no pack to merge")
    if len(packs) == 1:
        return packs[0]
    metas = [pack.metadata for pack in packs]
    first = packs[0]
    for pack, meta in zip(packs[1:], metas[1:], strict=True):
        if not np.array_equal(pack.grid.wavelength_nm, first.grid.wavelength_nm):
            raise MaterialPackFormatError("packs on different wavelength grids cannot be merged")
        differ = [key for key in _SHARED if meta[key] != metas[0][key]]
        if differ:
            raise MaterialPackFormatError(
                f"packs built differently cannot be merged: {', '.join(differ)} differ; "
                "use the files of one data release"
            )
    sources = sorted((s for m in metas for s in m["sources"]), key=lambda s: s["collection_id"])
    repeated = [c for c, n in Counter(s["collection_id"] for s in sources).items() if n > 1]
    if repeated:
        raise MaterialPackFormatError(f"collection {repeated[0]!r} is in more than one pack")
    rows = [(pack, row) for pack in packs for row in range(len(pack))]
    rows.sort(key=lambda item: item[0].records[item[1]].spectrum_id)
    records = [pack.records[row] for pack, row in rows]
    values = np.stack([pack.values[row] for pack, row in rows])

    meta = dict(metas[0])
    for key in (*DERIVED_KEYS, "content_sha256", "file_format_version", "class_dataset_shares"):
        meta.pop(key, None)
    meta.pop("pack_format_version", None)
    meta["sources"] = sources
    reports = [pack.exclusions for pack in packs]
    meta["exclusions"] = ExclusionReport.from_entries(
        [e for r in reports for e in r.entries], sum(r.not_examined for r in reports)
    ).to_dict()
    matches = zip(*(m["class_rule_matches"] for m in metas), strict=True)
    meta["class_rule_matches"] = [None if None in n else sum(n) for n in matches]
    meta["licences_included"] = dict(sorted(Counter(r.license for r in records).items()))
    meta["attributions"] = required_attributions(
        ((r.collection_id, r.license_basis) for r in records), sources
    )
    return MaterialPack(first.grid, values, records, meta)


def load_pack_folder(folder: str | os.PathLike[str]) -> MaterialPack:
    """The reflectance pack of a folder of data files: those of :data:`SPECTRA_FILES` that are
    there, merged. The pack's :attr:`~MaterialPack.absent_files` names the others.

    Raises:
        PackNotFoundError: the folder holds none of them.
        MaterialError: a file that is there cannot be read or does not fit the others.
    """
    found = [Path(folder) / name for name in SPECTRA_FILES]
    present = [path for path in found if path.is_file()]
    if not present:
        raise PackNotFoundError(f"the folder holds none of {', '.join(SPECTRA_FILES)}")
    pack = merge_packs([MaterialPack.load(path) for path in present])
    object.__setattr__(pack, "_absent", tuple(p.name for p in found if p not in present))
    return pack


def absent_classes(pack: MaterialPack) -> dict[str, str]:
    """``{class: file}``: the classes of the default pack that have no spectrum in ``pack``
    because their spectra lie in a file that was not there."""
    if not pack.absent_files:
        return {}
    from orss.materials.starter import load_starter_definition

    home = {c: name for name in pack.absent_files for c in SPECTRA_FILES.get(name, ())}
    have = set(pack.classes)
    lost: dict[str, str] = {}
    for class_name, entry in load_starter_definition().classes.items():
        files = [home.get(i.split(":")[0]) for i in entry.ids]
        if class_name not in have and all(files):
            lost[class_name] = str(files[0])
    return dict(sorted(lost.items()))


def absent_note(pack: MaterialPack) -> str:
    """In plain words which data files are not there and what is missing without them; empty
    if none is missing."""
    lost = absent_classes(pack)
    said = []
    for name in pack.absent_files:
        classes = [c for c, file in lost.items() if file == name]
        without = (
            f"without it there is no spectrum of {', '.join(classes)}"
            if classes
            else ("without it some classes have fewer spectra")
        )
        said.append(f"The data file {name} is not installed: {without}.")
    return " ".join(said)
