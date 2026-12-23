"""Made-up parts of a default pack: one collection per source group, under the licences the
real notices name."""

from __future__ import annotations

from pathlib import Path

from reviewed_refs import REVIEWED_DEFINITIONS
from synthetic import make_footer, make_row, write_collection

from orss.core import SpectralGrid
from orss.materials import ClassRule, MaterialPack, build_pack

ECOSTRESS = "LicenseRef-ECOSTRESS-Terms"
#: collection -> (licence, class of its spectra)
COLLECTIONS = {
    "ecostress": (ECOSTRESS, "vegetation.bark"),
    "slum": ("MPL-2.0", "pavement.concrete"),
    "usgs_splib07": ("CC0-1.0", "soil.moist"),
}
_CATEGORY = {"ecostress": "vegetation", "slum": "man_made", "usgs_splib07": "soil"}
RULES = [
    ClassRule(name, categories=frozenset({_CATEGORY[c]})) for c, (_, name) in COLLECTIONS.items()
]
GRID = SpectralGrid.regular(400.0, 2500.0, 50.0)


def collection_file(folder: Path, name: str, licence: str | None = None) -> Path:
    default, _ = COLLECTIONS[name]
    licence = licence or default
    rows = [
        make_row(
            i,
            id=f"{name}:s{i}",
            collection=name,
            license=licence,
            material_category=_CATEGORY[name],
        )
        for i in range(2)
    ]
    refs = {licence: dict(REVIEWED_DEFINITIONS[licence])} if licence.startswith("Lic") else {}
    footer = make_footer(id=name, license=licence, license_refs=refs, url="https://example.org")
    return write_collection(folder / f"{name}.parquet", rows, footer=footer)


def pack_of(folder: Path, *names: str, licence: str | None = None) -> MaterialPack:
    paths = [collection_file(folder, name, licence) for name in names]
    return build_pack(paths, GRID, class_rules=RULES)
