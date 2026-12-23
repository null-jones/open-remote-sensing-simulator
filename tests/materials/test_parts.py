"""WP-2.14n1: the default pack as several files read as one. Made-up spectra; no network."""

from pathlib import Path

import numpy as np
import pytest
from partskit import COLLECTIONS, GRID, pack_of

from orss.errors import MaterialPackFormatError, PackNotFoundError
from orss.materials import (
    SPECTRA_FILES,
    MaterialPack,
    absent_classes,
    absent_note,
    load_pack_folder,
    merge_packs,
)

FILE_OF = {"usgs_splib07": "spectra.parquet", "slum": "spectra_slum.parquet",
           "ecostress": "spectra_ecostress.parquet"}  # fmt: skip


def _folder(tmp_path: Path, *names: str) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    for name in names:
        pack_of(tmp_path, name).save(data / FILE_OF[name])
    return data


def test_every_collection_has_one_file() -> None:
    collections = [c for names in SPECTRA_FILES.values() for c in names]
    assert len(collections) == len(set(collections))
    assert SPECTRA_FILES["spectra_slum.parquet"] == ("slum",)
    assert SPECTRA_FILES["spectra_ecostress.parquet"] == ("ecostress",)


def test_the_parts_merge_into_the_pack_they_were_cut_from(tmp_path: Path) -> None:
    whole = pack_of(tmp_path, *COLLECTIONS)
    parts = [pack_of(tmp_path, name) for name in reversed(COLLECTIONS)]
    merged = merge_packs(parts)
    assert merged.ids == whole.ids
    assert merged.classes == whole.classes
    assert np.array_equal(merged.values, whole.values, equal_nan=True)
    assert merged == whole
    assert merged.content_sha256 == whole.content_sha256
    assert [a["licence"] for a in merged.metadata["attributions"]] == [
        "LicenseRef-ECOSTRESS-Terms",
        "MPL-2.0",
    ]


def test_a_part_holds_only_its_own_sources_and_notices(tmp_path: Path) -> None:
    part = pack_of(tmp_path, "slum")
    assert [s["collection_id"] for s in part.metadata["sources"]] == ["slum"]
    assert [a["licence"] for a in part.metadata["attributions"]] == ["MPL-2.0"]


def test_packs_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    with pytest.raises(MaterialPackFormatError, match="more than one"):
        merge_packs([pack_of(tmp_path, "slum"), pack_of(tmp_path, "slum")])
    other = MaterialPack(GRID, *_without_rules(pack_of(tmp_path, "usgs_splib07")))
    with pytest.raises(MaterialPackFormatError, match="class_rules"):
        merge_packs([pack_of(tmp_path, "slum"), other])


def _without_rules(pack: MaterialPack) -> tuple[object, object, object]:
    meta = pack.metadata
    meta["class_rules"], meta["class_rule_matches"] = [], []
    del meta["content_sha256"], meta["file_format_version"]
    return pack.values, list(pack.records), meta


def test_a_folder_reads_as_one_pack(tmp_path: Path) -> None:
    pack = load_pack_folder(_folder(tmp_path, *COLLECTIONS))
    assert pack == pack_of(tmp_path, *COLLECTIONS)
    assert pack.absent_files == ()
    assert absent_note(pack) == ""
    assert absent_classes(pack) == {}


def test_without_ecostress_the_pack_says_which_classes_are_missing(tmp_path: Path) -> None:
    pack = load_pack_folder(_folder(tmp_path, "slum", "usgs_splib07"))
    assert pack.absent_files == ("spectra_ecostress.parquet",)
    lost = absent_classes(pack)
    # the four classes of the starter pack that only ECOSTRESS measures
    assert set(lost) == {
        "vegetation.bark",
        "soil.dry.sandy",
        "soil.dry.sandy_loam",
        "soil.dry.loam",
    }
    note = absent_note(pack)
    assert "spectra_ecostress.parquet is not installed" in note
    assert all(name in note for name in lost)


def test_a_folder_without_spectra_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PackNotFoundError, match=r"spectra_slum\.parquet"):
        load_pack_folder(tmp_path)
