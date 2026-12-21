"""WP-1.3g: malformed and odd packs, each refused with MaterialPackFormatError (never another
exception), and the lazy record sequence's small behaviours. Findings 2 and 4."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from packfile import forge, read_parts, with_column, write_parts
from packkit import GRID, direct_pack, valid_metadata

from orss.core import SpectralGrid
from orss.errors import MaterialPackFormatError
from orss.materials import MaterialPack


@pytest.fixture
def plain(tmp_path: Path) -> Path:
    return direct_pack(5, GRID, n_excluded=3).save(tmp_path / "plain.parquet")


def refused(path: Path) -> str:
    with pytest.raises(MaterialPackFormatError) as caught:
        MaterialPack.load(path)
    return str(caught.value)


def test_a_file_that_does_not_end_like_parquet_or_has_a_footer_longer_than_itself(
    tmp_path: Path,
) -> None:
    """Finding 2: the footer length word is read from the file's last 8 bytes; a file without the
    magic, or with a length beyond the file, is refused before anything is parsed."""
    bad = tmp_path / "a.parquet"
    bad.write_bytes(b"x" * 100)
    assert "PAR1" in refused(bad)
    bad.write_bytes(b"x" * 100 + struct.pack("<I", 5000) + b"PAR1")
    assert "footer length" in refused(bad)
    bad.write_bytes(b"PAR1")
    assert "not a readable Parquet file" in refused(bad)


def test_the_footer_json_must_be_an_object_without_non_finite_constants(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: the pack's footer JSON is a dict and may not contain NaN or Infinity tokens."""
    for raw in (b"[1, 2]", b'{"grid_wavelength_nm": [NaN]}', b'{"a": Infinity}', b"\xff\xfe"):
        path = write_parts(read_parts(plain), tmp_path / "f.parquet", raw_footer=raw)
        refused(path)


def test_footer_fields_of_the_wrong_type_are_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4: a grid with a non-number, a content hash that is not a string."""
    path = forge(
        plain, tmp_path / "a.parquet", footer=lambda f: f["grid_wavelength_nm"].__setitem__(0, "x")
    )
    assert "numbers" in refused(path)
    path = forge(plain, tmp_path / "b.parquet", footer=lambda f: f.update(content_sha256=5))
    assert "content_sha256" in refused(path)


def test_a_pack_without_an_exclusion_report_or_with_unreadable_sources_is_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: the exclusions section may not be null; sources footers must have the
    OpenSpecLib shape; the recorded policy must be a policy."""
    path = forge(
        plain, tmp_path / "a.parquet", sections=lambda s: s.update(exclusions=None), rehash=True
    )
    assert "exclusion report" in refused(path)
    path = forge(
        plain,
        tmp_path / "b.parquet",
        sections=lambda s: s["sources"][0].update(footer={}),
        rehash=True,
    )
    assert "footer shape" in refused(path)
    path = forge(
        plain, tmp_path / "c.parquet", footer=lambda f: f.update(licence_policy={}), rehash=True
    )
    assert "not a valid policy" in refused(path)


def test_a_built_in_policy_with_another_pin_is_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4: ``commercial_redistributable`` with a LicenseRef pin that is not the reviewed
    one admits more than the built-in policy and is refused."""

    def alter(footer: dict[str, Any]) -> None:
        pins = footer["licence_policy"]["allowed_refs"]
        pins["LicenseRef-USGS-PublicDomain"]["definition_sha256"] = "0" * 64
        pins["LicenseRef-Mine"] = dict(pins["LicenseRef-USGS-PublicDomain"])

    path = forge(plain, tmp_path / "f.parquet", footer=alter, rehash=True)
    assert "not the reviewed definition" in refused(path)


def test_load_wants_a_licence_policy_or_none(plain: Path) -> None:
    """Finding 4: ``policy`` must be a LicencePolicy."""
    with pytest.raises(TypeError, match="LicencePolicy"):
        MaterialPack.load(plain, policy="commercial_redistributable")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("column", "bad", "message"),
    [
        ("source_min_nm", float("inf"), "non-finite"),
        ("measured_low_nm", [1.0, None], "null"),
    ],
)
def test_non_finite_numbers_and_null_list_items_in_record_columns_are_refused(
    plain: Path, tmp_path: Path, column: str, bad: Any, message: str
) -> None:
    """Finding 4: record columns hold finite numbers and no null items."""

    def edit(table: pa.Table) -> pa.Table:
        items = table.column(column).to_pylist()
        items[0] = bad
        return with_column(table, column, pa.array(items, table.schema.field(column).type))

    path = forge(plain, tmp_path / "f.parquet", table=edit)  # refused before the hash is read
    assert message in refused(path)


def test_range_columns_of_different_lengths_are_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4: the start and end columns of one range list must hold equally long lists."""

    def edit(table: pa.Table) -> pa.Table:
        name = "measured_low_nm"
        items = table.column(name).to_pylist()
        items[0] = [*items[0], 1.0]
        return with_column(table, name, pa.array(items, table.schema.field(name).type))

    path = forge(plain, tmp_path / "f.parquet", table=edit, rehash=True)
    assert "different lengths" in refused(path)


def test_the_record_sequence_slices_reports_and_compares(plain: Path) -> None:
    """Finding 1: the lazily decoded records behave as a sequence: slices give tuples, the repr is
    short, and comparison with something that is not a sequence is False, not an error."""
    pack = MaterialPack.load(plain)
    records = pack.records
    assert tuple(records[1:3]) == (records[1], records[2])
    assert records[-1] == records[len(records) - 1]
    assert "5 spectrum records" in repr(records)
    assert records != 5
    assert records == list(records)


def test_a_pack_made_without_metadata_is_refused_naming_the_missing_keys() -> None:
    """WP-1.3j item 6: the constructor is as strict as ``load``: metadata without the sources, the
    exclusion report or a footer key is refused, naming the key, so that no pack exists that
    ``save`` writes and ``load`` refuses."""
    grid = SpectralGrid(np.arange(400.0, 700.0, 100.0))
    with pytest.raises(MaterialPackFormatError, match="'sources' is missing"):
        MaterialPack(grid, np.zeros((0, 3), dtype=np.float32), [], {})
    good = valid_metadata([])
    pack = MaterialPack(grid, np.zeros((0, 3), dtype=np.float32), [], good)
    assert len(pack.exclusions) == 0
    for key in ("selection", "licence_policy", "licences_included"):
        partial = {k: v for k, v in good.items() if k != key}
        with pytest.raises(MaterialPackFormatError, match=key):
            MaterialPack(grid, np.zeros((0, 3), dtype=np.float32), [], partial)


def test_the_constructor_refuses_metadata_that_disagrees_with_the_grid_or_the_sources(
    plain: Path,
) -> None:
    """Finding 3/4: derived views (licence definitions, citations) and the grid are never stored
    twice; metadata that gives them must agree with the grid and the sources."""
    pack = MaterialPack.load(plain)
    metadata = dict(pack.metadata)
    with pytest.raises(MaterialPackFormatError, match="grid_wavelength_nm"):
        MaterialPack(
            pack.grid, pack.values, list(pack.records), {**metadata, "grid_wavelength_nm": [1.0]}
        )
    with pytest.raises(MaterialPackFormatError, match="disagrees with the sources"):
        MaterialPack(
            pack.grid, pack.values, list(pack.records), {**metadata, "citations": {"sp": "x"}}
        )


def test_a_stray_exclusion_collection_a_non_canonical_section_and_a_swapped_section_are_refused(
    plain: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 4: the exclusion report may only name collections in ``sources``; a re-spaced
    section is a different file; the two sections
    must come in the documented order."""

    def stray(sections: dict[str, Any]) -> None:
        sections["exclusions"]["entries"][0][1] = "zz"
        sections["sources"][0]["num_rows"] -= 1  # so that the accounting still adds up

    path = forge(
        plain,
        tmp_path / "a.parquet",
        sections=stray,
        rehash=True,
    )
    assert "zz" in refused(path)

    import json

    import packfile

    parts = read_parts(plain)
    monkeypatch.setattr(packfile, "canonical_json", lambda v: json.dumps(v, indent=1).encode())
    path = write_parts(parts, tmp_path / "b.parquet")
    monkeypatch.undo()
    refused(path)  # the hash covers the section bytes, so a re-spaced section is a different file

    monkeypatch.setattr(packfile, "SECTION_NAMES", ("exclusions", "sources"))
    path = write_parts(parts, tmp_path / "c.parquet")
    monkeypatch.undo()
    refused(path)
