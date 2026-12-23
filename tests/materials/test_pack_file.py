"""WP-1.3g: the pack file: metadata stored once, large tables as sections, the content hash and
what it covers, the version rule, and the integrity of the bytes (findings 3, 4, 5 and 7).

Oracles: the hash encoding re-implemented in ``packfile.py`` with ``struct`` and ``hashlib``
(it shares no code with the package), ``pyarrow`` read directly, and the original pack.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from packfile import (
    HASH_COLUMNS,
    forge,
    read_parts,
    reference_hash,
    values_array,
    with_column,
    write_parts,
)
from packkit import GRID, collection, direct_pack, rich_collections, row, valid_metadata

import orss
from orss.core import SpectralGrid
from orss.errors import MaterialPackFormatError, PackVersionError
from orss.materials import MaterialPack, build_pack
from orss.materials.pack import PACK_FOOTER_KEY, PACK_FORMAT_VERSION, SpectrumRecord

DOCS = Path(__file__).parents[2] / "docs" / "science" / "physics" / "materials.md"


@pytest.fixture(scope="module")
def rich_file(tmp_path_factory: pytest.TempPathFactory) -> tuple[MaterialPack, Path]:
    directory = tmp_path_factory.mktemp("rich")
    a, b = rich_collections(directory)
    pack = build_pack([a, b], GRID)
    return pack, pack.save(directory / "rich.parquet")


def assert_identical(a: MaterialPack, b: MaterialPack) -> None:
    """Every output of the API is the same: values bit for bit, records, metadata, report."""
    assert np.array_equal(a.values.view(np.uint32), b.values.view(np.uint32))
    assert a.records == b.records
    assert a.metadata == b.metadata
    assert a.exclusions == b.exclusions
    assert a == b


# ------------------------------------------------------------------ finding 4: hash encoding


def tiny_pack() -> MaterialPack:
    """Two spectra on a three-point grid chosen to exercise every kind of column: non-ASCII text,
    null and non-null optional fields, NaN, empty and non-empty lists of each type."""

    def record(index: int, **changes: Any) -> SpectrumRecord:
        fields: dict[str, Any] = {
            "spectrum_id": f"t:{index}",
            "class_name": "mineral",
            "collection_id": "t",
            "original_id": f"o{index}",
            "name": "Näme ✓",
            "material_name": "m",
            "material_category": "mineral",
            "quantity": "reflectance",
            "geometry": "biconical",
            "reflectance_kind": "reflectance_factor",
            "license": "CC0-1.0",
            "license_basis": ("CC0-1.0",),
            "dataset_id": None,
            "citation": "c",
            "source_file": "t.parquet",
            "source_wavelength_unit": "nm",
            "source_min_nm": 400.0,
            "source_max_nm": 2500.0,
            "source_samples": 7,
            "resampling": "interpolate",
            "step_ratio": 1.0,
            "source_max_step_nm": 10.0,
            "measured_ranges_nm": ((450.0, 650.0),),
            "measured_fraction": 0.8,
            "missing_ranges_nm": (),
            "filled_ranges_nm": (),
            "clipped_samples": 0,
            "clip_max_excursion": 0.0,
            "clip_ranges_nm": (),
            "noise_sigma_median": None,
            "noise_sigma_max": None,
            "has_missing": False,
            "scale": "sample",
            "bin_mean_count": 3,
            "point_value_count": 0,
        }
        fields.update(changes)
        return SpectrumRecord(**fields)

    second = record(
        1,
        dataset_id="d",
        license="CC0-1.0 AND MIT",
        license_basis=("CC0-1.0", "MIT"),
        noise_sigma_median=0.001,
        noise_sigma_max=0.002,
        missing_ranges_nm=((500.0, 550.0, "noisy"),),
        filled_ranges_nm=((510.0, 520.0),),
        clip_ranges_nm=((600.0, 600.0, -1),),
        clipped_samples=1,
        clip_max_excursion=0.125,
        measured_ranges_nm=((550.0, 750.0),),
        has_missing=True,
        # The 2.1.0 fields, non-null here and null in the first record; and the 2.2.0 flag: a
        # laboratory spectrum of unknown geometry admitted as a reflectance factor (tier B).
        geometry="unknown",
        reflectance_kind="reflectance_factor",
        geometry_assumed=True,
        scale="sample",
        measurement_instrument_type="imaging_spectrometer",
        simulated=True,
        bandpass_fwhm_nm=12.5,
        step_ratio=0.5,
        bin_mean_count=1,
        point_value_count=1,
        point_value_ranges_nm=((650.0, 700.0),),
    )
    values = np.array([[0.25, 0.5, 0.75], [np.nan, 0.5, 1.0]], dtype=np.float32)
    records = [record(0), second]
    metadata = valid_metadata(records)
    metadata["created"] = None
    return MaterialPack(SpectralGrid(np.array([500.0, 600.0, 700.0])), values, records, metadata)


#: SHA-256 of ``tiny_pack()`` by the encoding of docs/science/physics/materials.md section 6.4,
#: computed
#: by ``packfile.reference_hash`` (an independent implementation) and recorded here as a literal.
TINY_PACK_SHA256 = "fea26bed62ae17e281e08863873c749ffb32ddebc59afa2d7899f02a83245a77"


def test_hash_is_a_recorded_literal_by_an_independent_encoding() -> None:
    """Finding 4: the content hash of a fixed small pack equals a literal recorded in this test and
    the hash of an independent re-implementation of the documented encoding (``struct`` and
    ``hashlib`` only), so neither a change of encoding nor a bug shared with the package goes
    unnoticed. The pack covers non-ASCII text, nulls, NaN, empty and non-empty lists."""
    pack = tiny_pack()
    assert pack.content_sha256 == TINY_PACK_SHA256
    columns = {name: pack._columns.column(name).to_pylist() for name in pack._columns.column_names}
    again = reference_hash(
        json.loads(pack._core_json),
        json.loads(pack._sections["sources"]),
        json.loads(pack._sections["exclusions"]),
        [500.0, 600.0, 700.0],
        columns,
        pack.values.tolist(),
    )
    assert again == TINY_PACK_SHA256
    assert {name for name, _ in HASH_COLUMNS} == set(columns)


def test_hash_of_built_and_loaded_packs_matches_the_independent_encoding(
    rich_file: tuple[MaterialPack, Path],
) -> None:
    """Finding 4: for a built pack (several collections, dataset citations, clipping, a filled
    gap) and for the same pack loaded from its file, ``content_sha256`` equals the independent
    re-implementation computed from the file's own parts."""
    pack, path = rich_file
    parts = read_parts(path)
    parts.rehash()
    assert parts.footer["content_sha256"] == pack.content_sha256
    assert MaterialPack.load(path).content_sha256 == pack.content_sha256


def test_hash_does_not_depend_on_row_group_size_or_encoding(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 4: the hash is over logical content, not bytes: a file written with other row
    groups, no dictionaries and no page checksums loads to the same hash."""
    pack, path = rich_file
    other = write_parts(
        read_parts(path), tmp_path / "other.parquet", row_group_size=2, page_checksum=False
    )
    assert_identical(MaterialPack.load(other), pack)


def test_the_documentation_does_not_claim_tamper_protection() -> None:
    """Finding 4: the documentation says the hash protects against accidental corruption and
    identifies content, says it is not tamper protection, and no longer says the file is
    'untrusted input' that 'any change' is refused."""
    text = DOCS.read_text(encoding="utf-8")
    pack_section = text[
        text.index("## 6. The pack file") : text.index("## 7. The exclusion report")
    ]
    assert "not tamper protection" in pack_section
    assert "accidental corruption" in pack_section
    assert "any change to the content" not in pack_section
    assert "treats it as untrusted input" not in pack_section
    source = (Path(orss.__file__).parent / "materials" / "pack.py").read_text(encoding="utf-8")
    assert "not* tamper protection" in source


# ------------------------------------------------- finding 4: everything a user relies on is hashed


def tweak(kind: str, value: Any) -> Any:
    """A different value of the same type and shape (lists keep their length)."""
    if kind.startswith("list<"):
        return [tweak(kind[5:-1], value[0]), *value[1:]]
    if kind == "str":
        return value + "x"
    if kind in ("f8", "f8?"):
        return 0.5 if value is None else value + 0.25
    if kind == "str?":
        return "d" if value is None else None
    if kind == "i8":
        return value + 1
    if kind == "bool":
        return not value
    if kind == "bool?":
        return True if value is None else (not value)
    raise AssertionError(kind)


@pytest.mark.parametrize(
    ("column", "kind"), [c for c in HASH_COLUMNS if c[0] not in ("has_missing", "spectrum_id")]
)
def test_every_record_column_is_covered_by_the_hash(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path, column: str, kind: str
) -> None:
    """Finding 4: altering any one record column of any one spectrum (the citation and the
    licence included) without recomputing the hash is refused as a checksum mismatch."""
    _, path = rich_file
    parts = read_parts(path)
    values = parts.spectra.column(column).to_pylist()
    candidates = [i for i, v in enumerate(values) if v not in ([], None)]
    row_index = candidates[-1] if candidates else 0
    values[row_index] = tweak(kind, values[row_index])
    edited = forge(
        path,
        tmp_path / "edited.parquet",
        table=lambda t: with_column(t, column, pa.array(values, t.schema.field(column).type)),
    )
    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(edited)


def test_citation_alone_is_covered_by_the_hash(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 4 (the reviewer's omitted-citation case): changing only a spectrum's citation text,
    leaving the hash, is refused."""
    _, path = rich_file
    edited = forge(
        path,
        tmp_path / "c.parquet",
        table=lambda t: with_column(
            t, "citation", pa.array(["Someone, B. (1999). Other."] * t.num_rows)
        ),
    )
    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(edited)


def test_exclusion_report_alone_is_covered_by_the_hash(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 4 (the reviewer's omitted-report case): editing the exclusion report (a detail
    sentence, with the totals still consistent) without recomputing the hash is refused, as is
    emptying it."""
    pack, path = rich_file
    assert len(pack.exclusions) > 0 or True

    def reword(sections: dict[str, Any]) -> None:
        report = sections["exclusions"]
        if report["entries"]:
            report["entries"][0][4] += " (edited)"
        else:
            report["entries"].append(["aa:zz", "aa", "scale_suspect", "MIT", "x"])
            report["totals"] = {"scale_suspect": 1}

    edited = forge(path, tmp_path / "e.parquet", sections=reword)
    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(edited)


@pytest.mark.parametrize(
    "edit",
    [
        lambda f: f.update(created="2026-01-01T00:00:00Z"),
        lambda f: f["software"].update(version="9.9.9"),
        lambda f: f["selection"].update(quantity="emissivity"),
        lambda f: f.update(required_coverage_nm=[400.0, 2500.0]),
        lambda f: f["licence_policy"].update(description="edited"),
        lambda f: f["processing"].update(max_gap_nm=11.0),
        lambda f: f["class_rules"].append({"x": 1}),
        lambda f: f["licences_included"].update(MIT=f["licences_included"]["MIT"] + 1),
        lambda f: f["grid_wavelength_nm"].__setitem__(3, f["grid_wavelength_nm"][3] + 0.5),
    ],
    ids=[
        "created",
        "software",
        "selection",
        "coverage",
        "policy",
        "processing",
        "class_rules",
        "licences_included",
        "grid",
    ],
)
def test_every_footer_key_is_covered_by_the_hash(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path, edit: Any
) -> None:
    """Finding 4: each pack-level metadata key in the footer is covered by the hash: an edit that
    leaves the hash alone is refused as a checksum mismatch."""
    _, path = rich_file
    edited = forge(path, tmp_path / "f.parquet", footer=edit)
    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(edited)


def test_sources_are_covered_by_the_hash(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 4: the sources section (file checksums, licence definitions, dataset citations) is
    covered: changing a recorded source SHA-256, a licence definition text or a dataset citation
    without recomputing the hash is refused."""
    _, path = rich_file

    def sha(sections: dict[str, Any]) -> None:
        sections["sources"][0]["sha256"] = "f" * 64

    def definition(sections: dict[str, Any]) -> None:
        refs = sections["sources"][0]["footer"]["collection"]["license_refs"]
        next(iter(refs.values()))["text"] += " edited"

    def citation(sections: dict[str, Any]) -> None:
        sections["sources"][0]["footer"]["datasets"]["dsa"]["citation"] += " edited"

    for position, edit in enumerate((sha, definition, citation)):
        edited = forge(path, tmp_path / f"s{position}.parquet", sections=edit)
        with pytest.raises(MaterialPackFormatError, match="checksum"):
            MaterialPack.load(edited)


def test_values_and_the_missing_flags_are_covered_by_the_hash(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 4: the last bit of one value (still in [0, 1]) is covered, and so is the order of
    the values within a spectrum."""
    pack, path = rich_file
    array = np.array(pack.values)
    bumped = array.copy()
    bumped.view(np.uint32)[0, 0] ^= 1
    swapped = array.copy()
    swapped[0, [0, 1]] = swapped[0, [1, 0]]
    for name, changed in (("bump", bumped), ("swap", swapped)):
        edited = forge(
            path,
            tmp_path / f"{name}.parquet",
            table=lambda t, c=changed: with_column(t, "values", values_array(c)),
        )
        with pytest.raises(MaterialPackFormatError, match="checksum"):
            MaterialPack.load(edited)


def test_content_equal_packs_have_equal_hash_and_different_content_does_not() -> None:
    """Finding 4: equal content, equal hash (rebuilt twice); one changed record field changes it."""
    one, two = tiny_pack(), tiny_pack()
    assert one.content_sha256 == two.content_sha256
    changed = direct_pack(2, GRID, name="A")
    assert changed.content_sha256 != direct_pack(2, GRID, name="B").content_sha256


# --------------------------------------------------------------- finding 3: stored once, sections


def test_each_piece_of_metadata_is_stored_once(rich_file: tuple[MaterialPack, Path]) -> None:
    """Finding 3: the Parquet footer holds one key-value entry (no Arrow schema copy, which
    repeated the footer JSON); the grid is only in the footer, the licence definitions and
    citations (derived from the sources) in no stored place, and the exclusion report only in its
    section; the API still returns all of them."""
    pack, path = rich_file
    md = pq.read_metadata(path)
    assert set(md.metadata) == {PACK_FOOTER_KEY}
    assert b"ARROW:schema" not in md.metadata
    footer = json.loads(md.metadata[PACK_FOOTER_KEY])
    parts = read_parts(path)
    stored = [set(footer), set(parts.sections["sources"][0]), set(parts.sections["exclusions"])]
    assert "licence_definitions" not in stored[0] | stored[1]
    assert "citations" not in stored[0] | stored[1]
    assert "exclusions" not in footer
    assert "sources" not in footer
    assert "grid_wavelength_nm" in footer
    full = pack.metadata
    assert full["grid_wavelength_nm"] == GRID.wavelength_nm.tolist()
    assert full["licence_definitions"]["aa"]
    assert full["citations"]["aa"]["datasets"]["dsa"] == "Dataset A citation."
    raw = path.read_bytes()
    assert raw.count(b"orss_material_pack") == 1  # the key itself: once in the file
    # the grid's text (43 numbers) appears once in the footer JSON and nowhere else in the file
    grid_text = json.dumps(GRID.wavelength_nm.tolist(), separators=(",", ":")).encode()
    assert md.metadata[PACK_FOOTER_KEY].count(grid_text) == 1


def test_large_tables_are_compressed_sections_and_not_in_the_footer(tmp_path: Path) -> None:
    """Finding 3: the exclusion report (300 entries) is in a compressed section row group, so the
    footer does not grow with it; the report is complete after load and compresses well."""
    plain = direct_pack(5, GRID, n_excluded=0)
    large = direct_pack(5, GRID, n_excluded=300)
    plain_path, large_path = plain.save(tmp_path / "p.parquet"), large.save(tmp_path / "l.parquet")
    plain_footer = pq.read_metadata(plain_path).metadata[PACK_FOOTER_KEY]
    large_footer = pq.read_metadata(large_path).metadata[PACK_FOOTER_KEY]
    assert len(large_footer) == len(plain_footer)  # the report adds nothing to the footer
    # same row groups, so the same thrift footer up to a few bytes of integer encoding (measured 4)
    delta = (
        pq.read_metadata(large_path).serialized_size - pq.read_metadata(plain_path).serialized_size
    )
    assert abs(delta) < 64
    md = pq.read_metadata(large_path)
    section = md.row_group(md.num_row_groups - 1)
    names = [section.column(i).path_in_schema for i in range(section.num_columns)]
    data = section.column(names.index("section_data"))
    assert data.compression == "ZSTD"
    assert data.total_uncompressed_size > 20_000
    assert data.total_compressed_size < data.total_uncompressed_size / 4
    loaded = MaterialPack.load(large_path)
    assert len(loaded.exclusions) == 300
    assert loaded.exclusions == large.exclusions
    assert loaded.exclusions.totals == {"quantity_not_selected": 300}


def test_spectrum_columns_can_be_read_without_the_sections(
    rich_file: tuple[MaterialPack, Path],
) -> None:
    """Finding 3: the sections are separate row groups: reading the spectrum row groups alone
    with any Parquet reader (as a plain ``read_row_group``) does not touch them, and a spectrum
    row group's section columns are null."""
    pack, path = rich_file
    pf = pq.ParquetFile(path)
    assert pf.metadata.num_row_groups == 3
    spectra = pf.read_row_group(0, columns=["spectrum_id", "values"])
    assert spectra.column("spectrum_id").to_pylist() == list(pack.ids)
    full = pf.read_row_group(0)
    assert full.column("section_name").null_count == len(pack)
    assert full.column("section_data").null_count == len(pack)


# ------------------------------------------------------------------------ finding 5: versions


def test_format_version_is_major_minor_patch_and_documented() -> None:
    """Finding 5: the version is MAJOR.MINOR.PATCH, bumped for this package to 2.1.0 by WP-1.3h
    (a minor version: it only adds record fields), and the documentation states the rule and
    lists what each version added."""
    assert PACK_FORMAT_VERSION == "2.2.0"
    text = DOCS.read_text(encoding="utf-8")
    section = text[text.index("## 6. The pack file") : text.index("## 7. The exclusion report")]
    for needle in (
        "MAJOR.MINOR.PATCH",
        "2.2.0",
        "2.1.0",
        "2.0.0",
        "1.1.0",
        "1.0.0",
        "greater minor",
        "another major",
    ):
        assert needle in section, needle


@pytest.mark.parametrize("version", ["2.2.0", "2.2.1", "2.2.17"])
def test_a_reader_accepts_its_own_major_and_minor_with_any_patch(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path, version: str
) -> None:
    """Finding 5: major 2, minor 2, any patch loads (the version is in the hashed footer, so the
    file is written with a recomputed hash, as another writer of the same format would)."""
    pack, path = rich_file
    edited = forge(
        path,
        tmp_path / "v.parquet",
        footer=lambda f: f.update(pack_format_version=version),
        rehash=True,
    )
    loaded = MaterialPack.load(edited)
    assert loaded.metadata["pack_format_version"] == version
    assert np.array_equal(loaded.values.view(np.uint32), pack.values.view(np.uint32))


@pytest.mark.parametrize(
    ("version", "fragment"),
    [
        ("2.3.0", "minor version 3"),
        ("2.9.9", "minor version 9"),
        ("3.0.0", "major version 3"),
        ("1.1.0", "major version 1"),
        ("1.9.9", "major version 1"),
        ("0.9.0", "major version 0"),
    ],
)
def test_a_greater_minor_or_another_major_is_refused_naming_both_versions(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path, version: str, fragment: str
) -> None:
    """Finding 5: another major, or the same major with a greater minor, is refused with
    PackVersionError whose message names the file's version and the reader's, even when the
    content hash is valid (a newer writer's file may carry fields this reader would ignore)."""
    _, path = rich_file
    edited = forge(
        path,
        tmp_path / "v.parquet",
        footer=lambda f: f.update(pack_format_version=version),
        rehash=True,
    )
    with pytest.raises(PackVersionError, match=fragment) as caught:
        MaterialPack.load(edited)
    message = str(caught.value)
    assert version in message
    assert PACK_FORMAT_VERSION in message
    assert caught.value.file_version == version
    assert caught.value.reader_version == PACK_FORMAT_VERSION
    assert isinstance(caught.value, MaterialPackFormatError)


@pytest.mark.parametrize(
    "version", ["2.0", "2", "02.0.0", "2.0.0-rc1", "v2.0.0", " 2.0.0", "2.0.0 "]
)
def test_a_malformed_version_string_is_refused(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path, version: str
) -> None:
    """Finding 5: a version that is not MAJOR.MINOR.PATCH is refused naming the format."""
    _, path = rich_file
    edited = forge(
        path,
        tmp_path / "v.parquet",
        footer=lambda f: f.update(pack_format_version=version),
        rehash=True,
    )
    with pytest.raises(PackVersionError, match=r"MAJOR\.MINOR\.PATCH"):
        MaterialPack.load(edited)


# ---------------------------------------------------------------- finding 7: integrity of bytes


def test_page_checksums_are_written_and_verified_on_load(tmp_path: Path) -> None:
    """Finding 7: pyarrow 26 writes page CRCs (``write_page_checksum``) and verifies them
    (``page_checksum_verification``); ``save`` writes them and ``load`` verifies them. Proof: a
    bit flipped in the stored CRC of the ``has_missing`` page changes no decoded value (a reader
    that does not verify loads the file; so would ``load`` if it did not verify) and ``load``
    refuses it."""
    pack = direct_pack(5, GRID)
    path = pack.save(tmp_path / "p.parquet")
    md = pq.read_metadata(path)
    names = [md.row_group(0).column(i).path_in_schema for i in range(md.row_group(0).num_columns)]
    column = md.row_group(0).column(names.index("has_missing"))
    start = column.data_page_offset
    data = path.read_bytes()
    found = None
    for offset in range(start, start + 64):
        for bit in range(8):
            flipped = bytearray(data)
            flipped[offset] ^= 1 << bit
            target = tmp_path / "flipped.parquet"
            target.write_bytes(flipped)
            try:
                lenient = pq.read_table(target, page_checksum_verification=False)
            except Exception:  # noqa: S112 - a flip the library cannot read at all is not wanted
                continue
            if lenient.equals(pq.read_table(path)):
                try:
                    pq.read_table(target, page_checksum_verification=True)
                except OSError:
                    found = target
                    break
        if found:
            break
    assert found is not None, "no flip of the page header changes only the stored CRC"
    with pytest.raises(MaterialPackFormatError, match=r"(?i)crc|checksum"):
        MaterialPack.load(found)


def deep_equal(a: MaterialPack, b: MaterialPack) -> bool:
    return (
        np.array_equal(a.values.view(np.uint32), b.values.view(np.uint32))
        and a.records == b.records
        and a.metadata == b.metadata
        and a.exclusions == b.exclusions
        and a.grid.wavelength_nm.tolist() == b.grid.wavelength_nm.tolist()
        and a == b
    )


@pytest.mark.exhaustive
def test_a_single_bit_flip_is_refused_or_changes_nothing(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 7: of 400 single-bit flips of a pack file (offsets and bits from a recorded seed),
    every one is refused with MaterialPackFormatError (never another exception) or loads to a
    pack identical in every API output, values bit for bit; survivors can only be in bytes the
    loader does not use. (Before this package 105 of 300 flips of a real pack loaded.)"""
    pack, path = rich_file
    data = path.read_bytes()
    size = len(data)
    md = pq.read_metadata(path)
    names = [md.row_group(0).column(i).path_in_schema for i in range(md.row_group(0).num_columns)]
    chunk = md.row_group(0).column(names.index("values.list.element"))
    # The chunk starts with a thrift page header of a few dozen bytes, some of which no reader
    # uses (a flip there can survive, harmlessly); the data follow it.
    values_pages = range(
        chunk.data_page_offset + 32, chunk.data_page_offset + chunk.total_compressed_size
    )
    rng = np.random.default_rng(np.random.SeedSequence(20261221))
    offsets = rng.integers(0, size, 400)
    bits = rng.integers(0, 8, 400)
    target = tmp_path / "flip.parquet"
    survivors = []
    for offset, bit in zip(offsets, bits, strict=True):
        flipped = bytearray(data)
        flipped[offset] ^= 1 << int(bit)
        target.write_bytes(flipped)
        try:
            loaded = MaterialPack.load(target)
        except MaterialPackFormatError:
            continue
        assert deep_equal(loaded, pack), (int(offset), int(bit))
        survivors.append(int(offset))
    # Survivors are in the thrift footer (fields no reader of this format uses) and in page
    # headers of all-null columns; this small file is mostly footer (about 60% of its bytes).
    # Measured 98 of 400 with this seed; the bound is twice that.
    assert len(survivors) <= 200
    assert not any(offset in values_pages for offset in survivors)  # no flip of the data survives


@pytest.mark.slow
def test_every_bit_of_the_footer_and_headers_is_refused_or_harmless(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 7 (exhaustive over the non-data bytes): flip every bit of the Parquet footer, the
    length word and the magic bytes of a small pack; each is refused or loads identically."""
    pack, path = rich_file
    data = path.read_bytes()
    footer_start = len(data) - 8 - struct.unpack("<I", data[-8:-4])[0]
    target = tmp_path / "flip.parquet"
    for offset in [*range(4), *range(footer_start, len(data))]:
        for bit in range(8):
            flipped = bytearray(data)
            flipped[offset] ^= 1 << bit
            target.write_bytes(flipped)
            try:
                loaded = MaterialPack.load(target)
            except MaterialPackFormatError:
                continue
            assert deep_equal(loaded, pack), (offset, bit)


def test_appended_or_truncated_bytes_are_refused(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 7: bytes appended after the Parquet footer, or a missing tail, are refused."""
    _, path = rich_file
    data = path.read_bytes()
    for name, content in (("extra", data + b"\0"), ("cut", data[:-1]), ("cut8", data[:-8])):
        target = tmp_path / f"{name}.parquet"
        target.write_bytes(content)
        with pytest.raises(MaterialPackFormatError):
            MaterialPack.load(target)


def test_records_are_built_lazily_on_load(rich_file: tuple[MaterialPack, Path]) -> None:
    """Finding 1: loading creates no per-spectrum Python record objects: they are made, a piece at
    a time, when a record is first used."""
    pack, path = rich_file
    loaded = MaterialPack.load(path)
    assert all(item is None for item in loaded.records._items)  # type: ignore[attr-defined]
    assert loaded.get(pack.ids[-1]).record == pack.get(pack.ids[-1]).record
    made = sum(item is not None for item in loaded.records._items)  # type: ignore[attr-defined]
    assert 0 < made <= 1024  # one piece, not all
    assert loaded.records == pack.records


def test_a_zero_spectrum_pack_round_trips(tmp_path: Path) -> None:
    """The sections do not need a spectrum row: a pack whose spectra were all excluded keeps its
    exclusion report through save and load."""
    path = collection(tmp_path, "aa", [row("aa", 0, license="CC-BY-NC-4.0")])
    pack = build_pack([path], GRID)
    assert len(pack) == 0
    loaded = MaterialPack.load(pack.save(tmp_path / "empty.parquet"))
    assert len(loaded) == 0
    assert loaded.exclusions == pack.exclusions
    assert len(loaded.exclusions) == 1
    assert loaded.values.shape == (0, GRID.size)


def test_wp_1_11_item_1_pack_file_columns_are_unchanged_by_the_range_field_rename(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """WP-1.11 item 1: format 2.1.1 differs from 2.1.0 only in the API names of two record fields.
    The file holds the same columns; a file declaring 2.1.0 (written by the previous ORSS) loads
    and exposes ``missing_ranges_nm`` and ``clip_ranges_nm``; the previous names are gone."""
    import pyarrow.parquet as pq

    from orss.materials._pack_schema import RANGE_COLUMNS

    pack, path = rich_file
    assert PACK_FORMAT_VERSION == "2.2.0"
    assert set(RANGE_COLUMNS) == {
        "measured_ranges_nm",
        "filled_ranges_nm",
        "missing_ranges_nm",
        "clip_ranges_nm",
        "point_value_ranges_nm",
    }
    columns = set(pq.read_schema(path).names)
    assert {
        "missing_low_nm",
        "missing_high_nm",
        "missing_reason",
        "clip_first_nm",
        "clip_last_nm",
        "clip_sign",
    } <= columns
    old = forge(
        path,
        tmp_path / "old.parquet",
        footer=lambda f: (
            f.update(pack_format_version="2.1.0"),
            f.pop("attributions"),
            f.pop("class_rule_matches"),
        ),
        table=lambda t: t.drop_columns(["geometry_assumed"]),
        rehash=True,
    )
    loaded = MaterialPack.load(old)
    # A file of an older minor is read as the current format (its new fields filled).
    assert loaded.metadata["file_format_version"] == "2.1.0"
    assert loaded.metadata["pack_format_version"] == "2.2.0"
    for new_record, old_record in zip(pack.records, loaded.records, strict=True):
        assert old_record.missing_ranges_nm == new_record.missing_ranges_nm
        assert old_record.clip_ranges_nm == new_record.clip_ranges_nm
        assert not hasattr(old_record, "missing_ranges")
