"""WP-1.3 AC1: reading OpenSpecLib Format v1 collection files with pyarrow only.

Every fault is written with :mod:`synthetic`, which follows the specification, and is checked
for the exact exception class and the conformance rule it names.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from synthetic import (
    CORE_COLUMN_TYPES,
    DEFAULT_AXIS_NM,
    NO_FOOTER,
    make_footer,
    make_row,
    write_collection,
)

from orss.errors import CollectionFormatError, UnsupportedFormatVersionError
from orss.materials.collection import CollectionFile, SourceRow, open_collection


def read_all(path: Path) -> list[SourceRow]:
    return list(open_collection(path).rows())


def expect_open_failure(path: Path, rule: str) -> CollectionFormatError:
    with pytest.raises(CollectionFormatError) as info:
        open_collection(path)
    assert info.value.rule == rule
    return info.value


def expect_rows_failure(path: Path, rule: str) -> CollectionFormatError:
    collection = open_collection(path)
    with pytest.raises(CollectionFormatError) as info:
        list(collection.rows())
    assert info.value.rule == rule
    return info.value


# ----------------------------------------------------------------------------- valid files


def test_valid_file_reads_rows_and_footer(tmp_path: Path) -> None:
    """WP-1.3 AC1: a conformant file opens, and its rows come back as written."""
    rows = [make_row(0), make_row(1, material_category="soil", geometry="bihemispherical")]
    path = write_collection(tmp_path / "a.parquet", rows)
    collection = open_collection(path)
    assert isinstance(collection, CollectionFile)
    assert collection.collection_id == "synth"
    assert collection.format_version == "1.0.0"
    assert collection.num_rows == 2
    assert len(collection.sha256) == 64
    got = list(collection.rows())
    assert [r.id for r in got] == ["synth:s0", "synth:s1"]
    assert got[1].material_category == "soil"
    assert got[1].geometry == "bihemispherical"
    assert got[0].license == "CC-BY-4.0"
    assert got[0].dataset_id is None
    np.testing.assert_array_equal(got[0].wavelengths, np.asarray(DEFAULT_AXIS_NM))
    expected = np.asarray(rows[0]["values"], dtype=np.float32)
    np.testing.assert_array_equal(got[0].values, expected)
    assert got[0].wavelengths.dtype == np.float64
    assert got[0].values.dtype == np.float32


def test_open_accepts_str_and_path(tmp_path: Path) -> None:
    """WP-1.3 AC1: a str and a Path give the same collection."""
    path = write_collection(tmp_path / "a.parquet")
    assert open_collection(str(path)).sha256 == open_collection(path).sha256


def test_nan_values_are_kept_as_missing(tmp_path: Path) -> None:
    """WP-1.3 AC1: NaN is the specified missing-value marker, and is not a fault (F9)."""
    values = [0.3] * len(DEFAULT_AXIS_NM)
    values[3] = float("nan")
    path = write_collection(tmp_path / "a.parquet", [make_row(0, values=values)])
    (row,) = read_all(path)
    assert np.isnan(row.values[3])
    assert np.isfinite(row.values[4])


def test_descending_axis_and_wavenumber_unit_are_accepted(tmp_path: Path) -> None:
    """WP-1.3 AC1: strictly decreasing axes and cm-1 axes conform; extents follow nm = 1e7 /
    cm-1."""
    wavenumbers = [4000.0, 3000.0, 2000.0, 1000.0]
    row = make_row(0, wavelength_unit="cm-1", wavelengths=wavenumbers, values=[0.1, 0.2, 0.3, 0.4])
    path = write_collection(tmp_path / "a.parquet", [row])
    (got,) = read_all(path)
    assert got.wavelength_unit == "cm-1"
    assert got.wavelengths[0] == 4000.0


def test_dataset_rows_and_citation(tmp_path: Path) -> None:
    """WP-1.3 AC1/AC9: dataset_id links a row to footer datasets and their citation."""
    footer = make_footer()
    footer["datasets"] = {
        "d1": {"title": "One", "citation": "Dataset one citation", "spectra_included": 1},
        "d2": {"title": "Two"},
    }
    rows = [make_row(0, dataset_id="d1"), make_row(1, dataset_id="d2")]
    collection = open_collection(write_collection(tmp_path / "a.parquet", rows, footer=footer))
    list(collection.rows())
    assert collection.citation_for("d1") == "Dataset one citation"
    assert collection.citation_for("d2") == "Synthetic, A. (2026). A test collection."
    assert collection.citation_for(None) == "Synthetic, A. (2026). A test collection."


def test_licence_ref_names_are_exposed(tmp_path: Path) -> None:
    """WP-1.3 AC3/AC9: license_refs definitions travel with the collection."""
    footer = make_footer(
        license_refs={"LicenseRef-X": {"name": "Terms X", "url": "https://example.org/x"}}
    )
    path = write_collection(
        tmp_path / "a.parquet", [make_row(0, license="LicenseRef-X")], footer=footer
    )
    collection = open_collection(path)
    assert collection.licence_ref_names == {"LicenseRef-X": "Terms X"}
    assert read_all(path)[0].license == "LicenseRef-X"


def test_large_file_is_read_in_batches(tmp_path: Path) -> None:
    """WP-1.3 AC1: more rows than one batch are all returned, in order."""
    rows = [make_row(i) for i in range(600)]
    got = read_all(write_collection(tmp_path / "a.parquet", rows))
    assert [r.id for r in got] == [f"synth:s{i}" for i in range(600)]


def test_extension_and_x_columns_are_accepted(tmp_path: Path) -> None:
    """WP-1.3 AC1: declared extension columns, x_ columns and extra are ignored, not errors."""
    footer = make_footer()
    footer["extensions"] = ["material"]
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0)],
        footer=footer,
        extra_columns={
            "material_formula": pa.array(["SiO2"]),
            "x_flat": pa.array([[1, 2]]),
            "extra": pa.array(['{"k": 1}']),
        },
    )
    assert len(read_all(path)) == 1


# ------------------------------------------------------------------- unreadable files


def test_directory_path_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: a directory given as the path raises CollectionFormatError (F1)."""
    expect_open_failure(tmp_path, "F1")


def test_missing_file_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: a path that does not exist raises CollectionFormatError (F1)."""
    expect_open_failure(tmp_path / "nope.parquet", "F1")


def test_non_parquet_file_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: a text file is not Parquet: CollectionFormatError (F1)."""
    path = tmp_path / "a.parquet"
    path.write_text("this is not parquet", encoding="utf-8")
    expect_open_failure(path, "F1")


def test_empty_file_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: a zero-byte file raises CollectionFormatError (F1)."""
    path = tmp_path / "a.parquet"
    path.write_bytes(b"")
    expect_open_failure(path, "F1")


@pytest.mark.parametrize("keep_fraction", [0.5, 0.9])
def test_truncated_file_is_refused(tmp_path: Path, keep_fraction: float) -> None:
    """WP-1.3 AC1: a truncated Parquet file raises CollectionFormatError (F1)."""
    good = write_collection(tmp_path / "good.parquet", [make_row(i) for i in range(20)])
    data = good.read_bytes()
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(data[: int(len(data) * keep_fraction)])
    expect_open_failure(bad, "F1")


# --------------------------------------------------------------------------- footer faults


def test_missing_footer_key_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: no 'openspeclib' key raises CollectionFormatError (F1)."""
    path = write_collection(tmp_path / "a.parquet", footer=NO_FOOTER)
    err = expect_open_failure(path, "F1")
    assert "openspeclib" in str(err)


def test_index_file_is_refused_with_a_hint(tmp_path: Path) -> None:
    """WP-1.3 AC1: an index file (openspeclib_index only) is not a collection file."""
    path = write_collection(
        tmp_path / "a.parquet", footer=NO_FOOTER, extra_metadata={b"openspeclib_index": b"{}"}
    )
    err = expect_open_failure(path, "F1")
    assert "index" in str(err)


def test_both_footer_keys_are_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: a file with both openspeclib and openspeclib_index fails F1 (spec section 2)."""
    path = write_collection(tmp_path / "a.parquet", extra_metadata={b"openspeclib_index": b"{}"})
    expect_open_failure(path, "F1")


@pytest.mark.parametrize(
    "raw", [b"not json at all", b"", b"\xff\xfe\x00", b'{"unterminated": ', b"[1, 2]", b'"text"']
)
def test_footer_that_is_not_a_json_object_is_refused(tmp_path: Path, raw: bytes) -> None:
    """WP-1.3 AC1: a footer that is not UTF-8 JSON, or not an object, raises (F1)."""
    path = write_collection(tmp_path / "a.parquet", footer=raw)
    expect_open_failure(path, "F1")


@pytest.mark.parametrize("version", ["2.0.0", "0.9.0", "10.0.0"])
def test_other_major_version_is_unsupported(tmp_path: Path, version: str) -> None:
    """WP-1.3 AC1: a format_version with major version other than 1:
    UnsupportedFormatVersionError."""
    footer = make_footer()
    footer["format_version"] = version
    path = write_collection(tmp_path / "a.parquet", footer=footer)
    with pytest.raises(UnsupportedFormatVersionError) as info:
        open_collection(path)
    assert info.value.rule == "F1"
    assert isinstance(info.value, CollectionFormatError)


@pytest.mark.parametrize(
    "version", ["1.0", "1", "v1.0.0", "1.0.0-beta", "01.0.0", "1.00.0", 1, None, ""]
)
def test_malformed_format_version_is_refused(tmp_path: Path, version: Any) -> None:
    """WP-1.3 AC1: a format_version that is not MAJOR.MINOR.PATCH is an F1 error, not
    'unsupported'."""
    footer = make_footer()
    footer["format_version"] = version
    path = write_collection(tmp_path / "a.parquet", footer=footer)
    err = expect_open_failure(path, "F1")
    assert not isinstance(err, UnsupportedFormatVersionError)


def test_missing_format_version_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: a footer without format_version raises (F1)."""
    footer = make_footer()
    del footer["format_version"]
    expect_open_failure(write_collection(tmp_path / "a.parquet", footer=footer), "F1")


@pytest.mark.parametrize("member", ["collection", "extensions", "created", "generator"])
def test_missing_footer_member_is_refused(tmp_path: Path, member: str) -> None:
    """WP-1.3 AC1: each required footer member is checked (F1)."""
    footer = make_footer()
    del footer[member]
    expect_open_failure(write_collection(tmp_path / "a.parquet", footer=footer), "F1")


@pytest.mark.parametrize("member", ["id", "title", "license", "citation", "inclusion"])
def test_missing_collection_member_is_refused(tmp_path: Path, member: str) -> None:
    """WP-1.3 AC1: each required collection member is checked (F1)."""
    footer = make_footer()
    del footer["collection"][member]
    expect_open_failure(write_collection(tmp_path / "a.parquet", footer=footer), "F1")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda f: f["collection"].update(id="Upper"),
        lambda f: f["collection"].update(id="a"),
        lambda f: f["collection"].update(id="_x"),
        lambda f: f["collection"].update(title=""),
        lambda f: f["collection"].update(citation=""),
        lambda f: f["collection"].update(inclusion="partial"),
        lambda f: f["collection"].update(inclusion="subset"),  # subset without notes
        lambda f: f["collection"].update(doi="not-a-doi"),
        lambda f: f["collection"].update(keywords="a,b"),
        lambda f: f["collection"].update(unknown_member=1),
        lambda f: f.update(extensions=["material", "material"]),
        lambda f: f.update(extensions=["bogus"]),
        lambda f: f.update(extensions="material"),
        lambda f: f.update(created="yesterday"),
        lambda f: f.update(created="2026-13-01T00:00:00Z"),
        lambda f: f.update(created="2026-02-30T00:00:00Z"),
        lambda f: f.update(created="2026-01-01T00:00:00"),
        lambda f: f.update(generator=""),
        lambda f: f.update(extra_member=1),
        lambda f: f.update(datasets=[]),
        lambda f: f["collection"].update(license_refs={"NotARef": {"name": "n"}}),
        lambda f: f["collection"].update(license_refs={"LicenseRef-A": {"url": "u"}}),
    ],
)
def test_footer_schema_violations_are_refused(tmp_path: Path, mutate: Any) -> None:
    """WP-1.3 AC1: footer values that break footer.schema.json are refused with rule F1."""
    footer = make_footer()
    mutate(footer)
    expect_open_failure(write_collection(tmp_path / "a.parquet", footer=footer), "F1")


@pytest.mark.parametrize(
    "created",
    ["2026-12-31T23:59:60Z", "2026-01-01T00:00:00.123456+05:30", "2026-01-01T00:00:00-23:59"],
)
def test_valid_created_forms_are_accepted(tmp_path: Path, created: str) -> None:
    """WP-1.3 AC1: leap second 60, fractions and offsets are valid RFC 3339 (spec section 3)."""
    footer = make_footer()
    footer["created"] = created
    open_collection(write_collection(tmp_path / "a.parquet", footer=footer))


@pytest.mark.parametrize(
    "licence", ["NOASSERTION", "Apache-2.0 AND MIT", "LicenseRef-Undefined", "not a licence"]
)
def test_footer_collection_licence_is_checked(tmp_path: Path, licence: str) -> None:
    """WP-1.3 AC1/AC3: collection.license is a valid expression with defined LicenseRefs
    (F1/F11)."""
    footer = make_footer(license=licence)
    path = write_collection(tmp_path / "a.parquet", footer=footer)
    if licence in {"NOASSERTION", "Apache-2.0 AND MIT"}:
        open_collection(path)
    else:
        expect_open_failure(path, "F11")


def test_footer_dataset_faults_are_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: dataset entries are validated (F1)."""
    for bad in (
        {"d": {"title": ""}},
        {"d": {}},
        {"bad key!": {"title": "t"}},
        {"d": {"title": "t", "inclusion": "subset"}},
        {"d": {"title": "t", "spectra_included": -1}},
        {"d": {"title": "t", "spectra_included": True}},
        {"d": {"title": "t", "doi": "x"}},
    ):
        footer = make_footer()
        footer["datasets"] = bad
        expect_open_failure(write_collection(tmp_path / "a.parquet", footer=footer), "F1")


def test_higher_minor_version_tolerates_unknown_members(tmp_path: Path) -> None:
    """WP-1.3 AC1: a 1.x file with x > 0 may carry unknown footer members, columns and extensions
    (spec section 11); they are ignored."""
    footer = make_footer()
    footer["format_version"] = "1.3.0"
    footer["future_member"] = {"a": 1}
    footer["extensions"] = ["material", "hologram"]
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0, geometry="holographic")],
        footer=footer,
        extra_columns={"future_column": pa.array(["x"])},
    )
    (row,) = read_all(path)
    assert row.geometry == "holographic"


def test_minor_zero_rejects_unknown_column(tmp_path: Path) -> None:
    """WP-1.3 AC1: in a 1.0 file a column outside the spec and without x_ is F3."""
    path = write_collection(
        tmp_path / "a.parquet", extra_columns={"surprise": pa.array(["a", "b", "c"])}
    )
    expect_open_failure(path, "F3")


# ---------------------------------------------------------------------- column faults


@pytest.mark.parametrize("column", list(CORE_COLUMN_TYPES))
def test_missing_required_column_is_refused(tmp_path: Path, column: str) -> None:
    """WP-1.3 AC1: each required column, when missing, raises CollectionFormatError (F2)."""
    path = write_collection(tmp_path / "a.parquet", drop_columns=[column])
    err = expect_open_failure(path, "F2")
    assert column in str(err)


@pytest.mark.parametrize(
    ("column", "wrong"),
    [
        ("id", pa.int64()),
        ("collection", pa.int32()),
        ("material_category", pa.binary()),
        ("quantity", pa.int64()),
        ("geometry", pa.float64()),
        ("wavelength_unit", pa.int64()),
        ("license", pa.int64()),
        ("wavelengths", pa.list_(pa.float32())),
        ("wavelengths", pa.list_(pa.int64())),
        ("values", pa.list_(pa.float64())),
        ("values", pa.list_(pa.int32())),
        ("wavelength_min_nm", pa.float32()),
        ("wavelength_max_nm", pa.int64()),
        ("dataset_id", pa.int64()),
    ],
)
def test_wrong_column_type_is_refused(tmp_path: Path, column: str, wrong: pa.DataType) -> None:
    """WP-1.3 AC1: a column of the wrong Arrow type raises CollectionFormatError (F2)."""
    rows = [make_row(i, dataset_id=None) for i in range(3)]
    if column in {"wavelengths", "values"}:
        arrays = {column: pa.array([[1, 2]] * 3, type=wrong)}
        path = write_collection(tmp_path / "a.parquet", rows, column_arrays=arrays)
    elif column == "dataset_id":
        arrays = {column: pa.array([1, 2, 3], type=wrong)}
        path = write_collection(tmp_path / "a.parquet", rows, column_arrays=arrays)
    elif pa.types.is_string(CORE_COLUMN_TYPES[column]):
        values = [1, 2, 3] if pa.types.is_integer(wrong) else [1.0, 2.0, 3.0]
        if pa.types.is_binary(wrong):
            values = [b"a", b"b", b"c"]
        path = write_collection(
            tmp_path / "a.parquet", rows, column_arrays={column: pa.array(values, type=wrong)}
        )
    else:
        path = write_collection(
            tmp_path / "a.parquet",
            rows,
            column_arrays={column: pa.array([1.0, 2.0, 3.0]).cast(wrong)},
        )
    err = expect_open_failure(path, "F2")
    assert column in str(err)


def test_equivalent_type_variants_are_accepted(tmp_path: Path) -> None:
    """WP-1.3 AC1: large_string, dictionary strings and large_list conform (spec section 4)."""
    rows = [make_row(i) for i in range(3)]
    path = write_collection(
        tmp_path / "a.parquet",
        rows,
        column_arrays={
            "name": pa.array([r["name"] for r in rows], type=pa.large_string()),
            "geometry": pa.array([r["geometry"] for r in rows]).dictionary_encode(),
            "values": pa.array([r["values"] for r in rows], type=pa.large_list(pa.float32())),
        },
    )
    assert len(read_all(path)) == 3


def test_all_null_dataset_id_column_of_null_type_is_accepted(tmp_path: Path) -> None:
    """WP-1.3 AC1: a nullable column that is all null may use the Arrow null type (spec
    section 4)."""
    path = write_collection(tmp_path / "a.parquet", column_arrays={"dataset_id": pa.nulls(3)})
    assert [r.dataset_id for r in read_all(path)] == [None, None, None]


def test_extension_column_needs_declared_extension(tmp_path: Path) -> None:
    """WP-1.3 AC1: an extension column without the extension in the footer is F3."""
    path = write_collection(
        tmp_path / "a.parquet", extra_columns={"material_formula": pa.array(["a", "b", "c"])}
    )
    expect_open_failure(path, "F3")


def test_extension_column_with_wrong_type_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: an extension column of the wrong type is F4."""
    footer = make_footer()
    footer["extensions"] = ["material"]
    path = write_collection(
        tmp_path / "a.parquet",
        footer=footer,
        extra_columns={"material_formula": pa.array([1, 2, 3])},
    )
    expect_open_failure(path, "F4")


def test_x_column_must_be_flat(tmp_path: Path) -> None:
    """WP-1.3 AC1: an x_ column holding structs is F3."""
    path = write_collection(
        tmp_path / "a.parquet",
        extra_columns={"x_nested": pa.array([{"a": 1}, {"a": 2}, {"a": 3}])},
    )
    expect_open_failure(path, "F3")


def test_duplicate_column_names_are_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: two columns with one name are refused (F3)."""
    import pyarrow.parquet as pq

    table = pa.table({"id": ["a:1"], "x_a": [1]})
    table = pa.Table.from_arrays(
        [table["id"], table["x_a"], table["x_a"]], names=["id", "x_a", "x_a"]
    )
    path = tmp_path / "dup.parquet"
    pq.write_table(
        table.replace_schema_metadata({b"openspeclib": json.dumps(make_footer()).encode()}), path
    )
    expect_open_failure(path, "F3")


# ---------------------------------------------------------------------------- row faults


def test_mismatched_values_and_wavelengths_length_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: values shorter or longer than wavelengths raises (F9)."""
    for bad in (list(range(3)), [0.1] * (len(DEFAULT_AXIS_NM) + 1)):
        path = write_collection(tmp_path / "a.parquet", [make_row(0), make_row(1, values=bad)])
        err = expect_rows_failure(path, "F9")
        assert "synth:s1" in str(err)


def test_empty_collection_conforms(tmp_path: Path) -> None:
    """WP-1.3 AC1: a collection with zero rows conforms to the specification (R1 exempts
    empty files), so it opens and yields nothing."""
    collection = open_collection(write_collection(tmp_path / "a.parquet", []))
    assert collection.num_rows == 0
    assert list(collection.rows()) == []


def test_empty_collection_with_declared_datasets_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: every footer dataset needs a row (F12), so zero rows cannot satisfy it."""
    footer = make_footer()
    footer["datasets"] = {"d": {"title": "t"}}
    path = write_collection(tmp_path / "a.parquet", [], footer=footer)
    expect_rows_failure(path, "F12")


@pytest.mark.parametrize(
    "column", ["id", "collection", "original_id", "name", "material_name", "license"]
)
@pytest.mark.parametrize("bad", ["", "   ", "\t"])
def test_empty_or_blank_strings_are_refused(tmp_path: Path, column: str, bad: str) -> None:
    """WP-1.3 AC1: non-empty columns reject empty and whitespace-only strings (F2)."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0), make_row(1, **{column: bad})])
    err = None
    try:
        collection = open_collection(path)
        list(collection.rows())
    except CollectionFormatError as exc:
        err = exc
    assert err is not None
    assert err.rule in {"F2", "F5", "F6", "F11"}


@pytest.mark.parametrize("column", ["id", "collection", "name", "geometry", "license", "values"])
def test_nulls_in_required_columns_are_refused(tmp_path: Path, column: str) -> None:
    """WP-1.3 AC1: a null in a non-nullable column is F2."""
    rows = [make_row(0), make_row(1), make_row(2)]
    arrow_type = CORE_COLUMN_TYPES[column]
    data = [r[column] for r in rows]
    data[1] = None
    path = write_collection(
        tmp_path / "a.parquet", rows, column_arrays={column: pa.array(data, type=arrow_type)}
    )
    expect_rows_failure(path, "F2")


def test_null_extent_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: nulls in wavelength_min_nm are F2."""
    rows = [make_row(0), make_row(1)]
    path = write_collection(
        tmp_path / "a.parquet",
        rows,
        column_arrays={"wavelength_min_nm": pa.array([400.0, None], type=pa.float64())},
    )
    expect_rows_failure(path, "F2")


@pytest.mark.parametrize(
    "bad_id", ["other:s1", "synth:", "synth:has space", "synth:a/b", "s1", "synth:" + "a" * 201]
)
def test_id_must_match_collection_grammar(tmp_path: Path, bad_id: str) -> None:
    """WP-1.3 AC1: ids must be '{collection}:' plus 1 to 200 of [A-Za-z0-9._~-] (F5)."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, id=bad_id)])
    expect_rows_failure(path, "F5")


def test_id_with_maximum_length_is_accepted(tmp_path: Path) -> None:
    """WP-1.3 AC1: a local id of exactly 200 characters is valid (F5)."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, id="synth:" + "a.~-_" * 40)])
    assert len(read_all(path)) == 1


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: ids are unique within the file (F5), also across batches."""
    rows = [make_row(i) for i in range(300)] + [make_row(0)]
    expect_rows_failure(write_collection(tmp_path / "a.parquet", rows), "F5")


def test_collection_column_must_equal_footer_id(tmp_path: Path) -> None:
    """WP-1.3 AC1: a row whose collection differs from the footer's is F6."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, collection="other")])
    expect_rows_failure(path, "F6")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("material_category", "Mineral"),
        ("material_category", "rocks"),
        ("quantity", "Reflectance"),
        ("quantity", "radiance"),
        ("geometry", "Biconical"),
        ("geometry", "nadir"),
        ("wavelength_unit", "NM"),
        ("wavelength_unit", "microns"),
    ],
)
def test_vocabulary_values_are_case_sensitive_and_closed(
    tmp_path: Path, column: str, value: str
) -> None:
    """WP-1.3 AC1: vocabulary values outside the specified, case-sensitive sets are F7."""
    kwargs: dict[str, Any] = {column: value}
    if column == "wavelength_unit":
        kwargs.update(wavelength_min_nm=400.0, wavelength_max_nm=2500.0)
    path = write_collection(tmp_path / "a.parquet", [make_row(0, **kwargs)])
    expect_rows_failure(path, "F7")


@pytest.mark.parametrize(
    "category",
    [
        "mineral",
        "rock",
        "soil",
        "vegetation",
        "npv",
        "water",
        "snow_ice",
        "man_made",
        "meteorite",
        "lunar",
        "organic_compound",
        "mixture",
        "other",
    ],
)
def test_every_specified_category_is_accepted(tmp_path: Path, category: str) -> None:
    """WP-1.3 AC1: all 13 material_category values of vocabularies.json read."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, material_category=category)])
    assert read_all(path)[0].material_category == category


@pytest.mark.parametrize(
    "geometry",
    [
        "bidirectional",
        "biconical",
        "directional_hemispherical",
        "hemispherical_directional",
        "hemispherical_conical",
        "bihemispherical",
        "directional",
        "unknown",
    ],
)
def test_every_specified_geometry_is_accepted(tmp_path: Path, geometry: str) -> None:
    """WP-1.3 AC1: all 8 geometry values of vocabularies.json read."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, geometry=geometry)])
    assert read_all(path)[0].geometry == geometry


@pytest.mark.parametrize("quantity", ["reflectance", "transmittance", "emissivity", "absorbance"])
def test_every_specified_quantity_is_accepted(tmp_path: Path, quantity: str) -> None:
    """WP-1.3 AC1: all 4 quantity values read (absorbance is rejected later, by Selection)."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, quantity=quantity)])
    assert read_all(path)[0].quantity == quantity


@pytest.mark.parametrize(
    "wavelengths",
    [
        [500.0],
        [],
        [500.0, 500.0, 600.0],
        [500.0, 700.0, 600.0],
        [500.0, float("nan"), 600.0],
        [500.0, float("inf")],
        [0.0, 500.0],
        [-5.0, 500.0],
    ],
)
def test_axis_faults_are_refused(tmp_path: Path, wavelengths: list[float]) -> None:
    """WP-1.3 AC1: axes with <2 points, repeats, non-monotonic, non-finite or <= 0 are F8."""
    values = [0.2] * len(wavelengths)
    row = make_row(
        0, wavelengths=wavelengths, values=values, wavelength_min_nm=500.0, wavelength_max_nm=600.0
    )
    expect_rows_failure(write_collection(tmp_path / "a.parquet", [row]), "F8")


def test_null_element_in_axis_is_refused(tmp_path: Path) -> None:
    """WP-1.3 AC1: a null inside wavelengths is F8; inside values is F9."""
    arrays = {"wavelengths": pa.array([[500.0, None, 600.0]], type=pa.list_(pa.float64()))}
    row = make_row(0, wavelengths=[500.0, 550.0, 600.0], values=[0.1, 0.2, 0.3])
    expect_rows_failure(write_collection(tmp_path / "a.parquet", [row], column_arrays=arrays), "F8")
    arrays = {"values": pa.array([[0.1, None, 0.3]], type=pa.list_(pa.float32()))}
    expect_rows_failure(write_collection(tmp_path / "b.parquet", [row], column_arrays=arrays), "F9")


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), 1.0e11, -1.0e11, -1.23e34])
def test_infinite_and_sentinel_values_are_refused(tmp_path: Path, bad: float) -> None:
    """WP-1.3 AC1: infinities and finite values above 1e10 in magnitude are F9."""
    values = [0.2] * len(DEFAULT_AXIS_NM)
    values[2] = bad
    expect_rows_failure(
        write_collection(tmp_path / "a.parquet", [make_row(0, values=values)]), "F9"
    )


def test_value_at_sentinel_threshold_is_accepted(tmp_path: Path) -> None:
    """WP-1.3 AC1: a finite value of magnitude exactly 1e10 is not above the F9 limit."""
    values = [0.2] * len(DEFAULT_AXIS_NM)
    values[2] = 1.0e10
    (row,) = read_all(write_collection(tmp_path / "a.parquet", [make_row(0, values=values)]))
    assert float(row.values[2]) == pytest.approx(1.0e10, rel=1e-6, abs=0)


@pytest.mark.parametrize(
    ("unit", "axis", "low", "high"),
    [
        ("nm", [500.0, 600.0], 500.0, 600.0),
        ("um", [0.5, 0.6], 500.0, 600.0),
        ("cm-1", [10000.0, 20000.0], 500.0, 1000.0),
    ],
)
def test_extents_must_match_axis(
    tmp_path: Path, unit: str, axis: list[float], low: float, high: float
) -> None:
    """WP-1.3 AC1: wavelength_min/max_nm equal the converted axis ends; any other is F10."""
    ok = make_row(
        0,
        wavelength_unit=unit,
        wavelengths=axis,
        values=[0.1, 0.2],
        wavelength_min_nm=low,
        wavelength_max_nm=high,
    )
    assert len(read_all(write_collection(tmp_path / "ok.parquet", [ok]))) == 1
    for kwargs in (
        {"wavelength_min_nm": low * 1.001, "wavelength_max_nm": high},
        {"wavelength_min_nm": low, "wavelength_max_nm": high * 0.999},
        {"wavelength_min_nm": high, "wavelength_max_nm": low},
        {"wavelength_min_nm": float("nan"), "wavelength_max_nm": high},
    ):
        bad = make_row(0, wavelength_unit=unit, wavelengths=axis, values=[0.1, 0.2], **kwargs)
        expect_rows_failure(write_collection(tmp_path / "bad.parquet", [bad]), "F10")


def test_extent_tolerance_is_relative_1e_6(tmp_path: Path) -> None:
    """WP-1.3 AC1: F10 allows |a-b| <= 1e-6 max(|a|,|b|): 5e-7 relative passes, 5e-6 fails."""
    base = {"wavelengths": [500.0, 600.0], "values": [0.1, 0.2]}
    near = make_row(0, wavelength_min_nm=500.0 * (1 + 5e-7), wavelength_max_nm=600.0, **base)
    assert len(read_all(write_collection(tmp_path / "ok.parquet", [near]))) == 1
    far = make_row(0, wavelength_min_nm=500.0 * (1 + 5e-6), wavelength_max_nm=600.0, **base)
    expect_rows_failure(write_collection(tmp_path / "bad.parquet", [far]), "F10")


@pytest.mark.parametrize(
    "licence",
    [
        "",
        "garbage here",
        "MIT and Apache-2.0",
        "MIT  AND  Apache-2.0",
        " MIT",
        "DocumentRef-x:LicenseRef-y",
        "LicenseRef-Undefined",
        "(MIT",
        "MIT AND",
        "NOASSERTION AND MIT",
    ],
)
def test_invalid_licence_fields_are_refused(tmp_path: Path, licence: str) -> None:
    """WP-1.3 AC1/AC3: row licences must be valid SPDX with defined LicenseRefs (F2/F11)."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, license=licence)])
    with pytest.raises(CollectionFormatError) as info:
        list(open_collection(path).rows())
    assert info.value.rule in {"F2", "F11"}


def test_dataset_id_rules(tmp_path: Path) -> None:
    """WP-1.3 AC1: dataset_id must be a footer dataset (F12) and each dataset needs a row;
    counts match."""
    footer = make_footer()
    footer["datasets"] = {"d1": {"title": "One"}}
    expect_rows_failure(
        write_collection(tmp_path / "a.parquet", [make_row(0, dataset_id="nope")], footer=footer),
        "F12",
    )
    expect_rows_failure(
        write_collection(tmp_path / "b.parquet", [make_row(0, dataset_id=None)], footer=footer),
        "F12",
    )
    footer["datasets"] = {"d1": {"title": "One", "spectra_included": 2}}
    expect_rows_failure(
        write_collection(tmp_path / "c.parquet", [make_row(0, dataset_id="d1")], footer=footer),
        "F12",
    )
    footer = make_footer()
    footer["datasets"] = {"d1": {"title": "t"}}
    expect_rows_failure(
        write_collection(tmp_path / "d.parquet", [make_row(0, dataset_id="")], footer=footer), "F2"
    )


def test_extra_must_be_a_json_object(tmp_path: Path) -> None:
    """WP-1.3 AC1: non-null extra values must be JSON objects (F4)."""
    ok = write_collection(
        tmp_path / "ok.parquet", [make_row(0)], extra_columns={"extra": pa.array(['{"a": [1]}'])}
    )
    assert len(read_all(ok)) == 1
    for bad in ("[1]", "not json", '"s"', "1"):
        path = write_collection(
            tmp_path / "bad.parquet", [make_row(0)], extra_columns={"extra": pa.array([bad])}
        )
        expect_rows_failure(path, "F4")


def test_oversized_row_group_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.3 AC1: a row group above the uncompressed size limit is refused with rule 'limit'."""
    from orss.materials import collection

    path = write_collection(tmp_path / "a.parquet")
    monkeypatch.setattr(collection, "MAX_ROW_GROUP_BYTES", 100)
    expect_open_failure(path, "limit")


def test_error_names_the_file(tmp_path: Path) -> None:
    """WP-1.3 AC1: the error carries the path as given and the rule."""
    path = tmp_path / "named.parquet"
    path.write_text("x", encoding="utf-8")
    err = expect_open_failure(path, "F1")
    assert err.path == str(path)
    assert "named.parquet" in str(err)
