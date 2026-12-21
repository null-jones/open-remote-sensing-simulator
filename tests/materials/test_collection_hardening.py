"""WP-1.3d: hostile and non-conforming collection files.

Every fault is built small in ``tmp_path`` with :mod:`synthetic` (which follows the
specification, not the reader). Each test's docstring names the finding it closes; the
conformance fixture it mirrors, where there is one, is named too.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from synthetic import (
    DEFAULT_AXIS_NM,
    make_footer,
    make_row,
    write_collection,
)

from orss.errors import CollectionFormatError
from orss.materials.collection import SourceRow, open_collection
from orss.materials.licence import ANY_STATED, COMMERCIAL_REDISTRIBUTABLE


def read_all(path: Path) -> list[SourceRow]:
    return list(open_collection(path).rows())


def refusal(path: Path) -> CollectionFormatError:
    """The format error raised while opening and reading ``path`` (fails if there is none)."""
    with pytest.raises(CollectionFormatError) as info:
        read_all(path)
    return info.value


def invalid_utf8_strings(count: int) -> pa.Array:
    """A string column whose values are not UTF-8, built without validation."""
    bad = b"\xff\xfe\xfd"
    offsets = np.arange(count + 1, dtype=np.int32) * len(bad)
    return pa.Array.from_buffers(
        pa.string(), count, [None, pa.py_buffer(offsets), pa.py_buffer(bad * count)]
    )


def footer_with_raw_json(mutate: Any) -> bytes:
    """The default footer's JSON text after ``mutate(text) -> text``."""
    return mutate(json.dumps(make_footer())).encode()


# ---------------------------------------------------------------- finding 2: duplicate keys


def test_duplicate_top_level_footer_key_is_refused(tmp_path: Path) -> None:
    """WP-1.3d finding 2: a key defined twice at the top level of the footer is refused (the
    last would silently win)."""
    raw = footer_with_raw_json(lambda t: t[:-1] + ', "generator": "second"}')
    err = refusal(write_collection(tmp_path / "a.parquet", footer=raw))
    assert err.rule == "F1"
    assert "more than once" in str(err)
    assert "'generator'" in str(err)
    assert "a.parquet" in str(err)


def test_duplicate_key_in_a_licence_definition_is_refused(tmp_path: Path) -> None:
    """WP-1.3d finding 2: the hidden-first-definition attack: a LicenseRef- definition whose
    ``text`` is given twice, the first saying non-commercial and the last the reviewed text.
    Refused at any depth, not only at the top."""
    raw = (
        b'{"format_version":"1.0.0","collection":{"id":"synth","title":"t",'
        b'"license":"LicenseRef-X","citation":"c","inclusion":"complete",'
        b'"license_refs":{"LicenseRef-X":{"name":"n","text":"Non-commercial use only",'
        b'"text":"Free for all"}}},"extensions":[],"created":"2026-01-02T03:04:05Z",'
        b'"generator":"g"}'
    )
    err = refusal(
        write_collection(tmp_path / "a.parquet", [make_row(0, license="LicenseRef-X")], footer=raw)
    )
    assert err.rule == "F1"
    assert "'text'" in str(err)


@pytest.mark.parametrize(
    ("where", "mutate"),
    [
        ("collection", lambda t: t.replace('"title":', '"title": "dup", "title":', 1)),
        (
            "datasets key",
            lambda t: t.replace('"extensions"', '"datasets": {}, "datasets": {}, "extensions"'),
        ),
        (
            "extensions list's object sibling",
            lambda t: t.replace('"created"', '"created": "x", "created"'),
        ),
    ],
)
def test_duplicate_keys_at_every_level_are_refused(tmp_path: Path, where: str, mutate: Any) -> None:
    """WP-1.3d finding 2: duplicates are found in the collection object, among the top-level
    members and next to unrelated ones."""
    raw = footer_with_raw_json(mutate)
    # the replaced text must really duplicate a key, or the test proves nothing
    assert raw != footer_with_raw_json(lambda t: t)
    err = refusal(write_collection(tmp_path / "a.parquet", footer=raw))
    assert err.rule == "F1", where
    assert "more than once" in str(err), where


def test_duplicate_key_in_a_row_extra_is_refused(tmp_path: Path) -> None:
    """WP-1.3d finding 2: the same rule applies to the JSON of the ``extra`` column (F4)."""
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0)],
        extra_columns={"extra": pa.array(['{"a": 1, "a": 2}'])},
    )
    err = refusal(path)
    assert err.rule == "F4"
    assert "more than once" in str(err)


def test_same_key_in_different_objects_is_not_a_duplicate(tmp_path: Path) -> None:
    """WP-1.3d finding 2: only a repeat within one object counts; ``title`` in the collection
    and in a dataset is fine."""
    footer = make_footer()
    footer["datasets"] = {"d": {"title": "same"}}
    footer["collection"]["title"] = "same"
    path = write_collection(tmp_path / "a.parquet", [make_row(0, dataset_id="d")], footer=footer)
    assert len(read_all(path)) == 1


# ---------------------------------------------------------------- finding 3: raw exceptions


def test_400_nested_parentheses_in_a_row_licence(tmp_path: Path) -> None:
    """WP-1.3d finding 3: 400 nested parentheses were a RecursionError; now a format error
    naming the file, rule F2/F11 and the nesting limit."""
    licence = "(" * 400 + "MIT" + ")" * 400
    path = write_collection(tmp_path / "deep.parquet", [make_row(0, license=licence)])
    err = refusal(path)
    assert err.rule == "F11"
    assert "deep.parquet" in str(err)
    assert "nesting limit" in str(err)


def test_400_nested_parentheses_in_footer_licences(tmp_path: Path) -> None:
    """WP-1.3d finding 3: the same limit applies to collection.license and dataset licences."""
    licence = "(" * 400 + "MIT" + ")" * 400
    path = write_collection(tmp_path / "a.parquet", footer=make_footer(license=licence))
    assert refusal(path).rule == "F11"
    footer = make_footer()
    footer["datasets"] = {"d": {"title": "D", "license": licence}}
    path = write_collection(tmp_path / "b.parquet", [make_row(0, dataset_id="d")], footer=footer)
    assert refusal(path).rule == "F11"


def test_200_nested_parentheses_are_refused_like_the_conformance_suite(tmp_path: Path) -> None:
    """WP-1.3d finding 5 (f11_deep_nesting): 200 nested parentheses are non-conformant."""
    licence = "(" * 200 + "MIT" + ")" * 200
    path = write_collection(tmp_path / "a.parquet", [make_row(0, license=licence)])
    assert refusal(path).rule == "F11"


def test_deeply_nested_footer_json_is_a_format_error(tmp_path: Path) -> None:
    """WP-1.3d finding 3: 100 000 nested arrays in the footer were a RecursionError; now a
    format error (F1) that names the file."""
    deep = "[" * 100_000 + "]" * 100_000
    raw = footer_with_raw_json(lambda t: t[:-1] + f', "x_deep": {deep}}}')
    err = refusal(write_collection(tmp_path / "nest.parquet", footer=raw))
    assert err.rule == "F1"
    assert "nest.parquet" in str(err)
    assert "nested too deeply" in str(err)


def test_deeply_nested_extra_json_is_a_format_error(tmp_path: Path) -> None:
    """WP-1.3d finding 3: the same for a row's ``extra`` (F4)."""
    deep = "[" * 20_000 + "]" * 20_000  # 40 kB, under MAX_STRING_BYTES
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0)],
        extra_columns={"extra": pa.array([f'{{"a": {deep}}}'])},
    )
    err = refusal(path)
    assert err.rule == "F4"
    assert "nested too deeply" in str(err)


def test_invalid_utf8_in_a_core_string_value_is_f2(tmp_path: Path) -> None:
    """WP-1.3d finding 3 / 5 (f2_invalid_utf8_name): bytes that are not UTF-8 in ``name`` were
    a UnicodeDecodeError; now F2 naming the column."""
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0), make_row(1)],
        column_arrays={"name": invalid_utf8_strings(2)},
    )
    err = refusal(path)
    assert err.rule == "F2"
    assert "'name'" in str(err)
    assert "UTF-8" in str(err)


def test_invalid_utf8_in_extra_is_f4(tmp_path: Path) -> None:
    """WP-1.3d finding 3 / 5 (f4_invalid_utf8_extra): invalid UTF-8 in ``extra`` is F4."""
    path = write_collection(
        tmp_path / "a.parquet", [make_row(0)], extra_columns={"extra": invalid_utf8_strings(1)}
    )
    err = refusal(path)
    assert err.rule == "F4"
    assert "UTF-8" in str(err)


def test_invalid_utf8_in_a_column_name_is_f1(tmp_path: Path) -> None:
    """WP-1.3d finding 3 / 5 (f1_invalid_utf8_column_name): a column name that is not UTF-8
    was a UnicodeDecodeError while opening; now F1. The file is patched after writing: the name
    ``x_abcd`` becomes four bytes that are not UTF-8 (same length, so offsets stay valid)."""
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0)],
        extra_columns={"x_abcd": pa.array([1.0])},
    )
    data = path.read_bytes()
    assert data.count(b"x_abcd") >= 1
    path.write_bytes(data.replace(b"x_abcd", b"x_\xff\xfe\xfd\xfc"))
    err = refusal(path)
    assert err.rule == "F1"
    assert "UTF-8" in str(err)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_non_json_constants_in_the_footer_are_refused(tmp_path: Path, constant: str) -> None:
    """WP-1.3d finding 3 / 5 (f1_footer_nan): NaN (and Infinity) are not JSON; a footer
    holding one is F1, in an unknown member of a 1.1.0 file as in a known one."""
    future = make_footer()
    future["format_version"] = "1.1.0"
    raw = json.dumps(future)[:-1].encode() + f', "x_future": {constant}}}'.encode()
    err = refusal(write_collection(tmp_path / "a.parquet", footer=raw))
    assert err.rule == "F1"
    assert constant in str(err)
    raw_known = footer_with_raw_json(lambda t: t.replace('"Synthetic test collection"', constant))
    assert refusal(write_collection(tmp_path / "b.parquet", footer=raw_known)).rule == "F1"


def test_nan_in_extra_is_f4(tmp_path: Path) -> None:
    """WP-1.3d finding 3: NaN in a row's extra is not JSON either (F4)."""
    path = write_collection(
        tmp_path / "a.parquet", [make_row(0)], extra_columns={"extra": pa.array(['{"a": NaN}'])}
    )
    assert refusal(path).rule == "F4"


# ---------------------------------------------------------------- finding 4: case-exact values


@pytest.mark.parametrize(
    "licence", ["noassertion", "Noassertion", "licenseref-foo", "LICENSEREF-foo"]
)
def test_case_variants_of_special_values_are_refused_in_a_row(tmp_path: Path, licence: str) -> None:
    """WP-1.3d finding 4 / 5 (f11_lowercase_noassertion, f11_lowercase_licenseref): a case
    variant of NOASSERTION or of the LicenseRef- prefix is F11, so the permissive
    'any stated licence' policy never sees it; the policy itself also refuses to parse it."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, license=licence)])
    err = refusal(path)
    assert err.rule == "F11"
    assert "case" in str(err)
    for policy in (ANY_STATED, COMMERCIAL_REDISTRIBUTABLE):
        with pytest.raises(ValueError, match="case"):
            policy.decide(licence, {})


def test_case_variants_are_refused_in_footer_licences_too(tmp_path: Path) -> None:
    """WP-1.3d finding 4: collection.license and datasets.*.license are checked the same way."""
    path = write_collection(tmp_path / "a.parquet", footer=make_footer(license="noassertion"))
    assert refusal(path).rule == "F11"
    footer = make_footer()
    footer["datasets"] = {"d": {"title": "D", "license": "licenseref-x"}}
    path = write_collection(tmp_path / "b.parquet", [make_row(0, dataset_id="d")], footer=footer)
    assert refusal(path).rule == "F11"


def test_exact_special_values_are_still_accepted(tmp_path: Path) -> None:
    """WP-1.3d finding 4: NOASSERTION and a defined LicenseRef- keep working."""
    footer = make_footer(
        license="NOASSERTION", license_refs={"LicenseRef-Lab": {"name": "Lab terms"}}
    )
    rows = [make_row(0, license="NOASSERTION"), make_row(1, license="LicenseRef-Lab")]
    assert [
        r.license for r in read_all(write_collection(tmp_path / "a.parquet", rows, footer=footer))
    ] == [
        "NOASSERTION",
        "LicenseRef-Lab",
    ]


# ---------------------------------------------------------------- finding 5: conformance, unit


@pytest.mark.parametrize(
    "created",
    [
        "2026-10-29T12:00:00+12:60",
        "2026-10-29T12:00:00-00:60",
        "2026-10-29T12:00:00+24:00",
        "2026-10-29T12:00:00+99:00",
    ],
)
def test_impossible_created_offsets_are_refused(tmp_path: Path, created: str) -> None:
    """WP-1.3d finding 5 (f1_created_bad_offset): offsets beyond +-23:59 are not offsets."""
    footer = make_footer()
    footer["created"] = created
    err = refusal(write_collection(tmp_path / "a.parquet", footer=footer))
    assert err.rule == "F1"
    assert "offset" in str(err)


@pytest.mark.parametrize(
    "created",
    [
        "2026-10-29T12:00:00+23:59",
        "2026-10-29T12:00:00-23:59",
        "2026-10-29T12:00:00+00:00",
        "2026-10-29T12:00:00+12:59",
    ],
)
def test_extreme_valid_created_offsets_are_accepted(tmp_path: Path, created: str) -> None:
    """WP-1.3d finding 5: the bound is exact: 23:59 and minute 59 are valid."""
    footer = make_footer()
    footer["created"] = created
    assert len(read_all(write_collection(tmp_path / "a.parquet", footer=footer))) == 3


@pytest.mark.parametrize("column", ["material_keywords", "measurement_processing"])
def test_null_element_in_a_string_list_is_f2(tmp_path: Path, column: str) -> None:
    """WP-1.3d finding 5 (f2_null_keyword_element): string-list columns must not contain null
    elements (spec section 4)."""
    extension = "material" if column == "material_keywords" else "measurement"
    footer = make_footer()
    footer["extensions"] = [extension]
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0), make_row(1)],
        footer=footer,
        extra_columns={column: pa.array([["a"], ["b", None]], pa.list_(pa.string()))},
    )
    err = refusal(path)
    assert err.rule == "F2"
    assert column in str(err)


def test_string_lists_with_null_lists_and_empty_lists_are_fine(tmp_path: Path) -> None:
    """WP-1.3d finding 5: a null list and an empty list are not null elements."""
    footer = make_footer()
    footer["extensions"] = ["material", "measurement"]
    arrays = pa.array([None, [], ["x"]], pa.list_(pa.string()))
    path = write_collection(
        tmp_path / "a.parquet",
        footer=footer,
        extra_columns={"material_keywords": arrays, "measurement_processing": arrays},
    )
    rows = read_all(path)
    assert [r.measurement_processing for r in rows] == [None, (), ("x",)]


def test_integral_float_spectra_counts_are_counts(tmp_path: Path) -> None:
    """WP-1.3d finding 5 (f12_spectra_included_float): 99.0 is a JSON Schema integer, so the
    footer is valid and the mismatch with the 3 rows is rule F12, not F1; 3.0 equals 3 rows."""
    footer = make_footer()
    footer["datasets"] = {"d": {"title": "D", "spectra_included": 99.0}}
    rows = [make_row(i, dataset_id="d") for i in range(3)]
    err = refusal(write_collection(tmp_path / "a.parquet", rows, footer=footer))
    assert err.rule == "F12"
    assert "99" in str(err)
    footer["datasets"]["d"]["spectra_included"] = 3.0
    footer["datasets"]["d"]["spectra_available"] = 10.0
    assert len(read_all(write_collection(tmp_path / "b.parquet", rows, footer=footer))) == 3


@pytest.mark.parametrize("count", [99.5, -1.0, True, "3", None])
def test_other_non_integer_counts_are_still_f1(tmp_path: Path, count: Any) -> None:
    """WP-1.3d finding 5: only integral floats are integers; 99.5, negatives, booleans, strings
    and null stay F1."""
    footer = make_footer()
    footer["datasets"] = {"d": {"title": "D", "spectra_included": count}}
    path = write_collection(tmp_path / "a.parquet", [make_row(0, dataset_id="d")], footer=footer)
    assert refusal(path).rule == "F1"


def test_future_minor_version_still_requires_flat_columns(tmp_path: Path) -> None:
    """WP-1.3d finding 5 (f3_future_minor_nested_column): in a 1.1.0 file an unknown column is
    tolerated, but a struct column is not (every column is flat, spec section 6). Cheap:
    schema only."""
    footer = make_footer()
    footer["format_version"] = "1.1.0"
    flat = write_collection(
        tmp_path / "flat.parquet", footer=footer, extra_columns={"future": pa.array([1, 2, 3])}
    )
    assert len(read_all(flat)) == 3
    nested = pa.array([{"a": 1}, {"a": 2}, {"a": 3}])
    path = write_collection(
        tmp_path / "nested.parquet", footer=footer, extra_columns={"future": nested}
    )
    err = refusal(path)
    assert err.rule == "F3"
    assert "'future'" in str(err)


# ---- F13 for bandpass_fwhm (checked because the column is read and exposed, finding 7)


def bandpass_file(tmp_path: Path, bandpass: list[Any] | None, name: str = "bp.parquet") -> Path:
    footer = make_footer()
    footer["extensions"] = ["bandpass"]
    rows = [make_row(0), make_row(1)]
    fwhm = bandpass if bandpass is not None else [[5.0] * len(DEFAULT_AXIS_NM)] * 2
    return write_collection(
        tmp_path / name,
        rows,
        footer=footer,
        extra_columns={"bandpass_fwhm": pa.array(fwhm, pa.list_(pa.float32()))},
    )


@pytest.mark.parametrize(
    ("label", "bad"),
    [
        ("shorter than the axis", [5.0] * 3),
        ("longer than the axis", [5.0] * (len(DEFAULT_AXIS_NM) + 1)),
        ("infinite", [5.0] * (len(DEFAULT_AXIS_NM) - 1) + [float("inf")]),
        ("negative infinity", [5.0] * (len(DEFAULT_AXIS_NM) - 1) + [float("-inf")]),
        ("negative", [5.0] * (len(DEFAULT_AXIS_NM) - 1) + [-0.5]),
        ("null element", [5.0] * (len(DEFAULT_AXIS_NM) - 1) + [None]),
    ],
)
def test_bandpass_faults_are_f13(tmp_path: Path, label: str, bad: list[Any]) -> None:
    """WP-1.3d finding 5 (f13_bandpass_length, f13_infinite_element) / 7: bandpass_fwhm must be
    as long as the axis, finite and non-negative or NaN."""
    good = [5.0] * len(DEFAULT_AXIS_NM)
    err = refusal(bandpass_file(tmp_path, [good, bad]))
    assert err.rule == "F13", label
    assert "bandpass_fwhm" in str(err)


def test_valid_bandpass_is_exposed_with_nan_zero_and_null_rows(tmp_path: Path) -> None:
    """WP-1.3d finding 7: bandpass_fwhm reaches the row as float32, NaN and zero are allowed,
    a null list is None."""
    n = len(DEFAULT_AXIS_NM)
    first = [0.0, float("nan"), *([7.5] * (n - 2))]
    path = bandpass_file(tmp_path, [first, None])
    one, two = read_all(path)
    assert one.bandpass_fwhm is not None
    assert one.bandpass_fwhm.dtype == np.float32
    assert one.bandpass_fwhm.shape == (n,)
    assert one.bandpass_fwhm[0] == 0.0
    assert np.isnan(one.bandpass_fwhm[1])
    assert one.bandpass_fwhm[2] == np.float32(7.5)
    assert two.bandpass_fwhm is None


# ---------------------------------------------------------------- finding 7: source metadata


def test_rows_without_extension_columns_have_none_metadata(tmp_path: Path) -> None:
    """WP-1.3d finding 7: with no measurement or bandpass columns every new field is None
    (``simulated`` too: unknown, not False)."""
    (row, *_) = read_all(write_collection(tmp_path / "a.parquet"))
    assert row.bandpass_fwhm is None
    assert row.measurement_processing is None
    assert row.measurement_instrument_type is None
    assert row.measurement_reference is None
    assert row.simulated is None


def test_measurement_metadata_is_exposed(tmp_path: Path) -> None:
    """WP-1.3d finding 7: measurement_instrument_type, measurement_reference and
    measurement_processing (in order) come through; ``simulated`` is True only when the
    processing flags say ``simulated`` (spec section 5), False when they are stated without
    it, None when they are null."""
    footer = make_footer()
    footer["extensions"] = ["measurement"]
    rows = [make_row(i) for i in range(4)]
    path = write_collection(
        tmp_path / "a.parquet",
        rows,
        footer=footer,
        extra_columns={
            "measurement_instrument_type": pa.array(["ftir", None, "goniometer", "ftir"]),
            "measurement_reference": pa.array(["spectralon", "absolute", None, None]),
            "measurement_processing": pa.array(
                [["averaged", "simulated"], ["smoothed", "averaged"], [], None],
                pa.list_(pa.string()),
            ),
        },
    )
    got = read_all(path)
    assert [r.measurement_instrument_type for r in got] == ["ftir", None, "goniometer", "ftir"]
    assert [r.measurement_reference for r in got] == ["spectralon", "absolute", None, None]
    assert [r.measurement_processing for r in got] == [
        ("averaged", "simulated"),
        ("smoothed", "averaged"),
        (),
        None,
    ]
    assert [r.simulated for r in got] == [True, False, False, None]


def test_simulated_is_an_exact_flag_not_a_substring(tmp_path: Path) -> None:
    """WP-1.3d finding 7: a flag that merely contains the word (``not_simulated``,
    ``Simulated``) does not make a spectrum simulated."""
    footer = make_footer()
    footer["extensions"] = ["measurement"]
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0), make_row(1)],
        footer=footer,
        extra_columns={
            "measurement_processing": pa.array(
                [["not_simulated", "Simulated"], ["simulated"]], pa.list_(pa.string())
            )
        },
    )
    assert [r.simulated for r in read_all(path)] == [False, True]


def test_new_row_fields_keep_the_old_constructor_working() -> None:
    """WP-1.3d finding 7: the new fields are optional, so code that builds a SourceRow from the
    first eleven fields (the pack's tests do) is unaffected."""
    row = SourceRow(
        id="c:a",
        original_id="a",
        name="n",
        material_name="m",
        material_category="mineral",
        quantity="reflectance",
        geometry="unknown",
        wavelength_unit="nm",
        license="MIT",
        dataset_id=None,
        wavelengths=np.array([1.0, 2.0]),
        values=np.array([0.1, 0.2], np.float32),
    )
    assert row.bandpass_fwhm is None
    assert row.simulated is None


# ---------------------------------------------------------------- finding 9: mutation gaps


def test_whitespace_only_dataset_citation_is_treated_as_absent(tmp_path: Path) -> None:
    """WP-1.3d finding 9: a dataset citation of only whitespace falls back to the collection's
    citation (found by mutation: removing ``.strip()`` survived)."""
    footer = make_footer()
    footer["datasets"] = {
        "blank": {"title": "B", "citation": "   \t\n"},
        "empty": {"title": "E", "citation": ""},
        "real": {"title": "R", "citation": " Real citation "},
    }
    rows = [make_row(i, dataset_id=d) for i, d in enumerate(["blank", "empty", "real"])]
    collection = open_collection(write_collection(tmp_path / "a.parquet", rows, footer=footer))
    fallback = "Synthetic, A. (2026). A test collection."
    assert collection.citation_for("blank") == fallback
    assert collection.citation_for("empty") == fallback
    assert collection.citation_for("real") == " Real citation "


def test_pyarrow_written_file_is_not_mutated_by_reading(tmp_path: Path) -> None:
    """WP-1.3d: reading leaves the file's Parquet footer metadata as written (the integral-float
    count conversion acts on the parsed copy only)."""
    footer = make_footer()
    footer["datasets"] = {"d": {"title": "D", "spectra_included": 1.0}}
    path = write_collection(tmp_path / "a.parquet", [make_row(0, dataset_id="d")], footer=footer)
    before = pq.read_metadata(path).metadata[b"openspeclib"]
    read_all(path)
    assert pq.read_metadata(path).metadata[b"openspeclib"] == before


def test_licence_ref_names_are_names_that_carry_the_definition(tmp_path: Path) -> None:
    """WP-1.3d finding 1: ``licence_ref_names`` still maps identifier to name (it compares and
    formats as the name, so existing callers work), and each value carries the whole definition
    that ``LicencePolicy.decide`` pins; ``licence_ref_definitions`` is the plain form."""
    definition = {"name": "Lab terms", "text": "Use freely.", "url": "https://example.org"}
    footer = make_footer(license_refs={"LicenseRef-Lab": definition})
    collection = open_collection(write_collection(tmp_path / "a.parquet", footer=footer))
    names = collection.licence_ref_names
    assert names == {"LicenseRef-Lab": "Lab terms"}
    assert names["LicenseRef-Lab"].definition == definition  # type: ignore[attr-defined]
    assert collection.licence_ref_definitions == {"LicenseRef-Lab": definition}
    assert type(collection.licence_ref_definitions["LicenseRef-Lab"]) is dict
