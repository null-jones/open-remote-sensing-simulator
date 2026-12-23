"""WP-1.3d finding 6: resource limits on what a small file can make the reader allocate.

Limits (``orss.materials.collection``): ``MAX_SAMPLES_PER_SPECTRUM`` 100 000,
``MAX_STRING_BYTES`` 65 536, ``MAX_ROW_GROUP_SAMPLES`` 4 194 304, ``MAX_TEXT_CHUNK_BYTES``
8 MiB, ``MAX_FOOTER_BYTES`` 8 MiB; their origin (the largest values in OpenSpecLib v0.3.0) is in
the module and in ``docs/science/physics/materials.md``.

Two kinds of test. In-process tests check each limit's boundary and message. Subprocess tests
(``memprobe.py``) measure the peak resident memory a read adds, with the hostile files scaled
so that a reader without the limits costs 70 to 250 MB (the files in the finding cost 2 to 4
GB). Measured while writing these tests, on macOS arm64 (delta of ``ru_maxrss``, MB):

========================= ================== ===============
file                      reader before      reader now
========================= ================== ===============
5M constant wavelengths   253                0.02
1M-sample spectrum        71                 6.3
30 MB ``name``            117                1.4
64 rows x 1.2 MB ``name`` 226                5.5
========================= ================== ===============

Assertions use 35 MB: at least 5 times the largest value measured now and half the smallest
before.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from synthetic import DEFAULT_AXIS_NM, make_footer, make_row, write_collection

from orss.errors import CollectionFormatError
from orss.materials import collection as collection_module
from orss.materials.collection import (
    MAX_FOOTER_BYTES,
    MAX_SAMPLES_PER_SPECTRUM,
    MAX_STRING_BYTES,
    open_collection,
)

PROBE = Path(__file__).with_name("memprobe.py")
#: Peak-memory budget of a refused read, MB: see the module docstring for its origin.
BUDGET_MB = 35.0


def refusal(path: Path) -> CollectionFormatError:
    with pytest.raises(CollectionFormatError) as info:
        list(open_collection(path).rows())
    return info.value


def list_column(arrays: list[np.ndarray], dtype: Any) -> pa.Array:
    """A list<float> column from one NumPy array per row."""
    offsets = np.concatenate(([0], np.cumsum([len(a) for a in arrays]))).astype(np.int32)
    flat = np.concatenate(arrays).astype(dtype)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat))


def spectra(lengths: list[int], *, bandpass: bool = False) -> dict[str, Any]:
    """``rows`` and ``column_arrays`` for spectra of the given lengths (axis 400 nm upward in
    1 nm steps, values 0.3), extents correct."""
    axes = [400.0 + np.arange(n) for n in lengths]
    rows = [
        make_row(
            i,
            wavelength_min_nm=float(a[0]),
            wavelength_max_nm=float(a[-1]),
        )
        for i, a in enumerate(axes)
    ]
    arrays = {
        "wavelengths": list_column(axes, np.float64),
        "values": list_column([np.full(n, 0.3) for n in lengths], np.float32),
    }
    return {"rows": rows, "column_arrays": arrays}


# ---------------------------------------------------------------- samples per spectrum


def test_spectrum_with_exactly_the_maximum_samples_is_accepted(tmp_path: Path) -> None:
    """WP-1.3d finding 6: MAX_SAMPLES_PER_SPECTRUM samples is the largest accepted spectrum."""
    kwargs = spectra([MAX_SAMPLES_PER_SPECTRUM, 50])
    (long, short) = list(open_collection(write_collection(tmp_path / "a.parquet", **kwargs)).rows())
    assert long.wavelengths.size == MAX_SAMPLES_PER_SPECTRUM
    assert short.wavelengths.size == 50


def test_one_sample_over_the_maximum_is_refused_naming_the_limit(tmp_path: Path) -> None:
    """WP-1.3d finding 6: one more sample is refused with rule 'limit', the file and the
    constant's name and value. Two rows, so the row group's total passes the metadata check
    and the per-list check on the decoded batch is the one that fires."""
    kwargs = spectra([MAX_SAMPLES_PER_SPECTRUM + 1, 50])
    err = refusal(write_collection(tmp_path / "long.parquet", **kwargs))
    assert err.rule == "limit"
    assert "long.parquet" in str(err)
    assert "MAX_SAMPLES_PER_SPECTRUM (100000)" in str(err)
    assert "has a list of 100001 samples" in str(err)


def test_a_single_long_spectrum_is_refused_from_the_metadata(tmp_path: Path) -> None:
    """WP-1.3d finding 6: with one spectrum in the group the Parquet metadata alone shows more
    samples than the limit allows for it, and the file is refused when it is opened,
    before any row is decoded."""
    kwargs = spectra([MAX_SAMPLES_PER_SPECTRUM + 1])
    path = write_collection(tmp_path / "a.parquet", **kwargs)
    with pytest.raises(CollectionFormatError) as info:
        open_collection(path)
    assert info.value.rule == "limit"
    assert "for 1 spectra, more than MAX_SAMPLES_PER_SPECTRUM" in str(info.value)


def test_values_over_the_limit_are_refused_as_a_limit_not_as_f9(tmp_path: Path) -> None:
    """WP-1.3d finding 6: the limit applies to ``values`` as well, and is reported before the
    length mismatch (F9) it also causes."""
    kwargs = spectra([50, 50])
    kwargs["column_arrays"]["values"] = list_column(
        [np.full(MAX_SAMPLES_PER_SPECTRUM + 1, 0.3), np.full(50, 0.3)], np.float32
    )
    err = refusal(write_collection(tmp_path / "a.parquet", **kwargs))
    assert err.rule == "limit"
    assert "'values'" in str(err)


def test_bandpass_over_the_limit_is_refused(tmp_path: Path) -> None:
    """WP-1.3d finding 6: ``bandpass_fwhm`` is read now, so it is limited like the axis."""
    footer = make_footer()
    footer["extensions"] = ["bandpass"]
    kwargs = spectra([50, 50])
    long = list_column([np.full(MAX_SAMPLES_PER_SPECTRUM + 1, 5.0), np.full(50, 5.0)], np.float32)
    err = refusal(
        write_collection(
            tmp_path / "a.parquet", footer=footer, extra_columns={"bandpass_fwhm": long}, **kwargs
        )
    )
    assert err.rule == "limit"
    assert "'bandpass_fwhm'" in str(err)


def test_the_limit_is_checked_before_the_samples_are_inspected(tmp_path: Path) -> None:
    """WP-1.3d finding 6: the length check comes first. The over-long axis here also holds a
    null element and is not monotonic; a reader that expanded the list before checking its
    length would report F8 instead of the limit."""
    n = MAX_SAMPLES_PER_SPECTRUM + 5
    axis = np.concatenate(([float(n)], np.arange(n - 1) + 1.0))
    kwargs = spectra([n, 50])
    flat = pa.array(np.concatenate([axis, 400.0 + np.arange(50)]).tolist())
    flat_with_null = pa.array([None, *flat.to_pylist()[1:]], pa.float64())
    offsets = pa.array([0, n, n + 50], pa.int32())
    kwargs["column_arrays"]["wavelengths"] = pa.ListArray.from_arrays(offsets, flat_with_null)
    err = refusal(write_collection(tmp_path / "a.parquet", **kwargs))
    assert err.rule == "limit"


def test_group_sample_total_limit_is_checked_from_the_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.3d finding 6: MAX_ROW_GROUP_SAMPLES bounds a row group's decoded axis. Lowered to
    100 here; the group holds 3 x 43 samples."""
    path = write_collection(tmp_path / "a.parquet")
    assert len(DEFAULT_AXIS_NM) * 3 > 100
    monkeypatch.setattr(collection_module, "MAX_ROW_GROUP_SAMPLES", 100)
    with pytest.raises(CollectionFormatError, match=r"MAX_ROW_GROUP_SAMPLES \(100\)") as info:
        open_collection(path)
    assert info.value.rule == "limit"
    monkeypatch.setattr(collection_module, "MAX_ROW_GROUP_SAMPLES", 3 * len(DEFAULT_AXIS_NM))
    assert len(list(open_collection(path).rows())) == 3  # exactly at the limit is fine


def test_per_spectrum_metadata_limit_uses_rows_times_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.3d finding 6: the metadata check allows MAX_SAMPLES_PER_SPECTRUM per row of the
    group: with the limit at 14 and three 43-sample rows, 129 > 42 is refused; at 43 it is fine."""
    path = write_collection(tmp_path / "a.parquet")
    monkeypatch.setattr(collection_module, "MAX_SAMPLES_PER_SPECTRUM", 14)
    with pytest.raises(CollectionFormatError, match="MAX_SAMPLES_PER_SPECTRUM"):
        open_collection(path)
    monkeypatch.setattr(collection_module, "MAX_SAMPLES_PER_SPECTRUM", len(DEFAULT_AXIS_NM))
    assert len(list(open_collection(path).rows())) == 3


# ---------------------------------------------------------------- string length


def test_string_of_exactly_the_maximum_bytes_is_accepted(tmp_path: Path) -> None:
    """WP-1.3d finding 6: MAX_STRING_BYTES bytes in ``name`` is accepted."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, name="n" * MAX_STRING_BYTES)])
    (row,) = open_collection(path).rows()
    assert len(row.name) == MAX_STRING_BYTES


def test_string_one_byte_over_the_maximum_is_refused_naming_the_limit(tmp_path: Path) -> None:
    """WP-1.3d finding 6: one byte more is refused, rule 'limit', with column, file and
    constant."""
    path = write_collection(
        tmp_path / "big.parquet", [make_row(0, name="n" * (MAX_STRING_BYTES + 1))]
    )
    err = refusal(path)
    assert err.rule == "limit"
    assert "'name'" in str(err)
    assert "big.parquet" in str(err)
    assert "MAX_STRING_BYTES (65536)" in str(err)


def test_string_limit_counts_bytes_not_characters(tmp_path: Path) -> None:
    """WP-1.3d finding 6: 32 769 two-byte characters are 65 538 bytes: refused, though the
    string has fewer than MAX_STRING_BYTES characters; 32 768 are accepted."""
    ok = write_collection(
        tmp_path / "ok.parquet", [make_row(0, name="é" * (MAX_STRING_BYTES // 2))]
    )
    assert len(list(open_collection(ok).rows())) == 1
    bad = write_collection(
        tmp_path / "bad.parquet", [make_row(0, name="é" * (MAX_STRING_BYTES // 2 + 1))]
    )
    assert refusal(bad).rule == "limit"


@pytest.mark.parametrize("column", ["material_name", "original_id", "license", "id"])
def test_every_core_string_column_is_limited(tmp_path: Path, column: str) -> None:
    """WP-1.3d finding 6: the limit is on every string field, not only ``name``."""
    value = "x" * (MAX_STRING_BYTES + 1)
    overrides = {column: f"synth:{value}" if column == "id" else value}
    path = write_collection(tmp_path / "a.parquet", [make_row(0, **overrides)])
    err = refusal(path)
    assert err.rule == "limit"
    assert f"'{column}'" in str(err)


def test_extra_and_string_list_elements_are_limited(tmp_path: Path) -> None:
    """WP-1.3d finding 6: ``extra`` and the elements of material_keywords and
    measurement_processing are string fields too."""
    big = "x" * (MAX_STRING_BYTES + 1)
    path = write_collection(
        tmp_path / "extra.parquet",
        [make_row(0)],
        extra_columns={"extra": pa.array([json.dumps({"k": big})])},
    )
    assert "'extra'" in str(refusal(path))
    footer = make_footer()
    footer["extensions"] = ["material", "measurement"]
    for column in ("material_keywords", "measurement_processing"):
        path = write_collection(
            tmp_path / f"{column}.parquet",
            [make_row(0)],
            footer=footer,
            extra_columns={column: pa.array([["ok", big]], pa.list_(pa.string()))},
        )
        err = refusal(path)
        assert err.rule == "limit"
        assert f"'{column}'" in str(err)


def test_large_string_columns_are_limited_too(tmp_path: Path) -> None:
    """WP-1.3d finding 6: the Arrow large_string variant is the same type (spec section 4) and
    the same limit."""
    path = write_collection(
        tmp_path / "a.parquet",
        [make_row(0, name="n" * (MAX_STRING_BYTES + 1))],
        column_types={"name": pa.large_string()},
    )
    assert refusal(path).rule == "limit"


def test_oversized_text_column_chunk_is_refused_from_the_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.3d finding 6: a text column chunk whose uncompressed size is over
    MAX_TEXT_CHUNK_BYTES is refused at open, before decoding (lowered to 100 bytes here)."""
    path = write_collection(tmp_path / "a.parquet")
    monkeypatch.setattr(collection_module, "MAX_TEXT_CHUNK_BYTES", 100)
    with pytest.raises(CollectionFormatError, match=r"MAX_TEXT_CHUNK_BYTES \(100\)") as info:
        open_collection(path)
    assert info.value.rule == "limit"


def test_oversized_footer_is_refused(tmp_path: Path) -> None:
    """WP-1.3d finding 6: a footer over MAX_FOOTER_BYTES is refused before it is parsed."""
    footer = make_footer(title="t" * MAX_FOOTER_BYTES)
    path = write_collection(tmp_path / "a.parquet", footer=footer)
    with pytest.raises(CollectionFormatError, match="MAX_FOOTER_BYTES") as info:
        open_collection(path)
    assert info.value.rule == "limit"


def test_footer_just_under_the_limit_is_accepted(tmp_path: Path) -> None:
    """WP-1.3d finding 6: the footer limit is a limit, not a ban on long titles."""
    footer = make_footer(title="t" * (MAX_FOOTER_BYTES - 1000))
    path = write_collection(tmp_path / "a.parquet", footer=footer)
    assert len(list(open_collection(path).rows())) == 3


# ---------------------------------------------------------------- measured memory


@pytest.fixture(scope="module")
def hostile(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Small files that would be expensive to read without the limits."""
    root = tmp_path_factory.mktemp("hostile")
    paths = {"warmup": write_collection(root / "warmup.parquet")}

    constant = np.full(5_000_000, 400.0)  # compresses to a few kB: dictionary + RLE
    paths["constant_axis"] = write_collection(
        root / "constant_axis.parquet",
        [make_row(0)],
        column_arrays={
            "wavelengths": list_column([constant], np.float64),
            "values": list_column([np.full(5_000_000, 0.3)], np.float32),
        },
    )
    del constant

    paths["long_spectrum"] = write_collection(
        root / "long_spectrum.parquet", **spectra([1_000_000])
    )
    paths["huge_name"] = write_collection(
        root / "huge_name.parquet", [make_row(0, name="x" * 30_000_000)]
    )
    paths["shared_name"] = write_collection(
        root / "shared_name.parquet", [make_row(i, name="y" * 1_200_000) for i in range(64)]
    )
    return paths


def probe(hostile: dict[str, Path], key: str) -> dict[str, Any]:
    """Read ``hostile[key]`` in a fresh interpreter (after a warm-up read) and return
    memprobe's report."""
    done = subprocess.run(
        [sys.executable, "-I", str(PROBE), str(hostile["warmup"]), str(hostile[key])],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    report: dict[str, Any] = json.loads(done.stdout)
    return report


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
@pytest.mark.parametrize(
    ("key", "limit_name"),
    [
        # 5 M constant samples in a 5 kB file (the finding's 50 M cost 2.4 GB): refused from the
        # metadata, the group total is over MAX_ROW_GROUP_SAMPLES.
        ("constant_axis", "MAX_ROW_GROUP_SAMPLES"),
        # one 1 M-sample spectrum (the finding's 20 M cost 4 GB): refused from the metadata.
        ("long_spectrum", "MAX_SAMPLES_PER_SPECTRUM"),
        # a 30 MB name (the finding's 500 MB cost 2-3 GB): refused from the metadata.
        ("huge_name", "MAX_TEXT_CHUNK_BYTES"),
        # 64 rows sharing one 1.2 MB name, dictionary-encoded: 77 MB if expanded per row;
        # refused from the decoded batch's dictionary without expanding it.
        ("shared_name", "MAX_STRING_BYTES"),
    ],
)
def test_hostile_small_file_is_refused_within_the_memory_budget(
    hostile: dict[str, Path], key: str, limit_name: str
) -> None:
    """WP-1.3d finding 6: a small file that would cost 70 to 250 MB to expand is refused, naming
    the limit, with a read that adds under 35 MB to the process's peak resident memory."""
    report = probe(hostile, key)
    assert report["outcome"].startswith("CollectionFormatError rule=limit"), report
    assert limit_name in report["outcome"], report
    assert key + ".parquet" in report["outcome"]
    assert report["delta_mb"] < BUDGET_MB, report


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_probe_reads_a_valid_file_fully(hostile: dict[str, Path]) -> None:
    """WP-1.3d finding 6: the probe itself works: a valid file reads all its rows (guards the
    refusal tests above against a probe that always reports an error)."""
    report = subprocess.run(
        [sys.executable, "-I", str(PROBE), str(hostile["warmup"]), str(hostile["warmup"])],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert json.loads(report.stdout)["outcome"] == "read 3 rows"


def test_string_list_expansion_bound_is_checked_from_the_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.3d finding 6: pyarrow cannot keep list elements as a dictionary, so a string-list
    column's possible expansion (elements x uncompressed bytes when dictionary-encoded) is
    bounded by MAX_LIST_EXPANSION_BYTES at open (lowered to 100 here)."""
    footer = make_footer()
    footer["extensions"] = ["measurement"]
    words = pa.array([["averaged"]] * 3, pa.list_(pa.string()))
    path = write_collection(
        tmp_path / "a.parquet", footer=footer, extra_columns={"measurement_processing": words}
    )
    assert len(list(open_collection(path).rows())) == 3
    monkeypatch.setattr(collection_module, "MAX_LIST_EXPANSION_BYTES", 100)
    with pytest.raises(CollectionFormatError, match=r"MAX_LIST_EXPANSION_BYTES \(100\)") as info:
        open_collection(path)
    assert info.value.rule == "limit"
