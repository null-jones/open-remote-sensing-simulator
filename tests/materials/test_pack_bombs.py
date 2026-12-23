"""WP-1.3j item 4: a list column is checked from the Parquet footer before it is decoded.

The reviewer's files: a 28.5 KB pack whose ``values`` cell held 25 million floats peaked at
545 MB before it was refused (also under ``TIGHT_PACK_LIMITS``), and a 12.5-million-item list in
another column cost 406 MB. The cause: Parquet records the *compressed* size of a row group, and a
dictionary or run-length encoded page of zeros is a few bytes on disk and a hundred megabytes
decoded; the loader checked the length of a list after decoding it. The fix reads each column
chunk's ``num_values`` (the decoded slot count) from the footer.

The files here are scaled down (8 million floats, 4 million list items) so that a regression costs
about 100 MB, and each is measured in a subprocess (``loadprobe.py``; ``ru_maxrss`` after a warm-up
load, bytes on macOS and kilobytes on Linux).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from packfile import read_parts, with_column, write_parts
from packkit import GRID, direct_pack

from orss.errors import MaterialPackFormatError, PackLimitError
from orss.errors import MaterialPackFormatError as FormatError
from orss.materials import DEFAULT_PACK_LIMITS, TIGHT_PACK_LIMITS, MaterialPack
from orss.materials._pack_schema import CURRENT
from orss.materials._parquet_footer import read_row_group_sizes

PROBE = Path(__file__).parent / "loadprobe.py"
LIST_COLUMNS = [kind.column for kind in CURRENT.leaf_kinds if kind.shape == "list"]


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return direct_pack(4, GRID).save(tmp_path_factory.mktemp("bombbase") / "base.parquet")


def bomb(base: Path, target: Path, column: str, items: int) -> Path:
    """``base`` with one spectrum whose ``column`` holds ``items`` zeros (or ``"a"``)."""
    parts = read_parts(base)
    table = parts.spectra.slice(0, 1)
    item_type = table.schema.field(column).type.value_type
    flat = (
        pa.array(["a"] * items, item_type)
        if pa.types.is_string(item_type)
        else pa.array(np.zeros(items), item_type)
    )
    column_array = pa.ListArray.from_arrays(pa.array([0, items], pa.int32()), flat)
    parts.spectra = with_column(table, column, column_array)
    return write_parts(parts, target)


def probe(warmup: Path, target: Path, limits: str) -> dict[str, Any]:
    run = subprocess.run(
        [sys.executable, str(PROBE), str(warmup), str(target), limits],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    report: dict[str, Any] = json.loads(run.stdout.strip().splitlines()[-1])
    return report


def no_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a row group was read before the list length was checked")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", forbidden)


def test_the_footer_sizes_are_the_ones_pyarrow_reports_for_a_valid_file(base: Path) -> None:
    """Item 4: the small Thrift reader gives, for every column chunk of every row group, the same
    number of values and uncompressed size as pyarrow does on a valid file (the oracle: pyarrow's
    own metadata objects, which are safe to build for a file that is not corrupted)."""
    data = base.read_bytes()
    length = int.from_bytes(data[-8:-4], "little")
    sizes = read_row_group_sizes(data[-8 - length : -8])
    md = pq.ParquetFile(base).metadata
    assert len(sizes) == md.num_row_groups == 3
    for index, group in enumerate(sizes):
        assert group.num_rows == md.row_group(index).num_rows
        assert len(group.chunks) == md.num_columns
        for column, chunk in enumerate(group.chunks):
            theirs = md.row_group(index).column(column)
            assert chunk.num_values == theirs.num_values
            assert chunk.total_uncompressed_size == theirs.total_uncompressed_size


@pytest.mark.parametrize(
    "limits", [DEFAULT_PACK_LIMITS, TIGHT_PACK_LIMITS], ids=["default", "tight"]
)
@pytest.mark.parametrize("column", LIST_COLUMNS)
def test_every_list_column_is_refused_from_the_footer_before_any_page_is_read(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, column: str, limits: Any
) -> None:
    """Item 4: a list of 6,000 items in any list column (more than the default limit of 5,000 and
    the tight limit of 256) is refused as ``max_list_length``, naming the column, with no data
    page read: under both presets, for each of the 13 list columns, strings and numbers."""
    assert len(LIST_COLUMNS) == 13
    path = bomb(base, tmp_path / "b.parquet", column, 6_000)
    no_decoding(monkeypatch)
    with pytest.raises(PackLimitError, match=column) as caught:
        MaterialPack.load(path, limits=limits)
    assert caught.value.limit == "max_list_length"
    assert caught.value.value >= 6_000
    assert caught.value.bound < caught.value.value


def test_a_values_cell_of_the_wrong_length_is_refused_from_the_footer(
    base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 4: the spectrum column must decode to exactly rows x grid points items: a cell of 10x
    the grid is refused without reading a page, naming the grid."""
    path = bomb(base, tmp_path / "v.parquet", "values", GRID.size * 10)
    no_decoding(monkeypatch)
    with pytest.raises(MaterialPackFormatError, match="values length differs from the grid"):
        MaterialPack.load(path, limits=TIGHT_PACK_LIMITS)


@pytest.fixture(scope="module")
def warmup(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return direct_pack(4, GRID).save(tmp_path_factory.mktemp("bombwarm") / "warm.parquet")


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
@pytest.mark.parametrize(
    ("column", "items", "limits"),
    [
        ("values", 8_000_000, "tight"),
        pytest.param("values", 8_000_000, "{}", marks=pytest.mark.exhaustive),
        pytest.param("missing_low_nm", 4_000_000, "tight", marks=pytest.mark.exhaustive),
        pytest.param("license_basis", 4_000_000, "{}", marks=pytest.mark.exhaustive),
        pytest.param("clip_sign", 4_000_000, "tight", marks=pytest.mark.exhaustive),
    ],
)
def test_the_reviewers_bombs_cost_a_few_megabytes_to_refuse(
    warmup: Path, tmp_path: Path, column: str, items: int, limits: str
) -> None:
    """Item 4 (the reviewer's 25-million-float ``values`` cell and 12.5-million-item list, scaled
    to 8 and 4 million): refused, under the tight and the default preset, adding under 15 MB of
    peak memory. Before the fix the same files added 44 to 108 MB (the reviewer's full-size files
    added 425 MB and 285 MB, peaks of 545 and 406 MB; after the fix 0.4 MB), so the bound is not
    vacuous.
    (Bound 15 MB: measured 0.4 MB.)"""
    path = bomb(warmup, tmp_path / "bomb.parquet", column, items)
    assert path.stat().st_size < 400_000
    report = probe(warmup, path, limits)
    assert report["outcome"] in {"PackLimitError"} or "values length differs" in report["outcome"]
    assert report["delta_mb"] < 15


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
@pytest.mark.slow
@pytest.mark.parametrize("column", LIST_COLUMNS)
def test_every_list_column_bomb_costs_a_few_megabytes_to_refuse(
    warmup: Path, tmp_path: Path, column: str
) -> None:
    """Item 4: the memory bound of the previous test for every list column, under the default
    preset (4 million items each)."""
    path = bomb(warmup, tmp_path / "bomb.parquet", column, 4_000_000)
    report = probe(warmup, path, "{}")
    assert report["outcome"] == "PackLimitError"
    assert report["limit"] == "max_list_length"
    assert report["delta_mb"] < 15


def test_a_footer_that_is_not_thrift_is_a_pack_format_error(base: Path, tmp_path: Path) -> None:
    """Item 4: the footer reader raises the package's error for a footer it cannot read (here the
    Thrift bytes are replaced by noise of the same length and the length word is kept)."""
    data = bytearray(base.read_bytes())
    length = int.from_bytes(data[-8:-4], "little")
    with pytest.raises(FormatError):
        read_row_group_sizes(bytes(b"\xff" * length))
    with pytest.raises(FormatError):
        read_row_group_sizes(bytes(data[-8 - length : -8 - length + 40]))
