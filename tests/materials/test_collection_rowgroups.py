"""WP-1.3i item 3: the collection reader reads one row group at a time, checks the Parquet
footer length before parsing it, and caps the rows of a file.

Memory is measured in a subprocess (``memprobe.py``: ``ru_maxrss``, bytes on macOS and kilobytes
on Linux, as a delta after a warm-up read). Scaled from the reviewer's files (a 13 MB file whose
batch of 256 rows over several row groups reached 1.06 GB): here 256 rows in 128 row groups of
2 rows, each row 90 000 constant samples (a few hundred kB on disk, 12 bytes per sample once
decoded). Measured on macOS arm64, delta of ``ru_maxrss`` after a warm-up read: 844 MB
before the change (the batch spans the groups), 12 MB after. A 30 MB footer: 687 MB before,
8 MB after; 300 000 tiny rows: 341 MB and 8.4 s before, 6 MB and 0.5 s after.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from synthetic import make_row, write_collection
from test_collection_limits import list_column

from orss.errors import CollectionFormatError
from orss.materials import collection as collection_module
from orss.materials.collection import (
    MAX_PARQUET_FOOTER_BYTES,
    MAX_ROWS_PER_FILE,
    open_collection,
)

PROBE = Path(__file__).with_name("memprobe.py")
#: Measured delta now 12 MB, before the change 844 MB; 60 MB is five times the one and a
#: fourteenth of the other.
BUDGET_MB = 60.0


def _rewrite_with_groups(path: Path, rows_per_group: int) -> Path:
    table = pq.read_table(path)
    pq.write_table(table, path, row_group_size=rows_per_group)
    return path


def test_batches_never_span_row_groups_and_all_rows_are_read(tmp_path: Path) -> None:
    """Item 3: a file in many small row groups yields the same rows, in the same order, as the
    same file in one group (the reader no longer lets a batch run across groups)."""
    rows = [make_row(i) for i in range(10)]
    one = write_collection(tmp_path / "one.parquet", rows)
    many = _rewrite_with_groups(write_collection(tmp_path / "many.parquet", rows), 3)
    assert pq.ParquetFile(many).metadata.num_row_groups == 4
    assert [r.id for r in open_collection(many).rows()] == [
        r.id for r in open_collection(one).rows()
    ]


def test_each_batch_comes_from_one_row_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 3: every call to ``iter_batches`` names exactly one row group (a mutant that reads
    the whole file in one call reads batches across groups)."""
    path = _rewrite_with_groups(
        write_collection(tmp_path / "a.parquet", [make_row(i) for i in range(7)]), 2
    )
    source = open_collection(path)
    seen: list[Any] = []
    real = source._parquet.iter_batches

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("row_groups"))
        return real(*args, **kwargs)

    monkeypatch.setattr(source._parquet, "iter_batches", spy)
    assert len(list(source.rows())) == 7
    assert seen == [[0], [1], [2], [3]]


@pytest.fixture(scope="module")
def groups_bomb(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("groups")
    n_rows, samples = 256, 90_000
    axis = list_column([np.full(samples, 400.0)] * n_rows, np.float64)
    values = list_column([np.full(samples, 0.3)] * n_rows, np.float32)
    rows = [make_row(i) for i in range(n_rows)]
    bomb = write_collection(
        root / "bomb.parquet", rows, column_arrays={"wavelengths": axis, "values": values}
    )
    _rewrite_with_groups(bomb, 2)
    return {"warmup": write_collection(root / "warmup.parquet"), "bomb": bomb}


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_256_rows_over_many_row_groups_stay_within_one_group_of_memory(
    groups_bomb: dict[str, Path],
) -> None:
    """Item 3: peak memory is bounded by one row group, not by a batch of 256 rows (844 MB
    measured here before the change). The probe refuses the file for its constant
    axis (a conformance rule, not a limit) after decoding the first group."""
    done = subprocess.run(
        [sys.executable, "-I", str(PROBE), str(groups_bomb["warmup"]), str(groups_bomb["bomb"])],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    report = json.loads(done.stdout)
    assert report["outcome"].startswith("CollectionFormatError"), report
    assert "rule=limit" not in report["outcome"], report
    assert report["delta_mb"] < BUDGET_MB, report


# ------------------------------------------------------------------------ footer length


def _footer_length(path: Path) -> int:
    return int.from_bytes(path.read_bytes()[-8:-4], "little")


def test_footer_length_is_checked_before_the_footer_is_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 3: a footer of exactly ``MAX_PARQUET_FOOTER_BYTES`` is accepted and one byte more
    is refused, naming the constant, and before pyarrow is asked to parse it."""
    path = write_collection(tmp_path / "a.parquet", extra_metadata={b"pad": b"z" * 50_000})
    length = _footer_length(path)
    parsed: list[Path] = []
    real = pq.ParquetFile

    def spy(p: Any, *args: Any, **kwargs: Any) -> Any:
        parsed.append(p)
        return real(p, *args, **kwargs)

    monkeypatch.setattr(collection_module.pq, "ParquetFile", spy)
    monkeypatch.setattr(collection_module, "MAX_PARQUET_FOOTER_BYTES", length)
    assert len(list(open_collection(path).rows())) == 3
    parsed.clear()
    monkeypatch.setattr(collection_module, "MAX_PARQUET_FOOTER_BYTES", length - 1)
    with pytest.raises(CollectionFormatError, match="MAX_PARQUET_FOOTER_BYTES") as info:
        open_collection(path)
    assert info.value.rule == "limit"
    assert f"{length} bytes" in str(info.value)
    assert parsed == []


def test_default_footer_limit_is_24_mib() -> None:
    """Item 3: the documented default (39 times the largest footer in v0.3.0, 645 694 bytes)."""
    assert MAX_PARQUET_FOOTER_BYTES == 24 * 2**20


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_a_large_footer_is_refused_with_a_small_memory_cost(tmp_path: Path) -> None:
    """Item 3 (scaled): a 25 MiB footer is refused from its length word; the read adds under
    35 MB (parsing it first costs a multiple of its size)."""
    path = write_collection(tmp_path / "big.parquet", extra_metadata={b"pad": b"z" * (25 * 2**20)})
    warm = write_collection(tmp_path / "warm.parquet")
    done = subprocess.run(
        [sys.executable, "-I", str(PROBE), str(warm), str(path)],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    report = json.loads(done.stdout)
    assert "rule=limit" in report["outcome"], report
    assert "MAX_PARQUET_FOOTER_BYTES" in report["outcome"], report
    assert report["delta_mb"] < 35.0, report


@pytest.mark.parametrize("tail", [b"", b"PAR", b"xxxxxxxxxxxx", b"\xff\xff\xff\xffPAR1"])
def test_a_file_without_a_parquet_tail_is_a_format_error(tmp_path: Path, tail: bytes) -> None:
    """Item 3: truncated or garbage files stay an F1 error (the length check must not crash)."""
    path = tmp_path / "x.parquet"
    path.write_bytes(tail)
    with pytest.raises(CollectionFormatError) as info:
        open_collection(path)
    assert info.value.rule in {"F1", "limit"}


# ---------------------------------------------------------------------------- row cap


def test_row_cap_is_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 3: exactly ``MAX_ROWS_PER_FILE`` rows are accepted, one more is refused at open
    (from the metadata) naming the constant."""
    monkeypatch.setattr(collection_module, "MAX_ROWS_PER_FILE", 5)
    ok = write_collection(tmp_path / "ok.parquet", [make_row(i) for i in range(5)])
    assert len(list(open_collection(ok).rows())) == 5
    over = write_collection(tmp_path / "over.parquet", [make_row(i) for i in range(6)])
    with pytest.raises(CollectionFormatError, match=r"MAX_ROWS_PER_FILE \(5\)") as info:
        open_collection(over)
    assert info.value.rule == "limit"
    assert "6 rows" in str(info.value)


def test_default_row_cap_leaves_room_over_the_release() -> None:
    """Item 3: 250 000 rows is 10 times the largest file of the v0.3.0 release (23 761)."""
    assert MAX_ROWS_PER_FILE == 250_000
