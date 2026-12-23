"""WP-1.7i item 11: tests for the mutants the re-review found alive. Each docstring names the
mutation it kills."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
from tests.io.conftest import make_product
from tests.io.test_zarr_hardening import BYTES, ZSTD, edit_json, zstd_frame

import orss.io._fs as fs
from orss.errors import (
    CompressedChunkError,
    CorruptProductError,
    TargetExistsError,
    UnsafePathError,
    UnsupportedCodecError,
)
from orss.io import read_zarr, write_zarr
from orss.io.zarr_io import check_zstd_frame


def test_a_fifo_swapped_in_as_a_chunk_is_refused_within_a_timeout(tmp_path: Path) -> None:
    """Mutant: the chunk open drops O_NONBLOCK. A FIFO put in place of a chunk after the store
    was opened must raise UnsafePathError at once; with a blocking open the read hangs forever,
    so the read runs in a thread that is given 10 s (and is released if it hangs, so the test
    fails instead of stalling)."""
    store = write_zarr(make_product(), tmp_path, "s.zarr")
    opened = read_zarr(store)
    chunk = store / "labels" / "c" / "0" / "0"
    chunk.unlink()
    if not hasattr(os, "mkfifo"):
        pytest.skip("Windows has no FIFOs")
    os.mkfifo(chunk)
    outcome: list[BaseException | str] = []

    def read() -> None:
        try:
            opened["labels"][...]
            outcome.append("read")
        except BaseException as exc:
            outcome.append(exc)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(10)
    if thread.is_alive():  # release a blocked open, then fail
        descriptor = os.open(chunk, os.O_RDWR)
        os.close(descriptor)
        thread.join(5)
        pytest.fail("reading a FIFO as a chunk hung (the open blocks without O_NONBLOCK)")
    assert len(outcome) == 1
    assert type(outcome[0]) is UnsafePathError, outcome


@pytest.mark.parametrize("dictionary_flag", [1, 2, 3])
def test_every_zstd_dictionary_id_size_is_refused(dictionary_flag: int) -> None:
    """Mutant: the dictionary check looks at one bit only (``descriptor & 1``). Dictionary-ID
    flag 2 (a 2-byte dictionary id) and 3 (4 bytes) are refused as CompressedChunkError, like 1."""
    frame = bytearray(zstd_frame([120], 120))
    frame[4] |= dictionary_flag
    with pytest.raises(CompressedChunkError, match="dictionary") as caught:
        check_zstd_frame(bytes(frame), 120, "t")
    assert type(caught.value) is CompressedChunkError


@pytest.mark.parametrize(
    "codecs",
    [
        [{"name": "bytes", "configuration": {"endian": "big"}}, ZSTD, {"name": "crc32c"}],
        [
            BYTES,
            {"name": "zstd", "configuration": {"level": 3, "checksum": True}},
            {"name": "crc32c"},
        ],
    ],
    ids=["big-endian", "zstd-checksum"],
)
def test_big_endian_and_checksummed_chains_are_exactly_unsupported_codec(
    tmp_path: Path, codecs: Any
) -> None:
    """Mutant: the chain-equality refusal raises CorruptProductError instead. A big-endian
    bytes codec or a zstd checksum is a codec the reader does not support:
    exactly UnsupportedCodecError."""
    store = write_zarr(make_product(), tmp_path, "s.zarr")
    edit_json(store / "labels" / "zarr.json", lambda d: d.update(codecs=codecs))
    with pytest.raises(UnsupportedCodecError) as caught:
        read_zarr(store)
    assert type(caught.value) is UnsupportedCodecError


def test_loser_of_concurrent_directory_commit(tmp_path: Path) -> None:
    """Mutant: the loser of two non-overwriting commits gets another class. Writer B builds its
    product; while it is open, writer A commits the same name. B's commit finds a non-empty
    directory there: exactly TargetExistsError (not a subclass, not ProductWriteError), nothing
    of B is left, and A's product is intact."""

    def lose() -> None:
        with fs.atomic_directory(tmp_path, "t", overwrite=False) as mine:
            (mine / "who").write_text("B")
            with fs.atomic_directory(tmp_path, "t", overwrite=False) as theirs:
                (theirs / "who").write_text("A")

    with pytest.raises(TargetExistsError) as caught:
        lose()
    assert type(caught.value) is TargetExistsError
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]
    assert (tmp_path / "t" / "who").read_text() == "A"


def test_loser_of_concurrent_file_commit(tmp_path: Path) -> None:
    """Same mutant for files (two file writers): the hard-link commit loses to a file created
    meanwhile with exactly TargetExistsError, and the winner's file is untouched."""

    def lose() -> None:
        with fs.atomic_file(tmp_path, "f.png", overwrite=False) as handle:
            handle.write(b"B")
            (tmp_path / "f.png").write_bytes(b"A")

    with pytest.raises(TargetExistsError) as caught:
        lose()
    assert type(caught.value) is TargetExistsError
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.png"]
    assert (tmp_path / "f.png").read_bytes() == b"A"


@pytest.mark.parametrize("where", ["labels/c", "labels/c/0"])
def test_a_nested_zarr_json_below_c_is_corrupt(tmp_path: Path, where: str) -> None:
    """Mutant: the nested-zarr.json rule is dropped or narrowed. A zarr.json anywhere below a
    layer's c/ directory is CorruptProductError, with a message about nested Zarr nodes (not the
    generic chunk-count one)."""
    store = write_zarr(make_product(), tmp_path, "s.zarr")
    (store / where / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))
    with pytest.raises(CorruptProductError, match="nested Zarr nodes") as caught:
        read_zarr(store)
    assert type(caught.value) is CorruptProductError


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_a_chunk_renamed_to_a_non_chunk_name_is_refused_at_open(tmp_path: Path, kind: str) -> None:
    """Mutant (found by mutation): the chunk-name rule in the reader's walk is dropped. A chunk
    file renamed to a name that is not an integer keeps the count of files right, so only the
    name rule refuses it at open (otherwise the store opens and the read finds the chunk
    'missing'); the same for a chunk-key directory (``c/0`` renamed ``c/x``)."""
    store = write_zarr(make_product(), tmp_path, "s.zarr")
    if kind == "file":
        (store / "labels" / "c" / "0" / "0").rename(store / "labels" / "c" / "0" / "x")
        match = "not a chunk file"
    else:
        (store / "labels" / "c" / "0").rename(store / "labels" / "c" / "x")
        match = "not a chunk key"
    with pytest.raises(CorruptProductError, match=match):
        read_zarr(store)
