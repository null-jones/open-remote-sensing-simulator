"""Hardening of the Zarr reader (WP-1.7e): each test names the finding it closes.

Hostile stores are built in ``tmp_path`` by writing a valid product with the ORSS writer and
editing files. Nothing large is written: memory tests use declared sizes of a few tens of MiB
and run the read in a subprocess.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import google_crc32c
import numcodecs
import numpy as np
import pytest
import zarr
from tests.io.conftest import make_product, make_provenance

import orss.io.zarr_io as zio
from orss.errors import (
    CompressedChunkError,
    CorruptProductError,
    LimitExceededError,
    MissingChunkError,
    StoreChangedError,
    TruncatedDataError,
    UnknownMetadataKeyError,
    UnsafePathError,
    UnsupportedCodecError,
    UnsupportedProductError,
)
from orss.io import BandTable, Layer, Product, ReadLimits
from orss.io.zarr_io import check_zstd_frame, read_zarr, write_zarr

MIB = 2**20


def edit_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """The standard 3-layer product with 4 x 4 chunks (several chunks per layer)."""
    return write_zarr(make_product(), tmp_path, "s.zarr", chunk_side=4)


def other_product() -> Product:
    """A product with the same layer names and shapes as make_product but other values and
    another provenance (what an attacker would swap in)."""
    table = BandTable(
        450.0 + 100.0 * np.arange(4), np.full(4, 10.0), tuple(f"b{i}" for i in range(4))
    )
    return Product(
        (
            Layer(
                "radiance",
                np.full((6, 5, 4), 7.0, np.float32),
                "radiance",
                "W m-2 sr-1 nm-1",
                table,
            ),
            Layer(
                "dn", np.full((6, 5, 4), 9, np.uint16), "digital_number", "DN", table, nodata=4095
            ),
            Layer("labels", np.full((6, 5), 3, np.int32), "mask", "1", nodata=-1),
        ),
        make_provenance(seed=999),
    )


# ------------------------------------------------------------------ B1: consolidated metadata


def test_b1_consolidated_metadata_in_group_is_refused(store: Path) -> None:
    """B1: a group zarr.json with a consolidated_metadata block is refused by name (zarr would
    otherwise use it instead of the documents ORSS validated)."""
    layer = json.loads((store / "labels" / "zarr.json").read_text())
    layer["chunk_grid"]["configuration"]["chunk_shape"] = [
        6,
        5,
    ]  # what the attacker wants zarr to use
    edit_json(
        store / "zarr.json",
        lambda d: d.update(
            consolidated_metadata={
                "kind": "inline",
                "must_understand": False,
                "metadata": {"labels": layer},
            }
        ),
    )
    with pytest.raises(UnknownMetadataKeyError, match="consolidated_metadata"):
        read_zarr(store)


def test_b1_consolidated_metadata_in_array_document_is_refused(store: Path) -> None:
    """B1: the key is refused in an array document too."""
    edit_json(store / "labels" / "zarr.json", lambda d: d.update(consolidated_metadata={}))
    with pytest.raises(UnknownMetadataKeyError, match="consolidated_metadata"):
        read_zarr(store)


@pytest.mark.parametrize(
    ("document", "key", "value"),
    [
        ("zarr.json", "extra", 1),
        ("labels/zarr.json", "extra", 1),
        ("labels/zarr.json", "storage_transformers_x", []),
        ("labels/zarr.json", "attributes", {"orss_layer": None, "extra": 1}),
    ],
)
def test_b1_unknown_metadata_keys_are_refused_naming_the_key(
    store: Path, document: str, key: str, value: Any
) -> None:
    """B1/M7: any key outside the allow-list, in a group or array document or in the array's
    attributes, is refused with an error that names it."""
    if key == "attributes":
        edit_json(store / document, lambda d: d["attributes"].update(extra=1))
        name = "extra"
    else:
        edit_json(store / document, lambda d: d.update({key: value}))
        name = key
    with pytest.raises(UnknownMetadataKeyError, match=name):
        read_zarr(store)


def test_b1_unknown_key_in_chunk_grid_is_refused(store: Path) -> None:
    """B1: allow-list applies inside chunk_grid and its configuration."""
    edit_json(store / "labels" / "zarr.json", lambda d: d["chunk_grid"].update(extra=1))
    with pytest.raises(UnknownMetadataKeyError, match="extra"):
        read_zarr(store)
    edit_json(store / "labels" / "zarr.json", lambda d: d["chunk_grid"].pop("extra"))
    edit_json(
        store / "labels" / "zarr.json", lambda d: d["chunk_grid"]["configuration"].update(extra=1)
    )
    with pytest.raises(UnknownMetadataKeyError, match="extra"):
        read_zarr(store)


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        (
            lambda d: d.update(
                chunk_key_encoding={"name": "v2", "configuration": {"separator": "."}}
            ),
            "chunk_key_encoding",
        ),
        (lambda d: d.update(storage_transformers=[{"name": "x"}]), "storage_transformers"),
        (lambda d: d.update(dimension_names=["a", "b"]), "dimension_names"),
        (lambda d: d.update(fill_value=5), "fill_value must be"),
        (lambda d: d.update(fill_value=True), "fill_value must be"),
    ],
)
def test_b1_array_values_outside_the_allow_list_are_refused(
    store: Path, change: Callable[[dict[str, Any]], None], fragment: str
) -> None:
    """B1: values (not only keys) of chunk_key_encoding, storage_transformers, dimension_names
    and fill_value must be what the writer produces; the refusal comes from ORSS's own
    validation (named in the message), not only from the later comparison with Zarr's view."""
    edit_json(store / "labels" / "zarr.json", change)
    with pytest.raises((UnsupportedProductError, CorruptProductError), match=fragment):
        read_zarr(store)


def test_b1_open_never_uses_the_zarr_group(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1(b): the open goes through arrays on the guarded store; zarr.open_group (which is
    what consults consolidated metadata) is never called."""

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("zarr.open_group must not be used")

    monkeypatch.setattr(zarr, "open_group", boom)
    assert read_zarr(store).names == ("radiance", "dn", "labels")


def _foreign_array(tmp_path: Path, store: Path, **overrides: Any) -> Any:
    """A zarr array like the 'labels' layer of ``store`` except for ``overrides``."""
    doc = json.loads((store / "labels" / "zarr.json").read_text())
    args: dict[str, Any] = {
        "shape": (6, 5),
        "chunks": (4, 4),
        "dtype": "int32",
        "serializer": zarr.codecs.BytesCodec(endian="little"),
        "compressors": (zarr.codecs.ZstdCodec(level=3), zarr.codecs.Crc32cCodec()),
        "fill_value": -1,
        "attributes": doc["attributes"],
        "dimension_names": ("row", "col"),
    }
    args.update(overrides)
    target = tmp_path / f"foreign{len(list(tmp_path.iterdir()))}.zarr"
    return zarr.create_array(store=target, zarr_format=3, filters=(), **args)


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"shape": (6, 6)}, "shape"),
        ({"dtype": "int64"}, "dtype"),
        ({"chunks": (3, 3)}, "chunk grid"),
        (
            {"compressors": (zarr.codecs.ZstdCodec(level=4), zarr.codecs.Crc32cCodec())},
            "codec chain",
        ),
        ({"fill_value": 0}, "fill value"),
        ({"dimension_names": ("a", "b")}, "dimension names"),
        ({"attributes": {"orss_layer": {}}}, "attributes"),
    ],
)
def test_b1_metadata_held_by_zarr_must_equal_what_orss_validated(
    store: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
    fragment: str,
) -> None:
    """B1(c): after opening, if the array zarr holds differs from the parsed and validated
    metadata in shape, dtype, chunk grid, codecs, fill value, dimension names or attributes,
    the open is refused naming the difference."""
    foreign = _foreign_array(tmp_path, store, **overrides)
    original = zio._open_array

    def fake(guarded: Any, name: str) -> Any:
        return foreign if name == "labels" else original(guarded, name)

    monkeypatch.setattr(zio, "_open_array", fake)
    with pytest.raises(CorruptProductError, match=fragment):
        read_zarr(store)


def test_b1_sharded_array_held_by_zarr_is_refused(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1(c)/B2: a sharded array with the same shape, dtype and outer chunks is still refused."""
    foreign = _foreign_array(tmp_path, store, shards=(4, 4), chunks=(2, 2), compressors=None)
    original = zio._open_array
    monkeypatch.setattr(
        zio, "_open_array", lambda g, n: foreign if n == "labels" else original(g, n)
    )
    with pytest.raises(CorruptProductError, match=r"chunk grid|codec"):
        read_zarr(store)


# ------------------------------------------------------------------ B2: codecs and frames

SHARDING = [
    {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [2, 2],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_codecs": [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "crc32c"},
            ],
            "index_location": "end",
        },
    }
]
BYTES = {"name": "bytes", "configuration": {"endian": "little"}}
ZSTD = {"name": "zstd", "configuration": {"level": 3, "checksum": False}}


@pytest.mark.parametrize(
    "codecs",
    [
        SHARDING,
        [BYTES, ZSTD],
        [BYTES, {"name": "gzip", "configuration": {"level": 1}}, {"name": "crc32c"}],
        [ZSTD, BYTES, {"name": "crc32c"}],
        [BYTES, ZSTD, {"name": "crc32c"}, {"name": "crc32c"}],
        [{"name": "bytes", "configuration": {"endian": "big"}}, ZSTD, {"name": "crc32c"}],
        [
            BYTES,
            {"name": "zstd", "configuration": {"level": 3, "checksum": True}},
            {"name": "crc32c"},
        ],
        [
            {"name": "transpose", "configuration": {"order": [1, 0]}},
            BYTES,
            ZSTD,
            {"name": "crc32c"},
        ],
        "bytes",
        [],
    ],
)
def test_b2_codec_chain_other_than_the_writers_is_refused(store: Path, codecs: Any) -> None:
    """B2(a): only bytes -> zstd -> crc32c (as the writer produces) is accepted; sharding
    and everything else raises a codec/metadata error."""
    edit_json(store / "labels" / "zarr.json", lambda d: d.update(codecs=codecs))
    with pytest.raises((UnsupportedCodecError, CorruptProductError)) as info:
        read_zarr(store)
    if isinstance(codecs, list) and codecs == SHARDING:
        assert isinstance(info.value, UnsupportedCodecError)
        assert "sharding_indexed" in str(info.value)


@pytest.mark.parametrize("level", [0, 23, -1, True, 3.0, "3", None])
def test_b2_zstd_level_must_be_an_int_from_1_to_22(store: Path, level: Any) -> None:
    """B2(a): the zstd level is validated (type and range)."""
    codecs = [
        BYTES,
        {"name": "zstd", "configuration": {"level": level, "checksum": False}},
        {"name": "crc32c"},
    ]
    edit_json(store / "labels" / "zarr.json", lambda d: d.update(codecs=codecs))
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_b2_other_zstd_level_in_range_is_accepted_when_consistent(store: Path) -> None:
    """B2(a): a level other than 3 within 1..22 is accepted if zarr agrees (decoding does not
    depend on the level); a positive control that the chain check is not simply 'level 3'."""
    codecs = [
        BYTES,
        {"name": "zstd", "configuration": {"level": 7, "checksum": False}},
        {"name": "crc32c"},
    ]
    edit_json(store / "labels" / "zarr.json", lambda d: d.update(codecs=codecs))
    assert read_zarr(store)["labels"][...].shape == (6, 5)


def zstd_frame(
    blocks: list[int], declared: int | None, *, checksum: bool = False, window: int = 0x58
) -> bytes:
    """A zstd frame of RLE blocks (one byte of payload each, regenerating ``blocks[i]`` zero
    bytes); ``declared`` is the content size field (None: absent). RFC 8878 section 3.1.1."""
    descriptor = (3 << 6 if declared is not None else 0) | (4 if checksum else 0)
    out = [struct.pack("<I", 0xFD2FB528), bytes([descriptor, window])]
    if declared is not None:
        out.append(struct.pack("<Q", declared))
    for index, size in enumerate(blocks):
        last = 1 if index == len(blocks) - 1 else 0
        out.append(struct.pack("<I", last | (1 << 1) | (size << 3))[:3] + b"\x00")
    if checksum:
        out.append(b"\x00\x00\x00\x00")
    return b"".join(out)


def with_crc(payload: bytes) -> bytes:
    return payload + struct.pack("<I", google_crc32c.value(payload))


def test_b2_frame_builder_makes_frames_zstd_accepts() -> None:
    """Positive control for the tests below: the builder's frames decode with numcodecs, and
    check_zstd_frame accepts the sized single frame."""
    frame = zstd_frame([100, 20], 120)
    assert numcodecs.Zstd().decode(frame) == b"\x00" * 120
    check_zstd_frame(frame, 120, "t")


def test_b2_real_writer_chunks_pass_the_frame_check(store: Path) -> None:
    """B2: every chunk the ORSS writer produces passes (edge chunks are stored full-size)."""
    for name, decoded in (
        ("labels", 4 * 4 * 4),
        ("dn", 4 * 4 * 4 * 2),
        ("radiance", 4 * 4 * 4 * 4),
    ):
        for chunk in (store / name / "c").rglob("*"):
            if chunk.is_file():
                check_zstd_frame(chunk.read_bytes()[:-4], decoded, str(chunk))


@pytest.mark.parametrize(
    ("data", "decoded", "fragment"),
    [
        (zstd_frame([100, 20], 121), 120, "declares 121"),
        (zstd_frame([2**17] * 8, 8 * 2**17), 120, "declares"),
        (zstd_frame([100, 20], None), 120, "does not declare"),
        (zstd_frame([120], 120) + zstd_frame([120], 120), 120, "follow the first"),
        (zstd_frame([120], 120) + b"\x00", 120, "follow the first"),
        (struct.pack("<II", 0x184D2A50, 4) + b"abcd" + zstd_frame([120], 120), 120, "skippable"),
        (b"\x00" * 40, 120, "magic"),
        (zstd_frame([120], 120)[:-2], 120, "truncated"),
        (zstd_frame([120], 120)[:8], 120, "truncated"),
        (zstd_frame([100, 20], 120)[:-4], 120, "truncated"),
        (zstd_frame([200_000, 1], 200_001), 200_001, "exceeds"),
        (zstd_frame([100, 100], 120), 120, "more than the declared"),
        (zstd_frame([1] * 40, 40), 40, "more than 4 blocks"),
        (zstd_frame([120], 120, checksum=True)[:-1], 120, "truncated|follow"),
    ],
)
def test_b2_frames_that_are_not_one_sized_frame_are_refused(
    data: bytes, decoded: int, fragment: str
) -> None:
    """B2(b): a frame declaring another size, declaring none, followed by more frames or bytes,
    preceded by a skippable frame, truncated, with an oversized block, with more blocks than
    the chunk can need, or regenerating more than declared is refused by check_zstd_frame."""
    # WP-1.7h item 4: a frame that is cut short is TruncatedDataError (the class the ENVI reader
    # raises for a short data file); every other refusal stays CompressedChunkError.
    expected = TruncatedDataError if "truncated" in fragment else CompressedChunkError
    with pytest.raises(expected, match=fragment) as caught:
        check_zstd_frame(data, decoded, "t")
    assert type(caught.value) is expected


def test_b2_frame_header_flags_are_refused() -> None:
    """B2(b): reserved bit, dictionary id and reserved block type are refused; the content
    checksum flag is accepted when the 4 checksum bytes are present."""
    good = bytearray(zstd_frame([120], 120))
    reserved = bytearray(good)
    reserved[4] |= 0x08
    with pytest.raises(CompressedChunkError, match="reserved bit"):
        check_zstd_frame(bytes(reserved), 120, "t")
    dictionary = bytearray(good)
    dictionary[4] |= 0x01
    with pytest.raises(CompressedChunkError, match="dictionary"):
        check_zstd_frame(bytes(dictionary), 120, "t")
    block_type = bytearray(good)
    block_type[-4] |= 0x06  # block type 3 (reserved)
    with pytest.raises(CompressedChunkError, match="reserved zstd block type"):
        check_zstd_frame(bytes(block_type), 120, "t")
    check_zstd_frame(zstd_frame([120], 120, checksum=True), 120, "t")


def test_b2_single_segment_and_short_size_fields_are_read() -> None:
    """B2: the content-size field in its 1-byte (single segment), 2-byte (+256) and 4-byte
    forms is read correctly (zstd's own encoder uses these for small chunks)."""
    block = struct.pack("<I", 1 | (1 << 1) | (120 << 3))[:3] + b"\x00"
    magic = struct.pack("<I", 0xFD2FB528)
    single = magic + bytes([0b00100000, 120]) + block  # single segment, 1-byte size
    check_zstd_frame(single, 120, "t")
    two = magic + bytes([0b01000000, 0x58]) + struct.pack("<H", 1000 - 256)
    big_block = struct.pack("<I", 1 | (1 << 1) | (1000 << 3))[:3] + b"\x00"
    check_zstd_frame(two + big_block, 1000, "t")
    four = magic + bytes([0b10000000, 0x58]) + struct.pack("<I", 120) + block
    check_zstd_frame(four, 120, "t")
    with pytest.raises(CompressedChunkError, match="declares 120"):
        check_zstd_frame(single, 121, "t")


def bomb_store(tmp_path: Path, frame: bytes) -> Path:
    """A valid store whose labels chunk 0/0 (decoded size 120 bytes) is replaced by ``frame``
    with a correct crc32c trailer."""
    store = write_zarr(make_product(), tmp_path, "bomb.zarr")
    (store / "labels" / "c" / "0" / "0").write_bytes(with_crc(frame))
    return store


@pytest.mark.parametrize(
    "frame",
    [
        zstd_frame([2**17] * 8, 8 * 2**17),
        zstd_frame([2**17] * 8, None),
        zstd_frame([100, 20], None),
        zstd_frame([2**17] * 2, 2 * 2**17) + zstd_frame([120], 120),
        struct.pack("<II", 0x184D2A50, 4) + b"abcd" + zstd_frame([120], 120),
    ],
)
def test_b2_bomb_frames_raise_a_specific_error_at_read(tmp_path: Path, frame: bytes) -> None:
    """B2(b): a chunk whose frame is a bomb, unsized, concatenated or preceded by a skippable
    frame is refused with CompressedChunkError when read (the store opens: the file is tiny)."""
    product = read_zarr(bomb_store(tmp_path, frame))
    with pytest.raises(CompressedChunkError):
        product["labels"][...]


READ_SCRIPT = textwrap.dedent(
    """
    import resource, sys
    from orss.io.zarr_io import read_zarr
    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    stores = sys.argv[1:]
    opened = [read_zarr(path) for path in stores]
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    outcomes = []
    for product in opened:
        try:
            product["labels"][...]
            outcomes.append("ok")
        except Exception as exc:
            outcomes.append(type(exc).__name__)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(" ".join(outcomes), (after - before) * scale)
    """
)
# The maximum a read may add to the process's peak resident set. A legitimate read of a
# 120-byte chunk adds nothing measurable (asserted below); every attack below adds 48 to
# 66 MiB if the frame check is removed (measured), so 12 MiB leaves a margin of 4x against the
# attack and more than 10x against the legitimate read (which adds under 1 MiB).
MAX_RSS_GROWTH = 12 * MIB


def read_in_subprocess(*stores: Path) -> tuple[list[str], int]:
    """Read layer ``labels`` of every store in one subprocess; return each outcome (an exception
    class name or ``ok``) and the growth of the peak resident set over all the reads."""
    done = subprocess.run(
        [sys.executable, "-c", READ_SCRIPT, *map(str, stores)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    *outcomes, growth = done.stdout.split()
    return outcomes, int(growth)


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_b2_memory_baseline_legitimate_read_grows_nothing(tmp_path: Path) -> None:
    """B2: control for the measurement below: a normal read adds far less than the bound."""
    store = write_zarr(make_product(), tmp_path, "ok.zarr")
    outcomes, growth = read_in_subprocess(store)
    assert outcomes == ["ok"]
    assert growth < MAX_RSS_GROWTH // 4


BOMB_FRAMES = [
    # declares 48 MiB (the decoder would allocate exactly that)
    ("declared far more than the chunk", zstd_frame([2**17] * 384, 384 * 2**17)),
    # no declared size, regenerates 32 MiB (numcodecs grows its buffer geometrically)
    ("no declared size, expands hugely", zstd_frame([2**17] * 256, None)),
    # four frames of 12 MiB each, each declaring its own size (numcodecs sums them)
    ("concatenated frames", b"".join(zstd_frame([2**17] * 96, 96 * 2**17) for _ in range(4))),
    # a skippable frame first, then a frame declaring 48 MiB
    (
        "skippable then declared",
        struct.pack("<II", 0x184D2A50, 4) + b"abcd" + zstd_frame([2**17] * 384, 384 * 2**17),
    ),
    # window descriptor claiming the maximum window (2 GiB+) on a bomb
    ("huge window", zstd_frame([2**17] * 256, None, window=0xF8)),
]


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_b2_decoding_memory_is_bounded_by_the_declared_chunk_size(tmp_path: Path) -> None:
    """B2(b) (WP-1.7i item 13: one subprocess reads all five bombs, was five): the peak
    resident memory (ru_maxrss) of reading chunks of 120 declared bytes does not grow past 12 MiB
    over all of them (the peak is monotone, so any one bomb that allocated its 32-66 MiB
    shows), and every read raises CompressedChunkError."""
    stores = []
    for index, (_, frame) in enumerate(BOMB_FRAMES):
        folder = tmp_path / f"s{index}"
        folder.mkdir()
        stores.append(bomb_store(folder, frame))
    outcomes, growth = read_in_subprocess(*stores)
    assert growth < MAX_RSS_GROWTH, f"peak grew by {growth / MIB:.0f} MiB ({outcomes})"
    assert outcomes == ["CompressedChunkError"] * len(BOMB_FRAMES), outcomes


# ------------------------------------------------------------------ M1: store changes after open


def test_m1_untouched_store_reads_correctly_from_8_threads(tmp_path: Path) -> None:
    """M1: an unchanged store reads the right data from 8 threads at once."""
    product = make_product(rows=12, cols=10, bands=4)
    store = write_zarr(product, tmp_path, "t.zarr", chunk_side=4)
    opened = read_zarr(store)
    expected = product["radiance"].data
    failures: list[BaseException] = []

    def work(index: int) -> None:
        try:
            for _ in range(5):
                got = opened["radiance"][index : index + 4, 1:9]
                np.testing.assert_array_equal(got, expected[index : index + 4, 1:9])
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures, failures[0]


def test_m1_deleted_store_raises(store: Path) -> None:
    """M1: deleting the store after open makes every read raise StoreChangedError (it used to
    return NaN fill values)."""
    opened = read_zarr(store)
    shutil.rmtree(store)
    for name in opened.names:
        with pytest.raises(StoreChangedError):
            opened[name][...]


def test_m1_deleted_chunk_raises(store: Path) -> None:
    """M1: deleting one chunk after open makes a read that touches it raise MissingChunkError
    (it used to return the fill value); a read of another chunk still works."""
    opened = read_zarr(store)
    (store / "radiance" / "c" / "0" / "1" / "0").unlink()
    with pytest.raises(MissingChunkError, match="missing"):
        opened["radiance"][...]
    assert opened["radiance"][0:4, 0:4].shape == (4, 4, 4)


def test_m1_store_replaced_by_another_product_raises(tmp_path: Path) -> None:
    """M1: replacing the store with another product (the writer's overwrite: rename a new
    directory into place) raises StoreChangedError rather than returning the new data under
    the old provenance."""
    store = write_zarr(make_product(), tmp_path, "s.zarr", chunk_side=4)
    opened = read_zarr(store)
    write_zarr(other_product(), tmp_path, "s.zarr", overwrite=True, chunk_side=4)
    with pytest.raises(StoreChangedError, match="replaced"):
        opened["labels"][...]


def test_m1_store_swapped_while_old_one_is_kept_raises(tmp_path: Path) -> None:
    """M1: the old directory is renamed away (not deleted, so its files are still readable
    through any handle) and another product renamed into place: the read raises
    StoreChangedError. This isolates the identity check from the missing-file errors."""
    store = write_zarr(make_product(), tmp_path, "s.zarr", chunk_side=4)
    opened = read_zarr(store)
    store.rename(tmp_path / "old.zarr")
    write_zarr(other_product(), tmp_path, "s.zarr", chunk_side=4)
    with pytest.raises(StoreChangedError, match="replaced"):
        opened["labels"][...]


def test_m1_store_replaced_by_a_symlink_raises(tmp_path: Path) -> None:
    """M1: the store directory replaced by a symlink to another product raises."""
    store = write_zarr(make_product(), tmp_path, "s.zarr", chunk_side=4)
    elsewhere = write_zarr(other_product(), tmp_path, "e.zarr", chunk_side=4)
    opened = read_zarr(store)
    store.rename(tmp_path / "old.zarr")
    store.symlink_to(elsewhere)
    with pytest.raises(StoreChangedError):
        opened["labels"][...]


def test_m1_chunk_replaced_by_symlink_raises(store: Path, tmp_path: Path) -> None:
    """M1: a chunk file replaced by a symlink (to a copy of itself) is not followed."""
    opened = read_zarr(store)
    chunk = store / "labels" / "c" / "0" / "0"
    copy = tmp_path / "copy"
    copy.write_bytes(chunk.read_bytes())
    chunk.unlink()
    chunk.symlink_to(copy)
    with pytest.raises(UnsafePathError, match="symlink"):
        opened["labels"][...]


def test_m1_directory_inside_store_replaced_by_symlink_raises(store: Path, tmp_path: Path) -> None:
    """M1: the c/ directory of a layer swapped for a symlink to a copy is not followed
    (chunks are opened one component at a time without following symlinks)."""
    opened = read_zarr(store)
    moved = tmp_path / "moved"
    shutil.copytree(store / "labels" / "c", moved)
    shutil.rmtree(store / "labels" / "c")
    (store / "labels" / "c").symlink_to(moved)
    with pytest.raises(UnsafePathError, match="symlink"):
        opened["labels"][...]


@pytest.mark.parametrize("document", ["zarr.json", "labels/zarr.json"])
def test_m1_metadata_edited_after_open_raises(store: Path, document: str) -> None:
    """M1: a group or layer zarr.json edited in place after open (same inode, so only the
    digest can tell) raises StoreChangedError."""
    opened = read_zarr(store)
    path = store / document
    path.write_text(path.read_text() + " ")
    with pytest.raises(StoreChangedError, match="changed since"):
        opened["labels"][...]


def test_m1_metadata_removed_after_open_raises(store: Path) -> None:
    """M1: a deleted layer zarr.json raises StoreChangedError."""
    opened = read_zarr(store)
    (store / "labels" / "zarr.json").unlink()
    with pytest.raises(StoreChangedError):
        opened["labels"][...]


def test_m1_chunk_that_is_a_directory_or_special_raises(store: Path) -> None:
    """M1: a chunk replaced by a directory is refused (not read, not filled)."""
    opened = read_zarr(store)
    chunk = store / "labels" / "c" / "0" / "0"
    chunk.unlink()
    chunk.mkdir()
    with pytest.raises((UnsafePathError, MissingChunkError, CorruptProductError)):
        opened["labels"][...]


def test_m1_guard_refuses_unexpected_chunk_keys(store: Path) -> None:
    """M1: the guarded store serves only the keys of the grid (a key outside it is refused)."""
    opened = read_zarr(store)
    guard = opened["labels"]._guard
    for key in (
        "labels/c/9/9",
        "labels/c/0",
        "labels/c/00/0",
        "labels/x/0/0",
        "other/c/0/0",
        "labels/c/-1/0",
    ):
        with pytest.raises(CorruptProductError, match="unexpected chunk key"):
            guard.read_chunk(key)


def test_m1_guarded_store_semantics(store: Path) -> None:
    """The guarded store is read-only, serves no partial reads and reports only metadata."""
    import asyncio

    opened = read_zarr(store)
    guarded = zio._GuardedStore(opened["labels"]._guard)
    assert guarded.with_read_only(True) is guarded
    with pytest.raises(UnsupportedProductError):
        guarded.with_read_only(False)
    assert asyncio.run(guarded.exists("labels/zarr.json"))
    assert not asyncio.run(guarded.exists("labels/c/0/0"))
    assert guarded.get_sync("nonexistent/zarr.json") is None
    with pytest.raises(UnsupportedProductError):
        guarded.get_sync("labels/c/0/0", byte_range=zarr.abc.store.RangeByteRequest(0, 4))
    proto = zarr.core.buffer.core.default_buffer_prototype()
    values = asyncio.run(guarded.get_partial_values(proto, [("labels/zarr.json", None)]))
    assert values[0] is not None


# ------------------------------------------------------------------ M4: linear open


def many_chunk_store(tmp_path: Path, rows: int, cols: int) -> Path:
    """A one-layer store of rows x cols one-pixel chunks: write a 1 x 1 product, then declare
    the larger shape and copy the one chunk file into every chunk position (fast and valid)."""
    one = Product(
        (Layer("labels", np.full((1, 1), 5, np.int32), "mask", "1", nodata=-1),), make_provenance()
    )
    store = write_zarr(one, tmp_path, "many.zarr", chunk_side=1)
    chunk = store / "labels" / "c" / "0" / "0"
    payload = chunk.read_bytes()
    for r in range(rows):
        row_dir = store / "labels" / "c" / str(r)
        row_dir.mkdir(exist_ok=True)
        for c in range(cols):
            (row_dir / str(c)).write_bytes(payload)
    edit_json(store / "labels" / "zarr.json", lambda d: d.update(shape=[rows, cols]))
    return store


def _open_cpu_seconds(*stores: Path) -> list[float]:
    """The least processor time of seven opens of each store, taken in turn: other programs on a
    busy machine add to the elapsed time but not to this, and a slow spell hits every store."""
    best = [float("inf")] * len(stores)
    for _ in range(7):
        for i, store in enumerate(stores):
            start = time.process_time()
            read_zarr(store).close()
            best[i] = min(best[i], time.process_time() - start)
    return best


def test_m4_open_time_is_linear_in_the_number_of_chunks(tmp_path: Path) -> None:
    """M4 (WP-1.7i item 13: the 20 000-chunk test is ``slow``; this default-run version
    asserts the scaling it guarded): opening 2 000 and then 4 000 one-pixel chunks takes about
    twice as long, not four times (quadratic): the least processor time at 4 000 is under 3.2x
    that at 2 000, plus 20 ms of noise allowance. Measured ratio about 2.0; the old quadratic
    code gave about 4."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    small = many_chunk_store(tmp_path / "a", 40, 50)  # 2 000 chunks
    large = many_chunk_store(tmp_path / "b", 80, 50)  # 4 000 chunks
    t_small, t_large = _open_cpu_seconds(small, large)
    assert t_large < 3.2 * t_small + 0.02, (t_small, t_large)
    with read_zarr(large) as opened:
        assert opened["labels"].shape == (80, 50)
        assert int(opened["labels"][79, 49]) == 5


@pytest.mark.slow
def test_m4_open_time_with_20000_chunks(tmp_path: Path) -> None:
    """M4 (slow): opening a 20 000-chunk store (one-pixel chunks) completes. Measured: 0.08 s to
    open (1.6 s including building the store). The bound of 30 s is about 375x the measured open
    time, so a slow CI machine cannot fail it; it guards against gross regressions only."""
    store = many_chunk_store(tmp_path, 200, 100)
    start = time.perf_counter()
    opened = read_zarr(store)
    elapsed = time.perf_counter() - start
    assert opened["labels"].shape == (200, 100)
    assert elapsed < 30.0
    assert int(opened["labels"][199, 99]) == 5


def test_m4_chunk_count_limit_boundary(tmp_path: Path) -> None:
    """M4: a layer of exactly max_files chunks is refused only if the store has more than
    max_files entries; the chunk-count check is on the declared grid (exact boundary)."""
    store = many_chunk_store(tmp_path, 3, 3)  # 9 chunk files + 3 row dirs + c + layer dir + 2 json
    entries = sum(1 for _ in store.rglob("*"))
    assert read_zarr(store, limits=ReadLimits(max_files=entries)).names == ("labels",)
    with pytest.raises(LimitExceededError, match="entries"):
        read_zarr(store, limits=ReadLimits(max_files=entries - 1))


def test_m4_declared_chunk_grid_larger_than_max_files_is_refused(store: Path) -> None:
    """M4: a declared grid of more chunks than max_files is refused before counting files."""
    for name in ("radiance", "dn", "labels"):
        edit_json(
            store / name / "zarr.json",
            lambda d: d.update(shape=[6000, 5000, *d["shape"][2:]]),
        )
    with pytest.raises(LimitExceededError, match="chunks"):
        read_zarr(store, limits=ReadLimits(max_files=1000))


def test_m4_nchunks_initialized_is_no_longer_used(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M4: the open does not call zarr's nchunks_initialized (quadratic)."""

    def boom(self: Any) -> int:
        raise AssertionError("nchunks_initialized must not be used")

    monkeypatch.setattr(zarr.Array, "nchunks_initialized", property(boom))
    assert read_zarr(store).names == ("radiance", "dn", "labels")


def test_m4_extra_files_in_a_layer_are_refused(store: Path) -> None:
    """M4: a stray file inside a layer's chunk tree (so the count of files is wrong) is
    refused at open."""
    (store / "labels" / "c" / "0" / "7").write_bytes(b"x")  # chunk-shaped name, one too many
    with pytest.raises(CorruptProductError, match="expected"):
        read_zarr(store)


def test_m4_missing_chunk_is_refused_at_open_as_missing(store: Path) -> None:
    """M4: counted during the walk, a missing chunk is MissingChunkError at open."""
    (store / "dn" / "c" / "1" / "1" / "0").unlink()
    with pytest.raises(MissingChunkError, match="1 of 4 chunks are missing"):
        read_zarr(store)


# ------------------------------------------------------------------ M7: metadata volume


def test_m7_total_metadata_bytes_limit(store: Path) -> None:
    """M7: the zarr.json files together are limited: each file is under max_metadata_bytes
    but their total is over max_total_metadata_bytes."""
    sizes = [p.stat().st_size for p in store.rglob("zarr.json")]
    total = sum(sizes)
    assert max(sizes) < total
    limits = ReadLimits(max_metadata_bytes=max(sizes), max_total_metadata_bytes=total)
    assert read_zarr(store, limits=limits).names == ("radiance", "dn", "labels")  # exactly at
    with pytest.raises(LimitExceededError, match=r"zarr\.json files"):
        read_zarr(store, limits=ReadLimits(max_total_metadata_bytes=total - 1))


def test_m7_total_metadata_limit_applies_to_bytes_actually_read(store: Path) -> None:
    """M7: the guard also counts the bytes it reads (a file that grew after the directory
    walk cannot exceed the total)."""
    group_size = (store / "zarr.json").stat().st_size
    guard = zio._StoreGuard(store, ReadLimits(max_total_metadata_bytes=group_size))
    guard.read_document("zarr.json")  # exactly at the limit: accepted
    with pytest.raises(LimitExceededError, match="total more than"):
        guard.read_document("radiance/zarr.json")


def test_m7_many_big_metadata_files_are_refused_cheaply(tmp_path: Path) -> None:
    """M7: 8 layers each with a 1 MiB zarr.json (each in the per-file limit) are refused by
    the total limit (4 MiB, the untrusted preset) before any is parsed."""
    layers = tuple(
        Layer(f"l{i}", np.zeros((2, 2), np.uint8), "mask", "1", description="x") for i in range(8)
    )
    store = write_zarr(Product(layers, make_provenance()), tmp_path, "big.zarr")
    for i in range(8):
        edit_json(
            store / f"l{i}" / "zarr.json",
            lambda d: d["attributes"]["orss_layer"].update(description="x" * 1_000_000),
        )
    with pytest.raises(LimitExceededError, match=r"zarr\.json files"):
        read_zarr(store, limits=ReadLimits.untrusted())


def test_m7_default_product_reads_under_the_untrusted_preset(store: Path) -> None:
    """M7: the preset is usable: an ordinary product opens under ReadLimits.untrusted()."""
    assert read_zarr(store, limits=ReadLimits.untrusted()).names == ("radiance", "dn", "labels")


# ------------------------------------------------------------------ code review items


def test_review_zarr_product_container_protocol(store: Path) -> None:
    """Review: ``name in product``, iteration over layer names and ``len`` match the in-memory
    product (iteration yields names)."""
    opened = read_zarr(store)
    assert "radiance" in opened
    assert "nope" not in opened
    assert 3 not in opened
    assert list(opened) == ["radiance", "dn", "labels"]
    assert len(opened) == 3


def test_review_plain_file_is_not_a_product(tmp_path: Path) -> None:
    """Review: a path that is a plain file raises CorruptProductError saying a directory was
    expected, not UnsafePathError."""
    f = tmp_path / "plain.zarr"
    f.write_bytes(b"x")
    with pytest.raises(CorruptProductError, match="not a directory"):
        read_zarr(f)
    fifo = tmp_path / "fifo.zarr"
    if not hasattr(os, "mkfifo"):
        pytest.skip("Windows has no FIFOs")
    os.mkfifo(fifo)
    with pytest.raises(UnsafePathError, match="special file"):  # WP-1.7i item 6
        read_zarr(fifo)


# ------------------------------------------------------------------ mutation-found test gaps


def test_gap_chunk_symlink_inside_store_is_refused_at_open_as_a_symlink(
    store: Path, tmp_path: Path
) -> None:
    """Gap: a chunk symlink is refused at open specifically as a symlink (not as a 'special
    file', which a missing symlink check would also raise as the same class)."""
    target = tmp_path / "target"
    target.write_bytes((store / "labels" / "c" / "0" / "0").read_bytes())
    (store / "labels" / "c" / "0" / "0").unlink()
    (store / "labels" / "c" / "0" / "0").symlink_to(target)
    # "contains a symlink": the walk's own message (the test's path itself contains "symlink")
    with pytest.raises(UnsafePathError, match="contains a symlink"):
        read_zarr(store)


def test_gap_max_layer_bytes_exact_boundary(store: Path) -> None:
    """Gap: a layer of exactly max_layer_bytes is accepted, one byte over is refused. The
    largest layer is radiance: 6 x 5 x 4 float32 = 480 bytes."""
    assert read_zarr(store, limits=ReadLimits(max_layer_bytes=480)).names == (
        "radiance",
        "dn",
        "labels",
    )
    with pytest.raises(LimitExceededError, match="per-layer limit"):
        read_zarr(store, limits=ReadLimits(max_layer_bytes=479))


def test_m4_chunk_count_limit_exact_boundary(store: Path) -> None:
    """M4: a declared grid of exactly max_files chunks passes the chunk-count check (it then
    fails because the chunks are absent); one chunk more is LimitExceededError."""
    entries = sum(1 for _ in store.rglob("*"))

    def declare(chunks_along_rows: int) -> None:
        for name in ("radiance", "dn", "labels"):

            def change(d: dict[str, Any]) -> None:
                d["shape"] = [4 * chunks_along_rows, 4, *d["shape"][2:]]
                d["chunk_grid"]["configuration"]["chunk_shape"][:2] = [4, 4]

            edit_json(store / name / "zarr.json", change)

    declare(entries)
    with pytest.raises(MissingChunkError):
        read_zarr(store, limits=ReadLimits(max_files=entries))
    declare(entries + 1)
    with pytest.raises(LimitExceededError, match="chunks"):
        read_zarr(store, limits=ReadLimits(max_files=entries))


def test_m1_store_swapped_during_open_is_refused(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: a store renamed away and replaced while it is being opened is refused at the end of
    the open (the identity of the root is re-checked)."""
    original = zio._open_array

    def swap_then_open(guarded: Any, name: str) -> Any:
        if name == "radiance":
            store.rename(tmp_path / "old.zarr")
            write_zarr(other_product(), tmp_path, "s.zarr", chunk_side=4)
        return original(guarded, name)

    monkeypatch.setattr(zio, "_open_array", swap_then_open)
    with pytest.raises(StoreChangedError):
        read_zarr(store)
