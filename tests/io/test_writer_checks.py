"""WP-1.7i items 2, 8 and 10: writers check what a source returns and what it declares, raise
only package errors for bad arguments, and refuse what the default read limits would refuse."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.io.conftest import make_product, make_provenance

import orss.io.envi as envi_mod
import orss.io.zarr_io as zarr_mod
from orss.errors import (
    CorruptProductError,
    InvalidProductError,
    LimitExceededError,
    UnsafePathError,
)
from orss.io import (
    DEFAULT_READ_LIMITS,
    BandTable,
    LayerKind,
    Product,
    ReadLimits,
    read_envi,
    read_zarr,
    render_quicklook,
    write_envi,
    write_quicklook,
    write_zarr,
)
from orss.io.limits import metadata_problems, stored_chunk_limit, zstd_compress_bound
from orss.io.product import check_layer_metadata

TABLE3 = BandTable((500.0, 600.0, 700.0))


@dataclasses.dataclass
class Source:
    """A layer source that can lie about what its blocks look like."""

    shape: tuple[int, ...] = (16, 16, 3)
    dtype: np.dtype[Any] = dataclasses.field(default_factory=lambda: np.dtype("float32"))
    name: str = "radiance"
    kind: LayerKind = LayerKind.RADIANCE
    unit: str = "W m-2 sr-1 nm-1"
    bands: BandTable | None = TABLE3
    nodata: int | float | None = None
    description: str = ""
    block: Callable[[tuple[int, ...], np.dtype[Any]], np.ndarray[Any, Any]] | None = None

    def read_block(
        self, rows: slice, cols: slice = slice(None), bands: slice = slice(None)
    ) -> np.ndarray[Any, Any]:
        extent = [
            len(range(*s.indices(n))) for s, n in zip((rows, cols, bands), self.shape, strict=False)
        ]
        honest = tuple(extent[: len(self.shape)])
        if self.block is not None:
            return self.block(honest, self.dtype)
        return np.ones(honest, dtype=self.dtype)


@dataclasses.dataclass
class FakeProduct:
    layers: tuple[Source, ...]
    provenance: Any = dataclasses.field(default_factory=make_provenance)
    georeference: Any = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.layers)

    def __getitem__(self, name: str) -> Source:
        return next(layer for layer in self.layers if layer.name == name)

    def __contains__(self, name: object) -> bool:
        return name in self.names


def lying_bands(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
    """Two bands where the layer declares three."""
    return np.ones((*shape[:2], 2), dtype=dtype)


def wrong_dtype(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
    del dtype
    return np.ones(shape, dtype=np.int64)


def scalar_broadcast(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
    """One column where several were asked for (a block a lenient writer would broadcast)."""
    return np.ones((shape[0], 1, shape[2]), dtype=dtype)


def not_an_array(shape: tuple[int, ...], dtype: np.dtype[Any]) -> Any:
    del dtype
    return np.ones(shape).tolist()


def _empty(directory: Path) -> None:
    assert list(directory.iterdir()) == [], sorted(p.name for p in directory.iterdir())


def _writers(directory: Path, product: FakeProduct) -> list[Callable[[], Any]]:
    return [
        lambda: write_envi(product, "radiance", directory, "b.envi", interleave="bsq"),  # type: ignore[arg-type]
        lambda: write_envi(product, "radiance", directory, "b.envi", interleave="bil"),  # type: ignore[arg-type]
        lambda: write_envi(product, "radiance", directory, "b.envi", interleave="bip"),  # type: ignore[arg-type]
        lambda: write_zarr(product, directory, "s.zarr"),  # type: ignore[arg-type]
    ]


# ------------------------------------------------------------------ item 2: lying sources


@pytest.mark.parametrize("target", range(4), ids=["bsq", "bil", "bip", "zarr"])
@pytest.mark.parametrize(
    ("lie", "match"),
    [
        (lying_bands, "returned shape"),
        (wrong_dtype, "returned dtype int64, but the layer declares float32"),
        (not_an_array, "not a numpy.ndarray"),
    ],
    ids=["bands", "dtype", "type"],
)
def test_a_source_that_lies_about_its_blocks_is_refused_and_nothing_is_left(
    tmp_path: Path, target: int, lie: Callable[..., Any], match: str
) -> None:
    """WP-1.7i item 2: a layer declaring (16, 16, 3) float32 whose blocks have 2 bands, are int64
    or are not arrays is refused with InvalidProductError by every writer path (bsq, bil, bip,
    Zarr), the message names the block and both shapes/dtypes, and nothing is left behind.
    (With bsq the byte count of the old bad bundle even matched.)"""
    product = FakeProduct((Source(block=lie),))
    with pytest.raises(InvalidProductError, match=match):
        _writers(tmp_path, product)[target]()
    _empty(tmp_path)


@pytest.mark.parametrize("target", range(4), ids=["bsq", "bil", "bip", "zarr"])
def test_an_honest_source_writes_through_the_same_path(tmp_path: Path, target: int) -> None:
    """WP-1.7i item 2 (control): the stand-in with honest blocks is written, so the refusals
    above come from the lies."""
    product = FakeProduct((Source(),))
    out = _writers(tmp_path, product)[target]()
    assert out.exists()


def test_a_two_dimensional_lie_is_refused_for_zarr(tmp_path: Path) -> None:
    """WP-1.7i item 2: a 2-D layer returning the wrong columns is refused too."""
    source = Source(
        shape=(16, 16),
        dtype=np.dtype("int32"),
        name="labels",
        kind=LayerKind.MASK,
        unit="1",
        bands=None,
        block=lambda shape, dtype: np.ones((shape[0], shape[1] - 1), dtype=dtype),
    )
    with pytest.raises(InvalidProductError, match="returned shape"):
        write_zarr(FakeProduct((source,)), tmp_path, "s.zarr")  # type: ignore[arg-type]
    _empty(tmp_path)


def test_byte_order_alone_is_not_a_dtype_lie(tmp_path: Path) -> None:
    """WP-1.7i item 2: a source whose blocks are big-endian float32 for a declared float32 is
    the same dtype and is written (the file's own byte order is applied on writing)."""
    source = Source(block=lambda shape, dtype: np.full(shape, 2.0, dtype=">f4"))
    out = write_envi(FakeProduct((source,)), "radiance", tmp_path, "b.envi")  # type: ignore[arg-type]
    assert read_envi(out)["radiance"].data.dtype == np.dtype("float32")


@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
def test_envi_checks_the_total_bytes_written_against_the_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interleave: str
) -> None:
    """WP-1.7i item 2: even if the per-block check were bypassed, a data file whose size is not
    lines x samples x bands x item size is refused before the commit (here a broadcast one-column
    block would write 1/16th of the data) and nothing is left."""

    def unchecked(layer: Any, rows: slice, cols: slice, bands: slice | None = None) -> Any:
        return (
            layer.read_block(rows, cols) if bands is None else layer.read_block(rows, cols, bands)
        )

    monkeypatch.setattr(envi_mod, "read_block_checked", unchecked)
    product = FakeProduct((Source(block=scalar_broadcast),))
    with pytest.raises(InvalidProductError, match=r"bytes were written"):
        write_envi(product, "radiance", tmp_path, "b.envi", interleave=interleave)  # type: ignore[arg-type]
    _empty(tmp_path)


def test_zarr_checks_the_total_samples_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7i item 2: the same defence for Zarr: a broadcast block fills the chunks (NumPy
    broadcasts it) but the number of samples delivered is short of the layer's shape."""

    def unchecked(layer: Any, rows: slice, cols: slice, bands: slice | None = None) -> Any:
        return (
            layer.read_block(rows, cols) if bands is None else layer.read_block(rows, cols, bands)
        )

    monkeypatch.setattr(zarr_mod, "read_block_checked", unchecked)
    product = FakeProduct((Source(block=scalar_broadcast),))
    with pytest.raises(InvalidProductError, match=r"samples were written"):
        write_zarr(product, tmp_path, "s.zarr")  # type: ignore[arg-type]  # one chunk: broadcasts
    _empty(tmp_path)


# ------------------------------------------------------------------ item 2: shared metadata rules

BAD_METADATA: list[tuple[str, dict[str, Any], str]] = [
    ("int16-radiance", {"dtype": np.dtype("int16")}, "needs a float dtype"),
    ("float-digital-number", {"kind": LayerKind.DIGITAL_NUMBER, "unit": "DN"}, "integer dtype"),
    ("radiance-without-bands", {"bands": None}, "needs a band table"),
    ("wrong-unit", {"unit": "DN"}, "not allowed for kind"),
    ("unknown-kind", {"kind": "banana"}, "is not one of"),
    ("float-nodata-sentinel", {"nodata": -9999.0}, "can only be NaN"),
    ("band-count", {"bands": BandTable((500.0, 600.0))}, "band table has 2 bands"),
    ("description-braces", {"description": "{x}"}, "braces"),
    ("bad-name", {"name": "Radiance"}, "invalid layer name"),
    ("mask-two-dimensional-bands", {"shape": (16, 16), "kind": LayerKind.MASK, "unit": "1",
                                    "dtype": np.dtype("int32")}, "2-D layer cannot have a band"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("changes", "match"), [(c, m) for _, c, m in BAD_METADATA], ids=[i for i, _, _ in BAD_METADATA]
)
def test_writers_refuse_the_metadata_the_reader_refuses(
    tmp_path: Path, changes: dict[str, Any], match: str
) -> None:
    """WP-1.7i item 2: each metadata combination the readers refuse (they call
    check_layer_metadata) is refused by the shared function and by both writers (ENVI where the
    layer is 3-D), with nothing written."""
    source = dataclasses.replace(Source(), **changes)
    with pytest.raises(InvalidProductError, match=match):
        check_layer_metadata(
            source.name, source.shape, source.dtype, source.kind, source.unit,
            source.bands, source.nodata, source.description,
        )  # fmt: skip
    product = FakeProduct((source,))
    with pytest.raises(InvalidProductError, match=match):
        write_zarr(product, tmp_path, "s.zarr")  # type: ignore[arg-type]
    if len(source.shape) == 3 and source.name == "radiance":
        with pytest.raises(InvalidProductError, match=match):
            write_envi(product, "radiance", tmp_path, "b.envi")  # type: ignore[arg-type]
    _empty(tmp_path)


def test_the_reader_applies_the_same_function_to_a_store(tmp_path: Path) -> None:
    """WP-1.7i item 2: the reader refuses the combination the writer refuses: a store whose
    integer layer is relabelled as radiance in its metadata is CorruptProductError."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    document = store / "dn" / "zarr.json"
    text = document.read_text()
    assert '"kind":"digital_number"' in text.replace(" ", "")
    document.write_text(
        text.replace('"digital_number"', '"radiance"').replace('"DN"', '"W m-2 sr-1 nm-1"')
    )
    with pytest.raises(CorruptProductError, match="needs a float dtype"):
        read_zarr(store)


# ------------------------------------------------------------------ item 8: raw exceptions

BAD_PATHS: list[tuple[str, Any]] = [
    ("nul", "a\x00b"),
    ("int", 5),
    ("none", None),
    ("bytes", b"/tmp/x"),
    ("empty", ""),
    ("float", 1.5),
]


def _calls(good: Path) -> list[tuple[str, Callable[[Any], Any]]]:
    product = make_product()
    image = render_quicklook(np.ones((4, 4)))
    return [
        ("read_zarr", lambda p: read_zarr(p)),
        ("read_envi", lambda p: read_envi(p)),
        ("write_zarr", lambda p: write_zarr(product, p, "s.zarr")),
        ("write_envi", lambda p: write_envi(product, "dn", p, "b.envi")),
        ("write_quicklook", lambda p: write_quicklook(image, p, "q.png")),
    ]


@pytest.mark.parametrize(("label", "bad"), BAD_PATHS, ids=[b[0] for b in BAD_PATHS])
@pytest.mark.parametrize("which", range(5), ids=["rz", "re", "wz", "we", "wq"])
def test_bad_path_arguments_raise_package_errors_naming_the_argument(
    tmp_path: Path, which: int, label: str, bad: Any
) -> None:
    """WP-1.7i item 8: a NUL in a path and an int, None, bytes, empty or float path raise
    InvalidProductError naming the argument ('path' for readers, 'directory' for writers),
    never a raw ValueError or TypeError, from all five public functions."""
    function, call = _calls(tmp_path)[which]
    expected = "path" if function.startswith("read") else "directory"
    with pytest.raises(InvalidProductError, match=expected):
        call(bad)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", ["a\x00b", 5, None, b"x"], ids=["nul", "int", "none", "bytes"])
def test_bad_names_raise_package_errors(tmp_path: Path, bad: Any) -> None:
    """WP-1.7i item 8: a NUL or non-string in ``name`` is UnsafePathError from every writer."""
    image = render_quicklook(np.ones((4, 4)))
    for call in (
        lambda: write_zarr(make_product(), tmp_path, bad),
        lambda: write_envi(make_product(), "dn", tmp_path, bad),
        lambda: write_quicklook(image, tmp_path, bad),
    ):
        with pytest.raises(UnsafePathError, match="invalid name"):
            call()


def test_path_like_objects_are_accepted(tmp_path: Path) -> None:
    """WP-1.7i item 8 (control): os.PathLike arguments still work everywhere."""

    class Wrapper(os.PathLike[str]):
        def __init__(self, path: Path) -> None:
            self.path = path

        def __fspath__(self) -> str:
            return str(self.path)

    out = write_zarr(make_product(), Wrapper(tmp_path), "s.zarr")
    read_zarr(Wrapper(out)).close()
    envi = write_envi(make_product(), "dn", Wrapper(tmp_path), "b.envi")
    read_envi(Wrapper(envi))


# ------------------------------------------------------------------ item 10: limits


def test_an_incompressible_chunk_at_the_decoded_limit_reads(tmp_path: Path) -> None:
    """WP-1.7i item 10: random bytes do not compress, so a chunk of exactly
    ``max_chunk_bytes`` decoded is stored a few bytes *larger* (zstd frame, crc32c). The stored
    limit is zstd's documented worst case plus the trailer, so it reads; the old rule (stored
    size against the decoded limit too) refused it."""
    rng = np.random.default_rng(np.random.SeedSequence(1707))
    data = rng.integers(0, 256, (256, 256, 1), dtype=np.uint8)  # 65 536 bytes, one chunk
    from orss.io import Layer, Product

    product = Product((Layer("labels", data[:, :, 0], LayerKind.MASK, "1"),), make_provenance())
    store = write_zarr(product, tmp_path, "p.zarr", chunk_side=256)
    stored = (store / "labels" / "c" / "0" / "0").stat().st_size
    limits = ReadLimits(max_chunk_bytes=65_536)
    assert stored > limits.max_chunk_bytes  # the old rule would have refused it
    assert stored <= stored_chunk_limit(limits.max_chunk_bytes)
    with read_zarr(store, limits=limits) as opened:
        assert np.array_equal(opened["labels"][...], data[:, :, 0])


def test_a_stored_chunk_above_the_worst_case_is_refused_at_open(tmp_path: Path) -> None:
    """WP-1.7i item 10: a chunk file one byte above zstd's worst case for the limit is refused
    with LimitExceededError naming the stored-chunk limit (and a file at the limit is not)."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    limits = ReadLimits(max_chunk_bytes=4096)
    bound = stored_chunk_limit(4096)
    chunk = next(p for p in (store / "labels" / "c").rglob("*") if p.is_file())
    chunk.write_bytes(b"\x00" * (bound + 1))
    with pytest.raises(LimitExceededError, match=f"stored-chunk limit is {bound}"):
        read_zarr(store, limits=limits)
    chunk.write_bytes(b"\x00" * bound)
    with (  # past the size check: refused as not a zstd frame
        pytest.raises(CorruptProductError),
        read_zarr(store, limits=limits) as opened,
    ):
        opened["labels"][...]


def test_zstd_compress_bound_matches_the_documented_formula() -> None:
    """WP-1.7i item 10: ZSTD_COMPRESSBOUND(n) = n + n/256 + (128 KiB - n)/2048 for n < 128 KiB
    (zstd.h). Hand values: n = 0 -> 64; n = 65 536 -> 65 536 + 256 + 32 = 65 824; n = 1 MiB ->
    1 048 576 + 4 096 = 1 052 672. stored_chunk_limit adds the 4-byte crc32c."""
    assert zstd_compress_bound(0) == 64
    assert zstd_compress_bound(65_536) == 65_824
    assert zstd_compress_bound(2**20) == 1_052_672
    assert stored_chunk_limit(2**20) == 1_052_676


def _big(shape: tuple[int, ...], **kw: Any) -> Source:
    return dataclasses.replace(Source(), shape=shape, **kw)


@pytest.mark.parametrize(
    ("shape", "dtype", "limit"),
    [
        ((1, 1_000_000, 3), "float32", "max_cols"),
        ((1_000_000, 1, 3), "float32", "max_rows"),
        ((16, 16, 5000), "float32", "max_bands"),
        ((65_536, 65_536, 8), "float32", "max_layer_bytes"),
    ],
    ids=["million-columns", "million-rows", "bands", "bytes"],
)
def test_writers_refuse_what_the_default_read_limits_refuse(
    tmp_path: Path, shape: tuple[int, ...], dtype: str, limit: str
) -> None:
    """WP-1.7i item 10: a product the default read limits would refuse (a million columns, rows,
    5000 bands, a 137 GB layer) is refused by both writers before anything is read or written,
    naming the limit. The stand-in source allocates nothing."""
    bands = BandTable(tuple(500.0 + i for i in range(shape[2])))
    product = FakeProduct((_big(shape, dtype=np.dtype(dtype), bands=bands),))
    with pytest.raises(InvalidProductError, match=f"ReadLimits.{limit}"):
        write_zarr(product, tmp_path, "s.zarr")  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError, match=f"ReadLimits.{limit}"):
        write_envi(product, "radiance", tmp_path, "b.envi")  # type: ignore[arg-type]
    _empty(tmp_path)


def test_zarr_writer_refuses_chunks_and_file_counts_the_reader_would_refuse(
    tmp_path: Path,
) -> None:
    """WP-1.7i item 10: chunks above max_chunk_bytes (a 20 000-pixel chunk side) and a store
    that would hold more than max_files entries (1 x 1 pixel chunks of a 500 x 500 layer) and
    more than max_layers layers are refused, naming the limit."""
    product = FakeProduct((_big((20_000, 20_000, 3)),))
    with pytest.raises(InvalidProductError, match=r"ReadLimits.max_chunk_bytes"):
        write_zarr(product, tmp_path, "s.zarr", chunk_side=20_000)  # type: ignore[arg-type]
    product = FakeProduct((_big((500, 500, 3)),))
    with pytest.raises(InvalidProductError, match=r"ReadLimits.max_files"):
        write_zarr(product, tmp_path, "s.zarr", chunk_side=1)  # type: ignore[arg-type]
    many = FakeProduct(
        tuple(dataclasses.replace(Source(), name=f"l{i}") for i in range(257))  # 256 allowed
    )
    with pytest.raises(InvalidProductError, match=r"ReadLimits.max_layers"):
        write_zarr(many, tmp_path, "s.zarr")  # type: ignore[arg-type]
    _empty(tmp_path)


# ---------------------------------------------------------------------- WP-2.15


def _big_provenance(product: Any, strings: int) -> Any:
    """``product`` with a provenance of about ``strings`` MiB."""
    note = "x" * (1024 * 1024 - 16)
    provenance = dataclasses.replace(
        product.provenance, extra={f"n{i}": note for i in range(strings)}
    )
    return Product(product.layers, provenance)


def test_envi_refuses_a_provenance_its_reader_would_refuse(tmp_path: Path) -> None:
    product = _big_provenance(make_product(), 17)
    assert product.provenance is not None
    assert len(product.provenance.to_json_bytes()) > DEFAULT_READ_LIMITS.max_metadata_bytes
    with pytest.raises(InvalidProductError, match="max_metadata_bytes"):
        write_envi(product, "radiance", tmp_path, "big.envi")
    assert list(tmp_path.iterdir()) == []


def test_envi_writes_and_reads_a_provenance_at_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    product = make_product()
    assert product.provenance is not None
    size = len(product.provenance.to_json_bytes())
    for limit, ok in ((size, True), (size - 1, False)):
        limits = dataclasses.replace(DEFAULT_READ_LIMITS, max_metadata_bytes=limit)
        monkeypatch.setattr(
            envi_mod, "metadata_problems", lambda found, at=limits: metadata_problems(found, at)
        )
        if ok:
            written = write_envi(product, "radiance", tmp_path, f"{limit}.envi")
            read_envi(written, limits=limits)
        else:
            with pytest.raises(InvalidProductError, match="max_metadata_bytes"):
                write_envi(product, "radiance", tmp_path, f"{limit}.envi")


def test_zarr_checks_the_metadata_before_any_data_is_read_or_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits = dataclasses.replace(DEFAULT_READ_LIMITS, max_metadata_bytes=100)
    monkeypatch.setattr(
        zarr_mod, "metadata_problems", lambda found: metadata_problems(found, limits)
    )
    reads: list[str] = []

    def block(shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
        reads.append("read")
        return np.zeros(shape, dtype)

    product = FakeProduct((Source(block=block),))
    with pytest.raises(InvalidProductError, match="max_metadata_bytes"):
        write_zarr(product, tmp_path, "s.zarr")
    assert reads == []
    assert list(tmp_path.iterdir()) == []


def test_zarr_metadata_is_checked_at_the_size_that_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sizes checked beforehand are those of the files the store then holds."""
    seen: list[dict[str, int]] = []

    def record(found: dict[str, int]) -> list[Any]:
        seen.append(dict(found))
        return []

    monkeypatch.setattr(zarr_mod, "metadata_problems", record)
    product = make_product(georeference=True)
    store = write_zarr(product, tmp_path, "s.zarr")
    on_disk = {
        p.relative_to(store).as_posix(): p.stat().st_size for p in sorted(store.rglob("zarr.json"))
    }
    assert seen == [on_disk]
