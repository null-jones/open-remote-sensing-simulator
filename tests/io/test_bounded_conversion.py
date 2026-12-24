"""WP-1.7h items 1 and 2: writers accept lazy products and work in bounded memory; lazy
products release their resources deterministically."""

from __future__ import annotations

import dataclasses
import gc
import json
import platform
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.io.conftest import make_product, make_provenance, open_fd_count, tree_bytes

import orss.io.envi as envi_mod
import orss.io.zarr_io as zarr_mod
from orss.errors import (
    InvalidProductError,
    ProductClosedError,
    SourceOverwriteError,
    StoreChangedError,
    TargetExistsError,
)
from orss.io import (
    ENVI_DATA_TYPES,
    BandTable,
    Layer,
    LayerKind,
    Product,
    ZarrLayer,
    ZarrProduct,
    read_envi,
    read_zarr,
    write_envi,
    write_zarr,
)
from orss.io.product import ALLOWED_DTYPES, LayerSource

ENVI_DTYPES = sorted(d.name for d in ENVI_DATA_TYPES.values())
ZARR_DTYPES = sorted(ALLOWED_DTYPES)


def cube(dtype: str, shape: tuple[int, ...] = (9, 7, 3)) -> NDArray[Any]:
    """A deterministic array of the dtype exercising its extremes (and NaN for floats)."""
    rng = np.random.default_rng(np.random.SeedSequence(1707))
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return rng.integers(0, 2, shape).astype(bool)
    if dt.kind == "f":
        data = rng.normal(0.0, 1e3, shape).astype(dt)
        data.flat[0], data.flat[1], data.flat[2] = np.nan, -0.0, np.finfo(dt).max
        return data
    info = np.iinfo(dt)
    data = rng.integers(info.min, info.max, shape, dtype=dt, endpoint=True)
    data.flat[0], data.flat[1] = info.min, info.max
    return data


def product_of(array: NDArray[Any], bands: bool = True) -> Product:
    table = BandTable(tuple(500.0 + 10.0 * i for i in range(array.shape[2])), None, None)
    nodata: int | float | None = None
    if array.dtype.kind == "f":
        nodata = float("nan")
    elif array.dtype.kind in "iu":
        nodata = int(np.iinfo(array.dtype).min)
    layer = Layer(
        "cube",
        array,
        LayerKind.OTHER,
        "1",
        table if bands else None,
        nodata,
        "round trip test",
    )
    return Product((layer,), make_provenance())


def assert_same_layer(actual: Any, expected: Any) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert (actual.name, actual.kind, actual.unit, actual.description) == (
        expected.name,
        expected.kind,
        expected.unit,
        expected.description,
    )
    assert actual.bands == expected.bands
    if expected.nodata is None or expected.nodata != expected.nodata:
        assert (actual.nodata is None) == (expected.nodata is None)
    else:
        assert actual.nodata == expected.nodata
    got = actual.load().data if isinstance(actual, ZarrLayer) else actual.data
    want = expected.load().data if isinstance(expected, ZarrLayer) else expected.data
    np.testing.assert_array_equal(got, want)  # exact, NaN equal to NaN
    assert got.tobytes() == want.tobytes()  # also -0.0 and the NaN payload


# ------------------------------------------------------------------ item 1: round trips


@pytest.mark.parametrize("dtype", ZARR_DTYPES)
def test_zarr_to_zarr_round_trip_every_dtype(tmp_path: Path, dtype: str) -> None:
    """WP-1.7h item 1: a lazy product copied to a new store (re-chunked) has the same layer
    values bit for bit, for every dtype Zarr supports (float64 with keep_dtype)."""
    source = product_of(cube(dtype))
    first = write_zarr(source, tmp_path, "a.zarr", keep_dtype=True)
    with read_zarr(first) as lazy:
        second = write_zarr(lazy, tmp_path, "b.zarr", keep_dtype=True, chunk_side=2)
    with read_zarr(second) as copy:
        assert copy["cube"].chunks[:2] == (2, 2)
        assert copy.provenance == source.provenance
        assert_same_layer(copy["cube"], source["cube"])


def test_zarr_copy_keeps_georeference_and_narrowed_float(tmp_path: Path) -> None:
    """WP-1.7h item 1: a copy keeps the georeference and provenance; a float64 layer that was
    stored as float32 stays float32 in the copy (no values are invented)."""
    data = cube("float64")
    data.flat[2] = 1.5  # a float64 value beyond float32 would make the narrowing write refuse
    source = Product(product_of(data).layers, make_provenance(), georeference={"epsg": 4326})
    first = write_zarr(source, tmp_path, "a.zarr")  # narrowed to float32
    with read_zarr(first) as lazy:
        second = write_zarr(lazy, tmp_path, "b.zarr", keep_dtype=True)
    with read_zarr(second) as copy, read_zarr(first) as original:
        assert copy.georeference == {"epsg": 4326}
        assert copy["cube"].dtype == np.dtype("float32")
        np.testing.assert_array_equal(copy["cube"][...], original["cube"][...])


@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
@pytest.mark.parametrize("byte_order", ["little", "big"])
@pytest.mark.parametrize("dtype", ENVI_DTYPES)
def test_zarr_to_envi_to_zarr_round_trip(
    tmp_path: Path, dtype: str, byte_order: Any, interleave: Any
) -> None:
    """WP-1.7h item 1: Zarr -> ENVI -> Zarr returns every value bit for bit and the layer's
    metadata, for every dtype ENVI supports, both byte orders and every interleave."""
    source = product_of(cube(dtype))
    store = write_zarr(source, tmp_path, "a.zarr", keep_dtype=True)
    with read_zarr(store) as lazy:
        bundle = write_envi(
            lazy, "cube", tmp_path, "b.envi", interleave=interleave, byte_order=byte_order
        )
    back = read_envi(bundle)
    assert back.provenance == source.provenance
    assert_same_layer(back["cube"], source["cube"])
    again = write_zarr(back, tmp_path, "c.zarr", keep_dtype=True)
    with read_zarr(again) as final:
        assert_same_layer(final["cube"], source["cube"])


@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
def test_lazy_and_in_memory_envi_bundles_are_byte_identical(
    tmp_path: Path, interleave: Any
) -> None:
    """WP-1.7h item 1: writing from the lazy layer produces exactly the files that writing
    the same data from memory does (data file, header with its SHA-256, provenance)."""
    source = product_of(cube("float32", (11, 6, 4)))
    store = write_zarr(source, tmp_path, "a.zarr", chunk_side=4)
    direct = write_envi(source, "cube", tmp_path, "direct.envi", interleave=interleave)
    with read_zarr(store) as lazy:
        via = write_envi(lazy, "cube", tmp_path, "via.envi", interleave=interleave)
    assert tree_bytes(via) == tree_bytes(direct)


# ------------------------------------------------------------------ item 1: counting stand-in


class CountingLayer:
    """Wraps a real :class:`ZarrLayer` and records every ``read_block`` (as the quick-look
    hardening tests record reads of the layer's backing array)."""

    def __init__(self, inner: ZarrLayer) -> None:
        self.inner = inner
        self.reads: list[tuple[int, int, int, int, int, int]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def read_block(
        self, rows: slice, cols: slice = slice(None), bands: slice = slice(None)
    ) -> NDArray[Any]:
        shape = self.inner.shape
        r0, r1, _ = rows.indices(shape[0])
        c0, c1, _ = cols.indices(shape[1])
        b0, b1, _ = bands.indices(shape[2])
        self.reads.append((r0, r1, c0, c1, b0, b1))
        return self.inner.read_block(rows, cols, bands)

    def row_reads(self) -> NDArray[Any]:
        """How many reads covered each source row (a row read in two column groups, or once per
        band, counts 2 or ``bands``)."""
        counts = np.zeros(self.inner.shape[0], dtype=int)
        for r0, r1, *_ in self.reads:
            counts[r0:r1] += 1
        return counts

    def samples_read(self) -> int:
        """Total samples (row x column x band) over all reads; equals the layer's size exactly
        when no sample was read twice."""
        return sum((r1 - r0) * (c1 - c0) * (b1 - b0) for r0, r1, c0, c1, b0, b1 in self.reads)

    def largest_read_bytes(self) -> int:
        return max(
            (r1 - r0) * (c1 - c0) * (b1 - b0) * self.inner.dtype.itemsize
            for r0, r1, c0, c1, b0, b1 in self.reads
        )


def counting_product(store: Path) -> tuple[ZarrProduct, CountingLayer]:
    lazy = read_zarr(store)
    counting = CountingLayer(lazy["cube"])
    return dataclasses.replace(lazy, layers=(counting,)), counting  # type: ignore[arg-type]


def make_store(tmp_path: Path, shape: tuple[int, int, int], chunk_side: int = 8) -> Path:
    return write_zarr(
        product_of(cube("float32", shape)), tmp_path, "src.zarr", chunk_side=chunk_side
    )


def test_zarr_write_reads_each_row_once_in_bounded_reads(tmp_path: Path) -> None:
    """WP-1.7h item 1: copying a lazy layer reads every source row exactly once when a chunk
    row spans the full width within the block budget, in one read per chunk row, and no read
    exceeds the budget. Layer 40 x 20 x 3 float32, chunks 8 x 8: a chunk row is
    8 * 20 * 3 * 4 = 1920 bytes, under the 16 MiB budget."""
    store = make_store(tmp_path, (40, 20, 3))
    product, counting = counting_product(store)
    write_zarr(product, tmp_path, "dst.zarr", chunk_side=8)
    assert counting.row_reads().tolist() == [1] * 40
    assert counting.samples_read() == 40 * 20 * 3
    assert [(r[0], r[1]) for r in counting.reads] == [(r, r + 8) for r in range(0, 40, 8)]
    assert counting.largest_read_bytes() <= zarr_mod.ZARR_WRITE_BLOCK_BYTES


def test_zarr_write_splits_columns_when_a_chunk_row_exceeds_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7h item 1: with a budget of 3 chunks (3 * 8 * 8 * 3 * 4 = 2304 bytes) a chunk row
    of a 40-column layer (8 * 40 * 3 * 4 = 3840 bytes) is read in column groups of 24 and 16
    columns: each row is read twice, no read exceeds max(budget, one chunk) and the copy is
    exact."""
    store = make_store(tmp_path, (16, 40, 3))
    monkeypatch.setattr(zarr_mod, "ZARR_WRITE_BLOCK_BYTES", 2304)
    product, counting = counting_product(store)
    out = write_zarr(product, tmp_path, "dst.zarr", chunk_side=8)
    assert counting.row_reads().tolist() == [2] * 16
    assert counting.samples_read() == 16 * 40 * 3  # no sample twice
    assert {(r[2], r[3]) for r in counting.reads} == {(0, 24), (24, 40)}
    assert counting.largest_read_bytes() <= 2304
    with read_zarr(out) as copy, read_zarr(store) as original:
        np.testing.assert_array_equal(copy["cube"][...], original["cube"][...])


def test_zarr_write_reads_a_chunk_wider_than_the_budget_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7h item 1: a block is never smaller than one chunk (a chunk cannot be written
    partly): with a budget of 1 byte every read is exactly one 8 x 8 x 3 chunk."""
    store = make_store(tmp_path, (16, 16, 3))
    monkeypatch.setattr(zarr_mod, "ZARR_WRITE_BLOCK_BYTES", 1)
    product, counting = counting_product(store)
    write_zarr(product, tmp_path, "dst.zarr", chunk_side=8)
    assert len(counting.reads) == 4
    assert counting.largest_read_bytes() == 8 * 8 * 3 * 4


@pytest.mark.parametrize("interleave", ["bil", "bip"])
def test_envi_bil_bip_read_each_row_once_in_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interleave: Any
) -> None:
    """WP-1.7h item 1: bil and bip read each source row exactly once, in blocks no larger
    than the budget. Budget 3000 bytes, rows of 20 * 3 * 4 = 240 bytes: 12 rows fit, and the
    source's chunk rows (8) align the block down to 8 rows."""
    store = make_store(tmp_path, (40, 20, 3))
    monkeypatch.setattr(envi_mod, "WRITE_BLOCK_BYTES", 3000)
    product, counting = counting_product(store)
    write_envi(product, "cube", tmp_path, "out.envi", interleave=interleave)
    assert counting.row_reads().tolist() == [1] * 40
    assert counting.samples_read() == 40 * 20 * 3
    assert counting.largest_read_bytes() <= 3000
    assert [(r[0], r[1]) for r in counting.reads] == [(r, r + 8) for r in range(0, 40, 8)]


def test_envi_bsq_reads_each_row_once_per_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7h item 1 (as documented): bsq from a lazy source reads every row once per band
    (3 times here), each read holding a single band and at most the budget."""
    store = make_store(tmp_path, (40, 20, 3))
    monkeypatch.setattr(envi_mod, "WRITE_BLOCK_BYTES", 400)  # 400 / (20 * 4) = 5 rows -> 8 aligned
    product, counting = counting_product(store)
    write_envi(product, "cube", tmp_path, "out.envi", interleave="bsq")
    assert counting.row_reads().tolist() == [3] * 40
    assert counting.samples_read() == 40 * 20 * 3  # every sample exactly once
    assert {(r[4], r[5]) for r in counting.reads} == {(0, 1), (1, 2), (2, 3)}
    assert counting.largest_read_bytes() <= 8 * 20 * 4


@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
def test_envi_row_larger_than_the_budget_is_written_in_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interleave: Any
) -> None:
    """WP-1.7h item 1: even a single row larger than the budget never makes a read larger than
    the budget (budget 100 bytes, a row is 20 * 3 * 4 = 240), and the bundle is byte-identical
    to the one written from memory with the default budget."""
    source = product_of(cube("float32", (6, 20, 3)))
    expected = write_envi(source, "cube", tmp_path, "direct.envi", interleave=interleave)
    store = write_zarr(source, tmp_path, "src.zarr", chunk_side=4)
    monkeypatch.setattr(envi_mod, "WRITE_BLOCK_BYTES", 100)
    product, counting = counting_product(store)
    out = write_envi(product, "cube", tmp_path, "out.envi", interleave=interleave)
    assert counting.largest_read_bytes() <= 100
    assert tree_bytes(out) == tree_bytes(expected)


# ------------------------------------------------------------------ item 1: refusals and atomicity


def test_writing_a_lazy_product_over_its_own_store_is_refused(tmp_path: Path) -> None:
    """WP-1.7h item 1: write_zarr(lazy, same directory, same name, overwrite=True) raises
    SourceOverwriteError before anything is written (the store is byte-for-byte unchanged and
    no temporary entry appears); another path to the same directory is refused too."""
    store = write_zarr(product_of(cube("float32")), tmp_path, "p.zarr")
    before = tree_bytes(store)
    entries = sorted(p.name for p in tmp_path.iterdir())
    with read_zarr(store) as lazy:
        with pytest.raises(SourceOverwriteError, match="read"):
            write_zarr(lazy, tmp_path, "p.zarr", overwrite=True)
        alias = tmp_path / "alias"
        alias.mkdir()
        (alias / "up").symlink_to(tmp_path)
        with pytest.raises(SourceOverwriteError):
            write_zarr(lazy, alias / "up", "p.zarr", overwrite=True)
        with pytest.raises(TargetExistsError):  # also without overwrite: the name is taken
            write_zarr(lazy, tmp_path, "p.zarr")
        assert lazy["cube"][...].shape == (9, 7, 3)  # still readable
    assert tree_bytes(store) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*entries, "alias"])


def test_writing_a_lazy_layer_into_its_own_store_as_envi_is_refused(tmp_path: Path) -> None:
    """WP-1.7h item 1: write_envi cannot clobber the Zarr store it reads from either: the
    store is not a replaceable ENVI bundle, so nothing changes."""
    store = write_zarr(product_of(cube("float32")), tmp_path, "p.zarr")
    before = tree_bytes(store)
    with read_zarr(store) as lazy, pytest.raises(TargetExistsError):
        write_envi(lazy, "cube", tmp_path, "p.zarr", overwrite=True)
    assert tree_bytes(store) == before


class ChangingLayer(CountingLayer):
    """Runs ``action`` just before its second read (a store edited while it is copied)."""

    def __init__(self, inner: ZarrLayer, action: Any) -> None:
        super().__init__(inner)
        self.action = action

    def read_block(
        self, rows: slice, cols: slice = slice(None), bands: slice = slice(None)
    ) -> NDArray[Any]:
        if len(self.reads) == 1:
            self.action()
        return super().read_block(rows, cols, bands)


def edit_layer_metadata(store: Path) -> None:
    path = store / "cube" / "zarr.json"
    document = json.loads(path.read_text())
    document["attributes"]["orss_layer"]["description"] = "edited during the copy"
    path.write_text(json.dumps(document))


@pytest.mark.parametrize("target", ["zarr", "envi"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_store_changed_during_copy_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, overwrite: bool
) -> None:
    """WP-1.7h item 1: the source's metadata is edited between two block reads; the reader's
    check raises StoreChangedError, the writer lets it through, and the output directory holds
    exactly what it held before (no temporary directory, no partial output; with overwrite an
    earlier product at the target is byte-for-byte intact)."""
    store = make_store(tmp_path, (40, 20, 3))
    monkeypatch.setattr(envi_mod, "WRITE_BLOCK_BYTES", 1000)  # several reads for ENVI too
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    name = "dst.zarr" if target == "zarr" else "dst.envi"
    if overwrite:
        previous = (
            write_zarr(make_product(), out_dir, name)
            if target == "zarr"
            else write_envi(make_product(), "dn", out_dir, name)
        )
        snapshot = tree_bytes(previous)
    lazy = read_zarr(store)
    layer = ChangingLayer(lazy["cube"], lambda: edit_layer_metadata(store))
    product = dataclasses.replace(lazy, layers=(layer,))  # type: ignore[arg-type]

    def convert() -> Path:
        if target == "zarr":
            return write_zarr(product, out_dir, name, chunk_side=8, overwrite=overwrite)
        return write_envi(product, "cube", out_dir, name, interleave="bip", overwrite=overwrite)

    with pytest.raises(StoreChangedError):
        convert()
    assert len(layer.reads) == 2  # it failed on the second read, not later
    expected_entries = [name] if overwrite else []
    assert sorted(p.name for p in out_dir.iterdir()) == expected_entries
    if overwrite:
        assert tree_bytes(out_dir / name) == snapshot
    lazy.close()


def test_writers_refuse_a_closed_product_and_leave_nothing(tmp_path: Path) -> None:
    """WP-1.7h items 1 and 2: copying a product that was closed raises ProductClosedError and
    leaves nothing in the output directory."""
    store = make_store(tmp_path, (16, 8, 3))
    lazy = read_zarr(store)
    lazy.close()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with pytest.raises(ProductClosedError):
        write_zarr(lazy, out_dir, "x.zarr")
    with pytest.raises(ProductClosedError):
        write_envi(lazy, "cube", out_dir, "x.envi")
    assert list(out_dir.iterdir()) == []


def test_a_layer_that_returns_the_wrong_shape_is_refused(tmp_path: Path) -> None:
    """WP-1.7h item 1: a LayerSource whose read_block returns a block of another shape is an
    InvalidProductError, not a corrupted store."""

    class Wrong(CountingLayer):
        def read_block(
            self, rows: slice, cols: slice = slice(None), bands: slice = slice(None)
        ) -> NDArray[Any]:
            return super().read_block(rows, cols, bands)[:-1]

    store = make_store(tmp_path, (16, 8, 3))
    lazy = read_zarr(store)
    product = dataclasses.replace(lazy, layers=(Wrong(lazy["cube"]),))  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError, match="returned shape"):
        write_zarr(product, tmp_path, "dst.zarr")
    lazy.close()


def test_layer_and_zarr_layer_satisfy_the_read_interface(tmp_path: Path) -> None:
    """WP-1.7h item 1: both layer classes return the same block for the same selection, 2-D
    layers refuse a band selection, and both accept being used as a LayerSource."""
    labels = np.arange(30, dtype=np.int32).reshape(5, 6)
    layer2d = Layer("labels", labels, LayerKind.MASK, "1")
    layer3d = product_of(cube("int16", (5, 6, 3))).layers[0]
    store = write_zarr(Product((layer2d, layer3d), make_provenance()), tmp_path, "p.zarr")
    with read_zarr(store) as lazy:
        for memory, stored in ((layer2d, lazy["labels"]), (layer3d, lazy["cube"])):
            source: LayerSource = memory
            other: LayerSource = stored
            np.testing.assert_array_equal(
                source.read_block(slice(1, 4), slice(2, 5)),
                other.read_block(slice(1, 4), slice(2, 5)),
            )
        np.testing.assert_array_equal(
            layer3d.read_block(slice(0, 5), slice(0, 6), slice(1, 2)),
            lazy["cube"].read_block(slice(0, 5), slice(0, 6), slice(1, 2)),
        )
        with pytest.raises(InvalidProductError, match="2-D"):
            layer2d.read_block(slice(0, 2), slice(0, 2), slice(0, 1))
        with pytest.raises(InvalidProductError, match="2-D"):
            lazy["labels"].read_block(slice(0, 2), slice(0, 2), slice(0, 1))


# ------------------------------------------------------------------ item 1: peak memory

_SETUP_SCRIPT = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    import numpy as np
    from orss.io import Provenance, write_zarr
    from orss.io.product import LayerKind

    class Synth:
        name, kind, unit, bands, nodata, description = "cube", LayerKind.OTHER, "1", None, None, ""
        dtype = np.dtype("float32")
        def __init__(self, shape):
            self.shape = shape
        def read_block(self, rows, cols=slice(None), bands=slice(None)):
            r = np.arange(*rows.indices(self.shape[0]), dtype=np.int32)[:, None, None]
            c = np.arange(*cols.indices(self.shape[1]), dtype=np.int32)[None, :, None]
            b = np.arange(*bands.indices(self.shape[2]), dtype=np.int32)[None, None, :]
            return ((r * 7 + c * 3 + b) % 251).astype(np.float32)

    class Source:
        def __init__(self, layer):
            self.layers, self.names = (layer,), (layer.name,)
            self.provenance = Provenance(
                renderer_name="t", renderer_version="1", input_documents_hash="sha256:" + "ab" * 32,
                seed=1, spectra=(), extra={},
            )
            self.georeference = None
        def __getitem__(self, name):
            return self.layers[0]
        def __contains__(self, name):
            return name == "cube"

    # 1600 x 1600 x 20 float32 = 204.8 MB decoded, in chunks of 64 x 64 x 20 (328 kB)
    write_zarr(Source(Synth((1600, 1600, 20))), Path(sys.argv[1]), "src.zarr", chunk_side=64)
    """
)

_CONVERT_SCRIPT = textwrap.dedent(
    """
    import resource, sys, time
    from pathlib import Path
    from orss.io import read_zarr, write_envi, write_zarr
    unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    directory, mode = Path(sys.argv[1]), sys.argv[2]
    with read_zarr(directory / "src.zarr") as product:
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
        started = time.perf_counter()
        if mode == "zarr":
            write_zarr(product, directory, "dst.zarr", chunk_side=128)
        else:
            write_envi(product, "cube", directory, "dst_" + mode + ".envi", interleave=mode)
        seconds = time.perf_counter() - started
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    print(after - before, seconds)
    """
)

LAYER_BYTES = 1600 * 1600 * 20 * 4

# Bound: 80 MB growth of the peak resident size. Origin: measured growth of this conversion on
# macOS (arm64) is 25 MB (bsq), 44 MB (bip), 48 MB (zarr), 53 MB (bil), where bil also holds
# the transposed copy of a 16 MiB block; the bound is ~1.5x the largest. It is 2.6x below the
# 205 MB layer, so a writer that loaded the layer (or two blocks of it, or its float64 copy)
# fails by a wide margin: loading the layer whole costs at least 205 MB. The bound is
# not a timing: no clock is asserted.
MEMORY_BOUND_BYTES = 80 * 10**6


@pytest.fixture(scope="module")
def big_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("big")
    subprocess.run(
        [sys.executable, "-c", _SETUP_SCRIPT, str(directory)],
        check=True,
        timeout=300,
        capture_output=True,
    )
    return directory


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["zarr", "bsq", "bil", "bip"])
def test_converting_a_200_mb_layer_uses_bounded_memory(big_store: Path, mode: str) -> None:
    """WP-1.7h item 1: converting a 204.8 MB (decoded) lazy layer to Zarr (re-chunked) or to
    ENVI (each interleave) grows the peak resident size by less than 80 MB, measured in a
    subprocess with ru_maxrss after the product is open."""
    done = subprocess.run(
        [sys.executable, "-c", _CONVERT_SCRIPT, str(big_store), mode],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    growth, _seconds = done.stdout.split()
    assert int(growth) < MEMORY_BOUND_BYTES, (platform.system(), mode, growth)
    assert int(growth) < LAYER_BYTES // 2
    if mode == "zarr":
        with read_zarr(big_store / "dst.zarr") as out, read_zarr(big_store / "src.zarr") as src:
            for r in (0, 777, 1599):  # spot check rows of the copy against the source
                np.testing.assert_array_equal(out["cube"][r], src["cube"][r])


# ------------------------------------------------------------------ item 2: close


def test_close_releases_the_descriptor_and_blocks_reads(tmp_path: Path) -> None:
    """WP-1.7h item 2: close() releases the directory descriptor at once; a read afterwards
    raises ProductClosedError naming the store; closing again does nothing; metadata that
    needs no read (names, provenance) and layers already loaded stay usable."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    baseline = open_fd_count(store)
    product = read_zarr(store)
    assert open_fd_count(store) == baseline + 1
    loaded = product["radiance"].load()
    assert not product.closed
    product.close()
    assert product.closed
    assert open_fd_count(store) == baseline
    with pytest.raises(ProductClosedError, match=r"p\.zarr"):
        product["radiance"][...]
    with pytest.raises(ProductClosedError):
        product["radiance"].load()
    with pytest.raises(ProductClosedError):
        product.load()
    with pytest.raises(ProductClosedError):
        product["labels"].read_block(slice(0, 1))
    product.close()  # harmless
    assert open_fd_count(store) == baseline
    assert product.names == ("radiance", "dn", "labels")
    assert product.provenance is not None
    assert loaded.data.shape == (6, 5, 4)


def test_context_manager_closes_even_on_error(tmp_path: Path) -> None:
    """WP-1.7h item 2: ``with read_zarr(path) as product`` closes on leaving the block,
    whether it ends normally or by an exception."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    baseline = open_fd_count(store)
    with read_zarr(store) as product:
        assert product["labels"][...].shape == (6, 5)
    assert product.closed
    with pytest.raises(RuntimeError), read_zarr(store) as failed:
        raise RuntimeError("boom")
    assert failed.closed
    assert open_fd_count(store) == baseline


def test_50_open_close_cycles_leak_no_descriptor(tmp_path: Path) -> None:
    """WP-1.7h item 2 (WP-1.7i item 13: 50 cycles instead of 200; a leak of one descriptor per
    cycle shows at 50 as at 200): open/read/close cycles leave the process's descriptor count
    where it started (the unfixed behaviour held every one until garbage collection)."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    gc.collect()
    baseline = open_fd_count(store)
    for _ in range(50):
        with read_zarr(store) as product:
            product["labels"][0]
        assert open_fd_count(store) <= baseline + 1
    assert open_fd_count(store) == baseline


def test_unclosed_products_release_their_descriptors_when_collected(tmp_path: Path) -> None:
    """WP-1.7h item 2 (WP-1.7i item 13: 50 products): products opened and dropped without
    close() hold descriptors, and gc.collect() releases all of them."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    gc.collect()
    baseline = open_fd_count(store)
    products = [read_zarr(store) for _ in range(50)]
    for product in products:
        product["labels"][0]
    assert open_fd_count(store) >= baseline + 50
    del products, product
    gc.collect()
    assert open_fd_count(store) == baseline
