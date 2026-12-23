"""WP-1.7b: tests for the Zarr v3 product store (AC3, AC6, AC7 and AC8 for Zarr)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import stat
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tests.io.conftest import make_product, make_provenance, peak_allocation, tree_bytes

import orss.io.zarr_io as zio
from orss.errors import (
    CorruptProductError,
    InvalidProductError,
    LimitExceededError,
    MissingProvenanceError,
    ProductNotFoundError,
    ProductWriteError,
    TargetExistsError,
    UnsafePathError,
    UnsupportedProductError,
)
from orss.io import BandTable, Layer, LayerKind, Product, ReadLimits
from orss.io.zarr_io import (
    ZarrLayer,
    ZarrProduct,
    default_chunk_shape,
    read_zarr,
    write_zarr,
)

DTYPES = ["uint8", "int16", "uint16", "int32", "float32", "float64"]
ALL_DTYPES = ["bool", "int8", "uint32", "int64", "uint64", *DTYPES]
SHAPES = [(3, 4, 5), (1, 4, 5), (3, 1, 5), (3, 4, 1), (7, 2, 3)]


def make_cube(shape: tuple[int, int, int], dtype: str) -> np.ndarray[Any, Any]:
    """value = 10000*row + 100*col + band, reduced for small integer types, so that swapping
    any two axes changes the array."""
    r, c, b = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    if dtype == "uint8":
        values = (7 * r + 11 * c + 3 * b + 1) % 251
    elif dtype == "int8":
        values = (7 * r + 11 * c + 3 * b) % 251 - 125
    elif dtype == "bool":
        values = (r + 2 * c + 3 * b) % 3 == 0
    elif dtype == "int16":
        values = 10000 * r + 100 * c + b - 15000
    else:
        values = 10000 * r + 100 * c + b
    return values.astype(dtype)


def table(bands: int, offset: float = 0.0, fwhm: bool = True, names: bool = True) -> BandTable:
    centres = 400.0 + offset + 12.5 * np.arange(bands) + 0.1
    return BandTable(
        tuple(centres),
        tuple(5.0 + 0.25 * np.arange(bands)) if fwhm else None,
        tuple(f"band {i}-x_y" for i in range(bands)) if names else None,
    )


def cube_product(shape: tuple[int, int, int], dtype: str, **kw: Any) -> Product:
    bands = table(shape[2])
    nodata = None if dtype in ("bool",) or dtype.startswith("float") else 3
    layer = Layer("cube", make_cube(shape, dtype), LayerKind.TRUTH, "1", bands, nodata=nodata)
    return Product((layer,), make_provenance(), **kw)


def bits(a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The array as raw unsigned integers, so NaN payloads and -0.0 compare exactly."""
    if a.dtype.kind == "f":
        return a.view(f"u{a.dtype.itemsize}")
    return a


def same_nodata(a: int | float | None, b: int | float | None) -> bool:
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and bool(np.isnan(b))
    return a == b and type(a) is type(b)


def assert_same(expected: Product, actual: Product, dtypes: dict[str, str] | None = None) -> None:
    """Exact equality of names, shapes, dtypes, bytes and every piece of metadata."""
    dtypes = dtypes or {}
    assert actual.names == expected.names
    assert actual.provenance == expected.provenance
    assert actual.georeference == expected.georeference
    for want, got in zip(expected.layers, actual.layers, strict=True):
        assert got.shape == want.shape
        assert got.dtype == np.dtype(dtypes.get(want.name, want.dtype.name))
        assert np.array_equal(bits(got.data), bits(want.data.astype(got.dtype)))
        assert (got.kind, got.unit, got.bands, got.description) == (
            want.kind,
            want.unit,
            want.bands,
            want.description,
        )
        assert same_nodata(got.nodata, want.nodata)


def roundtrip(product: Product, tmp_path: Path, **kw: Any) -> Product:
    out = write_zarr(product, tmp_path, "p.zarr", **kw)
    return read_zarr(out).load()


# --------------------------------------------------------------------- task 1: round trips


def test_roundtrip_default_product(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC3: the shared three-layer product (float cube with NaN, uint16 cube, int32
    mask) round-trips exactly, with provenance, georeference and metadata."""
    assert_same(product, roundtrip(product, tmp_path))


def test_roundtrip_single_layer_2d_mask(tmp_path: Path) -> None:
    """WP-1.7 AC3: a product with one 2-D mask layer round-trips."""
    data = make_cube((5, 3, 1), "int16")[:, :, 0]
    p = Product((Layer("m", data, LayerKind.MASK, "1", nodata=-14000),), make_provenance())
    assert_same(p, roundtrip(p, tmp_path))


def test_roundtrip_mixed_3d_and_2d_layers_with_different_band_tables(tmp_path: Path) -> None:
    """WP-1.7 AC3: layers with differing band counts, centres, FWHM, names, units, kinds and
    nodata keep their own metadata (no mix-up between layers)."""
    shape = (4, 6)
    a = Layer(
        "radiance",
        make_cube((*shape, 3), "float32"),
        LayerKind.RADIANCE,
        "W m-2 sr-1 nm-1",
        table(3, 0.0),
        description="first",
    )
    b = Layer(
        "dn",
        make_cube((*shape, 5), "uint16"),
        LayerKind.DIGITAL_NUMBER,
        "DN",
        table(5, 1000.0, fwhm=False),
        nodata=65535,
        description="second",
    )
    c = Layer("ids", make_cube((*shape, 1), "int32")[..., 0], LayerKind.MASK, "1", nodata=-1)
    d = Layer(
        "refl",
        make_cube((*shape, 2), "float64"),
        LayerKind.REFLECTANCE,
        "1",
        table(2, 5.0, names=False),
        nodata=float("nan"),
    )
    p = Product((a, b, c, d), make_provenance(), georeference={"epsg": 4326, "x": [1.5, 2]})
    out = roundtrip(p, tmp_path, keep_dtype=True)
    assert_same(p, out)
    assert out["dn"].bands is not None
    assert out["dn"].bands.fwhm_nm is None
    assert out["refl"].bands is not None
    assert out["refl"].bands.names is None
    assert out["radiance"].bands != out["dn"].bands


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_roundtrip_every_dtype_and_shape(tmp_path: Path, dtype: str, shape: Any) -> None:
    """WP-1.7 AC3: every supported dtype and shapes with a single row, column or band round-trip
    exactly (values encode row, column and band, so an axis mix-up is visible) when the dtype is
    preserved."""
    p = cube_product(shape, dtype)
    assert_same(p, roundtrip(p, tmp_path, keep_dtype=True))


def test_make_cube_detects_axis_mixups() -> None:
    """Test oracle: the cube differs under every axis permutation (so round-trip tests would
    notice a swap), for a shape whose axes all differ."""
    cube = make_cube((3, 4, 5), "float64")
    for perm in [(1, 0, 2), (0, 2, 1), (2, 1, 0)]:
        t = np.transpose(cube, perm)
        assert t.shape != cube.shape or not np.array_equal(t, cube)
    assert len(np.unique(cube)) == cube.size


def test_roundtrip_big_endian_input(tmp_path: Path) -> None:
    """WP-1.7 AC3: a big-endian array is stored little-endian and reads back equal in value."""
    be = make_cube((3, 4, 2), "float64").astype(">f8")
    p = Product((Layer("t", be, LayerKind.TRUTH, "1", table(2)),), make_provenance(), None)
    out = roundtrip(p, tmp_path, keep_dtype=True)
    assert np.array_equal(out["t"].data, be.astype("<f8"))
    assert out["t"].dtype == np.dtype("float64")


# --------------------------------------------------------------------- task 2: dtype rule


def test_float64_is_float32_by_default(tmp_path: Path) -> None:
    """WP-1.7 AC3: float64 input is stored as float32 by default, and the stored values are
    exactly ``astype(float32)`` of the input."""
    rng = np.random.default_rng(np.random.SeedSequence(5))
    data = rng.normal(0, 1e3, (5, 6, 4))
    p = Product((Layer("t", data, LayerKind.TRUTH, "1", table(4)),), make_provenance())
    out = write_zarr(p, tmp_path, "p.zarr")
    assert zarr.open_group(out, mode="r")["t"].dtype == np.dtype("float32")
    back = read_zarr(out)
    assert back["t"].dtype == np.dtype("float32")
    assert back["t"].source_dtype == "float64"
    assert np.array_equal(bits(back["t"].load().data), bits(data.astype(np.float32)))


def test_float64_preserved_on_request(tmp_path: Path) -> None:
    """WP-1.7 AC3: keep_dtype=True stores float64 and reads back bit-exact, including values
    float32 cannot represent."""
    data = np.full((3, 3, 2), 1.0 + 2.0**-40)
    p = Product((Layer("t", data, LayerKind.TRUTH, "1", table(2)),), make_provenance())
    out = roundtrip(p, tmp_path, keep_dtype=True)
    assert out["t"].dtype == np.dtype("float64")
    assert np.array_equal(out["t"].data, data)
    assert not np.array_equal(data.astype(np.float32).astype(np.float64), data)


def test_integer_and_bool_layers_never_converted(tmp_path: Path) -> None:
    """WP-1.7 AC3: integer and bool layers keep their dtype with and without keep_dtype."""
    layers = tuple(
        Layer(f"l_{d}", make_cube((3, 4, 1), d)[..., 0], LayerKind.MASK, "1")
        for d in ("uint8", "int16", "uint16", "int32", "uint64", "bool")
    )
    p = Product(layers, make_provenance())
    for keep in (False, True):
        sub = tmp_path / f"k{keep}"
        sub.mkdir()
        out = roundtrip(p, sub, keep_dtype=keep)
        assert [layer.dtype.name for layer in out.layers] == [
            layer.dtype.name for layer in p.layers
        ]
        assert_same(p, out)


def test_float32_overflow_is_an_error(tmp_path: Path) -> None:
    """WP-1.7 AC3: a finite float64 beyond the float32 range is refused (never written as inf),
    leaving nothing behind; with keep_dtype=True it is stored."""
    data = np.full((2, 2, 1), 1e300)
    p = Product((Layer("t", data, LayerKind.TRUTH, "1", table(1)),), make_provenance())
    with pytest.raises(InvalidProductError, match="float32 range"):
        write_zarr(p, tmp_path, "p.zarr")
    assert list(tmp_path.iterdir()) == []
    assert_same(p, roundtrip(p, tmp_path, keep_dtype=True))


def test_float64_inf_and_nan_survive_float32_default(tmp_path: Path) -> None:
    """WP-1.7 AC3: float64 inf and NaN are not mistaken for overflow in the default narrowing."""
    data = np.array([[[np.inf, -np.inf, np.nan, 1.5]]])
    p = Product((Layer("t", data, LayerKind.TRUTH, "1", table(4)),), make_provenance())
    out = roundtrip(p, tmp_path)
    assert np.array_equal(out["t"].data, data.astype(np.float32), equal_nan=True)


# --------------------------------------------------------------------- task 3: independent reader


def test_independent_reader_values_chunks_codecs_attrs(tmp_path: Path) -> None:
    """WP-1.7 AC3: plain zarr calls (not the ORSS reader) see the documented layout: values,
    chunk shape, codec chain (bytes little-endian, zstd, crc32c), fill value, dimension names,
    band tables, units, kinds and provenance in attributes."""
    product = make_product(georeference=True)
    out = write_zarr(product, tmp_path, "p.zarr")
    group = zarr.open_group(out, mode="r")
    assert group.metadata.zarr_format == 3
    assert sorted(group.keys()) == sorted(product.names)
    attrs = dict(group.attrs)
    assert set(attrs) == {"orss_product", "provenance", "georeference"}
    assert attrs["orss_product"] == {
        "format": "orss.product",
        "format_version": 1,
        "layers": list(product.names),
    }
    assert product.provenance is not None
    assert attrs["provenance"] == product.provenance.to_dict()
    assert attrs["georeference"] == {"note": "reserved for WP-3.x"}
    for layer in product.layers:
        arr = group[layer.name]
        assert isinstance(arr, zarr.Array)
        assert arr.shape == layer.shape
        assert arr.chunks == layer.shape  # tiny arrays: one chunk
        assert np.array_equal(bits(arr[...]), bits(layer.data))
        meta = arr.metadata.to_dict()
        assert tuple(meta["dimension_names"]) == ("row", "col", "band")[: layer.data.ndim]
        codecs = meta["codecs"]
        assert [c["name"] for c in codecs] == ["bytes", "zstd", "crc32c"]
        assert codecs[0]["configuration"] == {"endian": "little"}
        assert codecs[1]["configuration"]["level"] == zio.ZSTD_LEVEL
        info = arr.attrs["orss_layer"]
        assert isinstance(info, dict)
        assert info["unit"] == layer.unit
        assert info["kind"] == layer.kind.value
        assert info["source_dtype"] == layer.dtype.name
        if layer.bands is None:
            assert info["bands"] is None
        else:
            assert info["bands"]["centre_nm"] == list(layer.bands.centre_nm)
            assert info["bands"]["fwhm_nm"] == list(layer.bands.fwhm_nm or ())
            assert info["bands"]["names"] == list(layer.bands.names or ())
    assert group["dn"].attrs["orss_layer"]["nodata"] == 4095  # type: ignore[index]
    assert group["labels"].attrs["orss_layer"]["nodata"] == -1  # type: ignore[index]
    # Float fill value is NaN; int fill is the nodata value.
    assert np.isnan(group["radiance"].fill_value)  # type: ignore[arg-type]


def test_default_chunk_shape_rules() -> None:
    """WP-1.7 AC3/AC8: documented default chunking: 256x256 pixels with all bands, halved while
    a chunk exceeds 16 MiB, floor 16, never larger than the array."""
    assert default_chunk_shape((1024, 1024, 200), 4) == (128, 128, 200)
    assert default_chunk_shape((1000, 1000), 4) == (256, 256)
    assert default_chunk_shape((10, 300, 3), 4) == (10, 256, 3)
    assert default_chunk_shape((5000, 5000, 4096), 8) == (16, 16, 4096)
    c = default_chunk_shape((1024, 1024, 200), 4)
    assert np.prod(c) * 4 <= zio.MAX_DEFAULT_CHUNK_BYTES


# --------------------------------------------------------------------- task 4: lazy reading


def test_open_is_lazy_and_load_matches(tmp_path: Path) -> None:
    """WP-1.7 AC3: opening a store holding a 64 MB layer allocates far less than the layer; the
    layer is a lazy ZarrLayer; slicing and load() return equal data."""
    data = np.zeros((2000, 2000, 4), np.float32)
    data[::97, ::89, :] = 3.5
    p = Product((Layer("t", data, LayerKind.TRUTH, "1", table(4), copy=False),), make_provenance())
    out = write_zarr(p, tmp_path, "p.zarr")
    del p
    with peak_allocation() as peak:
        opened = read_zarr(out)
    assert peak() < 4_000_000
    assert isinstance(opened, ZarrProduct)
    assert isinstance(opened.layers[0], ZarrLayer)
    assert opened["t"].shape == (2000, 2000, 4)
    assert (opened.rows, opened.cols, opened["t"].n_bands) == (2000, 2000, 4)
    block = opened["t"][97:200, 89:300]
    assert np.array_equal(block, data[97:200, 89:300])
    loaded = opened["t"].load()
    assert isinstance(loaded, Layer)
    assert np.array_equal(loaded.data, data)
    assert not loaded.data.flags.writeable
    with pytest.raises(KeyError):
        opened["missing"]


def test_lazy_selection_errors(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC3: an invalid selection on a lazy layer raises InvalidProductError."""
    opened = read_zarr(write_zarr(product, tmp_path, "p.zarr"))
    with pytest.raises(InvalidProductError):
        opened["radiance"][100, 0, 0]
    with pytest.raises(InvalidProductError):
        opened["radiance"][0, 0, 0, 0]


# --------------------------------------------------------------------- task 5: special values


def test_special_float_values_bit_exact(tmp_path: Path) -> None:
    """WP-1.7 AC3: NaN (including a payload NaN), +/-inf, -0.0 and subnormals survive bit for bit
    in float32 and float64 layers written with the dtype preserved."""
    for dtype, uint in (("float32", "uint32"), ("float64", "uint64")):
        info = np.finfo(dtype)
        sub = np.array([info.smallest_subnormal, -info.smallest_subnormal, info.tiny / 2], dtype)
        payload = np.array([0x7FC00001 if dtype == "float32" else 0x7FF8000000000001], uint)
        payload_nan = payload.view(dtype)
        vals = np.concatenate(
            [
                np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, info.max, -info.max], dtype),
                sub,
                payload_nan,
            ]
        )
        data = np.tile(vals, (2, 1))[:, :, None]  # (2, n, 1)
        p = Product((Layer("t", data, LayerKind.TRUTH, "1", table(1)),), make_provenance())
        sub_dir = tmp_path / dtype
        sub_dir.mkdir()
        out = roundtrip(p, sub_dir, keep_dtype=True)
        assert np.array_equal(out["t"].data.view(uint), data.view(uint))
        assert np.signbit(out["t"].data[0, 4, 0])


def test_integer_extremes_survive(tmp_path: Path) -> None:
    """WP-1.7 AC3: the minimum and maximum of every integer dtype survive, including nodata at
    the extreme."""
    layers = []
    for d in ("uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64"):
        info = np.iinfo(d)
        data = np.array([[info.min, info.max, 0, 1]], dtype=d)
        layers.append(Layer(f"l_{d}", data, LayerKind.MASK, "1", nodata=int(info.max)))
    p = Product(tuple(layers), make_provenance())
    assert_same(p, roundtrip(p, tmp_path))


# --------------------------------------------------------------------- task 6: chunk boundaries


@pytest.mark.parametrize("rows", [8, 9, 3, 16, 1])
@pytest.mark.parametrize("cols", [8, 9, 5])
def test_chunk_boundaries(tmp_path: Path, rows: int, cols: int) -> None:
    """WP-1.7 AC3: with chunk_side=4 shapes that are an exact multiple, one more than a
    multiple, and smaller than one chunk all round-trip; the last partial chunk is written
    (every chunk file exists) and read."""
    p = cube_product((rows, cols, 3), "int32")
    out = write_zarr(p, tmp_path, "p.zarr", chunk_side=4)
    arr = zarr.open_group(out, mode="r")["cube"]
    assert isinstance(arr, zarr.Array)
    assert arr.chunks == (min(4, rows), min(4, cols), 3)
    n_expected = -(-rows // 4) * -(-cols // 4)
    assert arr.nchunks == n_expected == arr.nchunks_initialized
    files = [f for f in tree_bytes(out) if f.startswith("cube/c/")]
    assert len(files) == n_expected
    back = read_zarr(out)
    assert back["cube"].chunks == arr.chunks
    assert_same(p, back.load())
    # the last (partial) chunk region read on its own
    last = back["cube"][(rows - 1) // 4 * 4 :, (cols - 1) // 4 * 4 :]
    assert np.array_equal(last, p["cube"].data[(rows - 1) // 4 * 4 :, (cols - 1) // 4 * 4 :])


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "4"])
def test_bad_chunk_side_rejected(tmp_path: Path, product: Product, bad: Any) -> None:
    """WP-1.7 AC3: chunk_side must be a positive int."""
    with pytest.raises(InvalidProductError):
        write_zarr(product, tmp_path, "p.zarr", chunk_side=bad)
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------- task 7: hostile stores


def edit_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


@pytest.fixture
def store(tmp_path: Path, product: Product) -> Path:
    return write_zarr(product, tmp_path, "s.zarr")


def test_baseline_store_reads(store: Path) -> None:
    """Test oracle: the unmodified store used by the hostile-store tests reads fine."""
    assert read_zarr(store).names == ("radiance", "dn", "labels")


def test_enormous_declared_shape_rejected_without_allocation(store: Path) -> None:
    """WP-1.7 AC8/hostile: metadata declaring 10^9 x 10^9 raises LimitExceededError, allocating
    almost nothing."""
    edit_json(store / "radiance" / "zarr.json", lambda d: d.update(shape=[10**9, 10**9, 4]))
    with peak_allocation() as peak, pytest.raises(LimitExceededError):
        read_zarr(store)
    assert peak() < 2_000_000


def test_in_limit_shape_with_millions_of_chunks_rejected_quickly(store: Path) -> None:
    """WP-1.7 hostile (bug found): a shape inside the byte limits (30000 x 30000, 14 GB) whose
    6x5 chunks would be 30 million files is refused with LimitExceededError before zarr probes
    every chunk key (it used to take minutes)."""
    for name in ("radiance", "dn", "labels"):

        def change(d: dict[str, Any]) -> None:
            d["shape"] = [30000, 30000, *d["shape"][2:]]

        edit_json(store / name / "zarr.json", change)
    with peak_allocation() as peak, pytest.raises(LimitExceededError, match="chunks"):
        read_zarr(store)
    assert peak() < 2_000_000


def test_in_limit_shape_with_few_chunks_but_missing(store: Path) -> None:
    """WP-1.7 hostile: a shape inside the limits with big chunks (14 GB declared, 1 chunk file
    present of 100 needed) is CorruptProductError (missing chunks) without allocating the array."""
    for name in ("radiance", "dn", "labels"):

        def change(d: dict[str, Any]) -> None:
            d["shape"] = [30000, 30000, *d["shape"][2:]]
            d["chunk_grid"]["configuration"]["chunk_shape"][:2] = [3000, 3000]

        edit_json(store / name / "zarr.json", change)
    with peak_allocation() as peak, pytest.raises(CorruptProductError, match="missing"):
        read_zarr(store)
    assert peak() < 2_000_000


def test_enormous_chunk_shape_rejected(store: Path) -> None:
    """WP-1.7 hostile: an enormous declared chunk shape raises LimitExceededError."""

    def change(d: dict[str, Any]) -> None:
        d["chunk_grid"]["configuration"]["chunk_shape"] = [10**6, 10**6, 4]

    edit_json(store / "radiance" / "zarr.json", change)
    with peak_allocation() as peak, pytest.raises(LimitExceededError):
        read_zarr(store)
    assert peak() < 2_000_000


def test_custom_limits_enforced(store: Path) -> None:
    """WP-1.7 hostile: ReadLimits are honoured (rows, layer count, metadata size)."""
    with pytest.raises(LimitExceededError):
        read_zarr(store, limits=ReadLimits(max_rows=5))
    with pytest.raises(LimitExceededError):
        read_zarr(store, limits=ReadLimits(max_layers=2))
    with pytest.raises(LimitExceededError):
        read_zarr(store, limits=ReadLimits(max_metadata_bytes=100))
    with pytest.raises(LimitExceededError):
        read_zarr(store, limits=ReadLimits(max_files=3))
    with pytest.raises(LimitExceededError):
        read_zarr(store, limits=ReadLimits(max_chunk_bytes=50))
    with pytest.raises(InvalidProductError):
        read_zarr(store, limits="no")  # type: ignore[arg-type]


def test_missing_chunk_file_is_corrupt(store: Path) -> None:
    """WP-1.7 hostile: the writer writes every chunk (write_empty_chunks), so a missing chunk
    file is an error (CorruptProductError), not a silent fill value."""
    (store / "radiance" / "c" / "0" / "0" / "0").unlink()
    with pytest.raises(CorruptProductError, match="missing"):
        read_zarr(store)


def test_truncated_chunk_is_corrupt(store: Path) -> None:
    """WP-1.7 hostile: a truncated chunk raises CorruptProductError when read."""
    chunk = store / "radiance" / "c" / "0" / "0" / "0"
    chunk.write_bytes(chunk.read_bytes()[:10])
    layer = read_zarr(store)["radiance"]
    with pytest.raises(CorruptProductError):
        layer[...]
    with pytest.raises(CorruptProductError):
        layer.load()


def test_bitflipped_chunk_is_corrupt(store: Path) -> None:
    """WP-1.7 hostile: a corrupted chunk body fails the crc32c check (CorruptProductError)."""
    chunk = store / "dn" / "c" / "0" / "0" / "0"
    raw = bytearray(chunk.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    chunk.write_bytes(bytes(raw))
    with pytest.raises(CorruptProductError):
        read_zarr(store)["dn"].load()


def test_chunk_that_decodes_to_garbage_size_is_corrupt(store: Path) -> None:
    """WP-1.7 hostile: an empty chunk file raises CorruptProductError."""
    (store / "labels" / "c" / "0" / "0").write_bytes(b"")
    with pytest.raises(CorruptProductError):
        read_zarr(store)["labels"].load()


@pytest.mark.parametrize("payload", [b"not json", b"", b"[1, 2]", b'{"a": NaN}', b"\xff\xfe"])
@pytest.mark.parametrize("which", ["zarr.json", "radiance/zarr.json"])
def test_metadata_not_json(store: Path, which: str, payload: bytes) -> None:
    """WP-1.7 hostile: group or array metadata that is not a JSON object raises
    CorruptProductError."""
    (store / which).write_bytes(payload)
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_duplicate_json_keys_rejected(store: Path) -> None:
    """WP-1.7 hostile: duplicate keys in metadata are refused (ambiguity), CorruptProductError."""
    text = (store / "labels" / "zarr.json").read_text()
    (store / "labels" / "zarr.json").write_text(
        text.replace('"node_type"', '"shape": [1,1], "node_type"', 1)
    )
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_missing_group_attribute_provenance(store: Path) -> None:
    """WP-1.7 hostile: a store without the provenance attribute is refused
    (CorruptProductError)."""
    edit_json(store / "zarr.json", lambda d: d["attributes"].pop("provenance"))
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_provenance_null_or_invalid(store: Path) -> None:
    """WP-1.7 hostile: a null provenance, an unknown key, or a bad seed raises
    CorruptProductError."""
    original = (store / "zarr.json").read_text()
    for change in (
        lambda d: d["attributes"].update(provenance=None),
        lambda d: d["attributes"]["provenance"].update(unknown=1),
        lambda d: d["attributes"]["provenance"].update(seed="seven"),
        lambda d: d["attributes"]["provenance"].update(input_documents_hash="has space"),
        lambda d: d["attributes"].update(provenance=5),
    ):
        (store / "zarr.json").write_text(original)
        edit_json(store / "zarr.json", change)
        with pytest.raises(CorruptProductError):
            read_zarr(store)


def test_band_table_length_disagrees(store: Path) -> None:
    """WP-1.7 hostile: a band table whose length differs from the array's band count raises
    CorruptProductError."""

    def change(d: dict[str, Any]) -> None:
        b = d["attributes"]["orss_layer"]["bands"]
        b["centre_nm"] = b["centre_nm"][:-1]
        b["fwhm_nm"] = b["fwhm_nm"][:-1]
        b["names"] = b["names"][:-1]

    edit_json(store / "radiance" / "zarr.json", change)
    with pytest.raises(CorruptProductError):
        read_zarr(store)


@pytest.mark.parametrize(
    "change",
    [
        lambda a: a.update(unit=5),
        lambda a: a.update(unit="parsecs"),
        lambda a: a.update(description=[1]),
        lambda a: a.update(bands="x"),
        lambda a: a.update(bands={"centre_nm": "x", "fwhm_nm": None, "names": None}),
        lambda a: a.update(nodata="five"),
        lambda a: a.update(nodata=1.5),
        lambda a: a.update(nodata=True),
        lambda a: a.update(nodata=10**30),
        lambda a: a.update(source_dtype="complex64"),
        lambda a: a.update(source_dtype=7),
        lambda a: a.update(extra=1),
        lambda a: a.pop("kind"),
    ],
)
def test_layer_attribute_wrong_type_or_value(store: Path, change: Callable[..., None]) -> None:
    """WP-1.7 hostile: wrongly typed or out-of-range layer attributes raise CorruptProductError."""
    edit_json(store / "dn" / "zarr.json", lambda d: change(d["attributes"]["orss_layer"]))
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_layer_attributes_not_an_object(store: Path) -> None:
    """WP-1.7 hostile: orss_layer that is a list, or missing, raises CorruptProductError."""
    edit_json(store / "dn" / "zarr.json", lambda d: d["attributes"].update(orss_layer=[1]))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    edit_json(store / "dn" / "zarr.json", lambda d: d.update(attributes={}))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    edit_json(store / "dn" / "zarr.json", lambda d: d.update(attributes=3))
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_unknown_layer_kind(store: Path) -> None:
    """WP-1.7 hostile: an unknown layer kind raises CorruptProductError."""
    edit_json(
        store / "dn" / "zarr.json",
        lambda d: d["attributes"]["orss_layer"].update(kind="sparkles"),
    )
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_kind_inconsistent_with_dtype(store: Path) -> None:
    """WP-1.7 hostile: a kind that disagrees with the array dtype (radiance on integers) raises
    CorruptProductError."""
    edit_json(
        store / "dn" / "zarr.json",
        lambda d: d["attributes"]["orss_layer"].update(kind="radiance", unit="W m-2 sr-1 nm-1"),
    )
    with pytest.raises(CorruptProductError):
        read_zarr(store)


@pytest.mark.parametrize("evil", ["../x", "/etc", "a/b", "..", "UPPER", "", "x" * 80, None, 5])
def test_layer_name_escape(store: Path, evil: Any) -> None:
    """WP-1.7 hostile: a layer name in the group metadata that tries to leave the store
    (or is otherwise invalid) is refused with CorruptProductError; nothing outside is read."""
    outside = store.parent / "x"
    outside.mkdir()
    edit_json(store / "zarr.json", lambda d: d["attributes"]["orss_product"]["layers"].append(evil))
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_layers_list_mismatches_directories(store: Path) -> None:
    """WP-1.7 hostile: declared layers that differ from the store's entries (extra directory or
    missing directory, duplicate names, empty list) raise CorruptProductError."""
    (store / "extra").mkdir()
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    (store / "extra").rmdir()
    edit_json(store / "zarr.json", lambda d: d["attributes"]["orss_product"]["layers"].append("dn"))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    edit_json(store / "zarr.json", lambda d: d["attributes"]["orss_product"].update(layers=[]))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    edit_json(store / "zarr.json", lambda d: d["attributes"]["orss_product"].update(layers="dn"))
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_product_attribute_variants(store: Path) -> None:
    """WP-1.7 hostile: wrong format name, version, or key set; newer version raises
    UnsupportedProductError."""
    base = (store / "zarr.json").read_text()

    def reset() -> None:
        (store / "zarr.json").write_text(base)

    edit_json(store / "zarr.json", lambda d: d["attributes"]["orss_product"].update(format="x"))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    reset()
    edit_json(
        store / "zarr.json", lambda d: d["attributes"]["orss_product"].update(format_version=99)
    )
    with pytest.raises(UnsupportedProductError):
        read_zarr(store)
    reset()
    for bad in (0, "1", None, 1.0):
        edit_json(
            store / "zarr.json",
            lambda d, bad=bad: d["attributes"]["orss_product"].update(format_version=bad),
        )
        with pytest.raises(CorruptProductError):
            read_zarr(store)
        reset()
    edit_json(store / "zarr.json", lambda d: d["attributes"]["orss_product"].update(extra=1))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    reset()
    edit_json(store / "zarr.json", lambda d: d["attributes"].update(orss_product=[]))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    reset()
    edit_json(store / "zarr.json", lambda d: d["attributes"].update(georeference=[1]))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    reset()
    edit_json(store / "zarr.json", lambda d: d["attributes"].update(extra=1))
    with pytest.raises(CorruptProductError):
        read_zarr(store)
    reset()
    edit_json(store / "zarr.json", lambda d: d.update(node_type="array"))
    with pytest.raises(CorruptProductError):
        read_zarr(store)


def test_array_metadata_variants(store: Path) -> None:
    """WP-1.7 hostile: array metadata that is not an array, has a bad shape, data type, chunk grid
    or chunk shape raises a specific ORSS error."""
    base = (store / "radiance" / "zarr.json").read_text()
    cases: list[tuple[Callable[[dict[str, Any]], None], type[Exception]]] = [
        (lambda d: d.update(node_type="group"), CorruptProductError),
        (lambda d: d.update(shape=[4]), CorruptProductError),
        (lambda d: d.update(shape=[1, 2, 3, 4]), CorruptProductError),
        (lambda d: d.update(shape=[0, 5, 4]), CorruptProductError),
        (lambda d: d.update(shape=[-1, 5, 4]), CorruptProductError),
        (lambda d: d.update(shape="x"), CorruptProductError),
        (lambda d: d.update(shape=[6.0, 5, 4]), CorruptProductError),
        (lambda d: d.update(data_type="complex64"), UnsupportedProductError),
        (lambda d: d.update(data_type=3), UnsupportedProductError),
        (lambda d: d.update(shape=[7, 5, 4]), CorruptProductError),  # rows differ from others
        (lambda d: d.update(chunk_grid={"name": "rectilinear"}), UnsupportedProductError),
        (lambda d: d.update(chunk_grid=[1]), UnsupportedProductError),
        (lambda d: d.update(chunk_grid={"name": "regular"}), CorruptProductError),
        (
            lambda d: d["chunk_grid"]["configuration"].update(chunk_shape=[6, 5]),
            CorruptProductError,
        ),
        (
            lambda d: d["chunk_grid"]["configuration"].update(chunk_shape=[0, 5, 4]),
            CorruptProductError,
        ),
        (lambda d: d.update(zarr_format=2), UnsupportedProductError),
    ]
    for change, error in cases:
        (store / "radiance" / "zarr.json").write_text(base)
        edit_json(store / "radiance" / "zarr.json", change)
        with pytest.raises(error):
            read_zarr(store)


def test_codec_tampering_is_reported_as_corrupt_or_unsupported(store: Path) -> None:
    """WP-1.7 hostile: metadata naming an unknown codec raises an ORSS error, not a raw zarr
    exception."""
    edit_json(
        store / "radiance" / "zarr.json",
        lambda d: d.update(codecs=[{"name": "nonexistent", "configuration": {}}]),
    )
    with pytest.raises((CorruptProductError, UnsupportedProductError)):
        read_zarr(store)


def test_store_path_problems(tmp_path: Path, store: Path) -> None:
    """WP-1.7 hostile: a store path that is missing raises ProductNotFoundError; a symlink (to
    a real store) raises UnsafePathError; a plain file raises CorruptProductError saying a
    directory was expected (code review: it used to be UnsafePathError)."""
    with pytest.raises(ProductNotFoundError):
        read_zarr(tmp_path / "missing.zarr")
    f = tmp_path / "file.zarr"
    f.write_bytes(b"x")
    with pytest.raises(CorruptProductError, match="not a directory"):
        read_zarr(f)
    link = tmp_path / "link.zarr"
    link.symlink_to(store)
    with pytest.raises(UnsafePathError):
        read_zarr(link)


def test_symlink_and_special_files_inside_store(store: Path, tmp_path: Path) -> None:
    """WP-1.7 hostile: a symlinked chunk, layer directory or metadata file inside the store, or
    a FIFO, raises UnsafePathError."""
    secret = tmp_path / "secret"
    secret.write_bytes(b"secret")
    chunk = store / "labels" / "c" / "0" / "0"
    chunk.unlink()
    chunk.symlink_to(secret)
    with pytest.raises(UnsafePathError):
        read_zarr(store)
    chunk.unlink()
    chunk.write_bytes(b"")
    if not hasattr(os, "mkfifo"):
        pytest.skip("Windows has no FIFOs")
    os.mkfifo(store / "fifo")
    with pytest.raises(UnsafePathError):
        read_zarr(store)


def test_symlinked_layer_directory(store: Path, tmp_path: Path) -> None:
    """WP-1.7 hostile: a layer directory replaced by a symlink to another directory is refused."""
    other = tmp_path / "other"
    (store / "dn").rename(other)
    (store / "dn").symlink_to(other)
    with pytest.raises(UnsafePathError):
        read_zarr(store)


def test_zarr_v2_store_unsupported(tmp_path: Path) -> None:
    """WP-1.7 hostile: a Zarr v2 store (.zgroup/.zarray, written by zarr itself) raises a
    specific ORSS error."""
    v2 = tmp_path / "v2.zarr"
    g = zarr.open_group(v2, mode="w", zarr_format=2)
    g.create_array("radiance", shape=(2, 2, 2), dtype="float32", chunks=(2, 2, 2))
    with pytest.raises((CorruptProductError, UnsupportedProductError)):
        read_zarr(v2)


def test_plain_zarr_v3_group_without_orss_attributes(tmp_path: Path) -> None:
    """WP-1.7 hostile: a Zarr v3 group that is not an ORSS product raises CorruptProductError."""
    out = tmp_path / "plain.zarr"
    g = zarr.open_group(out, mode="w", zarr_format=3)
    g.create_array("a", shape=(2, 2), dtype="int32")
    with pytest.raises(CorruptProductError):
        read_zarr(out)


def test_empty_directory_is_not_a_store(tmp_path: Path) -> None:
    """WP-1.7 hostile: an empty directory raises ProductNotFoundError (no zarr.json)."""
    (tmp_path / "e").mkdir()
    with pytest.raises(ProductNotFoundError):
        read_zarr(tmp_path / "e")


def test_oversized_chunk_file_rejected(store: Path) -> None:
    """WP-1.7 hostile: a chunk file larger than max_chunk_bytes is refused before reading."""
    big = store / "labels" / "c" / "0" / "0"
    big.write_bytes(b"\0" * 5000)
    with pytest.raises(LimitExceededError):
        read_zarr(store, limits=ReadLimits(max_chunk_bytes=4096))


def test_dtype_mismatch_between_metadata_and_attribute_source_dtype(store: Path) -> None:
    """WP-1.7 hostile: a bool source_dtype on an integer array does not crash the reader; the
    reader still raises only ORSS errors or returns a product."""
    edit_json(
        store / "dn" / "zarr.json",
        lambda d: d["attributes"]["orss_layer"].update(source_dtype="bool"),
    )
    with contextlib.suppress(CorruptProductError):
        read_zarr(store)


# --------------------------------------------------------------------- task 8: writer safety


def snapshot(root: Path) -> dict[str, str]:
    """Recursive listing with SHA-256 of every file (directories listed too)."""
    out: dict[str, str] = {}
    for dirpath, dirs, files in os.walk(root):
        for d in dirs:
            out[str((Path(dirpath) / d).relative_to(root)) + "/"] = ""
        for f in files:
            p = Path(dirpath) / f
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_refuses_overwrite_and_leaves_target_unchanged(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: an existing target is refused without overwrite=True (TargetExistsError) and
    stays byte-for-byte unchanged; no temporary directory is left."""
    out = write_zarr(product, tmp_path, "p.zarr")
    before = snapshot(tmp_path)
    other = make_product(rows=3, cols=3, bands=2)
    with pytest.raises(TargetExistsError):
        write_zarr(other, tmp_path, "p.zarr")
    assert snapshot(tmp_path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.zarr"]
    assert read_zarr(out).rows == product.rows


def test_overwrite_replaces(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: overwrite=True replaces the existing store atomically with the new content."""
    write_zarr(product, tmp_path, "p.zarr")
    other = make_product(rows=3, cols=4, bands=2)
    out = write_zarr(other, tmp_path, "p.zarr", overwrite=True)
    assert_same(other, read_zarr(out).load())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.zarr"]


def test_overwrite_never_replaces_file_or_symlink(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: a file at the target raises TargetExistsError; a symlink at the target raises
    UnsafePathError even with overwrite=True; the symlink's destination is untouched."""
    (tmp_path / "f.zarr").write_bytes(b"data")
    with pytest.raises(TargetExistsError):
        write_zarr(product, tmp_path, "f.zarr", overwrite=True)
    assert (tmp_path / "f.zarr").read_bytes() == b"data"
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "keep").write_bytes(b"k")
    (tmp_path / "link.zarr").symlink_to(dest)
    for ow in (False, True):
        with pytest.raises(UnsafePathError):
            write_zarr(product, tmp_path, "link.zarr", overwrite=ow)
    assert snapshot(dest) == {"keep": hashlib.sha256(b"k").hexdigest()}
    assert (tmp_path / "link.zarr").is_symlink()


@pytest.mark.parametrize(
    "name", ["../x.zarr", "a/b.zarr", "/abs.zarr", "..", ".", "", ".hidden", "a\\b", "x" * 200]
)
def test_name_escape_refused(tmp_path: Path, product: Product, name: str) -> None:
    """WP-1.7 AC6: a store name that could escape the directory (or is not a plain name) is
    refused with UnsafePathError and nothing is written anywhere."""
    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(UnsafePathError):
        write_zarr(product, base, name)
    assert list(base.iterdir()) == []
    assert [p.name for p in tmp_path.iterdir()] == ["base"]


def test_missing_parent_and_file_as_parent(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: a missing parent directory, or a file as parent, raises ProductWriteError and
    creates nothing."""
    with pytest.raises(ProductWriteError):
        write_zarr(product, tmp_path / "nope", "p.zarr")
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "f").write_bytes(b"")
    with pytest.raises(ProductWriteError):
        write_zarr(product, tmp_path / "f", "p.zarr")
    assert [p.name for p in tmp_path.iterdir()] == ["f"]


@pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)
def test_read_only_parent(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: a read-only parent raises ProductWriteError and leaves nothing behind."""
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.raises(ProductWriteError):
            write_zarr(product, ro, "p.zarr")
        assert list(ro.iterdir()) == []
    finally:
        ro.chmod(stat.S_IRWXU)


def test_parent_given_as_symlink_is_resolved_once(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: a parent directory that is itself a symlink is resolved (documented) and the
    store is written in the real directory."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real)
    out = write_zarr(product, tmp_path / "alias", "p.zarr")
    assert out == real.resolve() / "p.zarr"
    assert (real / "p.zarr").is_dir()


def test_missing_provenance_and_non_product(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC2/AC6: a product without provenance raises MissingProvenanceError and a non-Product
    raises InvalidProductError; nothing is written."""
    bare = Product(product.layers, None)
    with pytest.raises(MissingProvenanceError):
        write_zarr(bare, tmp_path, "p.zarr")
    with pytest.raises(InvalidProductError):
        write_zarr("nope", tmp_path, "p.zarr")  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_failure_midway_leaves_nothing(
    tmp_path: Path, product: Product, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC6: an error raised while writing the second layer (after the first layer is on
    disk) leaves no store and no temporary directory, and is reported as ProductWriteError."""
    real = zio._convert_block
    seen: list[str] = []

    def failing(block: Any, dtype: Any, layer: str) -> Any:
        seen.append(layer)
        if layer != "radiance":
            raise OSError("disk full")
        return real(block, dtype, layer)

    monkeypatch.setattr(zio, "_convert_block", failing)
    with pytest.raises(ProductWriteError, match="disk full"):
        write_zarr(product, tmp_path, "p.zarr")
    assert {"radiance", "dn"} <= set(seen)
    assert list(tmp_path.iterdir()) == []


def test_failure_midway_keeps_existing_target(
    tmp_path: Path, product: Product, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC6: a failure during an overwrite leaves the pre-existing store byte-for-byte
    unchanged and no temporary directory."""
    write_zarr(product, tmp_path, "p.zarr")
    before = snapshot(tmp_path)
    real = zio._convert_block

    def failing(block: Any, dtype: Any, layer: str) -> Any:
        if layer == "labels":
            raise RuntimeError("boom")
        return real(block, dtype, layer)

    monkeypatch.setattr(zio, "_convert_block", failing)
    with pytest.raises(ProductWriteError):
        write_zarr(make_product(rows=3, cols=3, bands=2), tmp_path, "p.zarr", overwrite=True)
    assert snapshot(tmp_path) == before


def test_keyboard_interrupt_cleans_up(
    tmp_path: Path, product: Product, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC6: a KeyboardInterrupt midway propagates unchanged and leaves nothing behind."""

    def failing(block: Any, dtype: Any, layer: str) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(zio, "_convert_block", failing)
    with pytest.raises(KeyboardInterrupt):
        write_zarr(product, tmp_path, "p.zarr")
    assert list(tmp_path.iterdir()) == []


def test_name_with_temp_pattern_not_left(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: a successful write leaves exactly the store in the directory (no temporary or
    backup siblings), also after an overwrite."""
    write_zarr(product, tmp_path, "p.zarr")
    write_zarr(product, tmp_path, "p.zarr", overwrite=True)
    assert [p.name for p in tmp_path.iterdir()] == ["p.zarr"]


# --------------------------------------------------------------------- task 9: determinism


def test_identical_inputs_give_byte_identical_stores(tmp_path: Path) -> None:
    """WP-1.7 AC7: writing the same product to two directories gives the same file list and
    byte-identical files (zstd, crc32c and the sorted-key JSON metadata are deterministic)."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    write_zarr(make_product(), a, "p.zarr")
    write_zarr(make_product(), b, "p.zarr")
    assert snapshot(a / "p.zarr") == snapshot(b / "p.zarr")
    assert tree_bytes(a / "p.zarr") == tree_bytes(b / "p.zarr")
    # also with several chunks and a re-write to a different name
    p = cube_product((9, 11, 3), "float64")
    write_zarr(p, a, "q.zarr", chunk_side=4, keep_dtype=True)
    write_zarr(p, b, "other.zarr", chunk_side=4, keep_dtype=True)
    assert tree_bytes(a / "q.zarr") == tree_bytes(b / "other.zarr")


def test_no_timestamps_hosts_or_paths_in_store(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC7: no file of the store contains a date, a time, the host name, the user name or
    an absolute path (of the store or the temporary directory)."""
    import getpass
    import socket

    out = write_zarr(product, tmp_path, "p.zarr")
    iso = re.compile(rb"\d{4}-\d{2}-\d{2}")
    clock = re.compile(rb"\d{2}:\d{2}:\d{2}")
    needles = [bytes(str(tmp_path), "utf-8"), b".tmp", b"/tmp", b"/Users/", b"/home/"]
    for name in (socket.gethostname(), getpass.getuser()):
        if len(name) > 3:
            needles.append(name.encode())
    for rel, data in tree_bytes(out).items():
        if rel.endswith("zarr.json"):  # text files; chunks are compressed binary
            assert not iso.search(data), rel
            assert not clock.search(data), rel
            for n in needles:
                assert n not in data, (rel, n)
    for p in out.rglob("*"):
        assert p.stat().st_size >= 0
    assert not any(".tmp" in str(p) for p in out.rglob("*"))


def test_content_equal_after_rewrite(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC7: read(write(read(write(p)))) equals p: arrays and attributes are stable."""
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    first = roundtrip(product, tmp_path / "x")
    second = roundtrip(first, tmp_path / "y")
    assert_same(product, second)


# --------------------------------------------------------------------- task 11: property test


@st.composite
def small_products(draw: st.DrawFn) -> tuple[Product, int | None, bool]:
    rows = draw(st.integers(1, 7))
    cols = draw(st.integers(1, 7))
    n_layers = draw(st.integers(1, 3))
    layers = []
    for i in range(n_layers):
        dtype = draw(st.sampled_from(DTYPES))
        bands = draw(st.integers(1, 4))
        is3d = draw(st.booleans())
        shape = (rows, cols, bands) if is3d else (rows, cols)
        n = int(np.prod(shape))
        if dtype.startswith("float"):
            raw = draw(
                st.lists(
                    st.floats(width=32, allow_nan=True, allow_infinity=True),
                    min_size=n,
                    max_size=n,
                )
            )
            data = np.array(raw, dtype=dtype).reshape(shape)
            kind = LayerKind.TRUTH
        else:
            info = np.iinfo(dtype)
            raw_i = draw(
                st.lists(st.integers(int(info.min), int(info.max)), min_size=n, max_size=n)
            )
            data = np.array(raw_i, dtype=dtype).reshape(shape)
            kind = LayerKind.TRUTH
        bt = table(bands, float(draw(st.integers(0, 50)))) if is3d else None
        nodata = None
        if not dtype.startswith("float") and draw(st.booleans()):
            nodata = int(data.flat[0])
        elif dtype.startswith("float") and draw(st.booleans()):
            nodata = float("nan")
        layers.append(Layer(f"l{i}", data, kind, "1", bt, nodata=nodata))
    chunk = draw(st.sampled_from([None, 1, 2, 3]))
    keep = draw(st.booleans())
    return Product(tuple(layers), make_provenance(draw(st.integers(0, 2**31)))), chunk, keep


@settings(
    derandomize=True,
    database=None,
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(small_products())
def test_property_roundtrip_is_identity(
    tmp_path_factory: pytest.TempPathFactory, case: tuple[Product, int | None, bool]
) -> None:
    """WP-1.7 AC3: for random small products (dtypes, shapes, special float values, chunk sizes)
    write then read is the identity: dtypes preserved with keep_dtype, otherwise floats are
    float32 of the input."""
    product, chunk, keep = case
    tmp = tmp_path_factory.mktemp("prop")
    out = write_zarr(product, tmp, "p.zarr", chunk_side=chunk, keep_dtype=keep)
    back = read_zarr(out).load()
    dtypes = {
        layer.name: ("float32" if layer.dtype.kind == "f" and not keep else layer.dtype.name)
        for layer in product.layers
    }
    assert_same(product, back, dtypes)


# --------------------------------------------------------------------- task 10: large cube


class _CubeFile:
    """A 1024 x 1024 x 200 float32 cube on disk as a memory map, filled chunk by chunk so the
    test never holds it in memory. value = row*1000 + col + band/1000 (exactly float32
    representable at the sampled positions we compare)."""

    shape = (1024, 1024, 200)

    def __init__(self, path: Path) -> None:
        self.map = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=self.shape)
        bands = np.arange(self.shape[2], dtype=np.float32) / 8.0
        for r0 in range(0, 1024, 64):
            r = np.arange(r0, r0 + 64, dtype=np.float32)[:, None, None]
            c = np.arange(1024, dtype=np.float32)[None, :, None]
            self.map[r0 : r0 + 64] = r * 1024.0 + c + bands[None, None, :]
        self.map.flush()

    @staticmethod
    def expected(r0: int, r1: int, c0: int, c1: int) -> np.ndarray[Any, Any]:
        r = np.arange(r0, r1, dtype=np.float32)[:, None, None]
        c = np.arange(c0, c1, dtype=np.float32)[None, :, None]
        b = np.arange(200, dtype=np.float32)[None, None, :] / 8.0
        return np.asarray(r * 1024.0 + c + b, dtype=np.float32)


@pytest.mark.slow
def test_large_cube_bounded_memory(tmp_path: Path) -> None:
    """WP-1.7 AC8: a 1024 x 1024 x 200 float32 cube (800 MB) is written from a memory map and
    read back chunk by chunk with peak extra Python/NumPy allocation below 4 default chunks
    (4 x 12.8 MB = 51 MB, bound 64 MB); the full read-back is verified chunk by chunk."""
    import time

    src = _CubeFile(tmp_path / "cube.npy")
    chunk_bytes = 128 * 128 * 200 * 4
    bound = 64_000_000
    layer = Layer(
        "radiance",
        src.map,
        LayerKind.RADIANCE,
        "W m-2 sr-1 nm-1",
        table(200),
        copy=False,
    )
    product = Product((layer,), make_provenance())
    t0 = time.perf_counter()
    with peak_allocation() as peak_w:
        out = write_zarr(product, tmp_path, "big.zarr")
    t_write = time.perf_counter() - t0
    assert peak_w() < bound, f"write peak {peak_w()} (chunk {chunk_bytes})"
    t0 = time.perf_counter()
    opened = read_zarr(out)
    big = opened["radiance"]
    assert big.chunks == (128, 128, 200)
    assert big.shape == (1024, 1024, 200)
    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        for r0 in range(0, 1024, 128):
            for c0 in range(0, 1024, 128):
                got = big[r0 : r0 + 128, c0 : c0 + 128]
                assert np.array_equal(got, src.expected(r0, r0 + 128, c0, c0 + 128))
        peak_r = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    t_read = time.perf_counter() - t0
    # Reading must stay bounded: 3 chunk-sized buffers (expected, got, decode) plus slack.
    assert peak_r < bound, f"read peak {peak_r}"
    print(  # noqa: T201 - the measured numbers are reported with ``pytest -s``
        f"large cube: write {t_write:.1f}s peak {peak_w() / 1e6:.1f} MB; read+verify "
        f"{t_read:.1f}s peak {peak_r / 1e6:.1f} MB"
    )


def test_layer_name_outside_naming_rule_refused_even_if_directory_matches(store: Path) -> None:
    """WP-1.7 hostile: a layer directory renamed to a name that breaks the layer-name rule and
    declared consistently in the metadata is still refused (CorruptProductError)."""
    (store / "dn").rename(store / "DN")

    def change(d: dict[str, Any]) -> None:
        d["attributes"]["orss_product"]["layers"][1] = "DN"

    edit_json(store / "zarr.json", change)
    with pytest.raises(CorruptProductError):
        read_zarr(store)
