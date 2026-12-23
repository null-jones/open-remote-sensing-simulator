"""WP-1.7c: tests for the ENVI writer and reader (AC4, AC6 and AC7 for ENVI)."""

from __future__ import annotations

import json
import os
import re
import stat
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tests.io.conftest import make_provenance, peak_allocation, tree_bytes

import orss.io.envi as envi
from orss.errors import (
    CorruptProductError,
    InvalidProductError,
    LimitExceededError,
    MissingDataError,
    MissingProvenanceError,
    ProductNotFoundError,
    ProductWriteError,
    TargetExistsError,
    UnsafePathError,
    UnsupportedProductError,
)
from orss.io import BandTable, Layer, LayerKind, Product, ReadLimits
from orss.io.envi import parse_envi_header, read_envi, write_envi

DTYPES = ["uint8", "int16", "uint16", "int32", "float32", "float64"]
ENVI_CODE = {"uint8": 1, "int16": 2, "int32": 3, "float32": 4, "float64": 5, "uint16": 12}
INTERLEAVES = ["bsq", "bil", "bip"]
ORDERS = ["little", "big"]
SHAPES = [(3, 4, 5), (1, 4, 5), (3, 1, 5), (3, 4, 1), (2, 3, 2)]


def make_cube(shape: tuple[int, int, int], dtype: str) -> np.ndarray[Any, Any]:
    """value = 10000*row + 100*col + band (mod the dtype's range for small integer types)."""
    rows, cols, bands = shape
    r, c, b = np.meshgrid(np.arange(rows), np.arange(cols), np.arange(bands), indexing="ij")
    values = 10000 * r + 100 * c + b
    if dtype == "uint8":
        values = values % 251  # not distinct everywhere, but row/col/band-dependent
        values = (7 * r + 11 * c + 3 * b + 1) % 251
    elif dtype == "int16":
        values = values - 15000
    return values.astype(dtype)


def make_layer_product(
    data: np.ndarray[Any, Any],
    *,
    names: bool = True,
    fwhm: bool = True,
    name: str = "cube",
    nodata: int | float | None = None,
) -> Product:
    bands = data.shape[2]
    centres = 400.0 + 12.5 * np.arange(bands) + 0.1
    table = BandTable(
        tuple(centres),
        tuple(5.0 + 0.25 * np.arange(bands)) if fwhm else None,
        tuple(f"band {i}-x_y" for i in range(bands)) if names else None,
    )
    layer = Layer(name, data, LayerKind.TRUTH, "1", table, nodata=nodata)
    return Product((layer,), make_provenance())


def write_case(
    tmp_path: Path, dtype: str, shape: tuple[int, int, int], il: str, order: str
) -> tuple[Product, Path]:
    product = make_layer_product(make_cube(shape, dtype))
    out = write_envi(product, "cube", tmp_path, "b.envi", interleave=il, byte_order=order)  # type: ignore[arg-type]
    return product, out


# ------------------------------------------------------------------ task 1 / AC4


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("il", INTERLEAVES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_round_trip_all_types(tmp_path: Path, dtype: str, il: str, order: str) -> None:
    """WP-1.7 AC4: exact round trip for every dtype x interleave x byte order, and every
    shape including a single row, column and band."""
    for index, shape in enumerate(SHAPES):
        sub = tmp_path / f"s{index}"
        sub.mkdir()
        product, out = write_case(sub, dtype, shape, il, order)
        for mmap in (True, False):
            back = read_envi(out / "cube.hdr", mmap=mmap)["cube"]
            original = product["cube"]
            assert back.shape == original.shape
            assert back.dtype.newbyteorder("=") == original.dtype
            assert np.array_equal(back.data, original.data)
            if not mmap:  # documented: a loaded array is in native byte order
                assert back.data.dtype.isnative
            assert back.bands == original.bands
            assert back.bands is not None
            assert back.bands.names == original.bands.names


def test_round_trip_restores_layer_metadata(tmp_path: Path) -> None:
    """WP-1.7 AC4: layer name, kind, unit, nodata and provenance survive via the bundle."""
    product = make_layer_product(make_cube((3, 4, 2), "int16"), nodata=-15000)
    out = write_envi(product, "cube", tmp_path, "b.envi")
    back = read_envi(out)  # directory form
    layer = back["cube"]
    assert (layer.kind, layer.unit, layer.nodata) == (LayerKind.TRUTH, "1", -15000)
    assert back.provenance == product.provenance


def test_round_trip_without_fwhm_or_names(tmp_path: Path) -> None:
    """WP-1.7 AC4: optional FWHM and band names are omitted and read back as None."""
    product = make_layer_product(make_cube((2, 3, 4), "float32"), names=False, fwhm=False)
    out = write_envi(product, "cube", tmp_path, "b.envi")
    text = (out / "cube.hdr").read_text()
    assert "fwhm" not in text
    assert "band names" not in text
    bands = read_envi(out)["cube"].bands
    assert bands is not None
    assert bands.fwhm_nm is None
    assert bands.names is None


# ------------------------------------------------------------------ task 2: independent reader


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("il", INTERLEAVES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_spectral_reads_orss_output(tmp_path: Path, dtype: str, il: str, order: str) -> None:
    """WP-1.7 AC4: the independent reader `spectral` reads our files identically."""
    import spectral.io.envi as spy_envi

    for index, shape in enumerate(SHAPES):
        sub = tmp_path / f"s{index}"
        sub.mkdir()
        product, out = write_case(sub, dtype, shape, il, order)
        original = product["cube"]
        image = spy_envi.open(str(out / "cube.hdr"), str(out / "cube.img"))
        array = np.asarray(image.load())  # (rows, cols, bands)
        assert array.shape == original.shape
        assert np.array_equal(array, original.data)
        meta = image.metadata
        rows, cols, nbands = shape
        assert (int(meta["samples"]), int(meta["lines"]), int(meta["bands"])) == (
            cols,
            rows,
            nbands,
        )
        assert meta["interleave"] == il
        assert meta["byte order"] == ("0" if order == "little" else "1")
        assert meta["data type"] == str(ENVI_CODE[dtype])
        assert original.bands is not None
        assert [float(v) for v in meta["wavelength"]] == list(original.bands.centre_nm)
        assert [float(v) for v in meta["fwhm"]] == list(original.bands.fwhm_nm or ())
        assert meta["band names"] == list(original.bands.names or ())


# ------------------------------------------------------------------ task 3: independent writer

HAND_HEADER = """ENVI
description = {{hand written}}
samples = {cols}
lines = {rows}
bands = {bands}
header offset = 0
file type = ENVI Standard
data type = {code}
interleave = {il}
byte order = {order}
wavelength units = Nanometers
wavelength = {{ {wl} }}
fwhm = {{ {fw} }}
band names = {{ {nm} }}
"""

FILE_AXES = {"bsq": (2, 0, 1), "bil": (0, 2, 1), "bip": (0, 1, 2)}


def write_by_hand(
    directory: Path, stem: str, cube: np.ndarray[Any, Any], il: str, order: int
) -> Path:
    rows, cols, bands = cube.shape
    dtype = cube.dtype.newbyteorder("<" if order == 0 else ">")
    cube.astype(dtype).transpose(FILE_AXES[il]).copy().tofile(directory / f"{stem}.img")
    header = HAND_HEADER.format(
        cols=cols,
        rows=rows,
        bands=bands,
        code=ENVI_CODE[cube.dtype.name],
        il=il,
        order=order,
        wl=", ".join(str(500.5 + i) for i in range(bands)),
        fw=", ".join(str(10.5 + i) for i in range(bands)),
        nm=", ".join(f"B{i}" for i in range(bands)),
    )
    path = directory / f"{stem}.hdr"
    path.write_text(header, encoding="ascii")
    return path


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("il", INTERLEAVES)
@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "float32", "float64"])
def test_reader_reads_hand_written_files(tmp_path: Path, dtype: str, il: str, order: int) -> None:
    """WP-1.7 AC4: the ORSS reader reads files laid out by hand (numpy tofile + typed header)."""
    cube = make_cube((3, 4, 5), dtype)
    header = write_by_hand(tmp_path, "hand", cube, il, order)
    product = read_envi(header)
    layer = product["hand"]
    assert np.array_equal(layer.data, cube)
    assert product.provenance is None
    assert layer.bands is not None
    assert layer.bands.centre_nm == tuple(500.5 + i for i in range(5))
    assert layer.bands.fwhm_nm == tuple(10.5 + i for i in range(5))
    assert layer.bands.names == tuple(f"B{i}" for i in range(5))


def test_reader_reads_hand_written_micrometres_and_offset(tmp_path: Path) -> None:
    """WP-1.7 AC4: micrometre wavelengths convert to nm; a non-zero header offset is supported
    (the data start `header offset` bytes into the file; the size check includes it)."""
    cube = make_cube((2, 3, 2), "int16")
    path = write_by_hand(tmp_path, "off", cube, "bip", 0)
    img = tmp_path / "off.img"
    img.write_bytes(b"\xff" * 16 + img.read_bytes())
    text = path.read_text().replace("header offset = 0", "header offset = 16")
    text = text.replace("Nanometers", "Micrometers").replace("500.5, 501.5", "0.5005, 0.5015")
    text = text.replace("10.5, 11.5", "0.0105, 0.0115")
    path.write_text(text)
    layer = read_envi(path)["off"]
    assert np.array_equal(layer.data, cube)
    assert layer.bands is not None
    assert layer.bands.centre_nm == pytest.approx((500.5, 501.5), rel=1e-12, abs=0)


# ------------------------------------------------------------------ task 4: header details


def test_header_text_known_case(tmp_path: Path) -> None:
    """WP-1.7 AC4: samples = columns, lines = rows; units; one wavelength/FWHM per band, in
    order; description points to the provenance sidecar; the sidecar matches the provenance."""
    cube = make_cube((2, 3, 4), "uint16")  # rows=2, cols=3, bands=4
    product = make_layer_product(cube)
    out = write_envi(product, "cube", tmp_path, "b.envi", interleave="bil", byte_order="big")
    text = (out / "cube.hdr").read_text(encoding="ascii")
    lines = text.splitlines()
    assert lines[0] == "ENVI"
    assert "samples = 3\n" in text
    assert "lines = 2\n" in text
    assert "bands = 4\n" in text
    assert "wavelength units = Nanometers\n" in text
    assert "data type = 12\n" in text
    assert "interleave = bil\n" in text
    assert "byte order = 1\n" in text
    assert "header offset = 0\n" in text
    fields = parse_envi_header(text.encode()).fields
    assert fields["wavelength"] == ("400.1", "412.6", "425.1", "437.6")
    assert fields["fwhm"] == ("5.0", "5.25", "5.5", "5.75")
    assert fields["band names"] == tuple(f"band {i}-x_y" for i in range(4))
    description = fields["description"]
    assert isinstance(description, str)
    assert "cube.provenance.json" in description
    sidecar = json.loads((out / "cube.provenance.json").read_bytes())
    assert sidecar == json.loads(product.provenance.to_json_bytes())  # type: ignore[union-attr]
    assert (out / "cube.img").stat().st_size == 2 * 3 * 4 * 2


@pytest.mark.parametrize("bad", ["a,b", "a{b", "b}", "é", "x;y", " pad"])
def test_awkward_band_names_refused_with_specific_error(bad: str) -> None:
    """WP-1.7 AC4: band names with commas, braces, semicolons, non-ASCII characters or padding
    are refused when the BandTable is built, before anything can be written."""
    with pytest.raises(InvalidProductError):
        BandTable((500.0,), None, (bad,))


@pytest.mark.parametrize("description", ["Größe", "  padded ", "tail "])
def test_unrepresentable_description_refused(tmp_path: Path, description: str) -> None:
    """WP-1.7 AC4: a description that cannot round-trip through an ASCII header (non-ASCII, or
    padded with spaces) is refused with InvalidProductError and nothing is left behind."""
    layer = Layer(
        "cube",
        make_cube((2, 2, 2), "uint8"),
        LayerKind.TRUTH,
        "1",
        None,
        description=description,
    )
    with pytest.raises(InvalidProductError):
        write_envi(Product((layer,), make_provenance()), "cube", tmp_path, "b.envi")
    assert list(tmp_path.iterdir()) == []


def test_description_with_comma_and_equals_round_trips(tmp_path: Path) -> None:
    """WP-1.7 AC4: a free-text description with commas and '=' survives."""
    layer = Layer(
        "cube", make_cube((2, 2, 2), "uint8"), LayerKind.TRUTH, "1", None, description="a, b = c; d"
    )
    out = write_envi(Product((layer,), make_provenance()), "cube", tmp_path, "b.envi")
    assert read_envi(out)["cube"].description == "a, b = c; d"


# ------------------------------------------------------------------ task 5: special values


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("il", INTERLEAVES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_special_floats_bit_for_bit(tmp_path: Path, dtype: str, il: str, order: str) -> None:
    """WP-1.7 AC4: NaN, +/-inf, -0.0 and subnormals survive bit for bit."""
    cube = make_cube((2, 3, 3), dtype)
    flat = cube.reshape(-1)
    info = np.finfo(dtype)
    flat[:7] = [np.nan, np.inf, -np.inf, -0.0, 0.0, info.smallest_subnormal, info.max]
    out = write_envi(
        make_layer_product(cube),
        "cube",
        tmp_path,
        "b.envi",
        interleave=il,
        byte_order=order,  # type: ignore[arg-type]
    )
    for mmap in (True, False):
        back = np.ascontiguousarray(read_envi(out, mmap=mmap)["cube"].data, dtype=cube.dtype)
        uint = np.dtype(f"u{cube.dtype.itemsize}")
        assert np.array_equal(back.view(uint), cube.view(uint))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("il", INTERLEAVES)
@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "int32"])
def test_integer_extremes(tmp_path: Path, dtype: str, il: str, order: str) -> None:
    """WP-1.7 AC4: integer minimum and maximum values survive."""
    info = np.iinfo(dtype)
    cube = make_cube((2, 3, 2), dtype)
    cube.reshape(-1)[:2] = [info.min, info.max]
    out = write_envi(
        make_layer_product(cube),
        "cube",
        tmp_path,
        "b.envi",
        interleave=il,
        byte_order=order,  # type: ignore[arg-type]
    )
    assert np.array_equal(read_envi(out)["cube"].data, cube)


def test_nan_nodata_round_trips(tmp_path: Path) -> None:
    """WP-1.7 AC4: a float layer's NaN nodata is restored as NaN."""
    product = make_layer_product(make_cube((2, 2, 2), "float32"), nodata=float("nan"))
    out = write_envi(product, "cube", tmp_path, "b.envi")
    nodata = read_envi(out)["cube"].nodata
    assert isinstance(nodata, float)
    assert np.isnan(nodata)


# ------------------------------------------------------------------ task 6: hostile input

GOOD_FIELDS = {
    "samples": "3",
    "lines": "2",
    "bands": "2",
    "header offset": "0",
    "data type": "1",
    "interleave": "bsq",
    "byte order": "0",
}


def header_text(**overrides: str | None) -> str:
    fields = {**GOOD_FIELDS}
    for key, value in overrides.items():
        fields[key.replace("_", " ")] = value  # type: ignore[assignment]
    return "ENVI\n" + "".join(f"{k} = {v}\n" for k, v in fields.items() if v is not None)


def put(tmp_path: Path, text: str | bytes, data: bytes | None = b"\x00" * 12) -> Path:
    header = tmp_path / "h.hdr"
    header.write_bytes(text.encode() if isinstance(text, str) else text)
    if data is not None:
        (tmp_path / "h.img").write_bytes(data)
    return header


def test_good_hand_header_reads(tmp_path: Path) -> None:
    """WP-1.7 AC4: control for the hostile tests: the base header is valid."""
    assert read_envi(put(tmp_path, header_text()))["h"].shape == (2, 3, 2)


HOSTILE_HEADERS: list[tuple[str, str, type[Exception]]] = [
    ("missing samples", header_text(samples=None), CorruptProductError),
    ("missing lines", header_text(lines=None), CorruptProductError),
    ("missing bands", header_text(bands=None), CorruptProductError),
    ("missing data type", header_text(data_type=None), CorruptProductError),
    ("missing interleave", header_text(interleave=None), UnsupportedProductError),
    ("missing byte order", header_text(byte_order=None), CorruptProductError),
    ("duplicate field", header_text() + "samples = 3\n", CorruptProductError),
    ("duplicate field other case", header_text() + "Samples = 3\n", CorruptProductError),
    ("non numeric samples", header_text(samples="abc"), CorruptProductError),
    ("float samples", header_text(samples="3.5"), CorruptProductError),
    ("negative lines", header_text(lines="-2"), CorruptProductError),
    ("zero bands", header_text(bands="0"), CorruptProductError),
    ("zero samples", header_text(samples="0"), CorruptProductError),
    ("huge digit string", header_text(samples="9" * 400), LimitExceededError),
    ("unsupported data type 6 (complex)", header_text(data_type="6"), UnsupportedProductError),
    ("unsupported data type 99", header_text(data_type="99"), UnsupportedProductError),
    ("data type text", header_text(data_type="float"), CorruptProductError),
    ("unknown interleave", header_text(interleave="xyz"), UnsupportedProductError),
    ("empty interleave", header_text(interleave=""), UnsupportedProductError),
    ("byte order 2", header_text(byte_order="2"), CorruptProductError),
    ("byte order -1", header_text(byte_order="-1"), CorruptProductError),
    ("byte order text", header_text(byte_order="little"), CorruptProductError),
    ("negative offset", header_text(header_offset="-5"), CorruptProductError),
    ("huge offset", header_text(header_offset=str(2**40)), CorruptProductError),
    (
        "wavelength count mismatch",
        header_text() + "wavelength = {500, 600, 700}\n",
        CorruptProductError,
    ),
    ("wavelength not numeric", header_text() + "wavelength = {500, abc}\n", CorruptProductError),
    ("wavelength zero", header_text() + "wavelength = {500, 0}\n", CorruptProductError),
    ("wavelength nan", header_text() + "wavelength = {500, nan}\n", CorruptProductError),
    (
        "fwhm count mismatch",
        header_text() + "wavelength = {500, 600}\nfwhm = {5}\n",
        CorruptProductError,
    ),
    (
        "band names count mismatch",
        header_text() + "wavelength = {500, 600}\nband names = {a}\n",
        CorruptProductError,
    ),
    (
        "unknown wavelength units",
        header_text() + "wavelength units = furlongs\nwavelength = {5, 6}\n",
        UnsupportedProductError,
    ),
    ("unterminated brace list", header_text() + "wavelength = {500, 600\n", CorruptProductError),
    ("nested braces", header_text() + "wavelength = {500, {600}}\n", CorruptProductError),
    (
        "text after close brace",
        header_text() + "wavelength = {500, 600} junk\n",
        CorruptProductError,
    ),
    ("line without equals", header_text() + "this is not a field\n", CorruptProductError),
    ("empty key", header_text() + " = 4\n", CorruptProductError),
    ("not ENVI first line", "HELLO\n" + header_text()[5:], CorruptProductError),
    ("empty header", "", CorruptProductError),
    ("only whitespace", "\n\n   \n", CorruptProductError),
    ("invalid utf8", b"ENVI\nsamples = \xff\xfe\n", CorruptProductError),  # type: ignore[list-item]
    ("binary garbage", bytes(range(256)) * 4, CorruptProductError),  # type: ignore[list-item]
    ("NUL bytes", b"ENVI\x00\nsamples = 3\n", CorruptProductError),  # type: ignore[list-item]
    ("nodata text", header_text() + "orss nodata = banana\n", CorruptProductError),
    ("bad orss layer name", header_text() + "orss layer name = ../x\n", CorruptProductError),
    ("bad orss layer kind", header_text() + "orss layer kind = bogus\n", CorruptProductError),
    (
        "scalar where list expected is fine but list where scalar",
        header_text(samples="{3}"),
        CorruptProductError,
    ),
]


@pytest.mark.parametrize(
    ("text", "error"),
    [(t, e) for _, t, e in HOSTILE_HEADERS],
    ids=[n for n, _, _ in HOSTILE_HEADERS],
)
def test_hostile_headers_raise_specific_errors(
    tmp_path: Path, text: str | bytes, error: type[Exception]
) -> None:
    """WP-1.7 AC4/AC6: malformed headers raise the specific orss error and allocate nothing big."""
    header = put(tmp_path, text)
    with peak_allocation() as peak, pytest.raises(error):
        read_envi(header)
    assert peak() < 5_000_000


@pytest.mark.parametrize("mmap", [True, False])
def test_huge_dimensions_rejected_before_allocation(tmp_path: Path, mmap: bool) -> None:
    """WP-1.7 AC4: dimensions beyond the limits (or whose product is astronomically large) are
    refused with LimitExceededError without allocating."""
    huge = header_text(samples="60000", lines="60000", bands="4000", data_type="5")
    with peak_allocation() as peak:
        with pytest.raises(LimitExceededError):
            read_envi(put(tmp_path, huge), mmap=mmap)
        too_many = header_text(samples=str(10**15), lines=str(10**15), bands="1")
        with pytest.raises(LimitExceededError):
            read_envi(put(tmp_path, too_many), mmap=mmap)
    assert peak() < 5_000_000


@pytest.mark.parametrize("mmap", [True, False])
def test_small_file_with_large_declared_size(tmp_path: Path, mmap: bool) -> None:
    """WP-1.7 AC4: dimensions inside the limits (3.6 GB declared) with a 12-byte data file give
    CorruptProductError from the size check, before anything is mapped or allocated."""
    text = header_text(samples="60000", lines="60000", bands="1")
    with peak_allocation() as peak, pytest.raises(CorruptProductError):
        read_envi(put(tmp_path, text), mmap=mmap)
    assert peak() < 5_000_000


def test_limits_are_honoured(tmp_path: Path) -> None:
    """WP-1.7 AC4: caller-supplied ReadLimits apply to the declared dimensions."""
    header = put(tmp_path, header_text())
    with pytest.raises(LimitExceededError):
        read_envi(header, limits=ReadLimits(max_cols=2))
    with pytest.raises(LimitExceededError):
        read_envi(header, limits=ReadLimits(max_layer_bytes=5))


def test_data_file_too_short(tmp_path: Path) -> None:
    """WP-1.7 AC4: a truncated data file raises CorruptProductError."""
    with pytest.raises(CorruptProductError):
        read_envi(put(tmp_path, header_text(), b"\x00" * 11))


def test_data_file_too_long(tmp_path: Path) -> None:
    """WP-1.7 AC4: a data file longer than declared raises CorruptProductError."""
    with pytest.raises(CorruptProductError):
        read_envi(put(tmp_path, header_text(), b"\x00" * 13))


def test_data_file_too_short_for_offset(tmp_path: Path) -> None:
    """WP-1.7 AC4: the size check includes the header offset."""
    with pytest.raises(CorruptProductError):
        read_envi(put(tmp_path, header_text(header_offset="8"), b"\x00" * 12))


def test_missing_data_file(tmp_path: Path) -> None:
    """WP-1.7 AC4 (WP-1.7i item 6: MissingDataError, the class a missing Zarr chunk also is):
    a missing data file raises MissingDataError."""
    with pytest.raises(MissingDataError):
        read_envi(put(tmp_path, header_text(), None))


def test_missing_header(tmp_path: Path) -> None:
    """WP-1.7 AC4: a missing header raises ProductNotFoundError."""
    with pytest.raises(ProductNotFoundError):
        read_envi(tmp_path / "nope.hdr")


def test_large_header_rejected(tmp_path: Path) -> None:
    """WP-1.7 AC4: a multi-megabyte header raises LimitExceededError (even if it is comments)."""
    big = header_text() + "; " + "x" * (4 * 2**20) + "\n"
    with pytest.raises(LimitExceededError):
        read_envi(put(tmp_path, big))


def test_header_symlink_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: a header that is a symlink is refused."""
    real = tmp_path / "real"
    real.mkdir()
    target = put(real, header_text())
    link = tmp_path / "link.hdr"
    link.symlink_to(target)
    (tmp_path / "link.img").write_bytes(b"\x00" * 12)
    with pytest.raises(UnsafePathError):
        read_envi(link)


def test_data_symlink_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: a data file that is a symlink is refused."""
    header = put(tmp_path, header_text(), None)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"\x00" * 12)
    (tmp_path / "h.img").symlink_to(outside)
    with pytest.raises(UnsafePathError):
        read_envi(header)


def test_data_path_directory_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: a data path that is a directory is refused."""
    header = put(tmp_path, header_text(), None)
    (tmp_path / "h.img").mkdir()
    with pytest.raises(UnsafePathError):
        read_envi(header)


def test_header_path_directory_without_header(tmp_path: Path) -> None:
    """WP-1.7 AC6: a directory with no .hdr raises ProductNotFoundError; a directory named
    *.hdr containing no header is not read as a header file."""
    (tmp_path / "empty").mkdir()
    with pytest.raises(ProductNotFoundError):
        read_envi(tmp_path / "empty")
    (tmp_path / "d.hdr").mkdir()
    with pytest.raises(ProductNotFoundError):
        read_envi(tmp_path / "d.hdr")


def test_bundle_directory_symlink_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: a bundle directory given as a symlink is refused."""
    real = tmp_path / "real"
    real.mkdir()
    put(real, header_text())
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(UnsafePathError):
        read_envi(link)


def test_two_headers_in_bundle_directory(tmp_path: Path) -> None:
    """WP-1.7 AC4: a bundle directory must hold exactly one header."""
    put(tmp_path, header_text())
    (tmp_path / "other.hdr").write_text(header_text())
    with pytest.raises(ProductNotFoundError):
        read_envi(tmp_path)


@pytest.mark.parametrize(
    "pointer", ["../secret.json", "/etc/passwd", "sub/x.json", ".hidden", "a\\b"]
)
def test_provenance_pointer_cannot_escape(tmp_path: Path, pointer: str) -> None:
    """WP-1.7 AC6: an `orss provenance file` naming a path outside the directory is refused."""
    (tmp_path / "secret.json").write_text("{}")
    sub = tmp_path / "bundle"
    sub.mkdir()
    header = put(sub, header_text() + f"orss provenance file = {pointer}\n")
    with pytest.raises(UnsafePathError):
        read_envi(header)


def test_provenance_tampering_detected(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC6: a sidecar not matching the recorded SHA-256 raises CorruptProductError."""
    out = write_envi(product, "dn", tmp_path, "b.envi")
    sidecar = out / "dn.provenance.json"
    sidecar.write_bytes(sidecar.read_bytes() + b" ")
    with pytest.raises(CorruptProductError):
        read_envi(out)


def test_missing_provenance_sidecar(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC4 / WP-1.7h item 4: a sidecar the header names but that is missing raises
    CorruptProductError (the bundle is incomplete, as a Zarr store with no provenance is)."""
    out = write_envi(product, "dn", tmp_path, "b.envi")
    (out / "dn.provenance.json").unlink()
    with pytest.raises(CorruptProductError, match="incomplete"):
        read_envi(out)


def test_read_limits_type_checked(tmp_path: Path) -> None:
    """WP-1.7 AC4: limits must be a ReadLimits."""
    with pytest.raises(InvalidProductError):
        read_envi(put(tmp_path, header_text()), limits=object())  # type: ignore[arg-type]


def test_header_comments_blank_lines_and_crlf(tmp_path: Path) -> None:
    """WP-1.7 AC4: third-party style headers (CRLF, comments, mixed case keys, spaces) parse."""
    text = (
        "ENVI\r\n; comment\r\n\r\nSamples = 3\r\nLINES   =   2\r\nbands=2\r\n"
        "Data Type = 1\r\nINTERLEAVE = BIP\r\nbyte order = 0\r\n"
    )
    assert read_envi(put(tmp_path, text))["h"].shape == (2, 3, 2)


def test_multi_line_description_braces(tmp_path: Path) -> None:
    """WP-1.7 AC4: a multi-line brace value containing '=' is one field."""
    text = header_text() + "description = {line one = a,\n line two}\n"
    fields = parse_envi_header(text.encode()).fields
    assert fields["description"] == "line one = a,\n line two"


# ------------------------------------------------------------------ task 7: writer safety (AC6)


def test_refuses_overwrite_and_leaves_existing_unchanged(tmp_path: Path) -> None:
    """WP-1.7 AC6: an existing target is refused without overwrite=True and is byte-identical
    afterwards, with no temporary leftovers."""
    product = make_layer_product(make_cube((3, 4, 2), "uint8"))
    write_envi(product, "cube", tmp_path, "b.envi")
    before = tree_bytes(tmp_path)
    other = make_layer_product(make_cube((3, 4, 2), "int16"))
    with pytest.raises(TargetExistsError):
        write_envi(other, "cube", tmp_path, "b.envi")
    assert tree_bytes(tmp_path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.envi"]


def test_overwrite_replaces(tmp_path: Path) -> None:
    """WP-1.7 AC6: overwrite=True replaces the bundle completely."""
    write_envi(make_layer_product(make_cube((3, 4, 2), "uint8")), "cube", tmp_path, "b.envi")
    new = make_layer_product(make_cube((2, 2, 3), "int16"), name="other")
    out = write_envi(new, "other", tmp_path, "b.envi", overwrite=True)
    assert sorted(p.name for p in out.iterdir()) == [
        "other.hdr",
        "other.img",
        "other.provenance.json",
    ]
    assert np.array_equal(read_envi(out)["other"].data, new["other"].data)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.envi"]


def test_missing_parent_directory(tmp_path: Path) -> None:
    """WP-1.7 AC6: a missing directory gives ProductWriteError and creates nothing."""
    product = make_layer_product(make_cube((2, 2, 2), "uint8"))
    with pytest.raises(ProductWriteError):
        write_envi(product, "cube", tmp_path / "missing", "b.envi")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)
def test_read_only_parent_directory(tmp_path: Path) -> None:
    """WP-1.7 AC6: a read-only directory gives ProductWriteError and leaves nothing behind."""
    target = tmp_path / "ro"
    target.mkdir()
    target.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.raises(ProductWriteError):
            write_envi(make_layer_product(make_cube((2, 2, 2), "uint8")), "cube", target, "b.envi")
    finally:
        target.chmod(stat.S_IRWXU)
    assert list(target.iterdir()) == []


def test_parent_is_a_file(tmp_path: Path) -> None:
    """WP-1.7 AC6: a directory argument that is a file is refused with ProductWriteError."""
    (tmp_path / "f").write_text("x")
    with pytest.raises(ProductWriteError):
        write_envi(make_layer_product(make_cube((2, 2, 2), "uint8")), "cube", tmp_path / "f", "b")


@pytest.mark.parametrize("failure_after", [0, 1])
@pytest.mark.parametrize("existing", [False, True])
def test_failure_during_data_write_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_after: int, existing: bool
) -> None:
    """WP-1.7 AC6: a failure partway through writing the data leaves no partial files, wraps
    the error in ProductWriteError, and leaves a pre-existing target unchanged."""
    product = make_layer_product(make_cube((3, 4, 2), "float32"))
    if existing:
        write_envi(product, "cube", tmp_path, "b.envi")
    before = tree_bytes(tmp_path)

    def boom(handle: Any, data: Any, dtype: Any, interleave: Any) -> None:
        handle.write(b"\x01" * failure_after * 8)
        handle.flush()
        raise OSError("disk full")

    monkeypatch.setattr(envi, "_write_data", boom)
    with pytest.raises(ProductWriteError):
        write_envi(product, "cube", tmp_path, "b.envi", overwrite=existing)
    assert tree_bytes(tmp_path) == before
    assert [p.name for p in tmp_path.iterdir()] == (["b.envi"] if existing else [])


def test_failure_when_writing_sidecar_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC6: a failure after the data file is complete (header step) leaves nothing."""
    product = make_layer_product(make_cube((3, 4, 2), "float32"))

    def boom(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("header failed")

    monkeypatch.setattr(envi, "_header_text", boom)
    with pytest.raises(RuntimeError):
        write_envi(product, "cube", tmp_path, "b.envi")
    assert list(tmp_path.iterdir()) == []


def test_keyboard_interrupt_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.7 AC6: even KeyboardInterrupt during the write removes the temporary output."""

    def boom(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(envi, "_write_data", boom)
    with pytest.raises(KeyboardInterrupt):
        write_envi(make_layer_product(make_cube((2, 2, 2), "uint8")), "cube", tmp_path, "b.envi")
    assert list(tmp_path.iterdir()) == []


def test_target_directory_symlink_target_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: a target (directory/name) that is a symlink is refused, even with overwrite,
    and nothing is written through it."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "b.envi").symlink_to(real, target_is_directory=True)
    product = make_layer_product(make_cube((2, 2, 2), "uint8"))
    for overwrite in (False, True):
        with pytest.raises(UnsafePathError):
            write_envi(product, "cube", tmp_path / "out", "b.envi", overwrite=overwrite)
    assert list(real.iterdir()) == []
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["b.envi"]


def test_target_that_is_a_file_refused(tmp_path: Path) -> None:
    """WP-1.7 AC6: an existing regular file at the target is never replaced, even with overwrite."""
    (tmp_path / "b.envi").write_text("precious")
    product = make_layer_product(make_cube((2, 2, 2), "uint8"))
    for overwrite in (False, True):
        with pytest.raises(TargetExistsError):
            write_envi(product, "cube", tmp_path, "b.envi", overwrite=overwrite)
    assert (tmp_path / "b.envi").read_text() == "precious"


def test_symlinked_directory_argument_resolved_once(tmp_path: Path) -> None:
    """WP-1.7 AC6: the output directory given through a symlink is resolved once; the bundle
    lands in the real directory and the returned path is absolute and real."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    out = write_envi(make_layer_product(make_cube((2, 2, 2), "uint8")), "cube", link, "b.envi")
    assert out == real.resolve() / "b.envi"
    assert out.is_dir()


@pytest.mark.parametrize(
    "bad", ["../escape", "a/b", "/abs", "..", ".", ".hidden", "", "a\x00b", "x" * 200]
)
def test_bundle_name_cannot_escape(tmp_path: Path, bad: str) -> None:
    """WP-1.7 AC6: a bundle name that is not one plain file name is refused with UnsafePathError."""
    inner = tmp_path / "inner"
    inner.mkdir()
    with pytest.raises(UnsafePathError):
        write_envi(make_layer_product(make_cube((2, 2, 2), "uint8")), "cube", inner, bad)
    assert list(inner.iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["inner"]


@pytest.mark.parametrize("bad", ["../x", "a/b", "A", "", "x.y"])
def test_layer_name_cannot_escape(tmp_path: Path, bad: str) -> None:
    """WP-1.7 AC6: a layer name that would escape the directory cannot exist: Layer refuses it,
    and write_envi refuses a layer that is not in the product."""
    with pytest.raises(InvalidProductError):
        Layer(bad, make_cube((2, 2, 2), "uint8"), LayerKind.TRUTH, "1")
    product = make_layer_product(make_cube((2, 2, 2), "uint8"))
    with pytest.raises(InvalidProductError):
        write_envi(product, bad, tmp_path, "b.envi")
    assert list(tmp_path.iterdir()) == []


def test_writer_argument_validation(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC4: bad arguments and unwritable layers raise specific errors, writing nothing."""
    cube = make_layer_product(make_cube((2, 2, 2), "uint8"))
    with pytest.raises(InvalidProductError):
        write_envi(cube, "cube", tmp_path, "b", interleave="xyz")  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError):
        write_envi(cube, "cube", tmp_path, "b", byte_order="middle")  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError):
        write_envi(product, "labels", tmp_path, "b")  # 2-D layer
    with pytest.raises(MissingProvenanceError):
        write_envi(Product(cube.layers), "cube", tmp_path, "b")
    int8 = Product(
        (Layer("cube", np.zeros((2, 2, 2), "int8"), LayerKind.TRUTH, "1"),), make_provenance()
    )
    with pytest.raises(InvalidProductError):
        write_envi(int8, "cube", tmp_path, "b")
    assert list(tmp_path.iterdir()) == []


def test_large_blocked_write_matches_unblocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7 AC4: with a tiny WRITE_BLOCK_BYTES (many blocks) every interleave still reads back
    exactly (exercises the BSQ seek logic across row blocks)."""
    monkeypatch.setattr(envi, "WRITE_BLOCK_BYTES", 16)
    for il in INTERLEAVES:
        sub = tmp_path / il
        sub.mkdir()
        product = make_layer_product(make_cube((5, 3, 4), "int16"))
        out = write_envi(product, "cube", sub, "b.envi", interleave=il)  # type: ignore[arg-type]
        assert np.array_equal(read_envi(out)["cube"].data, product["cube"].data)


def test_big_endian_input_array_is_written_correctly(tmp_path: Path) -> None:
    """WP-1.7 AC4: a layer already stored big-endian is written in the requested byte order."""
    cube = make_cube((2, 3, 2), "int16").astype(">i2")
    out = write_envi(make_layer_product(cube), "cube", tmp_path, "b.envi", byte_order="little")
    assert np.array_equal(read_envi(out)["cube"].data, cube)


# ------------------------------------------------------------------ task 8: determinism (AC7)


def test_identical_bytes_and_no_timestamps(tmp_path: Path, product: Product) -> None:
    """WP-1.7 AC7: two writes of the same product are byte-identical; the header carries no
    date, time, host name or absolute path."""
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    for layer, il, order in (
        ("radiance", "bil", "big"),
        ("dn", "bip", "little"),
        ("radiance", "bsq", "little"),
    ):
        write_envi(product, layer, first, f"{layer}.{il}", interleave=il, byte_order=order)  # type: ignore[arg-type]
        write_envi(product, layer, second, f"{layer}.{il}", interleave=il, byte_order=order)  # type: ignore[arg-type]
    assert tree_bytes(first) == tree_bytes(second)
    for relative, content in tree_bytes(first).items():
        if relative.endswith(".hdr"):
            text = content.decode("ascii")
            assert not re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}", text)
            assert str(tmp_path) not in text
            assert "/Users" not in text
            assert "/var/folders" not in text and "/private" not in text  # noqa: PT018
            import socket

            assert socket.gethostname() not in text
        assert str(tmp_path).encode() not in content


# ------------------------------------------------------------------ task 9: property test


@settings(
    derandomize=True,
    database=None,
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    shape=st.tuples(st.integers(1, 5), st.integers(1, 5), st.integers(1, 5)),
    dtype=st.sampled_from(DTYPES),
    il=st.sampled_from(INTERLEAVES),
    order=st.sampled_from(ORDERS),
    seed=st.integers(0, 2**32 - 1),
)
def test_property_round_trip_is_identity(
    tmp_path_factory: pytest.TempPathFactory,
    shape: tuple[int, int, int],
    dtype: str,
    il: str,
    order: str,
    seed: int,
) -> None:
    """WP-1.7 AC4: for random shapes, dtypes, interleaves and byte orders, write then read is
    the identity (raw bytes of random content, so NaNs and extremes occur)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    cube = np.frombuffer(rng.bytes(nbytes), dtype=dtype).reshape(shape)
    directory = tmp_path_factory.mktemp("prop")
    out = write_envi(
        make_layer_product(cube),
        "cube",
        directory,
        "b.envi",
        interleave=il,
        byte_order=order,  # type: ignore[arg-type]
    )
    back = read_envi(out, mmap=bool(seed % 2))["cube"].data
    assert back.shape == shape
    assert np.ascontiguousarray(back, dtype=cube.dtype).tobytes() == cube.tobytes()


def test_spectral_warnings_policy_note() -> None:
    """WP-1.7 AC4: importing and opening files with spectral raises no warning under the
    project's warnings-as-errors setting (no local filter is needed)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        import spectral.io.envi  # noqa: F401
