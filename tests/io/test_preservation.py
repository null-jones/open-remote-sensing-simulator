"""WP-1.7h item 5: what each format preserves, and what ENVI refuses, row by row.

The rows are those of the table "What each format preserves" in ``docs/guides/products.md``; the
id of each test's parametrisation is the row's id there (the last test checks that every row of
the table is tested and every test is in the table).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.io.conftest import make_product, make_provenance

from orss.errors import CorruptProductError, InvalidProductError
from orss.io import (
    BandTable,
    Layer,
    LayerKind,
    Product,
    read_envi,
    read_zarr,
    write_envi,
    write_zarr,
)
from orss.io._json import thaw_json

DOCS = Path(__file__).resolve().parents[2] / "docs" / "guides" / "products.md"
ROW_IDS = [
    "values-exact",
    "float64-narrowing",
    "dtype-refused",
    "name-kind-unit",
    "nodata",
    "description",
    "description-refused",
    "band-table",
    "provenance",
    "georeference",
    "other-layers",
    "layer-order",
    "two-d-refused",
    "byte-order",
    "data-digest",
]


def cube_layer(
    name: str = "cube",
    dtype: str = "uint16",
    *,
    description: str = "a cube",
    bands: BandTable | None = None,
    nodata: Any = 65535,
    kind: LayerKind = LayerKind.OTHER,
    unit: str = "1",
) -> Layer:
    rng = np.random.default_rng(np.random.SeedSequence(5))
    data = rng.integers(0, 100, (4, 3, 2)).astype(dtype)
    return Layer(name, data, kind, unit, bands, nodata, description)


def product_with(*layers: Layer, georeference: Any = None) -> Product:
    return Product(layers, make_provenance(), georeference=georeference)


def test_values_exact(tmp_path: Path) -> None:
    """Row ``values-exact`` (WP-1.7h item 5): every value, including NaN, -0.0 and the dtype's
    extremes, is bit-identical after a write and read, in both formats (Zarr: all dtypes;
    ENVI: its six; the round trips of test_bounded_conversion run every dtype and interleave)."""
    data = np.array([[[np.nan, -0.0, 1.5, np.finfo(np.float32).max]]], dtype=np.float32)
    source = product_with(Layer("cube", data, LayerKind.OTHER, "1", None, float("nan"), ""))
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z["cube"][...].tobytes() == data.tobytes()
    assert read_envi(write_envi(source, "cube", tmp_path, "a.envi"))["cube"].data.tobytes() == (
        data.tobytes()
    )


def test_float64_narrowing(tmp_path: Path) -> None:
    """Row ``float64-narrowing``: Zarr stores float64 as float32 unless keep_dtype=True and
    records the original dtype (``source_dtype``); ENVI writes float64 unchanged."""
    data = np.full((2, 2, 2), 1.0 + 2**-40, dtype=np.float64)
    source = product_with(Layer("cube", data, LayerKind.OTHER, "1", None, None, ""))
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as narrowed:
        assert narrowed["cube"].dtype == np.dtype("float32")
        assert narrowed["cube"].source_dtype == "float64"
        assert narrowed["cube"][0, 0, 0] == np.float32(1.0)
    with read_zarr(write_zarr(source, tmp_path, "b.zarr", keep_dtype=True)) as kept:
        assert kept["cube"].dtype == np.dtype("float64")
        assert kept["cube"][0, 0, 0] == 1.0 + 2**-40
    assert read_envi(write_envi(source, "cube", tmp_path, "a.envi"))["cube"].data[0, 0, 0] == (
        1.0 + 2**-40
    )


@pytest.mark.parametrize("dtype", ["int8", "uint32", "int64", "uint64", "bool"])
def test_dtype_refused(tmp_path: Path, dtype: str) -> None:
    """Row ``dtype-refused``: ENVI refuses (InvalidProductError naming the dtype, nothing
    written) the layer dtypes it has no data type code for; Zarr stores them."""
    data = np.zeros((2, 2, 2), dtype=dtype)
    source = product_with(Layer("cube", data, LayerKind.OTHER, "1", None, None, ""))
    with pytest.raises(InvalidProductError, match=dtype):
        write_envi(source, "cube", tmp_path, "a.envi")
    assert list(tmp_path.iterdir()) == []
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z["cube"].dtype == np.dtype(dtype)


def test_name_kind_unit(tmp_path: Path) -> None:
    """Row ``name-kind-unit``: the layer's name, kind and unit come back in both formats."""
    layer = cube_layer("my_layer", "float32", kind=LayerKind.TRUTH, unit="m", nodata=None)
    source = product_with(layer)
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        got = z["my_layer"]
        assert (got.name, got.kind, got.unit) == ("my_layer", LayerKind.TRUTH, "m")
    got_envi = read_envi(write_envi(source, "my_layer", tmp_path, "a.envi"))["my_layer"]
    assert (got_envi.name, got_envi.kind, got_envi.unit) == ("my_layer", LayerKind.TRUTH, "m")


@pytest.mark.parametrize(
    ("dtype", "nodata"), [("uint16", 65535), ("int16", -9999), ("float32", float("nan"))]
)
def test_nodata(tmp_path: Path, dtype: str, nodata: Any) -> None:
    """Row ``nodata``: an integer layer's nodata value, NaN for a float layer, and the absence
    of nodata, come back in both formats."""
    for value in (nodata, None):
        source = product_with(cube_layer(dtype=dtype, nodata=value, description=""))
        name = f"{dtype}-{value is None}"
        with read_zarr(write_zarr(source, tmp_path, name + ".zarr")) as z:
            zarr_nodata = z["cube"].nodata
        envi_nodata = read_envi(write_envi(source, "cube", tmp_path, name + ".envi"))["cube"].nodata
        for got in (zarr_nodata, envi_nodata):
            if value is None:
                assert got is None
            elif value != value:
                assert got is not None
                assert got != got  # NaN
            else:
                assert got == value


def test_description(tmp_path: Path) -> None:
    """Row ``description``: an ASCII description (including an empty one) comes back in both
    formats."""
    for text in ("", "radiance, calibrated (v2); 100% of pixels"):
        source = product_with(cube_layer(description=text))
        with read_zarr(write_zarr(source, tmp_path, f"a{len(text)}.zarr")) as z:
            assert z["cube"].description == text
        out = write_envi(source, "cube", tmp_path, f"a{len(text)}.envi")
        assert read_envi(out)["cube"].description == text


def test_description_refused(tmp_path: Path) -> None:
    """Row ``description-refused``: ENVI refuses a non-ASCII description, and one with leading
    or trailing spaces (a header cannot keep either), before writing anything; Zarr keeps the
    non-ASCII text (a description with surrounding spaces is stored as given)."""
    accented = product_with(cube_layer(description="Réflectance (µm)"))
    with pytest.raises(InvalidProductError, match="ASCII"):
        write_envi(accented, "cube", tmp_path, "a.envi")
    padded = product_with(cube_layer(description=" padded "))
    with pytest.raises(InvalidProductError, match="leading or trailing"):
        write_envi(padded, "cube", tmp_path, "b.envi")
    assert list(tmp_path.iterdir()) == []
    with read_zarr(write_zarr(accented, tmp_path, "a.zarr")) as z:
        assert z["cube"].description == "Réflectance (µm)"


@pytest.mark.parametrize(
    "table",
    [
        BandTable((450.0, 550.0), (20.0, 22.5), ("blue", "green")),
        BandTable((450.0, 550.0), None, None),
        BandTable((550.0, 450.0), (20.0, 20.0), None),  # not increasing: kept as given
    ],
)
def test_band_table(tmp_path: Path, table: BandTable) -> None:
    """Row ``band-table``: centres, FWHM and names (or their absence) come back unchanged in
    both formats."""
    source = product_with(cube_layer(bands=table))
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z["cube"].bands == table
    assert read_envi(write_envi(source, "cube", tmp_path, "a.envi"))["cube"].bands == table


def test_provenance(tmp_path: Path) -> None:
    """Row ``provenance``: the full provenance (seed, spectra, extra) comes back equal in both
    formats."""
    source = product_with(cube_layer())
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z.provenance == source.provenance
    assert read_envi(write_envi(source, "cube", tmp_path, "a.envi")).provenance == (
        source.provenance
    )


def test_georeference(tmp_path: Path) -> None:
    """Row ``georeference``: Zarr stores it. ENVI has no field for it: write_envi refuses a
    product that has one (InvalidProductError naming ``drop_georeference``, nothing written)
    unless drop_georeference=True, and then writes none (the bundle reads back with
    ``georeference is None`` and no header line mentions it)."""
    geo = {"epsg": 32633, "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 4000000.0]}
    source = product_with(cube_layer(), georeference=geo)
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert thaw_json(z.georeference) == geo
    with pytest.raises(InvalidProductError, match="drop_georeference"):
        write_envi(source, "cube", tmp_path, "a.envi")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.zarr"]
    out = write_envi(source, "cube", tmp_path, "a.envi", drop_georeference=True)
    assert read_envi(out).georeference is None
    header = (out / "cube.hdr").read_text().lower()
    for word in ("epsg", "32633", "map info"):
        assert word not in header
    # a product without a georeference needs no acknowledgement, and the flag is harmless
    plain = product_with(cube_layer())
    write_envi(plain, "cube", tmp_path, "b.envi")
    write_envi(plain, "cube", tmp_path, "c.envi", drop_georeference=True)


def test_other_layers(tmp_path: Path) -> None:
    """Row ``other-layers``: Zarr stores every layer; write_envi writes only the layer named in
    the call (a request for a layer that does not exist is an error naming the layers)."""
    source = make_product()
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z.names == source.names == ("radiance", "dn", "labels")
    out = write_envi(source, "dn", tmp_path, "a.envi")
    assert sorted(p.name for p in out.iterdir()) == ["dn.hdr", "dn.img", "dn.provenance.json"]
    assert read_envi(out).names == ("dn",)
    with pytest.raises(InvalidProductError, match="radiance"):
        write_envi(source, "missing", tmp_path, "b.envi")


def test_layer_order(tmp_path: Path) -> None:
    """Row ``layer-order``: Zarr keeps the product's layer order (ENVI holds one layer)."""
    source = product_with(cube_layer("zz"), cube_layer("aa"), cube_layer("mm"))
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z.names == ("zz", "aa", "mm")


def test_two_d_refused(tmp_path: Path) -> None:
    """Row ``two-d-refused``: ENVI refuses a 2-D layer (it needs rows, cols, bands) and
    writes nothing; Zarr stores it."""
    source = product_with(Layer("labels", np.zeros((3, 4), np.int16), LayerKind.MASK, "1"))
    with pytest.raises(InvalidProductError, match="3-D"):
        write_envi(source, "labels", tmp_path, "a.envi")
    assert list(tmp_path.iterdir()) == []
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z["labels"].shape == (3, 4)


@pytest.mark.parametrize("byte_order", ["little", "big"])
def test_byte_order(tmp_path: Path, byte_order: Any) -> None:
    """Row ``byte-order``: ENVI writes the byte order asked for and records it in the header
    (the read gives native-order values either way); Zarr always stores little-endian."""
    source = product_with(cube_layer(dtype="int16", nodata=None))
    out = write_envi(source, "cube", tmp_path, "a.envi", byte_order=byte_order)
    assert f"byte order = {0 if byte_order == 'little' else 1}" in (out / "cube.hdr").read_text()
    raw = np.fromfile(
        out / "cube.img",
        dtype=np.dtype("int16").newbyteorder("<" if byte_order == "little" else ">"),
    )
    np.testing.assert_array_equal(raw.reshape(2, 4, 3).transpose(1, 2, 0), source["cube"].data)
    np.testing.assert_array_equal(read_envi(out)["cube"].data, source["cube"].data)
    with read_zarr(write_zarr(source, tmp_path, "a.zarr")) as z:
        assert z["cube"].dtype == np.dtype("int16")  # native order after decoding
        chunk = (tmp_path / "a.zarr" / "cube" / "zarr.json").read_text()
        assert '"endian":"little"' in chunk.replace(" ", "")


def test_data_digest(tmp_path: Path) -> None:
    """Row ``data-digest``: an ENVI bundle records the SHA-256 of its data file and the reader
    checks it (a changed byte is refused); a Zarr store protects every chunk with a crc32c
    that the reader checks."""
    source = product_with(cube_layer())
    out = write_envi(source, "cube", tmp_path, "a.envi")
    image = out / "cube.img"
    raw = bytearray(image.read_bytes())
    raw[0] ^= 1
    image.write_bytes(bytes(raw))
    with pytest.raises(CorruptProductError, match="SHA-256"):
        read_envi(out)
    store = write_zarr(source, tmp_path, "a.zarr")
    chunk = next((store / "cube" / "c").rglob("0"))
    while chunk.is_dir():
        chunk = next(chunk.iterdir())
    data = bytearray(chunk.read_bytes())
    data[len(data) // 2] ^= 1
    chunk.write_bytes(bytes(data))
    with read_zarr(store) as z, pytest.raises(CorruptProductError):
        z["cube"][...]


def test_every_documented_row_is_tested_and_the_reverse() -> None:
    """WP-1.7h item 5: the table in docs/guides/products.md has exactly the rows tested here."""
    text = DOCS.read_text()
    section = text.split("## 5. What each format preserves", 1)[1].split("\n## ", 1)[0]
    documented = re.findall(r"^\| `([a-z0-9-]+)` \|", section, flags=re.MULTILINE)
    assert documented == ROW_IDS
    source = Path(__file__).read_text()
    for row in ROW_IDS:
        assert f"Row ``{row}``" in source, row
