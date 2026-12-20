"""The Product container, layers and band tables (WP-1.7 AC1)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidProductError, OrssError
from orss.io import UNITS, BandTable, Layer, LayerKind, Product

RAD = "W m-2 sr-1 nm-1"


def cube(rows: int = 3, cols: int = 4, bands: int = 2, dtype: Any = np.float32) -> np.ndarray:
    return np.arange(rows * cols * bands, dtype=dtype).reshape(rows, cols, bands)


def table(n: int = 2) -> BandTable:
    return BandTable(500.0 + 10.0 * np.arange(n))


def test_product_holds_named_typed_layers_in_order(product: Product) -> None:
    """WP-1.7 AC1: named arrays with units, kinds and band metadata, in order."""
    assert product.names == ("radiance", "dn", "labels")
    assert (product.rows, product.cols) == (6, 5)
    assert len(product) == 3
    assert "dn" in product
    assert "nope" not in product
    radiance = product["radiance"]
    assert radiance.kind is LayerKind.RADIANCE
    assert radiance.unit == RAD
    assert radiance.bands is not None
    assert radiance.bands.centre_nm == (450.0, 550.0, 650.0, 750.0)
    assert radiance.n_bands == 4
    assert product["labels"].n_bands is None
    assert [layer.name for layer in product] == list(product.names)
    with pytest.raises(KeyError, match="layers are"):
        product["nope"]


def test_layers_must_share_rows_and_cols() -> None:
    """WP-1.7 AC1: validated for consistent shapes."""
    a = Layer("a", cube(3, 4), "radiance", RAD, table())
    b = Layer("b", np.zeros((3, 5), np.uint8), "mask", "1")
    with pytest.raises(InvalidProductError, match="share rows and cols"):
        Product((a, b))
    with pytest.raises(InvalidProductError, match="duplicate layer name"):
        Product((a, a))
    with pytest.raises(InvalidProductError, match="at least one layer"):
        Product(())
    with pytest.raises(InvalidProductError, match="not a single Layer"):
        Product(a)  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError, match="must be a Layer"):
        Product((a, "b"))  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError, match="sequence of Layer"):
        Product(3)  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError, match="Provenance"):
        Product((a,), {"seed": 1})  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError, match="georeference"):
        Product((a,), None, [1])  # type: ignore[arg-type]


def test_band_table_length_must_match_bands() -> None:
    """WP-1.7 AC1: per-band metadata must match the band count."""
    with pytest.raises(InvalidProductError, match="band table has 3 bands, data has 2"):
        Layer("a", cube(), "radiance", RAD, table(3))
    with pytest.raises(InvalidProductError, match="needs a band table"):
        Layer("a", cube(), "radiance", RAD)
    with pytest.raises(InvalidProductError, match="2-D layer cannot have a band table"):
        Layer("a", np.zeros((2, 2), np.float32), "truth", "1", table(1))
    with pytest.raises(InvalidProductError, match="must be a BandTable"):
        Layer("a", cube(), "radiance", RAD, (500.0, 510.0))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "unit", "data", "message"),
    [
        ("radiance", "1", cube(), "unit '1' is not allowed for kind 'radiance'"),
        ("radiance", RAD, cube(dtype=np.int16), "needs a float dtype"),
        ("digital_number", "DN", cube(), "needs a integer dtype"),
        ("mask", "1", cube(dtype=np.float32), "needs a bool or integer dtype"),
        ("radiance", RAD, np.zeros((2, 2), np.float32), "needs 3-D data"),
        ("truth", "unknown", np.zeros((2, 2)), "not allowed"),
        ("truth", "furlongs", np.zeros((2, 2)), "not allowed"),
        ("bogus", "1", np.zeros((2, 2)), "is not one of"),
        ("truth", "1", np.zeros((2, 2), np.float16), "not supported"),
        ("truth", "1", np.zeros((2, 2), np.complex64), "not supported"),
        ("truth", "1", np.array([["a"]]), "not supported"),
        ("truth", "1", np.zeros((2, 0)), "at least 1"),
        ("truth", "1", np.zeros(3), "2-D or 3-D"),
        ("truth", "1", [[1.0]], "numpy.ndarray"),
    ],
)
def test_kind_constrains_unit_dtype_and_shape(
    kind: str, unit: str, data: Any, message: str
) -> None:
    """WP-1.7 AC1: the kind constrains the unit (from a documented vocabulary), dtype and shape."""
    bands = table(data.shape[2]) if isinstance(data, np.ndarray) and data.ndim == 3 else None
    with pytest.raises(InvalidProductError, match=message):
        Layer("a", data, kind, unit, bands)  # type: ignore[arg-type]


def test_unit_vocabulary_is_documented() -> None:
    """WP-1.7 AC1: units come from a small documented vocabulary."""
    assert {"W m-2 sr-1 nm-1", "W m-2 nm-1", "sr-1", "1", "DN"} <= set(UNITS)
    assert all(isinstance(text, str) and text for text in UNITS.values())


@pytest.mark.parametrize(
    "name", ["", "Radiance", "1abc", "a-b", "a.b", "../x", "a/b", "a" * 64, "_x", "é", None]
)
def test_layer_names_follow_one_rule(name: object) -> None:
    """WP-1.7 AC1: layer names are lowercase identifiers of bounded length (they become paths)."""
    with pytest.raises(InvalidProductError, match="invalid layer name"):
        Layer(name, np.zeros((1, 1)), "truth", "1")  # type: ignore[arg-type]
    Layer("a" * 63, np.zeros((1, 1)), "truth", "1")
    Layer("k_sky_0", np.zeros((1, 1)), "truth", "1")


def test_arrays_are_read_only_and_copied_at_most_once() -> None:
    """WP-1.7 AC1: arrays are stored read-only; copy=True isolates, copy=False shares."""
    source = cube()
    copied = Layer("a", source, "radiance", RAD, table())
    shared = Layer("b", source, "radiance", RAD, table(), copy=False)
    assert not copied.data.flags.writeable
    assert not shared.data.flags.writeable
    assert not np.shares_memory(copied.data, source)
    assert np.shares_memory(shared.data, source)
    source[0, 0, 0] = 99.0
    assert copied.data[0, 0, 0] == 0.0
    assert shared.data[0, 0, 0] == 99.0
    with pytest.raises(ValueError, match="read-only"):
        copied.data[0, 0, 0] = 1.0
    assert source.flags.writeable  # the caller's array is untouched


@pytest.mark.parametrize(
    "dtype",
    [
        "bool",
        "uint8",
        "int8",
        "uint16",
        "int16",
        "uint32",
        "int32",
        "uint64",
        "int64",
        "float32",
        "float64",
        ">f4",
        ">i2",
    ],
)
def test_dtype_is_never_changed(dtype: str) -> None:
    """WP-1.7 AC1: the container never changes dtype (including byte order)."""
    data = np.zeros((2, 3, 2), dtype=dtype)
    layer = Layer("x", data, "other", "1")
    assert layer.dtype == np.dtype(dtype)


def test_nodata_rules() -> None:
    """WP-1.7 AC1: nodata is NaN for floats and a stated in-range integer for integers."""
    floats = Layer("f", np.zeros((1, 1)), "truth", "1", nodata=float("nan"))
    assert isinstance(floats.nodata, float)
    assert math.isnan(floats.nodata)
    assert Layer("m", np.zeros((1, 1), np.uint8), "mask", "1", nodata=255).nodata == 255
    assert Layer("m", np.zeros((1, 1), np.int8), "mask", "1", nodata=np.int64(-128)).nodata == -128
    bad = [
        (np.float32, -9999.0, "only be NaN"),
        (np.uint8, 256, "outside the range"),
        (np.uint8, -1, "outside the range"),
        (np.uint8, 1.0, "must be an int"),
        (np.uint8, True, "must be an int"),
        (np.bool_, 0, "bool layer"),
    ]
    for dtype, value, message in bad:
        with pytest.raises(InvalidProductError, match=message):
            Layer("m", np.zeros((1, 1), dtype), "truth", "1", nodata=value)


def test_description_rules() -> None:
    """WP-1.7 AC1: layer descriptions are bounded printable text without braces."""
    Layer("a", np.zeros((1, 1)), "truth", "1", description="K_dir for a unit-irradiance sun")
    for text in ("a{b", "line\nbreak", "x" * 1025):
        with pytest.raises(InvalidProductError):
            Layer("a", np.zeros((1, 1)), "truth", "1", description=text)


def test_band_table_validation_and_nearest() -> None:
    """WP-1.7 AC1: band centres and FWHMs in nm, optional names; nearest-band lookup."""
    t = BandTable([450.0, 550.0, 650.0], [10.0, 12.0, 14.0], ["blue", "green", "red"])
    assert t.nearest_band(549.0) == 1
    assert t.nearest_band(600.0) == 1  # equidistant: the lower index
    assert t.nearest_band(601.0) == 2
    assert t.nearest_band(10_000) == 2
    assert t.nearest_band(1.0) == 0
    for value in (math.nan, -5.0, True, "550"):
        with pytest.raises(InvalidProductError):
            t.nearest_band(value)  # type: ignore[arg-type]
    assert BandTable.from_dict(t.to_dict()) == t
    cases: list[tuple[Any, Any, Any]] = [
        ([], None, None),
        ([[500.0]], None, None),
        ([500.0, math.nan], None, None),
        ([500.0, -1.0], None, None),
        (["x"], None, None),
        ([500.0], [1.0, 2.0], None),
        ([500.0], [0.0], None),
        ([500.0], None, ["a", "b"]),
        ([500.0], None, "a"),
        ([500.0], None, ["a,b"]),
        ([500.0], None, [" a"]),
        ([500.0], None, ["é"]),
        ([500.0], None, [""]),
        ([500.0], None, [3]),
    ]
    for centre, fwhm, names in cases:
        with pytest.raises(InvalidProductError):
            BandTable(centre, fwhm, names)
    for bad in (
        [],
        {"centre_nm": None, "fwhm_nm": None, "names": None},
        {"centre_nm": "x", "fwhm_nm": None, "names": None},
        {"centre_nm": [True], "fwhm_nm": None, "names": None},
    ):
        with pytest.raises(InvalidProductError):
            BandTable.from_dict(bad)


def test_band_table_from_core_types() -> None:
    """WP-1.7 AC1: band metadata from an orss.core SpectralGrid or BandSet."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    from_grid = BandTable.from_grid(SpectralGrid.regular(400.0, 420.0, 5.0))
    assert from_grid.centre_nm == (400.0, 405.0, 410.0, 415.0, 420.0)
    assert from_grid.fwhm_nm is None
    band_set = BandSet.from_gaussians(grid, centre_nm=[500.0, 600.0], fwhm_nm=[10.0, 20.0])
    from_set = BandTable.from_band_set(band_set, names=["b1", "b2"])
    assert from_set.centre_nm == pytest.approx((500.0, 600.0), rel=1e-12, abs=0)
    assert from_set.fwhm_nm == pytest.approx((10.0, 20.0), rel=1e-12, abs=0)
    assert from_set.names == ("b1", "b2")


def test_band_table_from_band_set_without_defined_fwhm() -> None:
    """WP-1.7 AC1: a tabulated response without a defined FWHM gives fwhm_nm None."""
    from orss.core import TabulatedResponse

    grid = SpectralGrid.regular(400.0, 700.0, 1.0)
    ramp = TabulatedResponse.from_arrays([450.0, 500.0, 550.0], [0.2, 1.0, 1.0])
    band_set = BandSet([ramp], grid, quadrature="projected")
    assert BandTable.from_band_set(band_set).fwhm_nm is None


def test_with_provenance_keeps_layers(product: Product, provenance: Any) -> None:
    """WP-1.7 AC1: replacing provenance does not copy layers."""
    bare = Product(product.layers)
    assert bare.provenance is None
    assert bare.georeference is None
    again = bare.with_provenance(provenance)
    assert again.layers[0] is bare.layers[0]
    assert again.provenance == provenance


def test_errors_are_orss_errors() -> None:
    """WP-1.7 AC1: container errors are OrssError and ValueError."""
    with pytest.raises(OrssError):
        Product(())
    with pytest.raises(ValueError, match="layer"):
        Product(())
