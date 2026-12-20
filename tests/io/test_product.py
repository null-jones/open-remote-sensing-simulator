"""The Product container, layers and band tables (WP-1.7 AC1)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidProductError, OrssError
from orss.io import UNITS, BandTable, Layer, LayerKind, Product
from orss.io.product import ALLOWED_DTYPES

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


# ------------------------------------------------------------ additional AC1 tests

EVERY_KIND: list[tuple[str, str, Any, bool]] = [
    ("radiance", RAD, np.float32, True),
    ("reflectance", "1", np.float64, True),
    ("transfer", "sr-1", np.float32, True),
    ("transfer", "1", np.float64, True),
    ("digital_number", "DN", np.uint16, True),
    ("mask", "1", np.uint8, False),
    ("mask", "1", np.bool_, False),
    ("truth", "m", np.float32, False),
    ("truth", "deg", np.int16, False),
    ("other", "unknown", np.float64, False),
]


@pytest.mark.parametrize(("kind", "unit", "dtype", "spectral"), EVERY_KIND)
def test_every_layer_kind_constructs(kind: str, unit: str, dtype: Any, spectral: bool) -> None:
    """WP-1.7 AC1: every layer kind constructs in 2-D (where allowed) and 3-D form."""
    three = Layer("a", np.ones((3, 4, 2), dtype), kind, unit, table(2))
    assert three.kind is LayerKind(kind)
    assert three.shape == (3, 4, 2)
    assert three.n_bands == 2
    if not spectral or kind == "mask":
        two = Layer("b", np.ones((3, 4), dtype), kind, unit)
        assert two.shape == (3, 4)
        assert two.n_bands is None
        assert two.bands is None


@pytest.mark.parametrize("unit", sorted(UNITS))
def test_every_unit_is_accepted_by_kind_other_or_truth(unit: str) -> None:
    """WP-1.7 AC1: each vocabulary unit is accepted by some kind; 'unknown' only by kind other."""
    Layer("a", np.zeros((1, 1)), "other", unit)
    if unit == "unknown":
        with pytest.raises(InvalidProductError):
            Layer("a", np.zeros((1, 1)), "truth", unit)
    else:
        Layer("a", np.zeros((1, 1)), "truth", unit)


@pytest.mark.parametrize("unit", ["", "W/m2", "w m-2 sr-1 nm-1", "DN ", None, 1, "furlong"])
def test_units_outside_the_vocabulary_rejected(unit: Any) -> None:
    """WP-1.7 AC1: unit strings outside the vocabulary (including case/space variants) fail."""
    with pytest.raises(InvalidProductError, match="not allowed"):
        Layer("a", np.zeros((1, 1)), "other", unit)


def test_duplicate_names_differ_by_case_are_invalid() -> None:
    """WP-1.7 AC1: uppercase is not a valid layer name, so case cannot alias two layers."""
    with pytest.raises(InvalidProductError):
        Layer("Dn", np.zeros((1, 1)), "other", "1")


def test_mutating_callers_array_does_not_change_product() -> None:
    """WP-1.7 AC1: after construction the caller can change or free its array without effect, and
    writing into the product's array raises."""
    source = cube()
    snapshot = source.copy()
    layer = Layer("a", source, "radiance", RAD, table())
    product = Product((layer,))
    source[...] = -1.0
    assert np.array_equal(product["a"].data, snapshot)
    with pytest.raises(ValueError, match="read-only"):
        product["a"].data[0, 0, 0] = 5.0
    with pytest.raises(ValueError, match="cannot set WRITEABLE"):
        product["a"].data.flags.writeable = True


def test_read_only_flag_cannot_be_reenabled_on_owned_copy() -> None:
    """WP-1.7 AC1: a view derived from the stored array is read-only too."""
    layer = Layer("a", cube(), "radiance", RAD, table())
    view = layer.data[:, :, 0]
    assert not view.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        view[0, 0] = 1.0


def test_copy_false_of_readonly_array_stays_readonly() -> None:
    """WP-1.7 AC1: a read-only caller array with copy=False is shared and stays read-only; the
    caller's own flag is not changed by the layer."""
    source = cube()
    layer = Layer("a", source, "radiance", RAD, table(), copy=False)
    assert source.flags.writeable
    assert not layer.data.flags.writeable


@pytest.mark.parametrize("shape", [(), (3,), (2, 2, 2, 2), (1, 1, 1, 1, 1)])
def test_wrong_dimensionality_rejected(shape: tuple[int, ...]) -> None:
    """WP-1.7 AC1: 0-d, 1-d, 4-d and 5-d arrays are rejected for every kind."""
    for kind, unit, dtype in (
        ("truth", "1", np.float32),
        ("mask", "1", np.uint8),
        ("other", "1", np.float32),
        ("radiance", RAD, np.float32),
    ):
        with pytest.raises(InvalidProductError, match="-D data"):
            Layer("a", np.zeros(shape, dtype), kind, unit, None)


def test_zero_sized_arrays_rejected() -> None:
    """WP-1.7 AC1: rule: every dimension must be at least 1 (zero rows, columns or bands fail)."""
    for shape in ((0, 3), (3, 0), (0, 0), (0, 3, 2), (3, 0, 2)):
        with pytest.raises(InvalidProductError, match="at least 1"):
            Layer("a", np.zeros(shape), "truth", "1")
    with pytest.raises(InvalidProductError):
        Layer("a", np.zeros((3, 3, 0)), "truth", "1")


def test_nan_and_inf_accepted_in_float_layers() -> None:
    """WP-1.7 AC1: NaN and infinity are valid data in float layers and are stored unchanged."""
    data = np.array([[np.nan, np.inf], [-np.inf, 1.0]], np.float32)
    layer = Layer("a", data, "truth", "1", nodata=float("nan"))
    assert np.isnan(layer.data[0, 0])
    assert np.isposinf(layer.data[0, 1])
    assert np.isneginf(layer.data[1, 0])
    assert layer.data[1, 1] == 1.0


def test_band_table_values_must_be_positive_finite_but_unsorted_is_allowed() -> None:
    """WP-1.7 AC1: rule: centres need not be sorted (overlapping spectrometers) but must be
    finite and positive; FWHM positive and finite."""
    assert BandTable([900.0, 500.0, 700.0]).centre_nm == (900.0, 500.0, 700.0)
    assert BandTable([500.0, 500.0]).centre_nm == (500.0, 500.0)
    for bad in (math.inf, -math.inf, 0.0, -0.0, -1e-9):
        with pytest.raises(InvalidProductError, match="finite and > 0"):
            BandTable([500.0, bad])
        with pytest.raises(InvalidProductError, match="finite and > 0"):
            BandTable([500.0], [bad])


def test_band_table_is_frozen_and_copies_input() -> None:
    """WP-1.7 AC1: the band table stores tuples (not the caller's list or array)."""
    source = np.array([500.0, 600.0])
    t = BandTable(source)
    source[0] = 1.0
    assert t.centre_nm == (500.0, 600.0)
    assert all(type(v) is float for v in t.centre_nm)
    with pytest.raises(AttributeError):
        t.centre_nm = (1.0,)  # type: ignore[misc]
    assert len(t) == 2


@pytest.mark.parametrize("name", ["a" * 64, "b1", "B 1", "x-y_z.1", "~!@#$%^&*()"])
def test_valid_band_names(name: str) -> None:
    """WP-1.7 AC1: printable ASCII names up to 64 characters are accepted."""
    assert BandTable([500.0], None, [name]).names == (name,)


@pytest.mark.parametrize("name", ["a" * 65, "a{", "a}", "a;", "a,b", "a ", " a", "\t", "é", "a\nb"])
def test_invalid_band_names(name: str) -> None:
    """WP-1.7 AC1: names with ENVI-header characters, edge spaces, non-ASCII, control characters
    or over 64 characters are rejected."""
    with pytest.raises(InvalidProductError, match="band name"):
        BandTable([500.0], None, [name])


def test_band_table_fwhm_and_names_length_mismatch_messages() -> None:
    """WP-1.7 AC1: mismatched fwhm or names lengths name the counts."""
    with pytest.raises(InvalidProductError, match="fwhm_nm has 1 values for 2 bands"):
        BandTable([500.0, 600.0], [10.0])
    with pytest.raises(InvalidProductError, match="names has 3 entries for 2 bands"):
        BandTable([500.0, 600.0], None, ["a", "b", "c"])


def test_band_table_dict_round_trip_exact() -> None:
    """WP-1.7 AC1: to_dict/from_dict round-trips values exactly, including names None."""
    t = BandTable([450.1234567890123, 550.0], [9.87654321, 12.0], ["a", "b"])
    assert BandTable.from_dict(t.to_dict()) == t
    n = BandTable([1.0])
    assert n.to_dict() == {"centre_nm": [1.0], "fwhm_nm": None, "names": None}
    assert BandTable.from_dict(n.to_dict()) == n


def test_nearest_band_exact_and_nonfinite_inputs() -> None:
    """WP-1.7 AC1: exact centres map to themselves; integers are accepted; inf is rejected."""
    t = BandTable([400.0, 500.0, 600.0])
    assert [t.nearest_band(c) for c in (400, 500.0, 600)] == [0, 1, 2]
    with pytest.raises(InvalidProductError):
        t.nearest_band(math.inf)
    with pytest.raises(InvalidProductError):
        t.nearest_band(0)


def test_products_with_layers_of_different_band_counts_share_rows_and_cols() -> None:
    """WP-1.7 AC1: layers may have different band counts as long as rows and cols match; a
    mismatch in rows only, or columns only, raises."""
    a = Layer("a", cube(3, 4, 2), "radiance", RAD, table(2))
    b = Layer("b", cube(3, 4, 5), "radiance", RAD, table(5))
    assert Product((a, b)).names == ("a", "b")
    for shape in ((4, 4), (3, 5), (4, 3)):
        c = Layer("c", np.zeros(shape, np.uint8), "mask", "1")
        with pytest.raises(InvalidProductError, match="share rows and cols"):
            Product((a, c))
        with pytest.raises(InvalidProductError, match="share rows and cols"):
            Product((c, a))


def test_product_accepts_list_and_generator_of_layers_and_keeps_order() -> None:
    """WP-1.7 AC1: layers given as a list or generator become a tuple in the given order."""
    layers = [Layer(n, np.zeros((2, 2)), "truth", "1") for n in ("z", "a", "m")]
    assert Product(layers).names == ("z", "a", "m")
    assert isinstance(Product(iter(layers)).layers, tuple)


def test_georeference_is_frozen_copy() -> None:
    """WP-1.7 AC1: georeference is stored as an immutable copy and validated as JSON."""
    geo: dict[str, Any] = {"crs": "EPSG:4326", "origin": [1.0, 2.0]}
    p = Product((Layer("a", np.zeros((1, 1)), "truth", "1"),), georeference=geo)
    geo["crs"] = "x"
    assert p.georeference is not None
    assert p.georeference["crs"] == "EPSG:4326"
    with pytest.raises(InvalidProductError, match="georeference"):
        Product((Layer("a", np.zeros((1, 1)), "truth", "1"),), georeference={"x": {1}})


def test_equality_rule_and_repr() -> None:
    """WP-1.7 AC1: stated rule: Layer and Product compare by identity (eq=False, because arrays
    have no scalar equality), so equality is reflexive and independently built products differ;
    repr is a bounded string that names the layers and does not dump large arrays."""
    layer = Layer("a", np.zeros((300, 300), np.float64), "truth", "1")
    other = Layer("a", np.zeros((300, 300), np.float64), "truth", "1")
    p = Product((layer,))
    assert p == p
    assert layer == layer
    assert p != Product((other,))
    assert layer != other
    assert hash(p) == hash(p)
    text = repr(p)
    assert "name='a'" in text
    assert len(text) < 5_000
    assert "Provenance" in repr(Product((layer,), None)) or "provenance=None" in repr(p)


def test_band_table_equality_and_hash() -> None:
    """WP-1.7 AC1: band tables compare by value and hash by value."""
    a, b = BandTable([500.0, 600.0], [10.0, 10.0]), BandTable([500.0, 600.0], [10.0, 10.0])
    assert a == b
    assert hash(a) == hash(b)
    assert a != BandTable([500.0, 600.0])


def test_layer_kind_given_as_string_value_or_enum() -> None:
    """WP-1.7 AC1: kind may be the enum or its string value; stored as the enum."""
    for kind in ("truth", LayerKind.TRUTH):
        assert Layer("a", np.zeros((1, 1)), kind, "1").kind is LayerKind.TRUTH


def test_non_native_byte_order_kept_and_int_nodata_checked_against_dtype() -> None:
    """WP-1.7 AC1: big-endian arrays are kept as given; nodata limits follow the dtype."""
    layer = Layer("a", np.zeros((1, 1), ">u2"), "truth", "1", nodata=65535)
    assert layer.dtype.str == ">u2"
    with pytest.raises(InvalidProductError, match="outside the range"):
        Layer("a", np.zeros((1, 1), ">u2"), "truth", "1", nodata=65536)


# ----------------------------------------------------------------- properties

PROFILE = settings(
    derandomize=True,
    database=None,
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
dtype_names = st.sampled_from(sorted(ALLOWED_DTYPES))
shapes = st.one_of(
    st.tuples(st.integers(1, 5), st.integers(1, 5)),
    st.tuples(st.integers(1, 5), st.integers(1, 5), st.integers(1, 4)),
)


@PROFILE
@given(dtype_names, shapes, st.booleans(), st.sampled_from(["<", ">"]))
def test_property_read_only_isolated_and_dtype_preserved(
    dtype: str, shape: tuple[int, ...], copy: bool, order: str
) -> None:
    """WP-1.7 AC1: for generated dtypes, shapes and byte orders the stored array is read-only,
    keeps the dtype and values exactly, and with copy=True does not alias the caller's array."""
    dt = np.dtype(dtype).newbyteorder(order) if np.dtype(dtype).itemsize > 1 else np.dtype(dtype)
    source = (np.arange(int(np.prod(shape))) % 100).astype(dt).reshape(shape)
    layer = Layer("x", source, "other", "1", copy=copy)
    assert layer.dtype == dt
    assert layer.shape == shape
    assert not layer.data.flags.writeable
    assert np.array_equal(layer.data, source)
    assert np.shares_memory(layer.data, source) == (not copy)
    with pytest.raises(ValueError, match="read-only"):
        layer.data[(0,) * len(shape)] = 1
    p = Product((layer,))
    assert p == p
    assert p.rows == shape[0]
    assert p.cols == shape[1]


@PROFILE
@given(shapes)
def test_property_band_table_length_must_match(shape: tuple[int, ...]) -> None:
    """WP-1.7 AC1: a band table matches a 3-D layer exactly when its length equals the band axis."""
    if len(shape) != 3:
        return
    data = np.zeros(shape, np.float32)
    Layer("x", data, "radiance", RAD, table(shape[2]))
    for wrong in (shape[2] + 1, max(shape[2] - 1, 1) if shape[2] > 1 else 2):
        with pytest.raises(InvalidProductError, match="band table has"):
            Layer("x", data, "radiance", RAD, table(wrong))
