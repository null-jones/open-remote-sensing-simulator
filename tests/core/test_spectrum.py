"""Tests for orss.core.spectrum: Quantity, Spectrum, integrate (WP-1.1 AC2)."""

import copy
import math
import operator
import pickle
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import trapezoid

from orss.core import Quantity, SpectralGrid, Spectrum, integrate
from orss.errors import (
    GridMismatchError,
    InvalidGridError,
    InvalidSpectrumError,
    QuantityMismatchError,
    SpectrumShapeError,
)

HYPOTHESIS = settings(max_examples=60, deadline=None, database=None, derandomize=True)

GRID = SpectralGrid([400.0, 500.0, 700.0, 1000.0])
OTHER_GRID = SpectralGrid([400.0, 500.0, 700.0, 1000.5])


def spec(
    values: object, quantity: Quantity = Quantity.RADIANCE, grid: SpectralGrid = GRID
) -> Spectrum:
    return Spectrum(grid, values, quantity)  # type: ignore[arg-type]


# ------------------------------------------------------------------ Quantity


def test_quantity_members_and_kinds() -> None:
    """WP-1.1 AC2: the six quantities exist; radiance and irradiance are spectral densities."""
    assert {q.value for q in Quantity} == {
        "reflectance",
        "transmittance",
        "emissivity",
        "radiance",
        "irradiance",
        "response",
    }
    densities = {q for q in Quantity if q.is_spectral_density}
    assert densities == {Quantity.RADIANCE, Quantity.IRRADIANCE}
    assert all(q.is_dimensionless != q.is_spectral_density for q in Quantity)


# ------------------------------------------------------------------ construction


def test_values_shape_dtype_and_quantity() -> None:
    """WP-1.1 AC2: values of shape (..., n) on a grid, stored as float64, with a quantity."""
    values = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    s = Spectrum(GRID, values, "reflectance")
    assert s.quantity is Quantity.REFLECTANCE
    assert s.values.dtype == np.float64
    assert s.shape == (2, 3, 4)
    assert s.grid is GRID
    np.testing.assert_array_equal(s.values, values)
    np.testing.assert_array_equal(s.wavelength_nm, GRID.wavelength_nm)


def test_values_are_copied_and_read_only() -> None:
    """WP-1.1 AC2: the spectrum is immutable and isolated from the caller's array."""
    values = np.array([1.0, 2.0, 3.0, 4.0])
    s = spec(values)
    values[0] = 99.0
    assert s.values[0] == 1.0
    with pytest.raises(ValueError, match="read-only"):
        s.values[0] = 5.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        s.values.flags.writeable = True
    with pytest.raises(AttributeError):
        s._values = np.zeros(4)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del s._quantity


def test_nan_marks_missing_and_is_kept() -> None:
    """WP-1.1 AC2: NaN is allowed and preserved as a missing value."""
    s = spec([1.0, np.nan, 3.0, 4.0])
    assert np.isnan(s.values[1])


@pytest.mark.parametrize(
    ("values", "error", "match"),
    [
        ([1.0, 2.0, 3.0], SpectrumShapeError, r"\(\.\.\., 4\)"),
        ([[1.0, 2.0, 3.0]], SpectrumShapeError, "got shape"),
        (np.ones((4, 3)), SpectrumShapeError, "got shape"),
        (5.0, SpectrumShapeError, "got shape"),
        ([1.0, np.inf, 3.0, 4.0], InvalidSpectrumError, "infinities"),
        ([1.0, -np.inf, 3.0, 4.0], InvalidSpectrumError, "infinities"),
        ([1j, 2, 3, 4], InvalidSpectrumError, "real numbers"),
        ([True, False, True, False], InvalidSpectrumError, "real numbers"),
        (["a", "b", "c", "d"], InvalidSpectrumError, "real numbers"),
        ([[1.0], [1.0, 2.0]], InvalidSpectrumError, "real numbers"),
    ],
)
def test_invalid_values_raise(values: object, error: type[Exception], match: str) -> None:
    """WP-1.1 AC2: wrong trailing dimension, infinities and non-real data raise specific errors."""
    with pytest.raises(error, match=match):
        spec(values)


def test_unknown_quantity_and_wrong_grid_type_raise() -> None:
    """WP-1.1 AC2: the quantity must be a Quantity; the grid must be a SpectralGrid."""
    with pytest.raises(InvalidSpectrumError, match="valid quantities are"):
        Spectrum(GRID, [1, 2, 3, 4], "albedo")
    with pytest.raises(InvalidGridError, match="SpectralGrid"):
        Spectrum([400, 500], [1, 2], "radiance")  # type: ignore[arg-type]


# ------------------------------------------------------------------ arithmetic


def test_arithmetic_values_on_matching_grids() -> None:
    """WP-1.1 AC2: arithmetic on equal grids is element-wise (checked against NumPy)."""
    a_values = np.array([1.0, 2.0, 4.0, 8.0])
    t_values = np.array([0.5, 0.25, 1.0, 0.1])
    a = spec(a_values, Quantity.IRRADIANCE)
    b = spec(2 * a_values, Quantity.IRRADIANCE)
    t = spec(t_values, Quantity.TRANSMITTANCE)
    np.testing.assert_array_equal((a + b).values, a_values + 2 * a_values)
    np.testing.assert_array_equal((b - a).values, a_values)
    np.testing.assert_array_equal((a * t).values, a_values * t_values)
    np.testing.assert_array_equal((t * a).values, a_values * t_values)
    np.testing.assert_array_equal((a / t).values, a_values / t_values)
    np.testing.assert_array_equal((a * 3).values, 3 * a_values)
    np.testing.assert_array_equal((3 * a).values, 3 * a_values)
    np.testing.assert_array_equal((a / 4).values, a_values / 4)
    np.testing.assert_array_equal((-a).values, -a_values)
    np.testing.assert_array_equal((a * np.float32(2)).values, 2 * a_values)


def test_arithmetic_quantity_rules() -> None:
    """WP-1.1 AC2: quantities combine only in dimensionally unambiguous ways (item 15)."""
    rad = spec([1, 2, 3, 4], Quantity.RADIANCE)
    irr = spec([1, 2, 3, 4], Quantity.IRRADIANCE)
    refl = spec([0.1, 0.2, 0.3, 0.4], Quantity.REFLECTANCE)
    trans = spec([0.5, 0.5, 0.5, 0.5], Quantity.TRANSMITTANCE)
    # density x dimensionless, either order, and density / dimensionless: the density.
    assert (irr * trans).quantity is Quantity.IRRADIANCE
    assert (trans * irr).quantity is Quantity.IRRADIANCE
    assert (rad / trans).quantity is Quantity.RADIANCE
    # the same dimensionless quantity: kept (two-way transmittance, a ratio of two).
    assert (trans * trans).quantity is Quantity.TRANSMITTANCE
    assert (trans / trans).quantity is Quantity.TRANSMITTANCE
    assert (rad + rad).quantity is Quantity.RADIANCE
    assert (-refl).quantity is Quantity.REFLECTANCE
    with pytest.raises(QuantityMismatchError, match="same quantity"):
        _ = rad + irr
    with pytest.raises(QuantityMismatchError, match="same quantity"):
        _ = refl - trans
    with pytest.raises(QuantityMismatchError, match="both are spectral densities"):
        _ = rad * irr
    with pytest.raises(QuantityMismatchError, match="both are spectral densities"):
        _ = rad / irr
    with pytest.raises(QuantityMismatchError, match="cannot be divided by a spectral density"):
        _ = trans / irr
    for a, b in ((refl, trans), (trans, refl)):
        with pytest.raises(QuantityMismatchError, match="with_quantity"):
            _ = a * b
        with pytest.raises(QuantityMismatchError, match="with_quantity"):
            _ = a / b


def test_with_quantity_relabels_explicitly() -> None:
    """WP-1.1 AC2: with_quantity keeps grid and values and changes only the label."""
    refl = spec([0.1, 0.2, 0.3, 0.4], Quantity.REFLECTANCE)
    trans = spec([0.5, 0.5, 0.5, 0.5], Quantity.TRANSMITTANCE)
    product = (refl.with_quantity("transmittance") * trans).with_quantity(Quantity.REFLECTANCE)
    assert product.quantity is Quantity.REFLECTANCE
    np.testing.assert_array_equal(product.values, refl.values * trans.values)
    with pytest.raises(InvalidSpectrumError, match="valid quantities"):
        refl.with_quantity("albedo")


def test_negative_scalars_and_unary_minus() -> None:
    """WP-1.1 AC2: negative scalars scale with their sign; unary minus keeps the quantity."""
    s = spec([1.0, -2.0, 3.0, 0.5], Quantity.IRRADIANCE)
    np.testing.assert_array_equal((s * -2.0).values, [-2.0, 4.0, -6.0, -1.0])
    np.testing.assert_array_equal((-3 * s).values, [-3.0, 6.0, -9.0, -1.5])
    np.testing.assert_array_equal((s / -4.0).values, [-0.25, 0.5, -0.75, -0.125])
    negated = -s
    np.testing.assert_array_equal(negated.values, [-1.0, 2.0, -3.0, -0.5])
    assert negated.quantity is Quantity.IRRADIANCE
    assert negated.grid == s.grid


@pytest.mark.parametrize("scalar", [10**400, -(10**400), math.inf, -math.inf, math.nan])
def test_out_of_range_scalars_raise(scalar: float) -> None:
    """WP-1.1 AC2: scalars that are not finite float64 values raise InvalidSpectrumError."""
    s = spec([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(InvalidSpectrumError, match="scalar"):
        _ = s * scalar
    with pytest.raises(InvalidSpectrumError, match="scalar"):
        _ = scalar * s
    with pytest.raises(InvalidSpectrumError, match="scalar"):
        _ = s / scalar


def test_overflow_raises_instead_of_warning() -> None:
    """WP-1.1 AC2: results beyond float64 raise InvalidSpectrumError (no RuntimeWarning, which
    the suite turns into an error)."""
    big = spec([1e300, 1.0, 1.0, 1.0], Quantity.RADIANCE)
    t = spec([1e300, 1.0, 1.0, 1.0], Quantity.TRANSMITTANCE)
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        _ = big * t
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        _ = big * 1e10
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        _ = spec([1.7e308, 1.0, 1.0, 1.0]) + spec([1.7e308, 1.0, 1.0, 1.0])
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        _ = big / 1e-10
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        integrate(spec([1e308, 1e308, 1e308, 1e308]))


def test_leading_axes_that_do_not_broadcast_raise() -> None:
    """WP-1.1 AC2: (2, n) + (3, n) raises SpectrumShapeError, not a bare ValueError."""
    a = spec(np.ones((2, 4)))
    b = spec(np.ones((3, 4)))
    for op in (operator.add, operator.sub):
        with pytest.raises(SpectrumShapeError, match="broadcast"):
            op(a, b)
    t = spec(np.ones((3, 4)), Quantity.TRANSMITTANCE)
    with pytest.raises(SpectrumShapeError, match="broadcast"):
        _ = a * t
    with pytest.raises(SpectrumShapeError, match="broadcast"):
        _ = a / t


def test_masked_values_become_missing() -> None:
    """WP-1.1 AC2: a masked element is missing (NaN), never its hidden fill value."""
    masked = np.ma.masked_array([1.0, -9999.0, 3.0, 4.0], mask=[False, True, False, False])
    s = spec(masked)
    assert np.isnan(s.values[1])
    np.testing.assert_array_equal(s.values[[0, 2, 3]], [1.0, 3.0, 4.0])
    as_int = np.ma.masked_array([1, -9999, 3, 4], mask=[False, True, False, False])
    assert np.isnan(spec(as_int).values[1])
    with pytest.raises(InvalidSpectrumError, match="real numbers"):
        spec(np.ma.masked_array(["a", "b", "c", "d"]))


def test_copy_returns_self() -> None:
    """WP-1.1 AC2: copying an immutable spectrum is free."""
    s = spec([1.0, 2.0, 3.0, 4.0])
    assert copy.copy(s) is s
    assert copy.deepcopy(s) is s


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_arithmetic_on_different_grids_raises(op: Callable[[Spectrum, Spectrum], Spectrum]) -> None:
    """WP-1.1 AC2: arithmetic between spectra on different grids raises, never resamples."""
    a = spec([1, 2, 3, 4], Quantity.REFLECTANCE)
    b = spec([1, 2, 3, 4], Quantity.REFLECTANCE, OTHER_GRID)
    with pytest.raises(GridMismatchError, match=r"interpolate or orss\.core\.rebin"):
        op(a, b)


@pytest.mark.parametrize("operand", [np.ones(4), [1.0, 2.0, 3.0, 4.0], "x", None, True, 1 + 2j])
def test_arithmetic_with_non_spectra_raises_type_error(operand: object) -> None:
    """WP-1.1 AC2: only spectra (and real scalars for * and /) are valid operands; NumPy
    arrays, lists, strings, None, bool and complex all raise TypeError on either side."""
    s = spec([1, 2, 3, 4])
    for op in (operator.add, operator.sub, operator.mul, operator.truediv):
        with pytest.raises(TypeError):
            op(s, operand)
        with pytest.raises(TypeError):
            op(operand, s)


def test_scalar_on_the_left_of_division_is_refused() -> None:
    """WP-1.1 AC2: 1 / spectrum has no quantity rule and raises TypeError."""
    with pytest.raises(TypeError):
        _ = 1.0 / spec([1, 2, 3, 4])  # type: ignore[operator]


def test_division_by_zero_raises() -> None:
    """WP-1.1 AC2: zero divisors raise instead of producing inf or a fake missing value."""
    s = spec([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(InvalidSpectrumError, match="division by zero"):
        _ = s / 0.0
    with pytest.raises(InvalidSpectrumError, match="division by zero"):
        _ = s / spec([1.0, 0.0, 1.0, 1.0], Quantity.TRANSMITTANCE)


def test_arithmetic_broadcasts_leading_axes_and_propagates_nan() -> None:
    """WP-1.1 AC2: leading axes broadcast; NaN propagates element-wise."""
    stack = spec(np.arange(12.0).reshape(3, 4), Quantity.RADIANCE)
    t = spec([1.0, np.nan, 0.5, 0.25], Quantity.TRANSMITTANCE)
    product = stack * t
    assert product.shape == (3, 4)
    assert np.isnan(product.values[:, 1]).all()
    np.testing.assert_array_equal(product.values[:, 2], np.arange(12.0).reshape(3, 4)[:, 2] * 0.5)


# ------------------------------------------------------------------ value semantics


def test_equality_and_hash_by_value() -> None:
    """WP-1.1 AC2: equal grid, quantity, shape and values (NaN == NaN) means equal and same hash."""
    a = spec([1.0, np.nan, -0.0, 4.0])
    b = Spectrum(SpectralGrid(GRID.wavelength_nm.copy()), [1.0, np.nan, 0.0, 4.0], "radiance")
    assert a == b
    assert hash(a) == hash(b)
    assert hash(a) == hash(a)  # cached path
    assert a != spec([1.0, np.nan, 0.0, 4.0], Quantity.IRRADIANCE)
    assert a != spec([[1.0, np.nan, 0.0, 4.0]])
    assert a != spec([1.0, 2.0, 0.0, 4.0])
    assert a != spec([1.0, np.nan, 0.0, 4.0], Quantity.RADIANCE, OTHER_GRID)
    assert a != "spectrum"
    assert a == a
    assert len({a, b}) == 1


def test_nan_payload_does_not_change_hash() -> None:
    """WP-1.1 AC2: two NaN bit patterns are both 'missing' and hash equally."""
    other_nan = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)[0]
    assert np.isnan(other_nan)
    a = spec([1.0, np.nan, 3.0, 4.0])
    b = spec([1.0, other_nan, 3.0, 4.0])
    assert a == b
    assert hash(a) == hash(b)


def test_pickle_round_trip_and_repr() -> None:
    """WP-1.1 AC2: spectra pickle by value; repr names the quantity and shape."""
    s = spec(np.arange(8.0).reshape(2, 4), Quantity.EMISSIVITY)
    restored = pickle.loads(pickle.dumps(s))  # noqa: S301 - our own bytes
    assert restored == s
    assert not restored.values.flags.writeable
    assert "emissivity" in repr(s)
    assert "(2, 4)" in repr(s)


# ------------------------------------------------------------------ integrate


def test_integrate_is_exact_for_linear_and_has_known_error_for_quadratic() -> None:
    """WP-1.1 AC2: trapezoid integral; closed forms on a uniform grid.

    Linear f = 2λ + 1 on [400, 410]: exact 8210. Quadratic f = λ^2 on [400, 410] with h = 1:
    the trapezoid error is (b - a) h^2 f'' / 12 = 10 * 1 * 2 / 12 = 5/3 (exact for a
    quadratic). Tolerance 1e-9 absolute: rounding on values of order 1.6e6.
    """
    grid = SpectralGrid.regular(400, 410, 1)
    wl = grid.wavelength_nm
    linear = Spectrum(grid, 2 * wl + 1, Quantity.RADIANCE)
    assert integrate(linear) == pytest.approx(410**2 + 410 - 400**2 - 400, abs=1e-9)
    quadratic = Spectrum(grid, wl**2, Quantity.RADIANCE)
    exact = (410**3 - 400**3) / 3
    assert integrate(quadratic) - exact == pytest.approx(5 / 3, abs=1e-6)


@HYPOTHESIS
@given(
    steps=st.lists(st.floats(0.1, 20.0), min_size=1, max_size=30),
    rows=st.integers(1, 3),
    seed=st.integers(0, 2**32 - 1),
)
def test_integrate_matches_scipy_trapezoid_with_leading_axes(
    steps: list[float], rows: int, seed: int
) -> None:
    """WP-1.1 AC2: integrate over (..., n) equals scipy.integrate.trapezoid per row.

    Tolerance 1e-12 relative to sum|f|·span: summation-order rounding plus width rounding.
    """
    wl = 500.0 + np.concatenate(([0.0], np.cumsum(steps)))
    grid = SpectralGrid(wl)
    values = np.random.default_rng(seed).uniform(-1, 1, (rows, grid.size))
    result = integrate(Spectrum(grid, values, Quantity.RADIANCE))
    assert result.shape == (rows,)
    expected = trapezoid(values, wl, axis=-1)
    scale = np.abs(values).sum(axis=-1) * (wl[-1] - wl[0])
    assert np.all(np.abs(result - expected) <= 1e-12 * scale)


def test_integrate_propagates_nan() -> None:
    """WP-1.1 AC2: a missing value makes the integral missing."""
    result = integrate(spec([[1.0, np.nan, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]))
    assert np.isnan(result[0])
    assert np.isfinite(result[1])
