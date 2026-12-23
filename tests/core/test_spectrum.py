"""Tests for orss.core.spectrum: Quantity, Spectrum, integrate (WP-1.1 AC2)."""

import copy
import inspect
import math
import operator
import pickle
import re
import textwrap
from collections.abc import Callable
from pathlib import Path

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
        with pytest.raises(QuantityMismatchError, match=r"\.multiply\(other, quantity"):
            _ = a * b
        with pytest.raises(QuantityMismatchError, match=r"\.divide\(other, quantity"):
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


# ------------------------------------------------------------------ explicit-result methods

PHYSICS_DOC = Path(__file__).parents[2] / "docs" / "science" / "physics" / "spectral.md"


def _literal_blocks(docstring: str) -> list[str]:
    """Indented code blocks that follow a line ending in '::' in a docstring."""
    blocks: list[str] = []
    lines = inspect.cleandoc(docstring).splitlines()
    i = 0
    while i < len(lines):
        if lines[i].rstrip().endswith("::"):
            j = i + 1
            block: list[str] = []
            while j < len(lines) and (lines[j].startswith("    ") or not lines[j].strip()):
                block.append(lines[j])
                j += 1
            blocks.append(textwrap.dedent("\n".join(block)))
            i = j
        else:
            i += 1
    return blocks


def test_docstring_and_doc_examples_run() -> None:
    """Every example in the with_quantity/multiply/divide/complement docstrings and the python
    block in docs/science/physics/spectral.md section 1 executes, and gives the stated results."""
    namespace: dict[str, object] = {
        "math": math,
        "np": np,
        "L": spec([1.0, 2.0, 3.0, 4.0], Quantity.RADIANCE),
        "E": spec([2.0, 4.0, 5.0, 8.0], Quantity.IRRADIANCE),
        "rho": spec([0.1, 0.2, 0.3, 0.4], Quantity.REFLECTANCE),
        "reflectance": spec([0.1, 0.2, 0.3, 0.4], Quantity.REFLECTANCE),
    }
    ran = 0
    for method in (Spectrum.with_quantity, Spectrum.multiply, Spectrum.divide, Spectrum.complement):
        for block in _literal_blocks(method.__doc__ or ""):
            exec(block, dict(namespace))  # noqa: S102 - our own docstring examples
            ran += 1
    assert ran == 4  # with_quantity, multiply, divide, complement: one example each
    section = PHYSICS_DOC.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", section.split("## 2. Grids")[0], re.S)
    assert len(blocks) == 1
    doc_ns: dict[str, object] = {}
    exec(blocks[0], doc_ns)  # noqa: S102 - our own doc example
    # Independent oracle: L = E rho / pi, and pi L / E gives rho back.
    np.testing.assert_allclose(
        doc_ns["L"].values,  # type: ignore[attr-defined]
        np.array([1.5, 1.8, 1.7]) * np.array([0.2, 0.3, 0.4]) / math.pi,
        rtol=1e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        doc_ns["rho_back"].values,  # type: ignore[attr-defined]
        [0.2, 0.3, 0.4],
        rtol=1e-14,
        atol=0,
    )
    assert doc_ns["rho_tau"].quantity is Quantity.REFLECTANCE  # type: ignore[attr-defined]
    np.testing.assert_allclose(
        doc_ns["emissivity"].values,  # type: ignore[attr-defined]
        [0.8, 0.7, 0.6],
        rtol=1e-15,
        atol=0,
    )


def test_multiply_and_divide_values_and_labels() -> None:
    """multiply/divide reproduce hand values and carry the requested label, for a spectrum
    and a scalar operand and for leading-axis broadcasting."""
    rho = spec([0.1, 0.2, 0.4, 0.5], Quantity.REFLECTANCE)
    tau = spec([0.5, 0.25, 0.5, 0.2], Quantity.TRANSMITTANCE)
    product = rho.multiply(tau, quantity="reflectance")
    assert product.quantity is Quantity.REFLECTANCE
    # hand products: 0.05, 0.05, 0.2, 0.1 (each within one rounding of the float64 product)
    np.testing.assert_allclose(product.values, [0.05, 0.05, 0.2, 0.1], rtol=1e-15, atol=0)
    quotient = rho.divide(tau, quantity=Quantity.TRANSMITTANCE)
    assert quotient.quantity is Quantity.TRANSMITTANCE
    np.testing.assert_allclose(quotient.values, [0.2, 0.8, 0.8, 2.5], rtol=1e-15, atol=0)
    # reflectance factor from radiance and irradiance: pi L / E.
    radiance = spec([1.0, 2.0, 3.0, 4.0], Quantity.RADIANCE)
    irradiance = spec([2.0, 4.0, 5.0, 8.0], Quantity.IRRADIANCE)
    factor = radiance.multiply(math.pi, quantity="radiance").divide(
        irradiance, quantity="reflectance"
    )
    assert factor.quantity is Quantity.REFLECTANCE
    np.testing.assert_allclose(
        factor.values, [math.pi / 2, math.pi / 2, 3 * math.pi / 5, math.pi / 2], rtol=1e-15, atol=0
    )
    # radiance from irradiance and reflectance: E rho / pi
    out = irradiance.multiply(rho / math.pi, quantity="radiance")
    assert out.quantity is Quantity.RADIANCE
    np.testing.assert_allclose(
        out.values, [0.2 / math.pi, 0.8 / math.pi, 2.0 / math.pi, 4.0 / math.pi], rtol=1e-15, atol=0
    )
    # scalars of every real kind; broadcasting of leading axes
    np.testing.assert_allclose(
        rho.multiply(np.float32(2), quantity="response").values,
        [0.2, 0.4, 0.8, 1.0],
        rtol=1e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        rho.divide(4, quantity="response").values, [0.025, 0.05, 0.1, 0.125], rtol=1e-15, atol=0
    )
    stack = spec(np.arange(1.0, 9.0).reshape(2, 4), Quantity.REFLECTANCE)
    np.testing.assert_allclose(
        stack.multiply(tau, quantity="reflectance").values,
        np.arange(1.0, 9.0).reshape(2, 4) * [0.5, 0.25, 0.5, 0.2],
        rtol=1e-15,
        atol=0,
    )
    # the operators keep their strictness
    with pytest.raises(QuantityMismatchError):
        _ = rho * tau


def test_multiply_divide_complement_are_immutable_and_nan_propagates() -> None:
    """Results are ordinary immutable Spectrums; NaN propagates; inputs are untouched."""
    a = spec([0.1, math.nan, 0.4, 0.5], Quantity.REFLECTANCE)
    b = spec([0.5, 0.5, 0.5, 0.5], Quantity.TRANSMITTANCE)
    for result in (
        a.multiply(b, quantity="reflectance"),
        a.divide(b, quantity="reflectance"),
        a.complement(quantity="emissivity"),
    ):
        assert isinstance(result, Spectrum)
        assert np.isnan(result.values[1])
        assert np.isfinite(result.values[[0, 2, 3]]).all()
        with pytest.raises(ValueError, match="WRITEABLE"):
            result.values.flags.writeable = True
        with pytest.raises(AttributeError, match="immutable"):
            result._quantity = Quantity.RADIANCE  # type: ignore[misc]
    assert a.values[0] == 0.1
    assert a.multiply(b, quantity="reflectance").values.base is not a.values.base


def test_complement_values_labels_and_refusals() -> None:
    """complement gives 1 - values with the requested label for every dimensionless quantity
    and refuses spectral densities."""
    rho = spec([0.0, 0.25, 0.5, 1.5], Quantity.REFLECTANCE)
    eps = rho.complement(quantity="emissivity")
    assert eps.quantity is Quantity.EMISSIVITY
    np.testing.assert_allclose(eps.values, [1.0, 0.75, 0.5, -0.5], rtol=1e-15, atol=0)
    for quantity in (Quantity.TRANSMITTANCE, Quantity.EMISSIVITY, Quantity.RESPONSE):
        assert spec([0.25] * 4, quantity).complement(quantity="response").values[0] == 0.75
    for density in (Quantity.RADIANCE, Quantity.IRRADIANCE):
        with pytest.raises(QuantityMismatchError, match="dimensionless"):
            spec([0.25] * 4, density).complement(quantity="emissivity")
    with pytest.raises(InvalidSpectrumError, match="valid quantities"):
        rho.complement(quantity="albedo")
    with pytest.raises(TypeError):
        rho.complement()  # type: ignore[call-arg]


def test_multiply_and_divide_errors_are_specific() -> None:
    """Mismatched grids, non-broadcastable shapes, division by zero, non-finite scalars,
    unknown labels and a missing quantity each raise the specific exception."""
    a = spec([1.0, 2.0, 3.0, 4.0])
    for method in (a.multiply, a.divide):
        with pytest.raises(GridMismatchError):
            method(spec([1.0, 2.0, 3.0, 4.0], grid=OTHER_GRID), quantity="radiance")
        for bad in (math.inf, -math.inf, math.nan, 10**400):
            with pytest.raises(InvalidSpectrumError, match="scalar"):
                method(bad, quantity="radiance")
        with pytest.raises(InvalidSpectrumError, match="valid quantities"):
            method(2.0, quantity="albedo")
        with pytest.raises(TypeError):
            method(2.0)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            method(2.0, "radiance")  # type: ignore[misc]
    wide, tall = spec(np.ones((2, 4))), spec(np.ones((3, 4)))
    with pytest.raises(SpectrumShapeError, match="broadcast"):
        wide.multiply(tall, quantity="radiance")
    with pytest.raises(SpectrumShapeError, match="broadcast"):
        wide.divide(tall, quantity="radiance")
    # division by zero: a zero scalar and a zero element, and 0/0
    with pytest.raises(InvalidSpectrumError, match="division by zero"):
        a.divide(0.0, quantity="radiance")
    with pytest.raises(InvalidSpectrumError, match="division by zero"):
        a.divide(0, quantity="radiance")
    with pytest.raises(InvalidSpectrumError, match="division by zero"):
        a.divide(spec([1.0, 0.0, 1.0, 1.0], Quantity.IRRADIANCE), quantity="reflectance")
    with pytest.raises(InvalidSpectrumError, match="division by zero"):
        spec([0.0] * 4).divide(spec([0.0] * 4), quantity="reflectance")
    # overflow is refused, not turned into inf
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        spec([1e300] * 4).multiply(1e10, quantity="radiance")
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        spec([1e300] * 4).divide(1e-10, quantity="radiance")


# ------------------------------------------------------------------ non-Spectrum operands

BAD_OPERANDS: list[tuple[str, object]] = [
    ("masked", np.ma.masked_array([2.0, 2.0, 2.0, 2.0], mask=[True, False, False, False])),
    ("masked-nomask", np.ma.masked_array([2.0, 2.0, 2.0, 2.0])),
    ("ndarray", np.array([2.0, 2.0, 2.0, 2.0])),
    ("ndarray-0d", np.array(2.0)),
    ("list", [2.0, 2.0, 2.0, 2.0]),
    ("tuple", (2.0, 2.0)),
    ("complex", 2 + 0j),
    ("np-complex", np.complex128(2)),
    ("bool", True),
    ("np-bool", np.bool_(True)),
    ("str", "2"),
    ("none", None),
]


@pytest.mark.parametrize(("label", "operand"), BAD_OPERANDS, ids=[b[0] for b in BAD_OPERANDS])
def test_non_scalar_operands_raise_type_error_on_both_sides(label: str, operand: object) -> None:
    """Operators and the explicit methods accept only a Spectrum or a real scalar: every other
    operand (masked array, array, list, complex, bool, ...) raises TypeError on either side of
    each operator, never returning a MaskedArray."""
    s = spec([1.0, 2.0, 3.0, 4.0], Quantity.RADIANCE)
    for op in (operator.add, operator.sub, operator.mul, operator.truediv):
        with pytest.raises(TypeError):
            op(s, operand)
        with pytest.raises(TypeError):
            op(operand, s)
    with pytest.raises(TypeError, match="Spectrum"):
        s.multiply(operand, quantity="radiance")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Spectrum"):
        s.divide(operand, quantity="radiance")  # type: ignore[arg-type]


def test_masked_operand_message_comes_from_spectrum() -> None:
    """Spectrum * masked and Spectrum / masked raise TypeError with Spectrum's own message."""
    s = spec([1.0, 2.0, 3.0, 4.0], Quantity.RADIANCE)
    masked = np.ma.masked_array([2.0] * 4, mask=[True, False, False, False])
    for op in (operator.add, operator.sub, operator.mul, operator.truediv):
        with pytest.raises(TypeError, match="wrap an array in a Spectrum"):
            op(s, masked)
    with pytest.raises(TypeError, match="wrap an array in a Spectrum"):
        s.__rmul__(masked)


def test_real_scalars_of_every_kind_are_accepted_on_both_sides() -> None:
    """int, float and NumPy real scalars work with * and /, so the TypeError guard does not
    reject legitimate scalars."""
    s = spec([1.0, 2.0, 3.0, 4.0], Quantity.RADIANCE)
    for scalar in (2, 2.0, np.float32(2), np.float64(2), np.int64(2), np.uint8(2)):
        np.testing.assert_array_equal((s * scalar).values, [2.0, 4.0, 6.0, 8.0])
        np.testing.assert_array_equal((scalar * s).values, [2.0, 4.0, 6.0, 8.0])
        np.testing.assert_array_equal((s / scalar).values, [0.5, 1.0, 1.5, 2.0])
