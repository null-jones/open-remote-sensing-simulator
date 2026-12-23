"""Spectra on a wavelength grid: :class:`Quantity`, :class:`Spectrum` and :func:`integrate`."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from orss.core._arrays import FloatArray, finite_result, frozen, spectral_values
from orss.core.grid import SpectralGrid
from orss.errors import (
    GridMismatchError,
    InvalidGridError,
    InvalidSpectrumError,
    QuantityMismatchError,
    SpectralError,
    SpectrumShapeError,
)

__all__ = ["Quantity", "Spectrum", "integrate"]


class Quantity(StrEnum):
    """What a spectrum's values mean, and therefore their unit.

    ============== ============================== ==============
    member         unit                           kind
    ============== ============================== ==============
    REFLECTANCE    fraction (0-1 for most uses)   point sample
    TRANSMITTANCE  fraction                       point sample
    EMISSIVITY     fraction                       point sample
    RESPONSE       relative (dimensionless)       point sample
    RADIANCE       W m^-2 sr^-1 nm^-1             spectral density
    IRRADIANCE     W m^-2 nm^-1                   spectral density
    ============== ============================== ==============

    A *spectral density* is "per nm": changing the spectral variable (to µm or cm^-1)
    rescales it by the Jacobian. A *point sample* is a value at a wavelength and is
    unchanged by a change of variable. See ``docs/science/physics/spectral.md``.
    """

    REFLECTANCE = "reflectance"
    TRANSMITTANCE = "transmittance"
    EMISSIVITY = "emissivity"
    RADIANCE = "radiance"
    IRRADIANCE = "irradiance"
    RESPONSE = "response"

    @property
    def is_spectral_density(self) -> bool:
        """True for quantities expressed per unit wavelength (radiance, irradiance)."""
        return self in (Quantity.RADIANCE, Quantity.IRRADIANCE)

    @property
    def is_dimensionless(self) -> bool:
        """True for fractions and relative responses; the opposite of a spectral density."""
        return not self.is_spectral_density


def as_quantity(quantity: Quantity | str) -> Quantity:
    """Parse a :class:`Quantity` from itself or its string value.

    Raises:
        InvalidSpectrumError: an unknown quantity (the message lists the valid ones).
    """
    try:
        return Quantity(quantity)
    except ValueError as exc:
        valid = ", ".join(q.value for q in Quantity)
        raise InvalidSpectrumError(
            f"unknown quantity {quantity!r}; valid quantities are {valid}"
        ) from exc


def _scalar(value: object) -> float | None:
    """The value as a finite float if it is a real scalar (int, float, NumPy real; not bool),
    else None. Raises InvalidSpectrumError for real scalars that are not finite floats."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except OverflowError as exc:
        raise InvalidSpectrumError(
            f"scalar {value!r} is outside the float64 range (about ±1.8e308)"
        ) from exc
    if not math.isfinite(number):
        raise InvalidSpectrumError(f"scalar operand must be finite, got {number!r}")
    return number


class Spectrum:
    """Immutable spectral values of shape ``(..., n)`` on a :class:`SpectralGrid` of ``n``.

    The last axis is wavelength; leading axes (pixels, materials, Monte Carlo draws) are
    free. NaN marks a missing value (for example, a water-vapour band dropped from a field
    spectrum); masked elements of a NumPy masked array become NaN; infinities are refused.
    Values are stored as an immutable float64 copy.

    **Scope.** A Spectrum is for single spectra and small stacks (library spectra, solar
    irradiance, atmosphere tables, a few hundred draws). Image cubes stay plain NumPy
    arrays: use :func:`~orss.core.interpolate_array`, :func:`~orss.core.rebin_array` and
    :meth:`~orss.core.BandSet.apply` on them, which work in bounded chunks without copying
    the cube into an immutable store.

    **Arithmetic** is defined only between spectra on equal grids (else
    :class:`~orss.errors.GridMismatchError`; ORSS never resamples implicitly), and with
    finite real scalars for ``*`` and ``/``. Leading axes broadcast with NumPy rules.
    Quantities:

    * ``a + b``, ``a - b``: both must have the same quantity; the result keeps it.
    * ``-a``, ``a * scalar``, ``scalar * a``, ``a / scalar``: quantity kept.
    * ``density * dimensionless`` (either order) and ``density / dimensionless``: the
      density's quantity. Example: ``irradiance * transmittance -> irradiance``.
    * ``x * x`` and ``x / x`` for the *same* dimensionless quantity: that quantity
      (e.g. a two-way transmittance ``t * t``).

    Anything else raises :class:`~orss.errors.QuantityMismatchError`: two densities, a
    dimensionless quantity divided by a density, or two *different* dimensionless
    quantities (``reflectance * transmittance`` has no unambiguous label). The operators
    never guess a label; to compute such a product or quotient say what the result is with
    :meth:`multiply`, :meth:`divide` and :meth:`complement`, which take the result's
    quantity explicitly. Operands other than a Spectrum or a real scalar (a Python or NumPy
    int or float, not bool or complex), including NumPy arrays, masked arrays and lists,
    raise ``TypeError``. Division by zero, overflow beyond float64, and leading axes that do
    not broadcast raise :class:`~orss.errors.InvalidSpectrumError` or
    :class:`~orss.errors.SpectrumShapeError`. NaN propagates element-wise.

    Equality and hashing are by value: equal grids, equal quantities, equal shapes and
    equal values, with NaN equal to NaN.

    Args:
        grid: the wavelength grid.
        values: array-like of real numbers, shape ``(..., grid.size)``.
        quantity: what the values are (a :class:`Quantity` or its string value).

    Raises:
        InvalidGridError: ``grid`` is not a SpectralGrid.
        SpectrumShapeError: zero-dimensional values, or trailing dimension not ``grid.size``.
        InvalidSpectrumError: non-real or infinite values, or an unknown quantity.
    """

    __slots__ = ("_grid", "_hash", "_quantity", "_values")
    __array_ufunc__ = None  # make NumPy defer, so ndarray (op) Spectrum raises TypeError

    _grid: SpectralGrid
    _values: FloatArray
    _quantity: Quantity
    _hash: int | None

    def __init__(self, grid: SpectralGrid, values: ArrayLike, quantity: Quantity | str) -> None:
        if not isinstance(grid, SpectralGrid):
            raise InvalidGridError(
                f"grid must be a SpectralGrid, got {type(grid).__name__}; build one with "
                "SpectralGrid(wavelength_nm)"
            )
        quantity_enum = as_quantity(quantity)
        array = spectral_values(values, grid.size, name="values")
        self._set(grid, array, quantity_enum)

    def _set(self, grid: SpectralGrid, array: FloatArray, quantity: Quantity) -> None:
        object.__setattr__(self, "_grid", grid)
        object.__setattr__(self, "_values", frozen(array))
        object.__setattr__(self, "_quantity", quantity)
        object.__setattr__(self, "_hash", None)

    @classmethod
    def _trusted(cls, grid: SpectralGrid, array: FloatArray, quantity: Quantity) -> Spectrum:
        """Build from an array already known to be valid float64 (n trailing, no inf)."""
        spectrum = cls.__new__(cls)
        spectrum._set(grid, array, quantity)
        return spectrum

    def with_quantity(self, quantity: Quantity | str) -> Spectrum:
        """The same values relabelled as ``quantity`` (an explicit, deliberate relabel).

        This changes only the label; the values are not converted. Use it when the values
        already are the new quantity, for example a ``Spectrum`` read from a file with the
        wrong label. To compute a product or quotient whose result has a different
        quantity than the operators would give, use :meth:`multiply`, :meth:`divide` or
        :meth:`complement` instead, which label the result themselves::

            rho = L.multiply(math.pi, quantity="radiance").divide(E, quantity="reflectance")
        """
        return Spectrum._trusted(self._grid, self._values, as_quantity(quantity))

    def multiply(self, other: Spectrum | float, *, quantity: Quantity | str) -> Spectrum:
        """Element-wise product ``self * other`` whose result is labelled ``quantity``.

        Use it where the operator ``*`` refuses because the label would be ambiguous, for
        example the radiance reflected by a Lambertian surface of reflectance ``rho`` under
        irradiance ``E`` (``L = E rho / pi``, both on the same grid)::

            L = E.multiply(rho / math.pi, quantity="radiance")

        Args:
            other: a Spectrum on the same grid (leading axes broadcast), or a finite real
                scalar.
            quantity: the result's quantity (required, keyword-only). The caller is
                responsible for it being physically right; nothing is checked.

        Raises:
            InvalidSpectrumError: an unknown quantity, a non-finite scalar, or overflow.
            GridMismatchError: a different grid.
            SpectrumShapeError: leading axes that do not broadcast.
            TypeError: ``other`` is not a Spectrum or real scalar.
        """
        result_quantity = as_quantity(quantity)
        b = self._operand(other, "multiply")
        return self._result(lambda: self._values * b, result_quantity, "multiply")

    def divide(self, other: Spectrum | float, *, quantity: Quantity | str) -> Spectrum:
        """Element-wise quotient ``self / other`` whose result is labelled ``quantity``.

        Example, a reflectance factor from radiance ``L`` and irradiance ``E``::

            rho = L.multiply(math.pi, quantity="radiance").divide(E, quantity="reflectance")

        Arguments and errors are those of :meth:`multiply`, and in addition a zero divisor
        raises :class:`~orss.errors.InvalidSpectrumError` (it would give infinity, or NaN
        that would be mistaken for a missing value).
        """
        result_quantity = as_quantity(quantity)
        b = self._operand(other, "divide")
        return self._result(lambda: _divide(self._values, b), result_quantity, "divide")

    def complement(self, *, quantity: Quantity | str) -> Spectrum:
        """``1 - values`` for a dimensionless spectrum, labelled ``quantity``.

        Example, the emissivity of an opaque surface by Kirchhoff's law
        (``emissivity = 1 - reflectance``)::

            emissivity = reflectance.complement(quantity="emissivity")

        Raises:
            QuantityMismatchError: ``self`` is a spectral density (radiance, irradiance),
                for which ``1 - L`` has no meaning.
            InvalidSpectrumError: an unknown quantity.
        """
        result_quantity = as_quantity(quantity)
        if self._quantity.is_spectral_density:
            raise QuantityMismatchError(
                f"cannot take the complement of {self._quantity.value}: 1 - x is defined only "
                "for dimensionless quantities (reflectance, transmittance, emissivity, response)"
            )
        return self._result(lambda: np.subtract(1.0, self._values), result_quantity, "complement")

    @property
    def grid(self) -> SpectralGrid:
        """The wavelength grid."""
        return self._grid

    @property
    def values(self) -> FloatArray:
        """Values, shape ``(..., n)``, read-only float64, in the unit of :attr:`quantity`."""
        return self._values

    @property
    def quantity(self) -> Quantity:
        """What the values are."""
        return self._quantity

    @property
    def wavelength_nm(self) -> FloatArray:
        """Shortcut for ``grid.wavelength_nm``."""
        return self._grid.wavelength_nm

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of :attr:`values`."""
        return tuple(self._values.shape)

    # ------------------------------------------------------------------ value semantics

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Spectrum):
            return NotImplemented
        if self is other:
            return True
        return (
            self._quantity is other._quantity
            and self._grid == other._grid
            and self._values.shape == other._values.shape
            and bool(np.array_equal(self._values, other._values, equal_nan=True))
        )

    def __hash__(self) -> int:
        if self._hash is None:
            # Canonicalise so equal spectra hash equally: one NaN bit pattern, and -0.0 -> 0.0.
            canonical = np.where(np.isnan(self._values), np.nan, self._values) + 0.0
            digest = hash((self._grid, self._quantity, self._values.shape, canonical.tobytes()))
            object.__setattr__(self, "_hash", digest)
            return digest
        return self._hash

    def __copy__(self) -> Spectrum:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Spectrum:
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Spectrum is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Spectrum is immutable; cannot delete {name!r}")

    def __reduce__(self) -> tuple[type[Spectrum], tuple[SpectralGrid, FloatArray, str]]:
        return (Spectrum, (self._grid, np.array(self._values), self._quantity.value))

    def __repr__(self) -> str:
        return (
            f"Spectrum(quantity={self._quantity.value!r}, shape={self.shape}, grid={self._grid!r})"
        )

    # ------------------------------------------------------------------ arithmetic

    def _check_grid(self, other: Spectrum, op: str) -> None:
        if self._grid != other._grid:
            raise GridMismatchError(
                f"cannot {op} spectra on different grids ({self._grid!r} and {other._grid!r}); "
                "resample one with orss.core.interpolate or orss.core.rebin first"
            )

    def _result(self, compute: Callable[[], FloatArray], quantity: Quantity, op: str) -> Spectrum:
        """Evaluate ``compute`` with overflow and broadcasting turned into ORSS errors."""
        try:
            with np.errstate(over="ignore"):
                result = compute()
        except SpectralError:
            raise
        except ValueError as exc:
            raise SpectrumShapeError(
                f"cannot {op} spectra whose leading axes do not broadcast: {exc}"
            ) from exc
        finite_result(result, f"the result of {op}", InvalidSpectrumError)
        return Spectrum._trusted(self._grid, result, quantity)

    def _additive(self, other: Spectrum, op: str, sign: float) -> Spectrum:
        self._check_grid(other, op)
        if self._quantity is not other._quantity:
            raise QuantityMismatchError(
                f"cannot {op} {self._quantity.value} and {other._quantity.value}; "
                "both spectra must have the same quantity"
            )
        a, b = self._values, other._values
        if sign > 0:
            return self._result(lambda: np.add(a, b), self._quantity, op)
        return self._result(lambda: np.subtract(a, b), self._quantity, op)

    def _operand(self, other: object, op: str) -> FloatArray | float:
        """Validated right operand for the explicit methods: a same-grid Spectrum's values
        or a finite scalar. Anything else raises TypeError."""
        scalar = _scalar(other)
        if scalar is not None:
            return scalar
        if isinstance(other, Spectrum):
            self._check_grid(other, op)
            return other._values
        raise _operand_type_error(op, other)

    def __add__(self, other: object) -> Spectrum:
        _refuse_arrays(other, "add")
        if not isinstance(other, Spectrum):
            return NotImplemented
        return self._additive(other, "add", 1.0)

    def __sub__(self, other: object) -> Spectrum:
        _refuse_arrays(other, "subtract")
        if not isinstance(other, Spectrum):
            return NotImplemented
        return self._additive(other, "subtract", -1.0)

    def __neg__(self) -> Spectrum:
        return Spectrum._trusted(self._grid, np.negative(self._values), self._quantity)

    def _product_quantity(self, other: Spectrum, op: str) -> Quantity:
        mine, theirs = self._quantity, other._quantity
        if op == "multiply" and mine.is_dimensionless and theirs.is_spectral_density:
            return theirs
        if mine.is_spectral_density and theirs.is_dimensionless:
            return mine
        if mine.is_dimensionless and mine is theirs:
            return mine
        if mine.is_spectral_density and theirs.is_spectral_density:
            reason = "both are spectral densities"
        elif mine.is_dimensionless and theirs.is_dimensionless:
            reason = (
                "they are different dimensionless quantities, so the result has no "
                "unambiguous label; use .multiply(other, quantity=...) or "
                ".divide(other, quantity=...) to state it"
            )
        else:
            reason = "a dimensionless quantity cannot be divided by a spectral density"
        raise QuantityMismatchError(f"cannot {op} {mine.value} by {theirs.value}: {reason}")

    def __mul__(self, other: object) -> Spectrum:
        _refuse_arrays(other, "multiply")
        scalar = _scalar(other)
        if scalar is not None:
            return self._result(lambda: self._values * scalar, self._quantity, "multiply")
        if not isinstance(other, Spectrum):
            return NotImplemented
        self._check_grid(other, "multiply")
        quantity = self._product_quantity(other, "multiply")
        b = other._values
        return self._result(lambda: self._values * b, quantity, "multiply")

    def __rmul__(self, other: object) -> Spectrum:
        _refuse_arrays(other, "multiply")
        scalar = _scalar(other)
        if scalar is not None:
            return self._result(lambda: scalar * self._values, self._quantity, "multiply")
        return NotImplemented

    def __truediv__(self, other: object) -> Spectrum:
        _refuse_arrays(other, "divide")
        scalar = _scalar(other)
        if scalar is not None:
            return self._result(lambda: _divide(self._values, scalar), self._quantity, "divide")
        if not isinstance(other, Spectrum):
            return NotImplemented
        self._check_grid(other, "divide")
        quantity = self._product_quantity(other, "divide")
        b = other._values
        return self._result(lambda: _divide(self._values, b), quantity, "divide")


def _operand_type_error(op: str, other: object) -> TypeError:
    return TypeError(
        f"cannot {op} a Spectrum and a {type(other).__name__}: the operand must be a Spectrum "
        "on the same grid or a real scalar (int or float, not bool or complex); wrap an array "
        "in a Spectrum first"
    )


def _refuse_arrays(other: object, op: str) -> None:
    """Raise TypeError for NumPy arrays, masked arrays included.

    Returning NotImplemented is not enough for them: a masked array's reflected operator
    would run next and return a MaskedArray of Spectrum objects (or raise a bare TypeError).
    """
    if isinstance(other, np.ndarray):
        raise _operand_type_error(op, other)


def _divide(numerator: FloatArray, denominator: FloatArray | float) -> FloatArray:
    """Element-wise division that refuses zero divisors instead of making inf or a fake NaN."""
    if np.any(np.asarray(denominator) == 0.0):
        raise InvalidSpectrumError(
            "division by zero; a zero divisor would give infinity, or NaN that would be "
            "mistaken for a missing value"
        )
    result: FloatArray = np.asarray(numerator / denominator, dtype=np.float64)
    return result


def integrate(spectrum: Spectrum) -> FloatArray:
    """Integral over the grid's span by the trapezoid rule.

    Equation::

        I = sum_i f_i * w_i,   w_i = bin_widths_nm (trapezoid weights)
          = sum_{i=0}^{n-2} (f_i + f_{i+1}) / 2 * (λ_{i+1} - λ_i)

    which is exact when ``f`` is linear between samples (the representation used by
    :func:`~orss.core.interpolate`), and is also the integral of the bin histogram (the
    representation used by :func:`~orss.core.rebin`). Error for smooth ``f``:
    ``-(b - a) h^2 f''/12`` for spacing ``h``.

    Args:
        spectrum: values of shape ``(..., n)``.

    Returns:
        Shape ``(...)``: the integral over ``[λ_0, λ_{n-1}]``, in the spectrum's unit times
        nm (for radiance, W m^-2 sr^-1). NaN wherever any input value is NaN.

    Raises:
        InvalidSpectrumError: the integral overflows the float64 range.

    Reference: Press et al., *Numerical Recipes*, 3rd ed. (2007).
    """
    with np.errstate(over="ignore", invalid="ignore"):
        result: FloatArray = np.asarray(
            spectrum.values @ spectrum.grid.bin_widths_nm, dtype=np.float64
        )
    return finite_result(result, "the integral", InvalidSpectrumError)
