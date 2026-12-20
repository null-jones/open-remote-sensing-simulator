"""Spectra on a wavelength grid: :class:`Quantity`, :class:`Spectrum` and :func:`integrate`."""

from __future__ import annotations

import numbers
from enum import StrEnum
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import ArrayLike

from orss.core._arrays import FloatArray, frozen, spectral_values
from orss.core.grid import SpectralGrid
from orss.errors import GridMismatchError, InvalidSpectrumError, QuantityMismatchError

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
    unchanged by a change of variable. See ``docs/physics/spectral.md``.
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


def _is_real_scalar(value: object) -> TypeGuard[float]:
    """True for int, float and NumPy real scalars; False for bool and everything else."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


class Spectrum:
    """Immutable spectral values of shape ``(..., n)`` on a :class:`SpectralGrid` of ``n``.

    The last axis is wavelength; leading axes (pixels, materials, Monte Carlo draws) are
    free. NaN marks a missing value (for example, a water-vapour band dropped from a field
    spectrum); infinities are refused. Values are stored as a read-only float64 copy.

    **Arithmetic** is defined only between spectra on equal grids (else
    :class:`~orss.errors.GridMismatchError`; ORSS never resamples implicitly), and with real
    scalars for ``*`` and ``/``. Leading axes broadcast with NumPy rules. Quantities:

    * ``a + b``, ``a - b``: both must have the same quantity; the result keeps it.
    * ``a * b``: at least one must be dimensionless (see :attr:`Quantity.is_dimensionless`);
      the result takes the other's quantity (the left one's if both are dimensionless).
      Example: ``irradiance * transmittance -> irradiance``.
    * ``a / b``: ``b`` must be dimensionless; the result takes ``a``'s quantity.
    * ``spectrum * scalar``, ``scalar * spectrum``, ``spectrum / scalar``: quantity kept.

    Anything else raises :class:`~orss.errors.QuantityMismatchError` (or ``TypeError`` for an
    unsupported operand type, including NumPy arrays). Division by zero raises
    :class:`~orss.errors.InvalidSpectrumError`. To relabel a result, construct a new spectrum:
    ``Spectrum(s.grid, s.values, Quantity.REFLECTANCE)``. NaN propagates element-wise.

    Equality and hashing are by value: equal grids, equal quantities, equal shapes and
    equal values, with NaN equal to NaN.

    Args:
        grid: the wavelength grid.
        values: array-like of real numbers, shape ``(..., grid.size)``.
        quantity: what the values are (a :class:`Quantity` or its string value).

    Raises:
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
            raise TypeError(f"grid must be a SpectralGrid, got {type(grid).__name__}")
        quantity_enum = as_quantity(quantity)
        array = spectral_values(values, grid.size, name="values")
        object.__setattr__(self, "_grid", grid)
        object.__setattr__(self, "_values", frozen(array))
        object.__setattr__(self, "_quantity", quantity_enum)
        object.__setattr__(self, "_hash", None)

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

    def _check_same_quantity(self, other: Spectrum, op: str) -> None:
        if self._quantity is not other._quantity:
            raise QuantityMismatchError(
                f"cannot {op} {self._quantity.value} and {other._quantity.value}; "
                "both spectra must have the same quantity"
            )

    def __add__(self, other: object) -> Spectrum:
        if not isinstance(other, Spectrum):
            return NotImplemented
        self._check_grid(other, "add")
        self._check_same_quantity(other, "add")
        return Spectrum(self._grid, self._values + other._values, self._quantity)

    def __sub__(self, other: object) -> Spectrum:
        if not isinstance(other, Spectrum):
            return NotImplemented
        self._check_grid(other, "subtract")
        self._check_same_quantity(other, "subtract")
        return Spectrum(self._grid, self._values - other._values, self._quantity)

    def __neg__(self) -> Spectrum:
        return Spectrum(self._grid, -self._values, self._quantity)

    def __mul__(self, other: object) -> Spectrum:
        if _is_real_scalar(other):
            return Spectrum(self._grid, self._values * float(other), self._quantity)
        if not isinstance(other, Spectrum):
            return NotImplemented
        self._check_grid(other, "multiply")
        if other._quantity.is_dimensionless:
            quantity = self._quantity
        elif self._quantity.is_dimensionless:
            quantity = other._quantity
        else:
            raise QuantityMismatchError(
                f"cannot multiply {self._quantity.value} by {other._quantity.value}: "
                "at least one factor must be dimensionless (reflectance, transmittance, "
                "emissivity or response)"
            )
        return Spectrum(self._grid, self._values * other._values, quantity)

    def __rmul__(self, other: object) -> Spectrum:
        if _is_real_scalar(other):
            return Spectrum(self._grid, float(other) * self._values, self._quantity)
        return NotImplemented

    def __truediv__(self, other: object) -> Spectrum:
        if _is_real_scalar(other):
            return Spectrum(self._grid, _divide(self._values, float(other)), self._quantity)
        if not isinstance(other, Spectrum):
            return NotImplemented
        self._check_grid(other, "divide")
        if not other._quantity.is_dimensionless:
            raise QuantityMismatchError(
                f"cannot divide {self._quantity.value} by {other._quantity.value}: the divisor "
                "must be dimensionless; build the result explicitly with Spectrum(grid, values, "
                "quantity) if you know what it is"
            )
        return Spectrum(self._grid, _divide(self._values, other._values), self._quantity)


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

    Reference: Press et al., *Numerical Recipes*, 3rd ed. (2007), section 4.1.
    """
    result: FloatArray = np.asarray(spectrum.values @ spectrum.grid.bin_widths_nm, dtype=np.float64)
    return result
