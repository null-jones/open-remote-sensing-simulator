"""The wavelength grid: :class:`SpectralGrid`."""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from orss.core._arrays import FloatArray, as_float_array, frozen
from orss.errors import InvalidGridError

__all__ = ["SpectralGrid"]


def midpoints(array: FloatArray) -> FloatArray:
    """Midpoints of neighbouring values, formed so that they cannot overflow near 1.8e308."""
    result: FloatArray = array[:-1] + 0.5 * (array[1:] - array[:-1])
    return result


def _real_argument(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidGridError(f"{name} must be a real number in nm, got {value!r}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise InvalidGridError(f"{name} is outside the float64 range: {value!r}") from exc
    if not math.isfinite(number):
        raise InvalidGridError(f"{name} must be finite, got {number!r}")
    return number


# A whole number of steps is not always exact in float64: (900 - 350) / 1.1 is
# 499.99999999999994. Accept a step count within this relative distance of an integer.
_STEP_COUNT_RTOL = 1e-9
# Refuse to allocate absurd grids from a typo such as step_nm=1e-9 (2.1e12 points, 17 TB).
MAX_REGULAR_GRID_SIZE = 10_000_000


class SpectralGrid:
    """An immutable grid of sample wavelengths in nm: finite, positive, strictly increasing.

    A grid describes a spectrum on the closed interval ``[λ_0, λ_{n-1}]`` and nothing beyond
    it: ORSS never extrapolates past the end samples.

    **Bins.** Sample ``i`` owns the bin of wavelengths closer to ``λ_i`` than to any other
    sample, clipped to the grid's span. With ``n`` samples there are ``n + 1`` edges::

        e_0 = λ_0
        e_i = (λ_{i-1} + λ_i) / 2      for i = 1 .. n-1
        e_n = λ_{n-1}

    so the two end bins are half bins, and on a non-uniform grid a sample is not at the
    middle of its bin. The bin widths ``w_i = e_{i+1} - e_i`` equal the trapezoid-rule
    weights on the grid, which is why ``sum(f_i * w_i)`` is both the trapezoid integral of
    the piecewise-linear interpolant and the integral of the bin histogram. See
    ``docs/science/physics/spectral.md``.

    Equality and hashing are by value: two grids are equal if they hold the same
    wavelengths exactly.

    Args:
        wavelength_nm: sample wavelengths in nm, at least two, 1-D, finite, > 0, strictly
            increasing. Any real dtype is accepted and converted to float64; the array is
            copied, so later changes to the argument do not affect the grid.

    Raises:
        InvalidGridError: if any of the conditions above fails, or if two neighbours are so
            close that their midpoint rounds onto one of them (a zero-width bin).
    """

    __slots__ = ("_hash", "_wavelength_nm")

    _wavelength_nm: FloatArray
    _hash: int

    def __init__(self, wavelength_nm: ArrayLike) -> None:
        array = as_float_array(wavelength_nm, name="wavelength_nm", error=InvalidGridError)
        if array.ndim != 1:
            raise InvalidGridError(f"wavelength_nm must be 1-D, got shape {array.shape}")
        if array.size < 2:
            raise InvalidGridError(
                f"a spectral grid needs at least 2 wavelengths to define bins, got {array.size}"
            )
        if not np.isfinite(array).all():
            raise InvalidGridError("wavelength_nm must be finite (found NaN or infinity)")
        if not (array > 0.0).all():
            raise InvalidGridError(
                f"wavelength_nm must be > 0 nm, smallest value is {float(array.min())!r}"
            )
        steps = np.diff(array)
        if not (steps > 0.0).all():
            first_bad = int(np.argmax(steps <= 0.0))
            raise InvalidGridError(
                "wavelength_nm must be strictly increasing; "
                f"wavelength_nm[{first_bad}] = {float(array[first_bad])!r} is followed by "
                f"{float(array[first_bad + 1])!r}"
            )
        mids = midpoints(array)
        inside = (mids > array[:-1]) & (mids < array[1:])
        if not inside.all():
            first_bad = int(np.argmax(~inside))
            raise InvalidGridError(
                f"wavelength_nm[{first_bad}] = {float(array[first_bad])!r} and "
                f"wavelength_nm[{first_bad + 1}] = {float(array[first_bad + 1])!r} are too "
                "close: their midpoint is not representable between them in float64, so the "
                "bin between them would have zero width"
            )
        object.__setattr__(self, "_wavelength_nm", frozen(array))
        object.__setattr__(self, "_hash", hash(self._wavelength_nm.tobytes()))

    @classmethod
    def regular(cls, start_nm: float, stop_nm: float, step_nm: float) -> SpectralGrid:
        """A uniform grid from ``start_nm`` to ``stop_nm`` inclusive, ``step_nm`` apart.

        ``stop_nm - start_nm`` must be a whole multiple of ``step_nm`` (to a relative
        tolerance of 1e-9 on the step count, so ``regular(350, 900, 1.1)`` works although
        ``550 / 1.1`` is 499.99999999999994 in float64). Both end points are exact; interior
        points are ``start_nm + i * (stop_nm - start_nm) / (n - 1)`` (``numpy.linspace``).

        Args:
            start_nm: first wavelength, nm, a real number, finite, > 0.
            stop_nm: last wavelength, nm, finite, > ``start_nm``.
            step_nm: spacing, nm, finite, > 0.

        Raises:
            InvalidGridError: on non-numeric, non-finite or non-positive arguments,
                ``stop_nm <= start_nm``, a span that is not a whole number of steps, or a
                grid of ``MAX_REGULAR_GRID_SIZE`` points or more.
        """
        start_nm = _real_argument("start_nm", start_nm)
        stop_nm = _real_argument("stop_nm", stop_nm)
        step_nm = _real_argument("step_nm", step_nm)
        if step_nm <= 0.0:
            raise InvalidGridError(f"step_nm must be > 0, got {step_nm!r}")
        if stop_nm <= start_nm:
            raise InvalidGridError(
                f"stop_nm ({stop_nm!r}) must be greater than start_nm ({start_nm!r})"
            )
        steps = (stop_nm - start_nm) / step_nm
        if not steps < MAX_REGULAR_GRID_SIZE:
            raise InvalidGridError(
                f"start_nm={start_nm!r}, stop_nm={stop_nm!r}, step_nm={step_nm!r} would give "
                f"{steps:.3g} steps; the limit is {MAX_REGULAR_GRID_SIZE - 1}"
            )
        n_steps = round(steps)
        if n_steps < 1 or abs(steps - n_steps) > _STEP_COUNT_RTOL * max(1.0, steps):
            raise InvalidGridError(
                f"stop_nm - start_nm = {stop_nm - start_nm!r} nm is not a whole multiple of "
                f"step_nm = {step_nm!r} nm ({steps!r} steps)"
            )
        return cls(np.linspace(start_nm, stop_nm, n_steps + 1))

    @property
    def wavelength_nm(self) -> FloatArray:
        """Sample wavelengths, nm, shape ``(n,)``, read-only float64."""
        return self._wavelength_nm

    @property
    def size(self) -> int:
        """Number of sample wavelengths ``n`` (at least 2)."""
        return int(self._wavelength_nm.size)

    def __len__(self) -> int:
        return self.size

    @property
    def start_nm(self) -> float:
        """First wavelength, nm."""
        return float(self._wavelength_nm[0])

    @property
    def stop_nm(self) -> float:
        """Last wavelength, nm."""
        return float(self._wavelength_nm[-1])

    @property
    def bin_edges_nm(self) -> FloatArray:
        """Bin edges, nm, shape ``(n + 1,)``: the span's end points and the midpoints between
        neighbouring samples (see the class docstring). A new read-only array."""
        wl = self._wavelength_nm
        edges = np.empty(wl.size + 1, dtype=np.float64)
        edges[0] = wl[0]
        edges[1:-1] = midpoints(wl)
        edges[-1] = wl[-1]
        edges.flags.writeable = False
        return edges

    @property
    def bin_widths_nm(self) -> FloatArray:
        """Bin widths, nm, shape ``(n,)``: ``diff(bin_edges_nm)``, equal to the trapezoid-rule
        weights. They sum to ``stop_nm - start_nm``. A new read-only array."""
        widths = np.diff(self.bin_edges_nm)
        widths.flags.writeable = False
        return widths

    def __copy__(self) -> SpectralGrid:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> SpectralGrid:
        return self

    def __reduce__(self) -> tuple[type[SpectralGrid], tuple[FloatArray]]:
        return (SpectralGrid, (np.array(self._wavelength_nm),))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpectralGrid):
            return NotImplemented
        if self is other:
            return True
        return bool(np.array_equal(self._wavelength_nm, other._wavelength_nm))

    def __hash__(self) -> int:
        return self._hash

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"SpectralGrid is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"SpectralGrid is immutable; cannot delete {name!r}")

    def __repr__(self) -> str:
        return f"SpectralGrid(n={self.size}, start_nm={self.start_nm!r}, stop_nm={self.stop_nm!r})"


def require_grid(name: str, grid: object) -> SpectralGrid:
    """Return ``grid`` if it is a SpectralGrid, else raise InvalidGridError naming ``name``."""
    if not isinstance(grid, SpectralGrid):
        raise InvalidGridError(
            f"{name} must be a SpectralGrid, got {type(grid).__name__}; build one with "
            "SpectralGrid(wavelength_nm)"
        )
    return grid
