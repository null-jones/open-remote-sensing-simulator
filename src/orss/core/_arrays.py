"""Private array helpers shared by the spectral core.

Two jobs: turning caller input into immutable float64 arrays, and applying a sparse
linear map along the last axis of an ``(..., n)`` array with the core's NaN rule.

The NaN rule is a consequence of storing only the non-zero weights: an output element is
the sum of ``weight * input`` over the inputs whose weight is strictly positive, so a NaN
where the weight is zero has no effect, and a NaN where the weight is positive makes the
output NaN (IEEE 754 propagation). No renormalisation over the valid inputs takes place.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

from orss.errors import InvalidPhysicalInputError, InvalidSpectrumError, SpectrumShapeError

FloatArray = NDArray[np.float64]


def frozen(array: FloatArray) -> FloatArray:
    """Return an immutable float64 copy of ``array``.

    The copy is backed by a ``bytes`` object, so neither the array nor anything reachable
    from it (``.base``) can be made writeable again.
    """
    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    immutable: FloatArray = np.frombuffer(contiguous.tobytes(), dtype=np.float64).reshape(
        contiguous.shape
    )
    return immutable


def as_float_array(values: ArrayLike, *, name: str) -> FloatArray:
    """Convert real numeric input to a float64 array, refusing complex and non-numeric data.

    Raises:
        InvalidSpectrumError: if ``values`` is complex, boolean, or not numeric.
    """
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise InvalidSpectrumError(f"{name} must be an array of real numbers: {exc}") from exc
    if raw.dtype.kind not in "iuf":
        raise InvalidSpectrumError(
            f"{name} must be an array of real numbers (int or float), got dtype {raw.dtype}"
        )
    return np.asarray(raw, dtype=np.float64)


def positive_finite(values: ArrayLike, name: str) -> FloatArray:
    """Convert to float64 and require every element to be finite and > 0.

    Raises:
        InvalidPhysicalInputError: otherwise.
    """
    try:
        array = as_float_array(values, name=name)
    except InvalidSpectrumError as exc:
        raise InvalidPhysicalInputError(str(exc)) from exc
    if not np.isfinite(array).all() or not (array > 0.0).all():
        raise InvalidPhysicalInputError(f"{name} must be finite and > 0 everywhere")
    return array


def spectral_values(values: ArrayLike, n: int, *, name: str) -> FloatArray:
    """Validate an ``(..., n)`` array of spectral values: real, no infinities, trailing size n.

    NaN is allowed (it marks a missing value).

    Raises:
        InvalidSpectrumError: complex, non-numeric or infinite values.
        SpectrumShapeError: zero dimensions, or the trailing dimension is not ``n``.
    """
    array = as_float_array(values, name=name)
    if array.ndim == 0 or array.shape[-1] != n:
        raise SpectrumShapeError(
            f"{name} must have shape (..., {n}) to match a grid of {n} wavelengths, "
            f"got shape {array.shape}"
        )
    if np.isinf(array).any():
        raise InvalidSpectrumError(
            f"{name} contains infinities; only finite values and NaN (missing) are allowed"
        )
    return array


class SparseWeights:
    """An ``(m, n)`` matrix of non-negative weights applied along the last axis.

    Args:
        rows, cols, weights: coordinates and values of the non-zero weights. Entries with
            weight exactly zero are dropped so that they cannot propagate NaN.
        shape: ``(m, n)``.
        defined: boolean mask of length ``m``; rows where it is False produce NaN (used for
            out-of-range targets).
    """

    __slots__ = ("_defined", "_matrix", "shape")

    def __init__(
        self,
        rows: NDArray[np.intp],
        cols: NDArray[np.intp],
        weights: FloatArray,
        shape: tuple[int, int],
        defined: NDArray[np.bool_],
    ) -> None:
        keep = weights != 0.0
        matrix: Any = sp.csr_array(
            (weights[keep], (rows[keep], cols[keep])), shape=shape, dtype=np.float64
        )
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        self._matrix = matrix
        defined_copy = np.array(defined, dtype=bool, copy=True)
        defined_copy.flags.writeable = False
        self._defined = defined_copy
        self.shape = shape

    def dense(self) -> FloatArray:
        """The weights as a dense ``(m, n)`` array (a new, read-only array)."""
        out: FloatArray = np.asarray(self._matrix.toarray(), dtype=np.float64)
        out.flags.writeable = False
        return out

    def apply(self, values: FloatArray) -> FloatArray:
        """Apply to ``values`` of shape ``(..., n)``; return shape ``(..., m)``.

        ``values`` must already be float64 with trailing dimension ``n``.
        """
        m, n = self.shape
        leading = values.shape[:-1]
        flat = np.ascontiguousarray(values.reshape(-1, n))
        result: FloatArray = np.asarray(self._matrix @ flat.T, dtype=np.float64).T
        result = np.array(result, dtype=np.float64, order="C")
        result[:, ~self._defined] = np.nan
        return result.reshape((*leading, m))
