"""Private array helpers shared by the spectral core.

Three jobs: turning caller input into float64 arrays (refusing or translating masked
arrays), making immutable copies, and applying a linear map along the last axis of a
``(..., n)`` array, in bounded chunks, with the core's NaN rule.

The NaN rule: an output element is NaN if and only if an input that has strictly positive
weight in it is NaN. Inputs with zero weight never take part. There is no renormalisation
over the valid inputs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

from orss.errors import (
    InvalidPhysicalInputError,
    InvalidSpectrumError,
    OutputTooLargeError,
    SpectralError,
    SpectrumShapeError,
)

FloatArray = NDArray[np.float64]

# Chunks of the input are at most this large (bytes) while a linear map is applied, so the
# temporary copies (dtype conversion, NaN replacement) stay bounded for image cubes.
CHUNK_BYTES = 64 * 2**20

# The default limit on the size of the array an operation returns (bytes). Larger inputs are
# refused before anything is allocated; process them in tiles or raise the limit explicitly.
DEFAULT_MAX_OUTPUT_BYTES = 8 * 2**30


def frozen(array: ArrayLike) -> FloatArray:
    """Return an immutable float64 copy of ``array`` (one copy when it is already float64).

    The copy is backed by a ``bytes`` object, so neither the array nor anything reachable
    from it (``.base``) can be made writeable again.
    """
    result: FloatArray = frozen_as(array, np.float64)
    return result


def frozen_as(array: ArrayLike, dtype: Any) -> Any:
    """:func:`frozen` for any dtype: an immutable, native-byte-order copy backed by bytes."""
    source = np.asarray(array, dtype=dtype)
    return np.frombuffer(source.tobytes(order="C"), dtype=source.dtype).reshape(source.shape)


def freeze_csr(matrix: Any) -> Any:
    """Make every array inside a SciPy CSR matrix immutable (backed by ``bytes``)."""
    matrix.data = frozen_as(matrix.data, matrix.data.dtype)
    matrix.indices = frozen_as(matrix.indices, matrix.indices.dtype)
    matrix.indptr = frozen_as(matrix.indptr, matrix.indptr.dtype)
    return matrix


def work_dtype(dtype: np.dtype[Any]) -> type[np.floating[Any]]:
    """The precision ``apply`` computes in: float32 for any 4-byte float (either byte order),
    float64 for everything else (float16, float64 and longdouble of either byte order, and
    integers)."""
    if dtype.kind == "f" and dtype.itemsize == 4:
        return np.float32
    return np.float64


def is_masked(values: object) -> bool:
    """True for NumPy masked arrays."""
    return isinstance(values, np.ma.MaskedArray)


def as_float_array(
    values: ArrayLike,
    *,
    name: str,
    masked_as_nan: bool = False,
    error: type[SpectralError] = InvalidSpectrumError,
) -> FloatArray:
    """Convert real numeric input to a float64 array, refusing complex and non-numeric data.

    Masked arrays: with ``masked_as_nan`` the masked elements become NaN (missing values);
    otherwise a masked array is refused, because silently dropping the mask would let the
    hidden fill values through.

    Raises:
        ``error`` (default InvalidSpectrumError): complex, boolean or non-numeric input, or a
        masked array where none is allowed.
    """
    if is_masked(values):
        if not masked_as_nan:
            raise error(
                f"{name} must not be a masked array: masked coordinates cannot be ignored; "
                "remove the masked entries first"
            )
        masked: Any = values
        if masked.dtype.kind not in "iuf":
            raise error(f"{name} must be real numbers (int or float), got dtype {masked.dtype}")
        data = np.array(np.ma.getdata(masked), dtype=np.float64, copy=True)
        data[np.ma.getmaskarray(masked)] = np.nan
        return data
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise error(f"{name} must be an array of real numbers: {exc}") from exc
    if raw.dtype.kind not in "iuf":
        raise error(
            f"{name} must be an array of real numbers (int or float), got dtype {raw.dtype}"
        )
    return np.asarray(raw, dtype=np.float64)


def positive_finite(values: ArrayLike, name: str) -> FloatArray:
    """Convert to float64 and require every element to be finite and > 0 (no masks).

    Raises:
        InvalidPhysicalInputError: otherwise.
    """
    array = as_float_array(values, name=name, error=InvalidPhysicalInputError)
    if not np.isfinite(array).all() or not (array > 0.0).all():
        raise InvalidPhysicalInputError(f"{name} must be finite and > 0 everywhere")
    return array


def finite_result(result: FloatArray, what: str, error: type[SpectralError]) -> FloatArray:
    """Refuse a result that overflowed to infinity (inputs are known to be finite or NaN)."""
    if np.isinf(result).any():
        raise error(f"{what} overflows the float64 range (largest value about 1.8e308)")
    return result


def spectral_values(values: ArrayLike, n: int, *, name: str) -> FloatArray:
    """Validate an ``(..., n)`` array of spectral values: real, no infinities, trailing size n.

    NaN and masked elements are allowed (both mean missing; masked elements become NaN).

    Raises:
        InvalidSpectrumError: complex, non-numeric or infinite values.
        SpectrumShapeError: zero dimensions, or the trailing dimension is not ``n``.
    """
    array = as_float_array(values, name=name, masked_as_nan=True)
    check_trailing(array.shape, n, name)
    if np.isinf(array).any():
        raise InvalidSpectrumError(
            f"{name} contains infinities; only finite values and NaN (missing) are allowed"
        )
    return array


def check_trailing(shape: tuple[int, ...], n: int, name: str) -> None:
    """Raise SpectrumShapeError unless ``shape`` is ``(..., n)``."""
    if len(shape) == 0 or shape[-1] != n:
        raise SpectrumShapeError(
            f"{name} must have shape (..., {n}) to match a grid of {n} wavelengths, "
            f"got shape {shape}"
        )


def _chunks(values: Any, n: int, name: str, work: type[np.floating[Any]]) -> Any:
    """Yield ``(start, stop, chunk)`` over the rows of ``values`` viewed as ``(rows, n)``.

    Each chunk is a new C-contiguous array of dtype ``work`` with masked elements set to NaN.
    Infinities raise InvalidSpectrumError.
    """
    masked = is_masked(values)
    data: Any = np.ma.getdata(values) if masked else values
    mask: Any = np.ma.getmaskarray(values).reshape(-1, n) if masked else None
    flat = data.reshape(-1, n)
    rows = flat.shape[0]
    step = max(1, CHUNK_BYTES // max(1, n * np.dtype(work).itemsize))
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        chunk = np.array(flat[start:stop], dtype=work, order="C", copy=True)
        if mask is not None:
            chunk[mask[start:stop]] = np.nan
        if np.isinf(chunk).any():
            raise InvalidSpectrumError(
                f"{name} contains infinities; only finite values and NaN (missing) are allowed"
            )
        yield start, stop, chunk


def raw_values(values: ArrayLike, n: int, name: str) -> Any:
    """Check dtype, mask type and trailing size without converting the whole array.

    Returns the input as an ndarray (or masked array) for chunked processing.
    """
    if is_masked(values):
        array: Any = values
    else:
        try:
            array = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise InvalidSpectrumError(f"{name} must be an array of real numbers: {exc}") from exc
    if array.dtype.kind not in "iuf":
        raise InvalidSpectrumError(
            f"{name} must be an array of real numbers (int or float), got dtype {array.dtype}"
        )
    check_trailing(tuple(array.shape), n, name)
    return array


class SparseWeights:
    """An ``(m, n)`` matrix of non-negative weights applied along the last axis (float64).

    For resampling, where each output uses a few inputs. Only strictly positive weights are
    stored, so NaN propagates exactly by the NaN rule.

    Args:
        rows, cols, weights: coordinates and values of the weights; zeros are dropped.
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
        self._matrix = freeze_csr(matrix)
        self._defined = frozen_as(defined, np.bool_)
        self.shape = shape

    def dense(self) -> FloatArray:
        """The weights as a dense ``(m, n)`` float64 array (a new array)."""
        out: FloatArray = np.asarray(self._matrix.toarray(), dtype=np.float64)
        return out

    def apply(
        self,
        values: ArrayLike,
        name: str = "values",
        *,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> FloatArray:
        """Apply to ``values`` of shape ``(..., n)``; return float64 of shape ``(..., m)``.

        Raises:
            OutputTooLargeError: the output would exceed ``max_output_bytes`` (checked before
                anything is allocated).
        """
        m, n = self.shape
        array = raw_values(values, n, name)
        leading = tuple(array.shape[:-1])
        rows = math.prod(leading)
        check_output_size(rows, m, np.float64, max_output_bytes, name)
        out = np.empty((rows, m), dtype=np.float64)
        for start, stop, chunk in _chunks(array, n, name, np.float64):
            out[start:stop] = np.asarray(self._matrix @ chunk.T).T
        out[:, ~self._defined] = np.nan
        return out.reshape((*leading, m))


def check_output_size(
    rows: int, m: int, work: type[np.floating[Any]], max_output_bytes: int, name: str
) -> None:
    """Refuse, before allocating, an output of ``rows * m`` elements above the byte limit."""
    needed = rows * m * int(np.dtype(work).itemsize)
    if needed > max_output_bytes:
        raise OutputTooLargeError(
            f"applying to {name} with {rows} spectra would allocate an output of "
            f"{needed / 2**30:.2f} GiB ({rows} x {m} {np.dtype(work).name} values), above the "
            f"limit of {max_output_bytes / 2**30:.2f} GiB; process the input in tiles (for "
            "example a block of rows at a time) or raise max_output_bytes"
        )


class DenseWeights:
    """An ``(m, n)`` matrix of non-negative weights applied with a dense matrix product.

    For band integration, where outputs are few and each uses many inputs. float32 input
    is processed and returned in float32; any other real dtype in float64. The NaN rule is
    kept exactly: NaN inputs are replaced by 0 for the product, and a second product of the
    NaN mask with the positive-weight pattern marks the outputs to set to NaN.
    """

    __slots__ = ("_by_dtype", "_pattern", "shape")

    def __init__(self, weights: FloatArray) -> None:
        w64 = frozen(weights)
        self._by_dtype: dict[np.dtype[Any], Any] = {np.dtype(np.float64): w64}
        # The NaN pattern comes from the float64 weights: a weight that is positive in float64
        # but underflows to zero in float32 must still carry NaN, so both precisions agree.
        self._pattern: Any = freeze_csr(sp.csr_array((w64 > 0.0).astype(np.float32)))
        self.shape: tuple[int, int] = (int(w64.shape[0]), int(w64.shape[1]))

    @property
    def matrix(self) -> FloatArray:
        """The float64 weight matrix (read-only)."""
        result: FloatArray = self._by_dtype[np.dtype(np.float64)]
        return result

    def _weights_for(self, dtype: np.dtype[Any]) -> Any:
        if dtype not in self._by_dtype:
            # Backed by bytes like the float64 weights, so it cannot be made writeable.
            self._by_dtype[dtype] = frozen_as(self.matrix, dtype)
        return self._by_dtype[dtype]

    def apply(
        self,
        values: ArrayLike,
        name: str = "values",
        *,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> NDArray[np.floating[Any]]:
        """Apply to ``values`` of shape ``(..., n)``; return ``(..., m)``.

        Any 4-byte float input (either byte order) is computed in native float32 and
        returned as native float32; every other real input is computed in float64.

        Raises:
            OutputTooLargeError: the output would exceed ``max_output_bytes`` (checked before
                anything is allocated).
        """
        m, n = self.shape
        array = raw_values(values, n, name)
        work = work_dtype(array.dtype)
        weights_t = self._weights_for(np.dtype(work)).T
        leading = tuple(array.shape[:-1])
        rows = math.prod(leading)
        check_output_size(rows, m, work, max_output_bytes, name)
        out = np.empty((rows, m), dtype=work)
        for start, stop, chunk in _chunks(array, n, name, work):
            missing = np.isnan(chunk)
            if missing.any():
                chunk[missing] = 0.0
                block = chunk @ weights_t
                hit = np.asarray(self._pattern @ missing.T.astype(np.float32)).T > 0.0
                block[hit] = np.nan
            else:
                block = chunk @ weights_t
            out[start:stop] = block
        return out.reshape((*leading, m))
