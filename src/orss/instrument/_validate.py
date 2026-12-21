"""Argument checks shared by the instrument modules.

Every check raises one of the package's own errors (:mod:`orss.errors`) and names the argument,
so a caller (a person or a language model) can fix the call from the message alone. NumPy
scalars are accepted wherever the Python ones are; ``bool`` is never a number here.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.errors import (
    InstrumentError,
    InstrumentOutputTooLargeError,
    InstrumentShapeError,
    InvalidInstrumentParameterError,
    InvalidSignalError,
)

__all__ = [
    "as_real_array",
    "check_output_bytes",
    "finite_non_negative",
    "integer",
    "real",
    "require_instance",
    "shape_tuple",
]


def real(name: str, value: object) -> float:
    """``value`` as a float; refuses strings, ``None``, ``bool`` and anything not a real number."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidInstrumentParameterError(
            f"{name} must be a real number (int or float, or the NumPy scalar of one), "
            f"got {type(value).__name__} {value!r}"
        )
    try:
        return float(value)
    except OverflowError as exc:
        raise InvalidInstrumentParameterError(
            f"{name} is outside the float64 range: {value!r}"
        ) from exc


def integer(name: str, value: object, *, minimum: int | None = None) -> int:
    """``value`` as an int; refuses floats (even ``3.0``), strings, ``None`` and ``bool``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise InvalidInstrumentParameterError(
            f"{name} must be an integer (int or a NumPy integer), got "
            f"{type(value).__name__} {value!r}"
        )
    number = int(value)
    if minimum is not None and number < minimum:
        raise InvalidInstrumentParameterError(f"{name} must be at least {minimum}, got {number}")
    return number


def require_instance(name: str, value: object, cls: type | tuple[type, ...], hint: str) -> None:
    """Refuse ``value`` unless it is an instance of ``cls``; ``hint`` says how to build one."""
    if not isinstance(value, cls):
        wanted = cls.__name__ if isinstance(cls, type) else " or ".join(c.__name__ for c in cls)
        raise InvalidInstrumentParameterError(
            f"{name} must be a {wanted} ({hint}), got {type(value).__name__}"
        )


def shape_tuple(name: str, shape: object) -> tuple[int, ...]:
    """A map or array shape: a non-empty sequence of positive integers (a ``str`` is refused)."""
    if isinstance(shape, str | bytes) or not isinstance(shape, Sequence | np.ndarray):
        raise InstrumentShapeError(
            f"{name} must be a sequence of positive integers such as (rows, columns, n_bands), "
            f"got {type(shape).__name__} {shape!r}"
        )
    dims: list[int] = []
    for axis, dim in enumerate(shape):
        if isinstance(dim, bool) or not isinstance(dim, numbers.Integral):
            raise InstrumentShapeError(
                f"{name}[{axis}] must be an integer, got {type(dim).__name__} {dim!r} "
                "(sizes are not rounded)"
            )
        dims.append(int(dim))
    if not dims or any(d < 1 for d in dims):
        raise InstrumentShapeError(f"{name} must be non-empty with positive sizes, got {dims!r}")
    return tuple(dims)


def as_real_array(
    name: str,
    value: object,
    *,
    error: type[InstrumentError] = InvalidSignalError,
    allow_empty: bool = False,
) -> NDArray[Any]:
    """``value`` as an ndarray of a real (integer or float) dtype, without copying it.

    Refuses masked arrays (their mask would be dropped: pass ``valid=~mask``), complex numbers
    (the imaginary part would be dropped), strings, ``None`` and objects, ragged lists, and
    (unless ``allow_empty``) arrays with a zero-length axis. A memory-mapped array stays
    memory-mapped.
    """
    if isinstance(value, np.ma.MaskedArray):
        raise error(
            f"{name} is a masked array; its mask would be ignored. Pass the data as an ordinary "
            "array and the mask as valid=~mask (True marks a usable pixel), or fill masked "
            "values with NaN (numpy.ma.filled(x, numpy.nan))"
        )
    try:
        array: NDArray[Any] = np.asanyarray(value)
    except (ValueError, TypeError) as exc:
        raise error(f"{name} must be a rectangular array of real numbers: {exc}") from exc
    kind = array.dtype.kind
    if kind == "c":
        raise error(
            f"{name} is complex ({array.dtype}); the imaginary part would be dropped. Pass real "
            "values (the real part, if that is what is meant)"
        )
    if kind not in "iuf":
        raise error(
            f"{name} must be an array of real numbers (integer or float dtype), got "
            f"{type(value).__name__} with dtype {array.dtype}"
        )
    if array.size == 0 and not allow_empty:
        raise InstrumentShapeError(
            f"{name} must not be empty, got shape {array.shape}; every axis needs at least one "
            "element"
        )
    return array


def check_output_bytes(
    name: str, n_elements: int, bytes_per_element: int, max_output_bytes: object
) -> None:
    """Refuse, before anything is allocated, an output above ``max_output_bytes``."""
    limit = integer("max_output_bytes", max_output_bytes, minimum=1)
    needed = n_elements * bytes_per_element
    if needed > limit:
        raise InstrumentOutputTooLargeError(
            f"{name} would allocate {needed:,} bytes ({needed / 2**30:.2f} GiB: {n_elements:,} "
            f"elements of {bytes_per_element} bytes), above max_output_bytes = {limit:,} "
            f"({limit / 2**30:.2f} GiB). Process the scene in row blocks (simulate_dn_block, "
            "or FixedPatternMap.block for a map) or raise max_output_bytes"
        )


def finite_non_negative(name: str, value: object, *, maximum: float | None = None) -> float:
    """A real, finite, non-negative scalar (optionally at most ``maximum``)."""
    number = real(name, value)
    if not math.isfinite(number) or number < 0 or (maximum is not None and number > maximum):
        limit = "" if maximum is None else f" and at most {maximum:g}"
        raise InvalidInstrumentParameterError(
            f"{name} must be finite, at least 0{limit}; got {value!r}"
        )
    return number
