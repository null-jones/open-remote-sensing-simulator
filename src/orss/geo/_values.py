"""Checks on the numbers given to :mod:`orss.geo`; every message names the argument."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import InvalidGeoValueError

FloatArray = NDArray[np.float64]


def finite(field: str, value: ArrayLike, lo: float = -np.inf, hi: float = np.inf) -> FloatArray:
    """``value`` as float64, all finite and in ``[lo, hi]``.

    Raises:
        InvalidGeoValueError: not real numbers (bools and strings included), not finite, or
            outside the range.
    """
    try:
        array = np.asarray(value)
    except ValueError as exc:
        raise InvalidGeoValueError(field, "must be a number or a regular array") from exc
    if array.dtype.kind not in "iuf":
        raise InvalidGeoValueError(field, f"must hold real numbers, got dtype {array.dtype}")
    out = array.astype(np.float64)
    bad = ~(np.isfinite(out) & (out >= lo) & (out <= hi))
    if np.any(bad):
        first = float(out[bad].flat[0])
        allowed = "finite" if np.isinf(lo) and np.isinf(hi) else f"in [{lo:g}, {hi:g}]"
        raise InvalidGeoValueError(field, f"must be {allowed}, got {first!r}")
    return out


def scalar(field: str, value: object, lo: float = -np.inf, hi: float = np.inf) -> float:
    """One finite real number in ``[lo, hi]``.

    Raises:
        InvalidGeoValueError: as :func:`finite`, and for an array.
    """
    out = finite(field, value, lo, hi)  # type: ignore[arg-type]
    if out.ndim:
        raise InvalidGeoValueError(field, f"must be a single number, got shape {out.shape}")
    return float(out)


def broadcast(first: str, a: FloatArray, second: str, b: FloatArray) -> list[FloatArray]:
    """``a`` and ``b`` broadcast together."""
    try:
        return list(np.broadcast_arrays(a, b))
    except ValueError as exc:
        raise InvalidGeoValueError(
            second, f"of shape {b.shape} cannot be broadcast with {first} of shape {a.shape}"
        ) from exc


def wrap_longitude_deg(longitude_deg: FloatArray) -> FloatArray:
    """The same direction in [-180, 180)."""
    wrapped: FloatArray = np.mod(longitude_deg + 180.0, 360.0) - 180.0
    return wrapped
