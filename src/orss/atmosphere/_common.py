"""Private helpers shared by the atmosphere modules: one scalar validator and the canonical
byte encoders that every content hash and digest in the package is built from."""

from __future__ import annotations

import hashlib
import math
import reprlib
import struct

import numpy as np
from numpy.typing import NDArray

from orss.errors import AtmosphereError

__all__: list[str] = []

_REAL_TYPES = (int, float, np.integer, np.floating)


def real_scalar(
    name: str,
    value: object,
    *,
    lo: float | None,
    hi: float | None,
    lo_inclusive: bool,
    hi_inclusive: bool,
    error: type[AtmosphereError],
) -> float:
    """Validate a finite real scalar in a range and return it as a ``float``.

    Accepts Python and NumPy ``int`` and ``float`` scalars. Rejects, with ``error``: ``bool``
    (a flag, not a number), strings, complex numbers, ``None``, arrays of any shape (a 0-d
    array included), integers too large for a float64 (``10**400``), NaN and infinities.
    ``-0.0`` is returned as ``0.0``, so that equal values have equal hashes and keys.

    Args:
        name: the field or argument name, used in the message.
        value: the value to check.
        lo: lower bound, or ``None`` for no lower bound.
        hi: upper bound, or ``None`` for no upper bound.
        lo_inclusive: whether ``lo`` itself is valid.
        hi_inclusive: whether ``hi`` itself is valid.
        error: the exception class to raise.

    Raises:
        AtmosphereError: (the given subclass) for every rejection above and for a value
            outside the range.
    """
    if isinstance(value, bool) or not isinstance(value, _REAL_TYPES):
        shown = f"an array of shape {value.shape}" if isinstance(value, np.ndarray) else None
        raise error(f"{name} must be a real number, got {shown or reprlib.repr(value)}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise error(f"{name} is too large to convert to a float: {reprlib.repr(value)}") from exc
    left = "(-inf" if lo is None else f"{'[' if lo_inclusive else '('}{lo:g}"
    right = "inf)" if hi is None else f"{hi:g}{']' if hi_inclusive else ')'}"
    valid = f"{left}, {right}"
    if not math.isfinite(number):
        raise error(f"{name} must be finite and in {valid}, got {number!r}")
    if lo is not None and (number < lo if lo_inclusive else number <= lo):
        raise error(f"{name} must be in {valid}, got {number!r}")
    if hi is not None and (number > hi if hi_inclusive else number >= hi):
        raise error(f"{name} must be in {valid}, got {number!r}")
    return number + 0.0  # -0.0 -> 0.0


def update_text(digest: hashlib._Hash, value: str) -> None:
    """Feed a text into ``digest``: its UTF-8 byte length (u64 big-endian), then the bytes."""
    raw = value.encode("utf-8")
    digest.update(struct.pack(">Q", len(raw)))
    digest.update(raw)


def update_array(digest: hashlib._Hash, value: NDArray[np.float64]) -> None:
    """Feed an array into ``digest``: its number of axes and each extent (u64 big-endian),
    then the values as little-endian float64 in C order, with ``-0.0`` as ``0.0``."""
    digest.update(struct.pack(">Q", value.ndim))
    for extent in value.shape:
        digest.update(struct.pack(">Q", extent))
    digest.update((value + 0.0).astype("<f8").tobytes(order="C"))


def pack_floats(*values: float) -> bytes:
    """Little-endian float64 bytes of ``values``, with ``-0.0`` as ``0.0``."""
    return b"".join(struct.pack("<d", v + 0.0) for v in values)
