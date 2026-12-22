"""Shared validation, typing and small numerical helpers of the surface fields."""

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from orss.errors import InvalidSurfaceParameterError

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

MAX_COORDINATE_M = 1.0e8
"""Largest absolute world coordinate accepted, in metres."""

CHUNK_POINTS = 1 << 15
"""Points handled at once, to bound memory and stay in the CPU cache."""


@runtime_checkable
class CoverageField(Protocol):
    """Anything that gives a coverage in [0, 1] at world positions."""

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """Coverage at ``points_m``, shape ``(n, 2)`` in metres; returns shape ``(n,)``."""
        ...


def as_points(points_m: npt.ArrayLike) -> FloatArray:
    """``points_m`` as a finite float64 array of shape ``(n, 2)`` in metres."""
    points = np.asarray(points_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise InvalidSurfaceParameterError(
            "points_m", f"must have shape (n, 2), got {points.shape}"
        )
    if points.size and not np.all(np.abs(points) <= MAX_COORDINATE_M):
        raise InvalidSurfaceParameterError(
            "points_m", f"must be finite and within +/-{MAX_COORDINATE_M:g} m"
        )
    return points


def require(condition: bool, parameter: str, requirement: str) -> None:
    """Raise :class:`InvalidSurfaceParameterError` for ``parameter`` unless ``condition``."""
    if not condition:
        raise InvalidSurfaceParameterError(parameter, requirement)


def require_fraction(value: float, parameter: str) -> None:
    """``value`` must be in [0, 1]."""
    require(bool(0.0 <= value <= 1.0), parameter, f"must be from 0 to 1, got {value!r}")


def require_positive(value: float, parameter: str) -> None:
    """``value`` must be finite and above zero."""
    require(bool(np.isfinite(value) and value > 0), parameter, f"must be above 0, got {value!r}")


def require_non_negative(value: float, parameter: str) -> None:
    """``value`` must be finite and zero or more."""
    require(bool(np.isfinite(value) and value >= 0), parameter, f"must be 0 or more, got {value!r}")


def require_seed(seed: int, parameter: str = "seed") -> None:
    """``seed`` must be an integer from 0 to 2**64 - 1."""
    require(
        isinstance(seed, int | np.integer) and 0 <= int(seed) < 2**64,
        parameter,
        f"must be an integer from 0 to 2**64 - 1, got {seed!r}",
    )


def require_range(values: tuple[float, float], parameter: str) -> None:
    """``values`` must be ``(low, high)`` with ``0 < low <= high``."""
    require(
        len(values) == 2 and bool(0 < values[0] <= values[1] < np.inf),
        parameter,
        f"must be (low, high) with 0 < low <= high, got {values!r}",
    )


def smoothstep(x: FloatArray) -> FloatArray:
    """``3t**2 - 2t**3`` of ``t = clip(x, 0, 1)``."""
    t = np.clip(x, 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float64)


def ramp_below(distance: FloatArray, edge: npt.ArrayLike, softness: float) -> FloatArray:
    """1 well inside ``edge``, 0 well outside, a smooth step of width ``softness`` centred on it."""
    if softness <= 0.0:
        return (distance <= np.asarray(edge)).astype(np.float64)
    return 1.0 - smoothstep((distance - np.asarray(edge)) / softness + 0.5)
