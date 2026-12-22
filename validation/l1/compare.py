"""Judge a Monte Carlo result against an expected value: z-scores plus an absolute tolerance."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from validation.l1.geometry import FloatArray

Z_LIMIT = 5.0
#: Allowance for renderers that store single precision, relative to the largest expected value.
FLOAT32_RTOL = 2e-6


@dataclass(frozen=True)
class Comparison:
    """The outcome of one comparison.

    Attributes:
        name: what was compared.
        passed: every value has ``|z| < z_limit`` and, if a resolution was asked for, the
            result was precise enough to be worth passing.
        max_abs_error: largest ``|result - expected|``.
        tolerance: absolute error allowed before noise is considered (the oracle's own bound).
        max_abs_z: largest ``|z|``, where ``z = (|error| - tolerance)+ / standard error``.
        rms_z: root mean square of ``error / standard error`` ignoring the tolerance. Near 1
            for an unbiased result with an honest standard error.
        detectable: the offset from the expected value above which a value fails,
            ``tolerance + threshold * standard error`` at the noisiest value, where the
            threshold is what the pass rule counts: ``z_limit``, or with ``renders`` the
            Student's t value of the same tail probability (about 8 for 16 renders and
            ``z_limit`` 5).
        failures: number of values beyond the limit.
        worst: index of the value with the largest ``|z|``.
        reason: why it failed, empty if it passed.
    """

    name: str
    passed: bool
    max_abs_error: float
    tolerance: float
    max_abs_z: float
    rms_z: float
    detectable: float
    failures: int
    worst: tuple[int, ...]
    reason: str = ""

    def __str__(self) -> str:
        verdict = "pass" if self.passed else f"FAIL ({self.reason})"
        return (
            f"{self.name}: {verdict}; max |error| {self.max_abs_error:.3g} (tolerance "
            f"{self.tolerance:.3g}), max |z| {self.max_abs_z:.2f}, rms z {self.rms_z:.2f}, "
            f"smallest detectable error {self.detectable:.3g}"
        )


def compare(
    result: ArrayLike,
    expected: ArrayLike,
    standard_error: ArrayLike,
    *,
    tolerance: float = 0.0,
    z_limit: float = Z_LIMIT,
    renders: int | None = None,
    resolution: float | None = None,
    mask: np.ndarray | None = None,
    name: str = "result",
) -> Comparison:
    """Compare a result with an expected value, element by element.

    Args:
        result: the estimate.
        expected: the oracle.
        standard_error: standard error of ``result``; zero is allowed where the result is
            exact (any error beyond the tolerance then fails).
        tolerance: the oracle's own error bound, in the units of the values. A rounding
            allowance of ``FLOAT32_RTOL`` times the largest expected value is added.
        z_limit: largest acceptable ``|z|``.
        renders: number of independent renders the standard error was estimated from. With few
            renders the ratio follows Student's t, whose tails are far heavier than a normal
            distribution's; it is converted to the normal score of equal probability. Without
            this, 8 renders give a false alarm beyond 5 in about one value in 600.
        resolution: fail unless ``detectable`` is at most this. A noisy render passes any
            z-test, so state how small an error the test must be able to see.
        mask: elements to compare (broadcast from the leading axes of ``result``).
        name: used in messages.

    Raises:
        ValueError: for non-finite input, a negative standard error or nothing to compare.
    """
    value, truth, error = np.broadcast_arrays(
        np.asarray(result, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        np.asarray(standard_error, dtype=np.float64),
    )
    index = np.arange(value.size).reshape(value.shape)
    if mask is not None:
        value, truth, error, index = value[mask], truth[mask], error[mask], index[mask]
    if value.size == 0:
        raise ValueError(f"{name}: nothing to compare")
    if not (np.isfinite(value).all() and np.isfinite(truth).all() and np.isfinite(error).all()):
        raise ValueError(f"{name}: values must be finite")
    if (error < 0).any():
        raise ValueError(f"{name}: standard errors must not be negative")
    allowed_rounding = FLOAT32_RTOL * float(np.abs(truth).max())
    allowed = tolerance + allowed_rounding
    difference = value - truth
    excess = np.maximum(np.abs(difference) - allowed, 0.0)
    z = _score(excess, error, renders)
    noisy = error > allowed_rounding
    plain = np.abs(difference[noisy]) / error[noisy]
    worst = int(np.argmax(z))
    failures = int(np.sum(z >= z_limit))
    detectable = allowed + _threshold(z_limit, renders) * float(error.max())
    reason = ""
    if failures:
        reason = f"{failures} of {z.size} values beyond |z| = {z_limit:g}"
    elif resolution is not None and detectable > resolution:
        reason = (
            f"too noisy to judge: an error of {detectable:.3g} could go unnoticed, "
            f"{resolution:.3g} is required"
        )
    shape = np.broadcast_shapes(np.shape(result), np.shape(expected), np.shape(standard_error))
    return Comparison(
        name=name,
        passed=not reason,
        max_abs_error=float(np.abs(difference).max()),
        tolerance=allowed,
        max_abs_z=float(z.flat[worst]),
        rms_z=math.sqrt(float(np.mean(plain**2))) if plain.size else 0.0,
        detectable=detectable,
        failures=failures,
        worst=tuple(int(i) for i in np.unravel_index(index.flat[worst], shape)),
        reason=reason,
    )


def _threshold(z_limit: float, renders: int | None) -> float:
    """The ratio of error to standard error at which the normal score reaches ``z_limit``."""
    if renders is None:
        return z_limit
    return float(stats.t.isf(stats.norm.sf(z_limit), renders - 1))


def _score(excess: FloatArray, error: FloatArray, renders: int | None) -> FloatArray:
    ratio = np.divide(excess, error, out=np.where(excess > 0, np.inf, 0.0), where=error > 0)
    if renders is None:
        return np.asarray(ratio)
    if renders < 2:
        raise ValueError("a standard error needs at least 2 renders")
    log_tail = stats.t.logsf(ratio, renders - 1)
    with np.errstate(over="ignore"):
        return np.where(ratio > 0, -stats.norm.ppf(np.exp(log_tail)), 0.0)


def compare_renders(
    renders: ArrayLike,
    expected: ArrayLike,
    *,
    tolerance: float = 0.0,
    resolution: float | None = None,
    mask: np.ndarray | None = None,
    pixel_mask: np.ndarray | None = None,
    z_limit: float = Z_LIMIT,
    name: str = "result",
) -> list[Comparison]:
    """Compare independent renders, stacked on the first axis, with an expected image.

    Returns two comparisons: every value of the mean image, and the mean over the pixels of
    each band. The second finds a bias far below the noise of one pixel. Its standard error
    comes from the spread of the render means, so it is right even if a renderer's pixels or
    bands share random numbers. ``resolution`` applies to the second. ``mask`` selects the
    pixels of both; ``pixel_mask`` replaces it for the first (see ``Oracle.testable``).
    """
    stack = np.asarray(renders, dtype=np.float64)
    count = len(stack)
    if count < 2:
        raise ValueError("at least 2 independent renders are needed")
    truth = np.broadcast_to(np.asarray(expected, dtype=np.float64), stack.shape[1:])
    pixels = np.ones(stack.shape[1:-1], dtype=bool) if mask is None else mask
    each = compare(
        stack.mean(axis=0),
        truth,
        stack.std(axis=0, ddof=1) / math.sqrt(count),
        tolerance=tolerance,
        renders=count,
        mask=pixels if pixel_mask is None else pixel_mask,
        z_limit=z_limit,
        name=f"{name}, per pixel",
    )
    means = stack[:, pixels].mean(axis=1)
    whole = compare(
        means.mean(axis=0),
        truth[pixels].mean(axis=0),
        means.std(axis=0, ddof=1) / math.sqrt(count),
        tolerance=tolerance,
        renders=count,
        resolution=resolution,
        z_limit=z_limit,
        name=f"{name}, image mean",
    )
    return [each, whole]
