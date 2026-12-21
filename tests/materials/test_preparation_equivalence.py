"""WP-1.3f speed work: the vectorised helpers return what the straightforward code returned.

``estimate_noise``, ``find_axis_holes`` and the row medians were rewritten to avoid a Python loop
of ``np.median`` calls per window. Each is compared here, bit for bit, with the loop it replaced
(written out below as the oracle) on seeded random spectra with irregular axes, NaN, narrow
and wide windows and, by lowering the block size, on the chunked code path. The same equality
was checked on the whole OpenSpecLib v0.3.0 release (24 654 spectra, packs and records identical
before and after; see the work package report).
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from orss.materials import processing
from orss.materials.processing import (
    HOLE_NEIGHBOURS,
    HOLE_RATIO,
    NOISE_MIN_RESIDUALS,
    NOISE_SEGMENT_NM,
    NOISE_WINDOW_NM,
    SNAP_RTOL,
    estimate_noise,
    find_axis_holes,
)


def reference_noise(
    wavelength_nm: NDArray[np.float64], values: NDArray[np.float64], max_step_nm: float
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """The loop-over-windows implementation that ``estimate_noise`` replaced."""
    finite = np.isfinite(values)
    x, y = wavelength_nm[finite], values[finite]
    ks = np.arange(
        int(np.floor(wavelength_nm[0] / NOISE_SEGMENT_NM)),
        int(np.floor(wavelength_nm[-1] / NOISE_SEGMENT_NM)) + 1,
        dtype=np.int64,
    )
    sigma = np.full(ks.size, np.nan)
    if x.size < 5:
        return ks, sigma
    steps = np.diff(x)
    widest = np.maximum.reduce([steps[:-3], steps[1:-2], steps[2:-1], steps[3:]])
    centre = x[2:-2]
    neighbours_x = (x[:-4], x[1:-3], x[3:-1], x[4:])
    neighbours_y = (y[:-4], y[1:-3], y[3:-1], y[4:])
    residual = y[2:-2].copy()
    norm = np.ones_like(residual)
    for j in range(4):
        weight = np.ones_like(centre)
        for k in range(4):
            if k != j:
                weight *= (centre - neighbours_x[k]) / (neighbours_x[j] - neighbours_x[k])
        residual -= weight * neighbours_y[j]
        norm += weight * weight
    usable = widest <= max_step_nm * (1.0 + 1e-6)
    centre = centre[usable]
    scaled = np.abs(residual[usable]) / np.sqrt(norm[usable])
    margin = 0.5 * (NOISE_WINDOW_NM - NOISE_SEGMENT_NM)
    first = np.searchsorted(centre, ks * NOISE_SEGMENT_NM - margin, side="left")
    last = np.searchsorted(centre, (ks + 1) * NOISE_SEGMENT_NM + margin, side="right")
    for w in np.flatnonzero(last - first >= NOISE_MIN_RESIDUALS):
        sigma[w] = 1.4826 * float(np.median(scaled[first[w] : last[w]]))
    return ks, sigma


def reference_holes(wavelength_nm: NDArray[np.float64], max_gap_nm: float) -> NDArray[np.intp]:
    """``find_axis_holes`` (WP-1.3i rule) as plain loops: a step above the gap limit is a
    candidate; in a maximal run of candidates that does not touch an end of the axis a step is a
    hole when it exceeds 2.5 times the larger of the medians of up to 5 steps just before and just
    after the run; in a run that touches an end, when it exceeds 2.5 times the median of the (up
    to 10) steps among the 5 before and the 5 after it, itself left out."""
    steps = [float(d) for d in np.diff(wavelength_nm)]
    n = len(steps)
    wide = [d > max_gap_nm * (1.0 + SNAP_RTOL) for d in steps]
    holes: list[int] = []
    k = 0
    while k < n:
        if not wide[k]:
            k += 1
            continue
        first = k
        while k + 1 < n and wide[k + 1]:
            k += 1
        last = k
        k += 1
        if first > 0 and last < n - 1:
            sides = [
                steps[max(first - HOLE_NEIGHBOURS, 0) : first],
                steps[last + 1 : last + 1 + HOLE_NEIGHBOURS],
            ]
            reference = max(float(np.median(side)) for side in sides if side)
            holes.extend(i for i in range(first, last + 1) if steps[i] > HOLE_RATIO * reference)
        else:
            for i in range(first, last + 1):
                around = [
                    steps[j]
                    for j in range(i - HOLE_NEIGHBOURS, i + HOLE_NEIGHBOURS + 1)
                    if j != i and 0 <= j < n
                ]
                if around and steps[i] > HOLE_RATIO * float(np.median(around)):
                    holes.append(i)
    return np.array(holes, dtype=np.intp)


def random_axis(rng: np.random.Generator) -> NDArray[np.float64]:
    """Irregular axes: steps of 0.2 to 3 nm in places, 20 to 60 nm in others (holes), a short
    one now and then (fewer samples than a window needs)."""
    count = int(rng.integers(3, 900))
    steps = rng.choice([0.25, 0.5, 1.0, 1.0, 1.0, 2.5, 5.0, 13.0, 40.0], size=count)
    steps = np.where(rng.random(count) < 0.4, rng.uniform(0.2, 3.0, size=count), steps)
    return 350.0 + np.concatenate([[0.0], np.cumsum(steps)])


@pytest.mark.parametrize("block_elements", [2_000_000, 7])
def test_estimate_noise_equals_the_loop_over_windows(
    block_elements: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeds from ``SeedSequence(41)``; 300 spectra, white noise of sigma 1e-4 to 1e-2, 10 % NaN;
    the second parametrisation forces many small blocks of windows."""
    monkeypatch.setattr(processing, "_MEDIAN_BLOCK_ELEMENTS", block_elements)
    compared = 0
    for child in np.random.SeedSequence(41).spawn(300):
        rng = np.random.default_rng(child)
        axis = random_axis(rng)
        values = (
            0.4 + 0.1 * np.sin(axis / 50.0) + rng.normal(0.0, 10 ** rng.uniform(-4, -2), axis.size)
        )
        values[rng.random(axis.size) < 0.1] = np.nan
        for max_step in (2.0, 6.0):
            ks, sigma = estimate_noise(axis, values, max_step)
            ks_ref, sigma_ref = reference_noise(axis, values, max_step)
            np.testing.assert_array_equal(ks, ks_ref)
            assert sigma.tobytes() == sigma_ref.tobytes()
            compared += int(np.isfinite(sigma).sum())
    assert compared > 1000  # the comparison is not vacuous: many windows had an estimate


def test_find_axis_holes_equals_the_loop_version() -> None:
    """WP-1.3i item 4a: the vectorised rule equals the plain loops above. Seeds from
    ``SeedSequence(42)``; 600 irregular axes, three gap limits."""
    found = 0
    for child in np.random.SeedSequence(42).spawn(600):
        rng = np.random.default_rng(child)
        axis = random_axis(rng)
        for limit in (3.0, 10.0, 25.0):
            holes = find_axis_holes(axis, limit)
            np.testing.assert_array_equal(holes, reference_holes(axis, limit))
            found += holes.size
    assert found > 50


def test_row_medians_equal_numpy_median_for_odd_and_even_counts() -> None:
    rng = np.random.default_rng(np.random.SeedSequence(43))
    counts = np.array([1, 2, 3, 4, 5, 12, 13])
    block = np.full((counts.size, 13), np.inf)
    for row, count in enumerate(counts):
        block[row, :count] = rng.normal(size=count)
    expected = np.array([np.median(block[row, :count]) for row, count in enumerate(counts)])
    got = processing._row_medians(block.copy(), counts)
    assert got.tobytes() == expected.tobytes()
