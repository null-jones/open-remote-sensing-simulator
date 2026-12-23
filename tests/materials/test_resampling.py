"""Tests for the per-point resampling rule of ``orss.materials`` (WP-1.3f).

The rule (``docs/science/physics/materials.md`` section 4.5), for each pack grid point with its full
bin
(edges at the midpoints to its neighbours, symmetric at the grid ends):

1. bin mean: the whole bin measured and at least two valid source samples inside it: the mean
   over the bin of the source's piecewise-linear interpolant;
2. point value: else the linear interpolation at the grid wavelength, if it lies within measured
   data;
3. else missing.

Oracles are independent of the code under test: closed-form integrals of analytic functions
(``math.erf``, ``cos``), ``numpy.interp`` on a dense axis, hand-written bin edges and weights, and
the sampling statistics of white noise. Nothing is taken from ``bin_edges_nm`` or from the
earlier output of the builder.

Stored spectra are float32 (OpenSpecLib), which rounds a value in [0.05, 1] by at most
``2**-24 * 1 = 6e-8``; every tolerance below includes ``FLOAT32`` for that.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from synthetic import make_footer, make_row, write_collection

from orss.core import SpectralGrid
from orss.materials import ProcessingOptions, build_pack
from orss.materials.pack import MaterialPack
from orss.materials.processing import (
    BIN_MEAN,
    MIXED,
    POINT_VALUE,
    RULE_BIN_MEAN,
    RULE_MISSING,
    RULE_POINT_VALUE,
    point_value_ranges_nm,
    resample_to_grid,
    summarise_rules,
)

FLOAT32 = 1.0e-7
HYPOTHESIS = settings(max_examples=150, deadline=None, database=None, derandomize=True)

GRID_10 = SpectralGrid.regular(400.0, 800.0, 10.0)


def pack_of(
    tmp_path: Path,
    axis: NDArray[np.float64],
    values: NDArray[np.float64],
    grid: SpectralGrid = GRID_10,
    options: ProcessingOptions | None = None,
) -> MaterialPack:
    """Build a pack of one spectrum through ``build_pack`` (the real path, file and all)."""
    row = make_row(
        0, id="tt:s0", collection="tt", wavelengths=axis.tolist(), values=values.tolist()
    )
    path = write_collection(tmp_path / "tt.parquet", [row], footer=make_footer(id="tt"))
    # These tests use exactly straight synthetic lines (oracles by hand); WP-1.3i marks a perfectly
    # straight run of more than 20 nm as a provider's interpolation, so the rule is off here.
    options = options or ProcessingOptions(bridge_max_residual=0.0)
    pack = build_pack([path], grid, processing=options)
    assert len(pack.records) == 1, pack.exclusions
    return pack


def regular(start: float, stop: float, step: float) -> NDArray[np.float64]:
    return start + step * np.arange(round((stop - start) / step) + 1, dtype=np.float64)


def edges_of(grid: NDArray[np.float64]) -> NDArray[np.float64]:
    """Full-bin edges written out: midpoints, and the end bins symmetric about their point."""
    mid = 0.5 * (grid[:-1] + grid[1:])
    return np.concatenate([[grid[0] - (mid[0] - grid[0])], mid, [grid[-1] + (grid[-1] - mid[-1])]])


# ------------------------------------------------------------------------ test functions

SIGMA_NM = 1.0
LINE_NM = 600.3
LINE_DEPTH = 0.3


def line_function(wavelength_nm: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """``0.45 + 0.08 sin(l/5) - 0.3 exp(-(l - 600.3)^2 / 2)``: a smooth baseline with a 1 nm
    sigma absorption line (values 0.07 to 0.53). |f''| <= 0.08/25 + 0.3/1 everywhere."""
    x = np.asarray(wavelength_nm, dtype=np.float64)
    return (
        0.45
        + 0.08 * np.sin(x / 5.0)
        - LINE_DEPTH * np.exp(-((x - LINE_NM) ** 2) / (2.0 * SIGMA_NM**2))
    )


def line_mean(a: float, b: float) -> float:
    """Analytic mean of :func:`line_function` over ``[a, b]``: ``-5 cos(l/5)`` and the error
    function (the integral of ``exp(-u^2 / 2 s^2)`` is ``s sqrt(pi/2) erf(u / (s sqrt 2))``)."""
    sine = 0.08 * (-5.0 * (math.cos(b / 5.0) - math.cos(a / 5.0)))
    root = SIGMA_NM * math.sqrt(2.0)
    gauss = (
        LINE_DEPTH
        * SIGMA_NM
        * math.sqrt(math.pi / 2.0)
        * (math.erf((b - LINE_NM) / root) - math.erf((a - LINE_NM) / root))
    )
    return 0.45 + (sine - gauss) / (b - a)


# ------------------------------------------------------------------- end to end: bin means


def test_fine_source_with_narrow_line_gives_the_analytic_bin_means(tmp_path: Path) -> None:
    """Rule 1, through ``build_pack``: a 0.5 nm source with a 1 nm line on a 10 nm grid; every
    pack value, ends included, equals the analytic mean over its full bin.

    Tolerance: the mean of the interpolant differs from the mean of ``f`` by at most
    ``h^2 max|f''| / 12`` over the bin (trapezoid rule, ``h`` = 0.5 nm): 6.7e-5 away from the
    line (``max|f''| = 0.0032``) and 6.3e-3 within 13 nm of it (``max|f''| = 0.3032``), plus
    float32 storage. The point value differs from the bin mean by up to 0.0126 even away from the
    line (a sinusoid: ``0.08 (1 - sin(1)/1)``; more than ten tolerances at 30 of 40 points) and
    by 0.2 in the bin holding the line, so
    replacing the bin mean by interpolation anywhere on the path fails this test (confirmed by
    mutation, see the work package report)."""
    axis = regular(380.0, 820.0, 0.5)
    pack = pack_of(tmp_path, axis, line_function(axis))
    grid = GRID_10.wavelength_nm
    edges = edges_of(grid)  # hand-written bin edges, not GRID_10.bin_edges_nm
    expected = np.array([line_mean(edges[j], edges[j + 1]) for j in range(grid.size)])
    near_line = np.abs(grid - LINE_NM) <= 13.0
    tolerance = 0.25 / 12.0 * np.where(near_line, 0.3032, 0.0032) + FLOAT32
    values = pack.values[0].astype(np.float64)
    assert np.all(np.abs(values - expected) <= tolerance)
    # The test is not trivially true: away from the line the point value is more than ten
    # tolerances from the bin mean at 30 of the 40 points (a sinusoid's mean over a bin equals
    # its centre value where sin(l/5) crosses zero), and by 0.2 in the bin holding the line.
    point = line_function(grid)
    assert (np.abs(point - expected)[~near_line] > 10.0 * tolerance[~near_line]).sum() >= 30
    assert abs(point[grid == 600.0][0] - expected[grid == 600.0][0]) > 0.2
    (record,) = pack.records
    assert record.resampling == BIN_MEAN
    assert record.step_ratio == 1.0  # every pack value is a bin mean


def test_end_values_are_full_bin_means_not_half_bin_means(tmp_path: Path) -> None:
    """Rule 1 at the grid ends: for a source extending beyond the grid, the first and last pack
    values are the means over the symmetric full end bins [395, 405] and [795, 805].

    Source ``f = 0.3 + 0.001 (l - 400)`` (linear, so the mean of the interpolant is exact up to
    float32 rounding, 1e-7). The old half-bin rule gave the mean over [400, 405] and [795, 800]:
    f(402.5) and f(797.5), 2.5e-3 away from f(400) and f(800). The margin is asserted."""
    axis = regular(390.0, 810.0, 1.0)
    values = 0.3 + 0.001 * (axis - 400.0)
    pack = pack_of(tmp_path, axis, values)
    first, last = float(pack.values[0][0]), float(pack.values[0][-1])
    full_first, full_last = 0.3, 0.7  # means over the full bins: the linear function at 400, 800
    old_first = 0.3 + 0.001 * 2.5  # mean over [400, 405] (the old half bin)
    old_last = 0.3 + 0.001 * 397.5  # mean over [795, 800]
    assert first == pytest.approx(full_first, rel=0, abs=FLOAT32)
    assert last == pytest.approx(full_last, rel=0, abs=FLOAT32)
    assert abs(old_first - full_first) > 2.0e-3 > 1000.0 * FLOAT32 > 0  # margin >= 2e4 x tolerance
    assert abs(old_last - full_last) > 2.0e-3
    assert abs(first - old_first) > 2.0e-3
    assert abs(last - old_last) > 2.0e-3
    assert pack.records[0].resampling == BIN_MEAN


def test_source_ending_exactly_at_the_grid_end_gives_point_values_there(tmp_path: Path) -> None:
    """Rule 2 at the ends: a source from exactly 400 to 800 nm has no data for the full end bins
    [395, 405] and [795, 805]: the end values are the point values f(400) and f(800), the interior
    values are bin means, and the record says so (39 of 41 values are bin means)."""
    axis = regular(400.0, 800.0, 1.0)
    values = 0.3 + 0.001 * (axis - 400.0)
    pack = pack_of(tmp_path, axis, values)
    first, last = float(pack.values[0][0]), float(pack.values[0][-1])
    assert first == pytest.approx(0.3, rel=0, abs=FLOAT32)  # f(400); half-bin mean would be 0.3025
    assert last == pytest.approx(0.7, rel=0, abs=FLOAT32)
    (record,) = pack.records
    assert record.resampling == MIXED
    assert record.step_ratio == pytest.approx(39.0 / 41.0, rel=1e-12, abs=0)
    # interior points: the mean of a linear function over a full bin is its centre value
    assert pack.values[0][1:-1] == pytest.approx(
        0.3 + 0.001 * (GRID_10.wavelength_nm[1:-1] - 400.0), rel=0, abs=FLOAT32
    )


# --------------------------------------------------------------- end to end: per-point decision


def test_decision_is_per_pack_point_with_mixed_sampling(tmp_path: Path) -> None:
    """A source with 1 nm steps up to 600 nm and 30 nm steps after it, on a 10 nm grid: the fine
    part is bin-averaged, the coarse part interpolated; the old rule would have taken the one
    30 nm step to make the whole spectrum point-sampled.

    ``f = 0.5 + 0.3 sin(l / 5)``. Fine part (bins ending at or before 600): analytic mean
    ``0.5 + 0.3 (-5)(cos(b/5) - cos(a/5)) / (b - a)``; tolerance ``h^2 max|f''| / 12`` with
    h = 1 nm and max|f''| = 0.3/25: 1.0e-3. At the points where the bin mean and the point value
    differ by at least 20 x that (0.02) the pack value is asserted to be the mean and not the
    point value. Coarse part: the 600, 630, ... nodes joined by straight lines (``numpy.interp``);
    bins there hold at most one node, so they are point values. The bin of 600 nm straddles the
    junction and holds six fine nodes: a bin mean of the interpolant (dense trapezoid oracle)."""

    def f(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return 0.5 + 0.3 * np.sin(x / 5.0)

    axis = np.concatenate([regular(380.0, 600.0, 1.0), regular(630.0, 840.0, 30.0)])
    stored = f(axis).astype(np.float32).astype(np.float64)
    pack = pack_of(tmp_path, axis, f(axis))
    grid = GRID_10.wavelength_nm
    values = pack.values[0].astype(np.float64)
    edges = edges_of(grid)
    fine = grid <= 590.0  # bin [a, b] with b <= 595: inside the 1 nm part
    expected = 0.5 + 0.3 * (-5.0) * (np.cos(edges[1:] / 5.0) - np.cos(edges[:-1] / 5.0)) / (
        edges[1:] - edges[:-1]
    )
    tolerance = 1.0 / 12.0 * 0.3 / 25.0 + FLOAT32
    assert np.all(np.abs(values[fine] - expected[fine]) <= tolerance)
    differs = np.abs(f(grid) - expected) >= 20.0 * tolerance
    assert (differs & fine).sum() >= 8  # enough bins where mean and point value are far apart
    assert np.all(np.abs(values[differs & fine] - f(grid)[differs & fine]) >= 19.0 * tolerance)
    # coarse part: straight lines between the stored node values
    coarse = grid >= 610.0
    assert values[coarse] == pytest.approx(np.interp(grid[coarse], axis, stored), rel=0, abs=2e-7)
    # the junction bin [595, 605]: dense trapezoid of the interpolant of the stored nodes
    dense = np.linspace(595.0, 605.0, 100001)
    line = np.interp(dense, axis, stored)
    junction_mean = float(np.sum(0.5 * (line[1:] + line[:-1]) * np.diff(dense)) / 10.0)
    assert values[grid == 600.0][0] == pytest.approx(junction_mean, rel=0, abs=2e-7)
    # recorded: 21 bin means (400 to 600 nm) of 41 values
    (record,) = pack.records
    assert record.resampling == MIXED
    assert record.step_ratio == pytest.approx(21.0 / 41.0, rel=1e-12, abs=0)


def test_coarse_unaligned_source_is_interpolated(tmp_path: Path) -> None:
    """Rule 2: a 13 nm source (coarser than the 10 nm grid, not aligned: nodes at 381 + 13 i) with
    a curved spectrum: every pack value is the straight line between the two nodes around the
    grid wavelength, written out by hand for the points below."""
    axis = 381.0 + 13.0 * np.arange(34, dtype=np.float64)  # 381 .. 810
    values = 0.5 + 0.3 * np.sin(axis / 40.0)
    stored = values.astype(np.float32).astype(np.float64)
    pack = pack_of(tmp_path, axis, values)
    got = pack.values[0].astype(np.float64)
    # grid point 400: between nodes 394 (index 1) and 407 (index 2): t = 6 / 13
    by_hand = {
        400.0: stored[1] + (400.0 - 394.0) / 13.0 * (stored[2] - stored[1]),
        500.0: stored[9] + (500.0 - 498.0) / 13.0 * (stored[10] - stored[9]),  # 498, 511
        640.0: stored[19] + (640.0 - 628.0) / 13.0 * (stored[20] - stored[19]),  # 628, 641
        800.0: stored[32] + (800.0 - 797.0) / 13.0 * (stored[33] - stored[32]),  # 797, 810
    }
    grid = GRID_10.wavelength_nm
    for wavelength, expected in by_hand.items():
        assert got[grid == wavelength][0] == pytest.approx(expected, rel=0, abs=2e-7), wavelength
    # the spectrum is curved: the line between nodes is not the function (so this is not trivial)
    assert abs(by_hand[400.0] - (0.5 + 0.3 * math.sin(400.0 / 40.0))) > 1e-3
    (record,) = pack.records
    assert record.resampling == POINT_VALUE
    assert record.step_ratio == 0.0


def test_source_on_the_pack_grid_is_returned_unchanged(tmp_path: Path) -> None:
    """Identity: a source on exactly the pack grid (plus a margin) has one sample per bin, so
    every pack value is that sample, bit for bit in float32 (interior and ends alike)."""
    axis = regular(380.0, 820.0, 10.0)
    values = 0.5 + 0.3 * np.sin(1.7 * np.arange(axis.size))
    pack = pack_of(tmp_path, axis, values)
    stored = values.astype(np.float32)
    keep = np.isin(axis, GRID_10.wavelength_nm)
    np.testing.assert_array_equal(pack.values[0], stored[keep])
    assert pack.records[0].resampling == POINT_VALUE


# ---------------------------------------------------------------------- direct, small cases


def test_nan_sample_off_the_grid_removes_the_bin_mean_but_not_the_point_value() -> None:
    """Missing data: NaN at 503 nm on a 1 nm axis, 10 nm grid. The bin of 500 nm [495, 505]
    overlaps the intervals [502, 503] and [503, 504] of the interpolant: no bin mean; the grid
    wavelength lies between the valid samples 500 and 501: the point value is returned. The bin
    of 510 nm [505, 515] is untouched."""
    axis = regular(390.0, 810.0, 1.0)
    values = 0.3 + 0.001 * (axis - 400.0) ** 2 / 100.0
    values[axis == 503.0] = np.nan
    result, rule = resample_to_grid(SpectralGrid(axis), values[None, :], GRID_10)
    grid = GRID_10.wavelength_nm
    j500, j510, j490 = (int(np.flatnonzero(grid == w)[0]) for w in (500.0, 510.0, 490.0))
    assert rule[0, j500] == RULE_POINT_VALUE
    assert result[0, j500] == values[axis == 500.0][0]
    assert rule[0, j510] == RULE_BIN_MEAN
    assert rule[0, j490] == RULE_BIN_MEAN
    # a parabola's mean over the bin is not its centre value (curvature 2e-5 per nm^2 x 100 / 24)
    assert result[0, j510] != values[axis == 510.0][0]


@pytest.mark.parametrize("missing_nm", [395.0, 406.0])
def test_missing_sample_beside_a_bin_edge_still_removes_the_bin_mean(missing_nm: float) -> None:
    """Missing data: the bin of 400.5 nm on a 10 nm grid is [395.5, 405.5]. A NaN at 395 (or 406)
    nm lies outside the bin, but the interval of the interpolant that contains the edge, [395, 396]
    (or [405, 406]), overlaps the bin by 0.5 nm and depends on it: no bin mean there, the point
    value (400.5 lies between valid samples) instead. Neighbouring bins are unaffected."""
    grid = SpectralGrid.regular(400.5, 800.5, 10.0)
    axis = regular(380.0, 820.0, 1.0)
    values = 0.3 + 0.001 * (axis - 400.0)
    values[axis == missing_nm] = np.nan
    result, rule = resample_to_grid(SpectralGrid(axis), values[None, :], grid)
    assert rule[0, 0] == RULE_POINT_VALUE
    assert result[0, 0] == pytest.approx(0.3 + 0.001 * 0.5, rel=0, abs=1e-12)
    assert (rule[0, 2:] == RULE_BIN_MEAN).all()


def test_nan_exactly_on_a_grid_wavelength_makes_that_point_missing() -> None:
    """Rule 3: the grid wavelength coincides with a missing sample, and the bin touches the
    interpolant intervals next to it: NaN."""
    axis = regular(390.0, 810.0, 1.0)
    values = 0.3 + 0.001 * (axis - 400.0)
    values[axis == 500.0] = np.nan
    result, rule = resample_to_grid(SpectralGrid(axis), values[None, :], GRID_10)
    j500 = int(np.flatnonzero(GRID_10.wavelength_nm == 500.0)[0])
    assert np.isnan(result[0, j500])
    assert rule[0, j500] == RULE_MISSING
    assert (rule[0, :j500] == RULE_BIN_MEAN).all()
    assert (rule[0, j500 + 1 :] == RULE_BIN_MEAN).all()


def test_valid_node_next_to_a_missing_node_is_not_contaminated() -> None:
    """A grid wavelength exactly on a valid sample takes that sample alone, even if its
    neighbour is missing (a NaN weight of exactly 0 must not poison it)."""
    axis = regular(380.0, 820.0, 10.0)  # on the grid
    values = 0.3 + 0.001 * (axis - 400.0)
    values[axis == 510.0] = np.nan
    result, rule = resample_to_grid(SpectralGrid(axis), values[None, :], GRID_10)
    grid = GRID_10.wavelength_nm
    for wavelength in (500.0, 520.0):
        j = int(np.flatnonzero(grid == wavelength)[0])
        assert result[0, j] == values[axis == wavelength][0]
        assert rule[0, j] == RULE_POINT_VALUE
    j510 = int(np.flatnonzero(grid == 510.0)[0])
    assert np.isnan(result[0, j510])


def test_no_extrapolation_beyond_measured_data() -> None:
    """A source from 420 to 780 nm: the grid wavelengths at 400, 410 and 790, 800 are missing
    (never extrapolated); 420 is a point value (its bin [415, 425] starts before the data)."""
    axis = regular(420.0, 780.0, 1.0)
    values = 0.3 + 0.001 * (axis - 400.0)
    result, rule = resample_to_grid(SpectralGrid(axis), values[None, :], GRID_10)
    grid = GRID_10.wavelength_nm
    assert np.isnan(result[0, grid < 420.0]).all()
    assert np.isnan(result[0, grid > 780.0]).all()
    assert rule[0, grid == 420.0][0] == RULE_POINT_VALUE
    assert rule[0, grid == 780.0][0] == RULE_POINT_VALUE
    assert (rule[0, (grid > 420.0) & (grid < 780.0)] == RULE_BIN_MEAN).all()


def test_two_samples_in_the_bin_are_needed_for_a_bin_mean() -> None:
    """Rule 1 needs at least two source samples in the bin: a 7 nm source on a 10 nm grid has one
    or two nodes per bin (nodes at 381.5 + 7 i never sit on a bin edge)."""
    axis = 381.5 + 7.0 * np.arange(62, dtype=np.float64)  # 381.5 .. 808.5
    values = 0.2 + 0.3 * (np.arange(62) % 2)  # zigzag: bin mean differs from point value
    _, rule = resample_to_grid(SpectralGrid(axis), values[None, :], GRID_10)
    grid = GRID_10.wavelength_nm
    counts = [
        int(np.sum((axis >= a) & (axis <= b))) for a, b in zip(grid - 5, grid + 5, strict=True)
    ]
    np.testing.assert_array_equal(rule[0] == RULE_BIN_MEAN, np.array(counts) >= 2)
    assert set(counts) == {1, 2}  # both cases occur


def test_end_bin_uses_the_adjacent_step_symmetrically_on_a_nonuniform_grid() -> None:
    """The full end bin of a non-uniform grid [0, 10, 40] nm (here shifted to 400): first bin
    [395, 405], last bin [385+..]: written out. Grid 400, 410, 440: edges 395, 405, 425, 455."""
    grid = SpectralGrid(np.array([400.0, 410.0, 440.0]))
    axis = regular(380.0, 470.0, 1.0)
    values = 0.001 * (axis - 380.0)  # linear: the mean over a bin is its centre value
    result, rule = resample_to_grid(SpectralGrid(axis), values[None, :], grid)
    np.testing.assert_allclose(
        result[0], 0.001 * (np.array([400.0, 415.0, 440.0]) - 380.0), rtol=0, atol=1e-12
    )
    # the middle bin is [405, 425], centre 415, not the grid point 410: proves midpoint edges
    assert (rule[0] == RULE_BIN_MEAN).all()


def test_many_rows_are_independent_of_their_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows resampled together equal rows resampled one by one, bit for bit (the block size
    bounds memory only)."""
    rng = np.random.default_rng(np.random.SeedSequence(1234))
    axis = regular(380.0, 820.0, 1.0)
    data = rng.uniform(0.0, 1.0, size=(23, axis.size))
    data[3, 100:104] = np.nan
    data[7, 0] = np.nan
    whole, rule_whole = resample_to_grid(SpectralGrid(axis), data, GRID_10)
    monkeypatch.setattr("orss.materials.processing._RESAMPLE_BLOCK_ELEMENTS", 1)
    single, rule_single = resample_to_grid(SpectralGrid(axis), data, GRID_10)
    assert whole.tobytes() == single.tobytes()
    np.testing.assert_array_equal(rule_whole, rule_single)


# ------------------------------------------------------------------- record helper functions


def test_summarise_rules_and_point_ranges() -> None:
    rule = np.array([2, 1, 1, 2, 2, 0, 1], dtype=np.int8)
    assert summarise_rules(rule) == (MIXED, pytest.approx(3.0 / 6.0, rel=1e-12, abs=0))
    assert summarise_rules(np.array([1, 1, 0], dtype=np.int8)) == (BIN_MEAN, 1.0)
    assert summarise_rules(np.array([2, 0, 2], dtype=np.int8)) == (POINT_VALUE, 0.0)
    assert summarise_rules(np.zeros(3, dtype=np.int8)) == (BIN_MEAN, 0.0)  # nothing measured
    grid = SpectralGrid(np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]) + 400.0)
    # point values at grid indices 0, 3, 4: ranges from lower to upper bin edge (grid's own bins)
    assert point_value_ranges_nm(rule, grid) == (
        (400.0, 400.0 + 0.0 + 5.0),
        (400.0 + 25.0, 400.0 + 45.0),
    )


# ----------------------------------------------------------------------------- noise


#: Seeds of the independent renders: ``SeedSequence(NOISE_ENTROPY).spawn(RENDERS)``.
NOISE_ENTROPY = 20261221
RENDERS = 20000
NOISE_SIGMA = 0.01


def test_noise_of_a_bin_mean_matches_the_mean_of_a_piecewise_linear_interpolant() -> None:
    """A 1 nm source of white noise (sigma 0.01) on a 5 nm grid, 20000 independent renders (rng
    per render from ``SeedSequence(20261221).spawn(20000)``).

    A bin mean at 405 nm over [402.5, 407.5] of the interpolant of samples at integer nm has
    weights (nodes 402..408) [1/8, 7/8, 1, 1, 1, 7/8, 1/8] / 5, hand-computed from the hat
    functions (each node's integral of its hat over the bin): they sum to 1, and the variance is
    ``sigma^2 (2/64 + 2 x 49/64 + 3) / 25 = 0.1825 sigma^2``, standard deviation 0.4272 sigma (a
    plain average of 5 samples would give 0.4472 sigma: 4.7 % more, 4.8 standard errors of the
    variance at this many renders: a histogram-style bin average fails this test).

    Check: the sample variance of each point against the analytic one by a z-score on the
    chi-square distribution (``s^2 / sigma_a^2 - 1`` has standard deviation ``sqrt(2/(R-1))``),
    ``|z| < 5``, at every interior point and at the two end points (source beyond both ends)."""
    weights = np.array([1 / 8, 7 / 8, 1.0, 1.0, 1.0, 7 / 8, 1 / 8]) / 5.0
    assert weights.sum() == pytest.approx(1.0, rel=1e-15, abs=0)
    analytic_std = NOISE_SIGMA * math.sqrt(float(np.sum(weights**2)))
    assert analytic_std == pytest.approx(NOISE_SIGMA * 0.42720018726587655, rel=1e-12, abs=0)
    axis = regular(390.0, 470.0, 1.0)
    grid = SpectralGrid.regular(400.0, 460.0, 5.0)
    children = np.random.SeedSequence(NOISE_ENTROPY).spawn(RENDERS)
    renders = np.stack(
        [
            0.5 + NOISE_SIGMA * np.random.default_rng(child).standard_normal(axis.size)
            for child in children
        ]
    )
    result, rule = resample_to_grid(SpectralGrid(axis), renders, grid)
    assert (rule == RULE_BIN_MEAN).all()  # ends included: source reaches 397.5 and 462.5
    variance_ratio = result.var(axis=0, ddof=1) / analytic_std**2
    z_variance = (variance_ratio - 1.0) / math.sqrt(2.0 / (RENDERS - 1))
    assert np.all(np.abs(z_variance) < 5.0), z_variance
    z_mean = (result.mean(axis=0) - 0.5) / (analytic_std / math.sqrt(RENDERS))
    assert np.all(np.abs(z_mean) < 5.0), z_mean


def test_noise_of_a_point_value_is_the_sample_noise() -> None:
    """The end value of a source ending at the grid end is a point value: standard deviation
    sigma (not a mean over several samples), same z-score bound."""
    axis = regular(400.0, 460.0, 1.0)
    grid = SpectralGrid.regular(400.0, 460.0, 5.0)
    children = np.random.SeedSequence(NOISE_ENTROPY + 1).spawn(RENDERS)
    renders = np.stack(
        [
            0.5 + NOISE_SIGMA * np.random.default_rng(child).standard_normal(axis.size)
            for child in children
        ]
    )
    result, rule = resample_to_grid(SpectralGrid(axis), renders, grid)
    assert rule[0, 0] == RULE_POINT_VALUE
    assert rule[0, -1] == RULE_POINT_VALUE
    for column in (0, -1):
        z = (result[:, column].var(ddof=1) / NOISE_SIGMA**2 - 1.0) / math.sqrt(2.0 / (RENDERS - 1))
        assert abs(z) < 5.0, z


# ------------------------------------------------------------------------- properties


@st.composite
def resampling_cases(draw: st.DrawFn) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    count = draw(st.integers(min_value=2, max_value=60))
    steps = draw(
        st.lists(st.floats(min_value=0.25, max_value=40.0), min_size=count - 1, max_size=count - 1)
    )
    start = draw(st.floats(min_value=300.0, max_value=450.0))
    axis = start + np.concatenate([[0.0], np.cumsum(steps)])
    values = np.array(
        draw(st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=count, max_size=count))
    )
    missing = draw(st.lists(st.booleans(), min_size=count, max_size=count))
    values[np.array(missing)] = np.nan
    return axis, values


@HYPOTHESIS
@given(resampling_cases())
def test_values_stay_within_the_range_of_the_inputs(
    case: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    """Property: inputs in [0, 1] (some missing) give outputs in [0, 1] up to rounding (1e-12:
    a mean of a piecewise-linear function is bounded by its extremes), and a value is NaN
    exactly where the rule code says missing."""
    axis, values = case
    result, rule = resample_to_grid(SpectralGrid(axis), values[None, :], GRID_10)
    finite = np.isfinite(result[0])
    assert np.all(result[0][finite] >= -1e-12)
    assert np.all(result[0][finite] <= 1.0 + 1e-12)
    np.testing.assert_array_equal(finite, rule[0] != RULE_MISSING)
