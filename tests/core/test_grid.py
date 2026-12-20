"""Tests for orss.core.grid.SpectralGrid (WP-1.1 AC1)."""

import copy
import pickle

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import trapezoid

from orss.core import SpectralGrid
from orss.core.grid import MAX_REGULAR_GRID_SIZE
from orss.errors import InvalidGridError, OrssError

# Deterministic, file-free hypothesis runs (no example database, fixed derandomised seed).
HYPOTHESIS = settings(max_examples=60, deadline=None, database=None, derandomize=True)


@st.composite
def grids(draw: st.DrawFn, min_size: int = 2, max_size: int = 40) -> SpectralGrid:
    """Non-uniform grids with steps from 0.05 to 50 nm starting between 100 and 3000 nm."""
    n = draw(st.integers(min_size, max_size))
    start = draw(st.floats(100.0, 3000.0))
    steps = draw(st.lists(st.floats(0.05, 50.0), min_size=n - 1, max_size=n - 1))
    return SpectralGrid(start + np.concatenate(([0.0], np.cumsum(steps))))


# ------------------------------------------------------------------ construction


def test_from_array_stores_float64_copy() -> None:
    """WP-1.1 AC1: from-array constructor; float64 nm; the caller's array is copied."""
    source = np.array([400, 500, 600], dtype=np.int32)
    grid = SpectralGrid(source)
    source[0] = 999
    assert grid.wavelength_nm.dtype == np.float64
    np.testing.assert_array_equal(grid.wavelength_nm, [400.0, 500.0, 600.0])
    assert grid.size == len(grid) == 3
    assert grid.start_nm == 400.0
    assert grid.stop_nm == 600.0


def test_grid_is_immutable() -> None:
    """WP-1.1 AC1: attributes cannot be set and the array cannot be written or unlocked."""
    grid = SpectralGrid([400.0, 500.0, 600.0])
    with pytest.raises(AttributeError):
        grid._wavelength_nm = np.zeros(3)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        grid.anything = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del grid._wavelength_nm
    with pytest.raises(ValueError, match="read-only"):
        grid.wavelength_nm[0] = 1.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        grid.wavelength_nm.flags.writeable = True
    with pytest.raises(ValueError, match="read-only"):
        grid.bin_edges_nm[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        grid.bin_widths_nm[0] = 1.0


def test_regular_includes_both_ends_exactly() -> None:
    """WP-1.1 AC1: regular(start, stop, step) is inclusive and exact at both ends."""
    grid = SpectralGrid.regular(400.0, 2500.0, 0.1)
    assert grid.size == 21001
    assert grid.start_nm == 400.0
    assert grid.stop_nm == 2500.0
    # Each interior point within a few ulps of start + i*step (rounding of linspace).
    expected = 400.0 + 0.1 * np.arange(21001)
    np.testing.assert_allclose(grid.wavelength_nm, expected, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(
        SpectralGrid.regular(400, 410, 5).wavelength_nm, [400.0, 405.0, 410.0]
    )


@pytest.mark.parametrize(
    ("start", "stop", "step", "match"),
    [
        (400.0, 2501.0, 3.0, "whole multiple"),
        (400.0, 401.0, 0.3, "whole multiple"),
        (400.0, 400.5, 1.0, "whole multiple"),
        (400.0, 2500.0, 0.0, "step_nm must be > 0"),
        (400.0, 2500.0, -1.0, "step_nm must be > 0"),
        (500.0, 400.0, 1.0, "greater than"),
        (500.0, 500.0, 1.0, "greater than"),
        (float("nan"), 500.0, 1.0, "finite"),
        (400.0, float("inf"), 1.0, "finite"),
        (400.0, 500.0, float("nan"), "finite"),
        (400.0, 2500.0, 1e-9, "limit"),
        (400.0, 2500.0, 5e-324, "limit"),
        (-10.0, 10.0, 1.0, "> 0"),
        (0.0, 10.0, 1.0, "> 0"),
    ],
)
def test_regular_rejects_bad_arguments(start: float, stop: float, step: float, match: str) -> None:
    """WP-1.1 AC1: regular() raises InvalidGridError for inconsistent arguments."""
    with pytest.raises(InvalidGridError, match=match):
        SpectralGrid.regular(start, stop, step)


def test_regular_accepts_inexact_whole_step_counts() -> None:
    """WP-1.1 AC1: (900 - 350) / 1.1 is 499.99999999999994 in float64, yet 550 nm is a whole
    number of 1.1 nm steps; regular() accepts it and gives 501 exact-ended points."""
    assert (900.0 - 350.0) / 1.1 != 500.0
    grid = SpectralGrid.regular(350, 900, 1.1)
    assert grid.size == 501
    assert grid.start_nm == 350.0
    assert grid.stop_nm == 900.0
    np.testing.assert_allclose(np.diff(grid.wavelength_nm), 1.1, rtol=1e-12)


@pytest.mark.parametrize(
    ("args", "name"),
    [
        (("400", 500.0, 1.0), "start_nm"),
        ((400.0, np.array([500.0]), 1.0), "stop_nm"),
        ((400.0, 500.0, None), "step_nm"),
        ((400.0, 500.0, True), "step_nm"),
        ((400.0, 10**400, 1.0), "stop_nm"),
    ],
)
def test_regular_rejects_non_numeric_arguments(args: tuple[object, ...], name: str) -> None:
    """WP-1.1 AC1: strings, arrays, None, bool and out-of-range ints raise InvalidGridError
    naming the argument (not a bare TypeError or OverflowError)."""
    with pytest.raises(InvalidGridError, match=name):
        SpectralGrid.regular(*args)  # type: ignore[arg-type]


def test_error_messages_show_plain_floats() -> None:
    """WP-1.1 AC1: values in messages read 2600.0, not np.float64(2600.0)."""
    with pytest.raises(InvalidGridError) as info:
        SpectralGrid([2500.0, 2600.0, 2550.0])
    assert "np.float64" not in str(info.value)
    assert "2600.0" in str(info.value)


def test_grids_near_the_float64_limit_have_finite_bins() -> None:
    """WP-1.1 AC1: midpoints of huge wavelengths do not overflow (λ_i + λ_{i+1} would)."""
    grid = SpectralGrid([1.0e308, 1.5e308, 1.7e308])
    assert np.isfinite(grid.bin_edges_nm).all()
    np.testing.assert_allclose(grid.bin_edges_nm, [1.0e308, 1.25e308, 1.6e308, 1.7e308])


def test_copy_returns_the_same_immutable_object() -> None:
    """WP-1.1 AC1: copying an immutable grid is free."""
    grid = SpectralGrid.regular(400, 500, 1)
    assert copy.copy(grid) is grid
    assert copy.deepcopy(grid) is grid


def test_regular_size_limit_is_exclusive() -> None:
    """WP-1.1 AC1: the size guard is documented as MAX_REGULAR_GRID_SIZE points."""
    assert MAX_REGULAR_GRID_SIZE == 10_000_000
    with pytest.raises(InvalidGridError, match="limit"):
        SpectralGrid.regular(1.0, 1.0 + MAX_REGULAR_GRID_SIZE, 1.0)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([], "at least 2"),
        ([500.0], "at least 2"),
        (500.0, "1-D"),
        ([[400.0, 500.0]], "1-D"),
        ([500.0, 400.0], "strictly increasing"),
        ([400.0, 600.0, 500.0], "strictly increasing"),
        ([400.0, 500.0, 500.0], "strictly increasing"),
        ([400.0, np.nan], "finite"),
        ([400.0, np.inf], "finite"),
        ([-np.inf, 400.0], "finite"),
        ([0.0, 400.0], "> 0"),
        ([-5.0, 400.0], "> 0"),
        ([1.0, np.nextafter(1.0, 2.0), 2.0], "too close"),
        ([400 + 1j, 500 + 0j], "real numbers"),
        ([True, False], "real numbers"),
        (["400", "500"], "real numbers"),
        ([[400.0], [500.0, 600.0]], "real numbers"),
        (np.ma.masked_array([400.0, 500.0], mask=[False, True]), "masked"),
    ],
)
def test_invalid_grids_raise(values: object, match: str) -> None:
    """WP-1.1 AC1: empty, single-point, unsorted, duplicated, non-finite grids raise."""
    with pytest.raises(InvalidGridError, match=match):
        SpectralGrid(values)  # type: ignore[arg-type]


def test_invalid_grid_error_is_orss_and_value_error() -> None:
    """WP-1.1 AC1: the error is specific yet catchable as OrssError and ValueError."""
    assert issubclass(InvalidGridError, OrssError)
    assert issubclass(InvalidGridError, ValueError)


# ------------------------------------------------------------------ bins


def test_bin_edges_and_widths_on_non_uniform_grid_by_hand() -> None:
    """WP-1.1 AC1: edges are the span ends and neighbour midpoints (worked by hand)."""
    grid = SpectralGrid([1.0, 2.0, 4.0, 8.0])
    np.testing.assert_array_equal(grid.bin_edges_nm, [1.0, 1.5, 3.0, 6.0, 8.0])
    np.testing.assert_array_equal(grid.bin_widths_nm, [0.5, 1.5, 3.0, 2.0])


def test_bin_widths_on_uniform_grid_are_half_at_the_ends() -> None:
    """WP-1.1 AC1: on a uniform grid the end bins are half bins."""
    widths = SpectralGrid.regular(400, 410, 1).bin_widths_nm
    np.testing.assert_array_equal(widths, [0.5] + [1.0] * 9 + [0.5])


@HYPOTHESIS
@given(grid=grids(), data=st.data())
def test_bin_widths_are_trapezoid_weights(grid: SpectralGrid, data: st.DataObject) -> None:
    """WP-1.1 AC1: sum(f * widths) equals scipy's independent trapezoid rule; widths sum to
    the span.

    Tolerance: each width is a difference of wavelengths, so it carries an absolute rounding
    error of a few ulp of the largest wavelength (8 * eps * max(λ)); summed over |f|.
    """
    values = np.array(
        data.draw(st.lists(st.floats(-1e3, 1e3), min_size=grid.size, max_size=grid.size))
    )
    expected = trapezoid(values, grid.wavelength_nm)
    width_error = 8 * np.finfo(float).eps * grid.stop_nm
    assert abs(np.sum(values * grid.bin_widths_nm) - expected) <= width_error * (
        np.sum(np.abs(values)) + 1e-300
    )
    span = grid.stop_nm - grid.start_nm
    assert abs(grid.bin_widths_nm.sum() - span) <= width_error * grid.size
    edges = grid.bin_edges_nm
    assert edges[0] == grid.start_nm
    assert edges[-1] == grid.stop_nm
    assert np.all(np.diff(edges) > 0)
    # Each interior sample lies inside its own bin.
    wl = grid.wavelength_nm
    assert np.all((wl >= edges[:-1]) & (wl <= edges[1:]))


# ------------------------------------------------------------------ value semantics


def test_equality_and_hash_are_by_value() -> None:
    """WP-1.1 AC1: equal wavelengths give equal grids with equal hashes."""
    a = SpectralGrid.regular(400, 2500, 1)
    b = SpectralGrid(np.arange(400, 2501, dtype=np.int64))
    c = SpectralGrid.regular(400, 2500, 2)
    d = SpectralGrid(np.arange(400, 2501) + 1e-9)
    assert a == b
    assert hash(a) == hash(b)
    assert a != c
    assert a != d
    assert a == a
    assert a != "not a grid"
    assert len({a, b, c}) == 2
    assert {a: 1}[b] == 1


def test_pickle_round_trip() -> None:
    """WP-1.1 AC1: grids survive pickling (needed for multiprocessing) and stay immutable."""
    grid = SpectralGrid([400.0, 450.0, 700.0])
    restored = pickle.loads(pickle.dumps(grid))  # noqa: S301 - our own bytes
    assert restored == grid
    assert hash(restored) == hash(grid)
    assert not restored.wavelength_nm.flags.writeable


def test_repr_names_size_and_span() -> None:
    """WP-1.1 AC1: repr is short and informative."""
    text = repr(SpectralGrid.regular(400, 500, 1))
    assert "n=101" in text
    assert "400.0" in text
    assert "500.0" in text
