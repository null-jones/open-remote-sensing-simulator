"""Tests for orss.core.resample: interpolate and rebin (WP-1.1 AC3, AC4)."""

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad

from orss.core import (
    Quantity,
    SpectralGrid,
    Spectrum,
    _arrays,
    integrate,
    interpolate,
    interpolate_array,
    rebin,
    rebin_array,
)
from orss.errors import (
    GridMismatchError,
    InvalidGridError,
    InvalidSpectrumError,
    SpectrumShapeError,
)

HYPOTHESIS = settings(max_examples=60, deadline=None, database=None, derandomize=True)
EPS = np.finfo(np.float64).eps


@st.composite
def grids(draw: st.DrawFn, min_size: int = 2, max_size: int = 40) -> SpectralGrid:
    """Non-uniform grids with steps 0.05-50 nm starting between 100 and 3000 nm."""
    n = draw(st.integers(min_size, max_size))
    start = draw(st.floats(100.0, 3000.0))
    steps = draw(st.lists(st.floats(0.05, 50.0), min_size=n - 1, max_size=n - 1))
    return SpectralGrid(start + np.concatenate(([0.0], np.cumsum(steps))))


@st.composite
def grid_pairs_same_span(draw: st.DrawFn) -> tuple[SpectralGrid, SpectralGrid]:
    """A source grid and an independent target grid with the same first and last wavelength."""
    source = draw(grids())
    m = draw(st.integers(2, 30))
    cuts = np.sort(np.array(draw(st.lists(st.floats(0.0, 1.0), min_size=m - 2, max_size=m - 2))))
    inner = source.start_nm + cuts * (source.stop_nm - source.start_nm)
    target_wl = np.unique(np.concatenate(([source.start_nm], inner, [source.stop_nm])))
    # Keep neighbours at least 1e-6 of the span apart so bins are well defined.
    keep = np.concatenate(([True], np.diff(target_wl) > 1e-6 * (source.stop_nm - source.start_nm)))
    target_wl = target_wl[keep]
    target_wl[-1] = source.stop_nm
    if target_wl.size < 2:
        target_wl = np.array([source.start_nm, source.stop_nm])
    return source, SpectralGrid(target_wl)


def random_values(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-10.0, 10.0, shape)


# ------------------------------------------------------------------ AC4: constants


@HYPOTHESIS
@given(pair=grid_pairs_same_span(), constant=st.floats(-1e6, 1e6), sub=st.booleans())
def test_constant_is_unchanged_by_both_methods(
    pair: tuple[SpectralGrid, SpectralGrid], constant: float, sub: bool
) -> None:
    """WP-1.1 AC4: a constant spectrum is unchanged by interpolate and by rebin.

    Tolerance 8 eps relative: interpolate forms (1-t)c + tc and rebin sums overlap/width
    fractions, each a few roundings.
    """
    source, target = pair
    if sub and target.size > 2:  # also a target strictly inside the source span
        target = SpectralGrid(target.wavelength_nm[1:-1]) if target.size > 3 else target
    s = Spectrum(source, np.full(source.size, constant), Quantity.REFLECTANCE)
    tol = 8 * EPS * abs(constant) * max(1, target.size) + 1e-300
    for method in (interpolate, rebin):
        out = method(s, target).values
        assert np.all(np.isfinite(out))
        assert np.all(np.abs(out - constant) <= tol), method.__name__


# ------------------------------------------------------------------ AC4: linear exactness


@HYPOTHESIS
@given(
    source=grids(),
    positions=st.lists(st.integers(0, 10**6), min_size=2, max_size=30, unique=True),
    slope=st.floats(-10.0, 10.0),
    offset=st.floats(-1e3, 1e3),
)
def test_interpolate_is_exact_for_linear_functions(
    source: SpectralGrid, positions: list[int], slope: float, offset: float
) -> None:
    """WP-1.1 AC4: interpolate reproduces a + bλ at any in-range wavelength.

    Targets are distinct millionths of the source span (always a valid grid, so no example
    is skipped). Oracle: the linear function itself. Tolerance: rounding of
    (1-t) f_k + t f_{k+1}, bounded by 16 eps (|a| + |b| λ_max).
    """
    fractions = np.sort(np.array(positions, dtype=np.float64)) / 1e6
    target = SpectralGrid(source.start_nm + fractions * (source.stop_nm - source.start_nm))
    s = Spectrum(source, offset + slope * source.wavelength_nm, Quantity.REFLECTANCE)
    out = interpolate(s, target).values
    expected = offset + slope * target.wavelength_nm
    tol = 16 * EPS * (abs(offset) + abs(slope) * source.stop_nm)
    assert np.all(np.abs(out - expected) <= tol)


def test_interpolate_hand_example() -> None:
    """WP-1.1 AC3: linear interpolation on a non-uniform grid, worked by hand."""
    source = SpectralGrid([400.0, 500.0, 800.0])
    s = Spectrum(source, [1.0, 3.0, 0.0], Quantity.REFLECTANCE)
    target = SpectralGrid([400.0, 450.0, 500.0, 600.0, 800.0])
    # 450: halfway 1->3 = 2; 600: one third of the way 3->0 = 2.
    np.testing.assert_allclose(interpolate(s, target).values, [1.0, 2.0, 3.0, 2.0, 0.0], rtol=1e-15)


def test_interpolate_onto_source_grid_is_bit_exact() -> None:
    """WP-1.1 AC3: sampling at the source wavelengths returns the source values exactly."""
    source = SpectralGrid([400.0, 401.7, 455.0, 980.0, 2500.0])
    values = np.array([[0.1, 0.7, np.pi, 1e-30, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    out = interpolate(Spectrum(source, values, Quantity.REFLECTANCE), source).values
    np.testing.assert_array_equal(out, values)


def test_rebin_hand_example_with_partial_overlaps() -> None:
    """WP-1.1 AC3: rebin as overlap-weighted bin means, worked by hand.

    Source λ = 10..14 step 1 nm, values 1..5; bins [10, 10.5], [10.5, 11.5], [11.5, 12.5],
    [12.5, 13.5], [13.5, 14]. Target λ = 10, 12, 14: bins [10, 11], [11, 13], [13, 14].
      bin 1: 0.5 nm of value 1 + 0.5 nm of value 2  -> 1.5
      bin 2: 0.5*2 + 1*3 + 0.5*4 over 2 nm         -> 3.0
      bin 3: 0.5*4 + 0.5*5                          -> 4.5
    """
    source = SpectralGrid([10.0, 11.0, 12.0, 13.0, 14.0])
    s = Spectrum(source, [1.0, 2.0, 3.0, 4.0, 5.0], Quantity.RADIANCE)
    out = rebin(s, SpectralGrid([10.0, 12.0, 14.0])).values
    np.testing.assert_allclose(out, [1.5, 3.0, 4.5], rtol=1e-15)


# ------------------------------------------------------------------ AC4: conservation


@HYPOTHESIS
@given(
    n_coarse=st.integers(1, 40),
    k=st.sampled_from([1, 3, 5, 7, 9, 11]),
    start=st.floats(300.0, 2000.0),
    step=st.floats(0.01, 2.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_rebin_conserves_integral_on_nested_grids(
    n_coarse: int, k: int, start: float, step: float, seed: int
) -> None:
    """WP-1.1 AC4: rebin conserves the integral to 1e-10 relative on nested grids.

    Fine grid: step h; coarse grid: step k·h over the same span, k odd, so every coarse bin
    edge is a fine bin edge. Oracle: scipy-free sum of the source over its bins, computed
    via integrate (trapezoid weights); conservation is an identity of the scheme, so any
    error is rounding. 1e-10 is the AC's bound (observed ~1e-15).
    """
    fine = SpectralGrid(start + step * np.arange(n_coarse * k + 1))
    coarse = SpectralGrid(start + k * step * np.arange(n_coarse + 1))
    coarse = SpectralGrid(np.concatenate((coarse.wavelength_nm[:-1], [fine.stop_nm])))
    values = np.abs(random_values(seed, (2, fine.size))) + 0.1
    s = Spectrum(fine, values, Quantity.RADIANCE)
    before = integrate(s)
    after = integrate(rebin(s, coarse))
    np.testing.assert_allclose(after, before, rtol=1e-10, atol=0)


@HYPOTHESIS
@given(pair=grid_pairs_same_span(), seed=st.integers(0, 2**32 - 1))
def test_rebin_conserves_integral_on_any_grid_with_the_same_span(
    pair: tuple[SpectralGrid, SpectralGrid], seed: int
) -> None:
    """WP-1.1 AC4: conservation also holds for non-nested target grids with equal span
    (bins partition the span on both sides). Positive values so relative error is meaningful;
    1e-10 relative as in the AC."""
    source, target = pair
    values = np.abs(random_values(seed, (source.size,))) + 0.1
    s = Spectrum(source, values, Quantity.RADIANCE)
    np.testing.assert_allclose(integrate(rebin(s, target)), integrate(s), rtol=1e-10, atol=0)


@HYPOTHESIS
@given(
    source=grids(min_size=4),
    a=st.floats(0.0, 0.45),
    b=st.floats(0.55, 1.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_rebin_onto_a_sub_span_integrates_the_source_histogram(
    source: SpectralGrid, a: float, b: float, seed: int
) -> None:
    """WP-1.1 AC4: for a target strictly inside the source span, sum F_j W_j equals the
    integral of the source bin histogram over the target span (independent loop over bins).
    Tolerance 1e-10 relative."""
    lo = source.start_nm + a * (source.stop_nm - source.start_nm)
    hi = source.start_nm + b * (source.stop_nm - source.start_nm)
    target = SpectralGrid(np.linspace(lo, hi, 7))
    values = np.abs(random_values(seed, (source.size,))) + 0.1
    s = Spectrum(source, values, Quantity.RADIANCE)
    edges = source.bin_edges_nm
    expected = sum(
        v * max(0.0, min(hi, edges[i + 1]) - max(lo, edges[i])) for i, v in enumerate(values)
    )
    assert integrate(rebin(s, target)) == pytest.approx(expected, rel=1e-10, abs=0)


@HYPOTHESIS
@given(source=grids(), seed=st.integers(0, 2**32 - 1))
def test_rebin_onto_its_own_grid_is_the_identity(source: SpectralGrid, seed: int) -> None:
    """WP-1.1 AC3: each target bin is exactly one source bin. Tolerance 2 eps relative
    (v·w/w)."""
    values = random_values(seed, (3, source.size))
    out = rebin(Spectrum(source, values, Quantity.RADIANCE), source).values
    np.testing.assert_allclose(out, values, rtol=2 * EPS, atol=0)


def test_rebin_is_idempotent_on_nested_coarsening() -> None:
    """WP-1.1 AC3: rebinning fine -> medium -> coarse equals fine -> coarse when the bins
    nest (bin averages of bin averages). Tolerance 1e-13 relative: rounding."""
    fine = SpectralGrid.regular(400, 490, 1)  # 91 points
    medium = SpectralGrid.regular(400, 490, 3)  # edges every 3 nm at x.5: nested in fine
    coarse = SpectralGrid.regular(400, 490, 9)  # nested in medium (9 = 3 * 3)
    values = np.sin(fine.wavelength_nm / 7.0) + 2.0
    s = Spectrum(fine, values, Quantity.RADIANCE)
    np.testing.assert_allclose(
        rebin(rebin(s, medium), coarse).values, rebin(s, coarse).values, rtol=1e-13
    )


# ------------------------------------------------------------------ the two methods differ


def gaussian_line(wl: np.ndarray, centre: float, sigma: float, depth: float) -> np.ndarray:
    return 1.0 - depth * np.exp(-0.5 * ((wl - centre) / sigma) ** 2)


def test_rebin_returns_bin_averages_of_a_narrow_absorption_line() -> None:
    """WP-1.1 AC3: rebin of a 0.1 nm-sampled absorption line to a 10 nm grid matches the
    analytic bin average (scipy quad of the continuous line, an independent oracle).

    Line: depth 0.8, sigma 2 nm at 551.3 nm. Error of the source histogram (midpoint rule) is
    ~h^2 f''/24 ≈ 0.01 * 0.2 / 24 ≈ 1e-4 per unit, so tolerance 2e-4 absolute.
    """
    fine = SpectralGrid.regular(500.0, 600.0, 0.1)
    coarse = SpectralGrid.regular(500.0, 600.0, 10.0)
    s = Spectrum(fine, gaussian_line(fine.wavelength_nm, 551.3, 2.0, 0.8), Quantity.TRANSMITTANCE)
    out = rebin(s, coarse).values
    edges = coarse.bin_edges_nm
    expected = [
        quad(lambda x: gaussian_line(np.array(x), 551.3, 2.0, 0.8), lo, hi, points=[551.3])[0]
        / (hi - lo)
        for lo, hi in itertools.pairwise(edges)
    ]
    np.testing.assert_allclose(out, expected, rtol=0, atol=2e-4)
    # interpolate samples the line at 550 nm instead: far from the 10 nm bin average.
    sampled = interpolate(s, coarse).values
    assert abs(sampled[5] - expected[5]) > 0.1


def test_interpolate_and_rebin_give_different_answers_where_it_matters() -> None:
    """WP-1.1 AC3: on a curved spectrum rebin averages and interpolate samples.

    f = λ^2 on a fine grid moved to a coarse grid: interpolate returns ~λ^2 at the centre,
    rebin returns the bin mean λ^2 + w^2/12 (closed form for a centred bin of width w).
    Tolerance 1e-6 relative: piecewise-constant source error ~h^2/12 on h = 0.01.
    """
    fine = SpectralGrid.regular(10.0, 20.0, 0.01)
    coarse = SpectralGrid.regular(10.0, 20.0, 2.0)
    s = Spectrum(fine, fine.wavelength_nm**2, Quantity.RADIANCE)
    centres = coarse.wavelength_nm[1:-1]  # interior bins are centred, width 2
    np.testing.assert_allclose(interpolate(s, coarse).values[1:-1], centres**2, rtol=1e-12)
    np.testing.assert_allclose(rebin(s, coarse).values[1:-1], centres**2 + 4.0 / 12.0, rtol=1e-6)


# ------------------------------------------------------------------ AC3: out of range


def test_out_of_range_targets_are_nan_never_extrapolated() -> None:
    """WP-1.1 AC3: targets outside the source span give NaN for both methods."""
    source = SpectralGrid.regular(500.0, 600.0, 1.0)
    s = Spectrum(source, np.linspace(1.0, 2.0, source.size), Quantity.REFLECTANCE)
    target = SpectralGrid([400.0, 499.999, 500.0, 550.0, 600.0, 600.001, 700.0])
    out = interpolate(s, target).values
    assert np.isnan(out[[0, 1, 5, 6]]).all()
    np.testing.assert_allclose(out[[2, 3, 4]], [1.0, 1.5, 2.0], rtol=1e-14)
    # rebin: bins [400, 449.9995], ..., the bin of 500 is [499.9995, 525] -> starts outside.
    out = rebin(s, target).values
    assert np.isnan(out[[0, 1, 2, 4, 5, 6]]).all()
    assert np.isfinite(out[3])


def test_rebin_target_bin_partially_outside_is_nan() -> None:
    """WP-1.1 AC3: a target bin overlapping the source span only partly is NaN; one ending
    exactly at the span end is defined."""
    source = SpectralGrid.regular(500.0, 600.0, 1.0)
    s = Spectrum(source, np.ones(source.size), Quantity.RADIANCE)
    exact = rebin(s, SpectralGrid([500.0, 550.0, 600.0])).values
    np.testing.assert_allclose(exact, [1.0, 1.0, 1.0], rtol=1e-15)
    partial = rebin(s, SpectralGrid([490.0, 560.0, 600.0])).values
    assert np.isnan(partial[0])  # bin [490, 525]
    np.testing.assert_allclose(partial[1:], [1.0, 1.0], rtol=1e-15)


def test_disjoint_target_raises_instead_of_all_nan() -> None:
    """WP-1.1 AC3: a target grid with no overlap at all (micrometres passed as nanometres)
    raises GridMismatchError for both methods and both entry points, with the message of
    each method's own rule."""
    source = SpectralGrid.regular(500.0, 600.0, 1.0)
    s = Spectrum(source, np.ones(source.size), Quantity.RADIANCE)
    for far in (SpectralGrid([0.4, 2.5]), SpectralGrid([1000.0, 2000.0])):
        with pytest.raises(GridMismatchError, match="share no wavelength"):
            interpolate(s, far)
        with pytest.raises(GridMismatchError, match="positive width"):
            rebin(s, far)
        with pytest.raises(GridMismatchError, match=r"share no wavelength.*micrometres"):
            interpolate_array(s.values, source, far)
        with pytest.raises(GridMismatchError, match=r"positive width.*micrometres"):
            rebin_array(s.values, source, far)


def test_grids_touching_at_one_point_follow_each_methods_rule() -> None:
    """WP-1.1c item 7: interpolate evaluates a target that shares exactly one point (the end
    node) with the source: that point gets its value and the rest is NaN, nothing raises.
    rebin needs target bins inside the source with positive overlap, so touching spans
    raise. Both at the source's upper and lower end, for both entry points."""
    source = SpectralGrid.regular(500.0, 600.0, 1.0)
    values = np.linspace(1.0, 2.0, source.size)  # f(500) = 1, f(600) = 2
    s = Spectrum(source, values, Quantity.REFLECTANCE)
    above = SpectralGrid([600.0, 700.0])
    below = SpectralGrid([400.0, 500.0])
    for target, shared_value, shared_index in ((above, 2.0, 0), (below, 1.0, 1)):
        for result in (
            interpolate(s, target).values,
            interpolate_array(values, source, target),
        ):
            assert result[shared_index] == pytest.approx(shared_value, rel=1e-15, abs=0)
            assert np.isnan(result[1 - shared_index])
        with pytest.raises(GridMismatchError, match="positive width"):
            rebin(s, target)
        with pytest.raises(GridMismatchError, match="positive width"):
            rebin_array(values, source, target)


def test_positive_overlap_without_a_complete_bin_is_all_nan_not_an_error() -> None:
    """WP-1.1c item 7: rebin raises only for spans that do not overlap with positive width.
    Target [550, 700] overlaps [500, 600] over 50 nm, but its bins [550, 625] and [625, 700]
    are not inside the source, so the result is NaN without an exception."""
    source = SpectralGrid.regular(500.0, 600.0, 1.0)
    s = Spectrum(source, np.ones(source.size), Quantity.RADIANCE)
    assert np.isnan(rebin(s, SpectralGrid([550.0, 700.0])).values).all()


def test_non_grid_arguments_raise_invalid_grid_error() -> None:
    """WP-1.1 AC3: a list or array where a SpectralGrid is needed raises InvalidGridError."""
    source = SpectralGrid.regular(500.0, 600.0, 1.0)
    s = Spectrum(source, np.ones(source.size), Quantity.RADIANCE)
    with pytest.raises(InvalidGridError, match="target grid"):
        interpolate(s, [500.0, 550.0])  # type: ignore[arg-type]
    with pytest.raises(InvalidGridError, match="source grid"):
        rebin_array(s.values, source.wavelength_nm, source)  # type: ignore[arg-type]


# ------------------------------------------------------------------ AC3: NaN rules


def test_interpolate_nan_rules() -> None:
    """WP-1.1 AC3: NaN poisons only targets that give it non-zero weight."""
    source = SpectralGrid([10.0, 20.0, 30.0, 40.0])
    s = Spectrum(source, [1.0, np.nan, 3.0, 4.0], Quantity.REFLECTANCE)
    target = SpectralGrid([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    out = interpolate(s, target).values
    # 10 and 30 sit on finite samples next to the NaN: unaffected.
    assert out[0] == 1.0
    assert out[4] == 3.0
    # 15, 20, 25 give the NaN sample positive weight.
    assert np.isnan(out[[1, 2, 3]]).all()
    assert out[5] == pytest.approx(3.5, rel=1e-15, abs=0)


def test_rebin_nan_rules() -> None:
    """WP-1.1 AC3: NaN poisons a target bin only if its source bin overlaps it by a positive
    length; touching at an edge does not count."""
    source = SpectralGrid([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0])
    values = np.array([1.0, 1.0, 1.0, np.nan, 1.0, 1.0, 1.0])  # NaN bin is [12.5, 13.5]
    s = Spectrum(source, values, Quantity.RADIANCE)
    # Target 10, 15, 16 has bins [10, 12.5], [12.5, 15.5], [15.5, 16]: the first only touches
    # the NaN bin at 12.5, the second contains it.
    out = rebin(s, SpectralGrid([10.0, 15.0, 16.0])).values
    assert out[0] == pytest.approx(1.0, rel=1e-15, abs=0)
    assert np.isnan(out[1])
    assert out[2] == pytest.approx(1.0, rel=1e-15, abs=0)
    # Target 10, 15.2, 16 has first bin [10, 12.6]: overlaps the NaN bin by 0.1 nm -> NaN.
    out = rebin(s, SpectralGrid([10.0, 15.2, 16.0])).values
    assert np.isnan(out[0])
    assert np.isnan(out[1])
    assert out[2] == pytest.approx(1.0, rel=1e-15, abs=0)


def test_resampling_keeps_quantity_and_leading_shape() -> None:
    """WP-1.1 AC3: the result is a spectrum on the target grid with the same quantity."""
    source = SpectralGrid.regular(400, 500, 1)
    target = SpectralGrid.regular(400, 500, 5)
    s = Spectrum(source, np.ones((2, 3, source.size)), Quantity.EMISSIVITY)
    for method in (interpolate, rebin):
        out = method(s, target)
        assert out.grid == target
        assert out.quantity is Quantity.EMISSIVITY
        assert out.shape == (2, 3, target.size)


def test_empty_leading_axis() -> None:
    """WP-1.1 AC3: a (0, n) stack resamples to (0, m)."""
    source = SpectralGrid.regular(400, 500, 1)
    target = SpectralGrid.regular(400, 500, 5)
    s = Spectrum(source, np.ones((0, source.size)), Quantity.RADIANCE)
    assert interpolate(s, target).shape == (0, target.size)
    assert rebin(s, target).shape == (0, target.size)


# ------------------------------------------------------------------ invariants


@HYPOTHESIS
@given(pair=grid_pairs_same_span(), seed=st.integers(0, 2**32 - 1))
def test_broadcasting_equals_looping_over_leading_axes(
    pair: tuple[SpectralGrid, SpectralGrid], seed: int
) -> None:
    """WP-1.1 AC4: resampling a (2, 3, n) stack equals resampling each row (bit-exact:
    the same sums in the same order)."""
    source, target = pair
    values = random_values(seed, (2, 3, source.size))
    for method in (interpolate, rebin):
        stacked = method(Spectrum(source, values, Quantity.RADIANCE), target).values
        for i in range(2):
            for j in range(3):
                row = method(Spectrum(source, values[i, j], Quantity.RADIANCE), target).values
                np.testing.assert_array_equal(stacked[i, j], row)


@HYPOTHESIS
@given(pair=grid_pairs_same_span(), seed=st.integers(0, 2**32 - 1))
def test_results_do_not_depend_on_dtype_or_memory_order(
    pair: tuple[SpectralGrid, SpectralGrid], seed: int
) -> None:
    """WP-1.1 AC4: float32 and int inputs equal their float64 conversion; C and Fortran
    order give identical results (bit-exact)."""
    source, target = pair
    rng = np.random.default_rng(seed)
    as_int = rng.integers(-1000, 1000, (4, source.size))
    as_f32 = rng.uniform(-1, 1, (4, source.size)).astype(np.float32)
    as_f64 = np.asfortranarray(rng.uniform(-1, 1, (4, source.size)))
    for method in (interpolate, rebin):
        pairs = [
            (as_int, as_int.astype(np.float64)),
            (as_f32, as_f32.astype(np.float64)),
            (as_f64, np.ascontiguousarray(as_f64)),
        ]
        for given_values, reference in pairs:
            got = method(Spectrum(source, given_values, Quantity.RADIANCE), target).values
            want = method(Spectrum(source, reference, Quantity.RADIANCE), target).values
            np.testing.assert_array_equal(got, want)


@HYPOTHESIS
@given(pair=grid_pairs_same_span(), seed=st.integers(0, 2**32 - 1))
def test_results_are_bounded_by_the_source_range(
    pair: tuple[SpectralGrid, SpectralGrid], seed: int
) -> None:
    """WP-1.1 AC3: both methods are convex combinations, so outputs lie within the source's
    min and max (to 4 eps relative rounding)."""
    source, target = pair
    values = random_values(seed, (source.size,))
    s = Spectrum(source, values, Quantity.RADIANCE)
    slack = 4 * EPS * np.abs(values).max() * target.size
    for method in (interpolate, rebin):
        out = method(s, target).values
        assert np.all(out >= values.min() - slack)
        assert np.all(out <= values.max() + slack)


def test_rebin_end_bins_are_half_bins() -> None:
    """WP-1.1 AC3: the documented end-bin bias: on f = λ the first target value averages
    [λ_0, λ_0 + step/2], i.e. it equals λ_0 + step/4 (closed form)."""
    fine = SpectralGrid.regular(400.0, 500.0, 0.5)
    coarse = SpectralGrid.regular(400.0, 500.0, 10.0)
    s = Spectrum(fine, fine.wavelength_nm, Quantity.RADIANCE)
    out = rebin(s, coarse).values
    # Source bins on a 0.5 nm grid are centred on their samples except the half end bins,
    # so the histogram of f = λ has exact mean over [400, 405] of ~402.5; allow 0.5 nm/8.
    assert out[0] == pytest.approx(402.5, abs=0.0625)
    assert out[-1] == pytest.approx(497.5, abs=0.0625)
    assert math.isclose(out[5], 450.0, rel_tol=1e-12)


# ------------------------------------------------------------------ array-level resampling


@HYPOTHESIS
@given(pair=grid_pairs_same_span(), seed=st.integers(0, 2**32 - 1))
def test_array_functions_equal_the_spectrum_functions(
    pair: tuple[SpectralGrid, SpectralGrid], seed: int
) -> None:
    """WP-1.1 AC3 (item 12): interpolate_array and rebin_array give bit-identical results to
    the Spectrum versions, for float32, int, Fortran-ordered and NaN-containing input."""
    source, target = pair
    rng = np.random.default_rng(seed)
    values = rng.uniform(-5.0, 5.0, (3, 2, source.size))
    values[0, 1, rng.integers(0, source.size)] = np.nan
    inputs = [
        values,
        np.asfortranarray(values),
        values.astype(np.float32),
        rng.integers(-100, 100, (2, source.size)),
    ]
    for array in inputs:
        for spectrum_method, array_method in (
            (interpolate, interpolate_array),
            (rebin, rebin_array),
        ):
            expected = spectrum_method(
                Spectrum(source, np.asarray(array, dtype=np.float64), Quantity.RADIANCE), target
            ).values
            got = array_method(array, source, target)
            assert got.dtype == np.float64
            np.testing.assert_array_equal(got, expected)


def test_array_functions_work_in_bounded_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.1 AC3 (item 12): forcing many tiny chunks changes nothing (bit-exact)."""
    source = SpectralGrid.regular(400.0, 700.0, 1.0)
    target = SpectralGrid.regular(400.0, 700.0, 10.0)
    values = np.random.default_rng(7).uniform(0, 1, (17, 5, source.size))
    whole = rebin_array(values, source, target)
    monkeypatch.setattr(_arrays, "CHUNK_BYTES", 3 * source.size * 8)
    np.testing.assert_array_equal(rebin_array(values, source, target), whole)
    np.testing.assert_array_equal(
        interpolate_array(values, source, target),
        interpolate(Spectrum(source, values, Quantity.RADIANCE), target).values,
    )


def test_array_functions_treat_masked_elements_as_missing() -> None:
    """WP-1.1 AC3 (item 5): a masked element is NaN for the NaN rule, never its fill value.

    The masked sample sits at 425 nm with the fill value -9999. Targets are every 10 nm
    (all on source nodes, so interpolation never gives 425 nm any weight) plus 425.5 nm,
    strictly between the nodes 425 and 426, which does weight the masked sample (0.5)."""
    source = SpectralGrid.regular(400.0, 500.0, 1.0)
    target = SpectralGrid.regular(400.0, 500.0, 10.0)
    data = np.ones(source.size)
    data[25] = -9999.0
    masked = np.ma.masked_array(data, mask=np.arange(source.size) == 25)
    for method in (interpolate_array, rebin_array):
        out = method(masked, source, target)
        assert not (out < 0).any()
    # interpolation between nodes next to the masked sample: NaN with the mask, a large
    # negative number (0.5 * -9999 + 0.5 = -4999) if the mask were dropped.
    between = SpectralGrid([420.0, 425.5, 430.0])
    with_mask = interpolate_array(masked, source, between)
    assert np.isnan(with_mask[1])
    np.testing.assert_array_equal(with_mask[[0, 2]], [1.0, 1.0])
    dropped = interpolate_array(data, source, between)
    assert dropped[1] == pytest.approx(0.5 * -9999.0 + 0.5, rel=1e-12, abs=0)
    assert dropped[1] < -1000.0
    out = rebin_array(masked, source, target)
    # 425 nm lies in the target bins [415, 425] and [425, 435] (its own bin straddles 425).
    assert np.isnan(out[2])
    assert np.isnan(out[3])
    assert np.isfinite(out[[0, 1, 4]]).all()
    s = Spectrum(source, masked, Quantity.RADIANCE)
    np.testing.assert_array_equal(rebin(s, target).values, out)
    np.testing.assert_array_equal(interpolate(s, between).values, with_mask)


def test_array_functions_reject_bad_values() -> None:
    """WP-1.1 AC3: wrong trailing size, infinities and non-numeric data raise."""
    source = SpectralGrid.regular(400.0, 500.0, 1.0)
    target = SpectralGrid.regular(400.0, 500.0, 10.0)
    with pytest.raises(SpectrumShapeError):
        rebin_array(np.ones(source.size + 1), source, target)
    with pytest.raises(SpectrumShapeError):
        interpolate_array(1.0, source, target)
    with pytest.raises(InvalidSpectrumError, match="infinities"):
        rebin_array(np.full(source.size, np.inf), source, target)
    with pytest.raises(InvalidSpectrumError, match="real numbers"):
        interpolate_array(np.full(source.size, "x"), source, target)


# ------------------------------------------------------------------ documented limitations


def _absorption_line() -> tuple[SpectralGrid, SpectralGrid, np.ndarray]:
    """The docs section 4.3 example: depth 0.8, FWHM 1 nm at 760.3 nm, 0.1 nm grid."""
    fine = SpectralGrid.regular(700.0, 820.0, 0.1)
    coarse = SpectralGrid.regular(700.0, 820.0, 10.0)
    sigma = 1.0 / math.sqrt(8 * math.log(2))
    line = 1.0 - 0.8 * np.exp(-0.5 * ((fine.wavelength_nm - 760.3) / sigma) ** 2)
    return fine, coarse, line


def test_rebinning_does_not_commute_with_multiplication() -> None:
    """WP-1.1 AC3 (item 22): the two-way transmittance must be formed on the fine grid; the
    product of rebinned one-way values is 4.7 % low (10.7 % at air mass 3), as documented.
    Tolerance 0.05 percentage points: the documented figures are rounded to 0.1 %."""
    fine, coarse, t = _absorption_line()

    def binned(v: np.ndarray) -> float:
        return float(rebin(Spectrum(fine, v, Quantity.TRANSMITTANCE), coarse).values[6])

    for air_mass, documented in ((2, -0.047), (3, -0.107)):
        error = binned(t) ** air_mass / binned(t**air_mass) - 1.0
        assert error == pytest.approx(documented, abs=5e-4)


def test_rebin_between_similar_non_nested_grids_is_not_exact_for_lines() -> None:
    """WP-1.1 AC3 (item 22): 10 nm to 13 nm on f = 0.01 λ gives interior errors up to 0.0069
    (an apparent 0.69 nm shift), as documented; use rebin only for much coarser or nested
    targets. Tolerance 1e-6: rounding of the documented value."""
    source = SpectralGrid.regular(400.0, 920.0, 10.0)
    target = SpectralGrid.regular(400.0, 920.0, 13.0)
    out = rebin(Spectrum(source, 0.01 * source.wavelength_nm, Quantity.REFLECTANCE), target)
    error = np.abs(out.values - 0.01 * target.wavelength_nm)[1:-1]
    assert float(error.max()) == pytest.approx(0.0069231, abs=1e-6)


def test_end_bin_remedy_widen_the_target_and_drop_its_ends() -> None:
    """WP-1.1 AC3 (item 22): the end values of a rebinned sloped spectrum are biased by a
    quarter step times the slope; a target one step wider at each end, with its end samples
    dropped, gives unbiased values at the wanted wavelengths (exact for linear f on nested
    uniform grids, 1e-10 relative)."""
    fine = SpectralGrid.regular(380.0, 520.0, 0.5)
    s = Spectrum(fine, fine.wavelength_nm.copy(), Quantity.RADIANCE)
    wanted = SpectralGrid.regular(400.0, 500.0, 10.0)
    biased = rebin(s, wanted).values
    assert biased[0] - 400.0 == pytest.approx(10.0 / 4, abs=0.0625)
    widened = SpectralGrid.regular(390.0, 510.0, 10.0)
    fixed = rebin(s, widened).values[1:-1]
    np.testing.assert_allclose(fixed, wanted.wavelength_nm, rtol=1e-10)


def test_a_gap_left_out_of_a_grid_is_bridged_linearly() -> None:
    """WP-1.1 AC3 (item 22): samples missing from the grid (rather than stored as NaN) are
    bridged by a straight line without warning, so gaps must be stored as NaN."""
    with_gap = SpectralGrid([1300.0, 1350.0, 1500.0, 1550.0])  # 1350-1500 not measured
    s = Spectrum(with_gap, [0.4, 0.4, 0.2, 0.2], Quantity.REFLECTANCE)
    bridged = interpolate(s, SpectralGrid([1300.0, 1425.0, 1550.0])).values
    assert bridged[1] == pytest.approx(0.3, rel=1e-14, abs=0)
    stored = SpectralGrid.regular(1300.0, 1550.0, 50.0)
    nan_gap = Spectrum(stored, [0.4, 0.4, np.nan, np.nan, 0.2, 0.2], Quantity.REFLECTANCE)
    assert np.isnan(interpolate(nan_gap, SpectralGrid([1300.0, 1425.0, 1550.0])).values[1])
