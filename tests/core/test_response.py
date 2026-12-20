"""Tests for orss.core.response: spectral responses and BandSet (WP-1.1 AC5, AC6, AC7)."""

import math
import pickle

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad, trapezoid
from scipy.special import erf

from orss.core import (
    DEFAULT_TRUNCATION_SIGMA,
    FWHM_PER_SIGMA,
    BandSet,
    GaussianResponse,
    Quantity,
    SpectralGrid,
    SpectralResponse,
    Spectrum,
    TabulatedResponse,
)
from orss.errors import (
    GridMismatchError,
    InvalidResponseError,
    InvalidSpectrumError,
    ResponseOutsideGridError,
    ResponseUndersampledError,
    SpectrumShapeError,
)

HYPOTHESIS = settings(max_examples=50, deadline=None, database=None, derandomize=True)
EPS = np.finfo(np.float64).eps
# Independent of the implementation: sigma from FWHM by the textbook relation.
SQRT_8_LN2 = math.sqrt(8.0 * math.log(2.0))

GRID_1NM = SpectralGrid.regular(400.0, 2500.0, 1.0)
GRID_01NM = SpectralGrid.regular(400.0, 2500.0, 0.1)


def radiance(grid: SpectralGrid, values: np.ndarray) -> Spectrum:
    return Spectrum(grid, values, Quantity.RADIANCE)


# ------------------------------------------------------------------ AC5: Gaussian


def test_fwhm_sigma_relation() -> None:
    """WP-1.1 AC5: sigma = FWHM / (2 sqrt(2 ln 2)) and R(c ± FWHM/2) = 1/2 exactly (to rounding)."""
    assert pytest.approx(2.3548200450309493, rel=1e-15, abs=0) == FWHM_PER_SIGMA
    r = GaussianResponse(1000.0, 12.0)
    assert r.sigma_nm == pytest.approx(12.0 / SQRT_8_LN2, rel=1e-15, abs=0)
    np.testing.assert_allclose(r.evaluate([994.0, 1006.0]), [0.5, 0.5], rtol=4 * EPS)
    assert r.evaluate(1000.0) == 1.0
    assert r.centroid_nm == 1000.0
    assert r.fwhm_nm == 12.0


def test_gaussian_truncation_and_support() -> None:
    """WP-1.1 AC5: R is zero beyond ± k sigma and the support is [c - k sigma, c + k sigma]."""
    r = GaussianResponse(1000.0, 10.0)
    assert r.truncation_sigma == DEFAULT_TRUNCATION_SIGMA == 6.0
    half = 6.0 * 10.0 / SQRT_8_LN2
    lo, hi = r.support_nm
    assert lo == pytest.approx(1000.0 - half, rel=1e-15, abs=0)
    assert hi == pytest.approx(1000.0 + half, rel=1e-15, abs=0)
    inside = r.evaluate([lo + 1e-9, hi - 1e-9])
    np.testing.assert_allclose(inside, math.exp(-18.0), rtol=1e-6)
    np.testing.assert_array_equal(r.evaluate([lo - 1e-9, hi + 1e-9, 0.0, 1e6]), 0.0)


def test_gaussian_integral_matches_quad() -> None:
    """WP-1.1 AC5: the exact integral used for coverage equals scipy quad of evaluate().
    Tolerance 1e-10 relative: quad's default accuracy on a smooth integrand."""
    r = GaussianResponse(800.0, 7.0, truncation_sigma=4.0)
    breaks = [r.support_nm[0], 800.0, r.support_nm[1]]  # the truncation edges are jumps
    for lo, hi in [(0.0, 2000.0), (790.0, 805.0), (800.0, 900.0), (700.0, 795.0)]:
        points = [p for p in breaks if lo < p < hi]
        expected = quad(lambda x: float(r.evaluate(x)), lo, hi, points=points, limit=200)[0]
        assert r.integral_nm(lo, hi) == pytest.approx(expected, rel=1e-10, abs=0)
    assert r.integral_nm(900.0, 1000.0) == 0.0
    assert r.integral_nm(805.0, 790.0) == 0.0


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((500.0, 0.0), "fwhm_nm"),
        ((500.0, -1.0), "fwhm_nm"),
        ((500.0, math.nan), "fwhm_nm"),
        ((500.0, math.inf), "fwhm_nm"),
        ((math.nan, 10.0), "centre_nm"),
        ((math.inf, 10.0), "centre_nm"),
        ((500.0, 10.0, 2.9), "truncation_sigma"),
        ((500.0, 10.0, math.inf), "truncation_sigma"),
        ((500.0, 10.0, math.nan), "truncation_sigma"),
        (("500", 10.0), "real number"),
        ((500.0, True), "real number"),
        ((500.0, None), "real number"),
        ((500.0, 10.0, "6"), "real number"),
    ],
)
def test_invalid_gaussian_raises(args: tuple[object, ...], match: str) -> None:
    """WP-1.1 AC5: FWHM zero or negative, non-finite or non-numeric arguments raise."""
    with pytest.raises(InvalidResponseError, match=match):
        GaussianResponse(*args)  # type: ignore[arg-type]


def test_gaussian_is_an_immutable_value() -> None:
    """WP-1.1 AC5: responses compare and hash by value and cannot be changed."""
    a = GaussianResponse(500, 10)
    assert a == GaussianResponse(500.0, 10.0)
    assert hash(a) == hash(GaussianResponse(500.0, 10.0))
    assert isinstance(a.centre_nm, float)
    with pytest.raises(AttributeError):
        a.centre_nm = 1.0  # type: ignore[misc]
    assert pickle.loads(pickle.dumps(a)) == a  # noqa: S301 - our own bytes


# ------------------------------------------------------------------ AC5: tabulated


def test_tabulated_triangle_centroid_and_fwhm_closed_form() -> None:
    """WP-1.1 AC5: for a triangle with vertices a, b, c the centroid is (a + b + c) / 3 and
    the FWHM is (c - a) / 2 (half-height crossings at the side midpoints)."""
    r = TabulatedResponse.from_arrays([500.0, 510.0, 540.0], [0.0, 2.0, 0.0])
    assert r.centroid_nm == pytest.approx((500 + 510 + 540) / 3, rel=1e-15, abs=0)
    assert r.fwhm_nm == pytest.approx(20.0, rel=1e-14, abs=0)
    # Same triangle padded with zeros and finer breakpoints: same answers.
    r2 = TabulatedResponse.from_arrays(
        [480.0, 500.0, 505.0, 510.0, 525.0, 540.0, 560.0], [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0]
    )
    assert r2.centroid_nm == pytest.approx(r.centroid_nm, rel=1e-15, abs=0)
    assert r2.fwhm_nm == pytest.approx(20.0, rel=1e-14, abs=0)


def test_tabulated_boxcar_centroid_fwhm_and_integral() -> None:
    """WP-1.1 AC5: a trapezoidal 'boxcar' with 1 nm ramps: FWHM = plateau + 1, area known."""
    r = TabulatedResponse.from_arrays([600.0, 601.0, 621.0, 622.0], [0.0, 1.0, 1.0, 0.0])
    assert r.centroid_nm == pytest.approx(611.0, rel=1e-15, abs=0)
    assert r.fwhm_nm == pytest.approx(21.0, rel=1e-14, abs=0)
    assert r.integral_nm(0.0, 1e4) == pytest.approx(21.0, rel=1e-15, abs=0)
    assert r.integral_nm(600.0, 601.0) == pytest.approx(0.5, rel=1e-15, abs=0)
    assert r.integral_nm(600.5, 610.0) == pytest.approx(9.0 + 0.5 - 0.125, rel=1e-15, abs=0)
    assert r.integral_nm(700.0, 800.0) == 0.0


def test_tabulated_fwhm_is_nan_when_undefined() -> None:
    """WP-1.1 AC5: if R is still >= half maximum at a table end, FWHM is NaN."""
    assert math.isnan(TabulatedResponse.from_arrays([500, 510, 520], [1.0, 0.8, 0.0]).fwhm_nm)
    assert math.isnan(TabulatedResponse.from_arrays([500, 510, 520], [0.0, 0.8, 1.0]).fwhm_nm)


def test_tabulated_evaluate_is_linear_and_zero_outside() -> None:
    """WP-1.1 AC5: R is the piecewise-linear table inside and 0 outside."""
    r = TabulatedResponse.from_arrays([500.0, 510.0, 520.0], [0.2, 1.0, 0.4])
    np.testing.assert_allclose(
        r.evaluate([499.0, 500.0, 505.0, 515.0, 520.0, 521.0]),
        [0.0, 0.2, 0.6, 0.7, 0.4, 0.0],
        rtol=1e-15,
    )
    assert r.support_nm == (500.0, 520.0)
    np.testing.assert_array_equal(r.wavelength_nm, [500.0, 510.0, 520.0])
    np.testing.assert_array_equal(r.response, [0.2, 1.0, 0.4])


@pytest.mark.parametrize(
    ("wavelength", "values", "match"),
    [
        ([500, 510, 520], [0.0, -0.1, 1.0], ">= 0"),
        ([500, 510, 520], [0.0, np.nan, 1.0], "NaN"),
        ([500, 510, 520], [0.0, 0.0, 0.0], "positive somewhere"),
        ([500, 520, 510], [0.0, 1.0, 0.0], "strictly increasing"),
        ([500, 500, 510], [0.0, 1.0, 0.0], "strictly increasing"),
        ([500], [1.0], "at least 2"),
        ([500, 510, 520], [0.0, 1.0], "shape"),
        ([500, 510, 520], [0.0, np.inf, 1.0], "infinities"),
    ],
)
def test_invalid_tabulated_raises(wavelength: list[float], values: list[float], match: str) -> None:
    """WP-1.1 AC5: negative, NaN, all-zero or ill-gridded tables raise InvalidResponseError."""
    with pytest.raises(InvalidResponseError, match=match):
        TabulatedResponse.from_arrays(wavelength, values)


def test_tabulated_needs_a_1d_response_spectrum() -> None:
    """WP-1.1 AC5: the wrapped spectrum must be 1-D with quantity 'response'."""
    grid = SpectralGrid([500.0, 510.0])
    with pytest.raises(InvalidResponseError, match="quantity 'response'"):
        TabulatedResponse(Spectrum(grid, [0.0, 1.0], Quantity.REFLECTANCE))
    with pytest.raises(InvalidResponseError, match="1-D"):
        TabulatedResponse(Spectrum(grid, [[0.0, 1.0]], Quantity.RESPONSE))
    with pytest.raises(InvalidResponseError, match="must be a Spectrum"):
        TabulatedResponse([0.0, 1.0])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("table_offset_nm", "band_rtol"),
    [
        # Table nodes include every 1 nm grid node: R is sampled identically, so band values
        # differ only by the truncation ends (weights ~R(6 sigma) = 1.5e-8): rtol 1e-7.
        (0.0, 1e-7),
        # Table nodes offset by 0.02 nm: linear interpolation of the table onto the grid has a
        # mean bias of -h^2 R''/12, relative ~h^2/(12 sigma^2) = 0.05^2/(12 * 6.37^2) = 5e-6.
        # rtol 2e-5 (4x that estimate).
        (0.02, 2e-5),
    ],
)
def test_tabulated_copy_of_gaussian_matches_analytic(
    table_offset_nm: float, band_rtol: float
) -> None:
    """WP-1.1 AC7: a Gaussian tabulated every 0.05 nm has the analytic centroid and FWHM, and
    gives the same band averages as the analytic response.

    Tolerances: centroid 1e-6 nm (an offset table is asymmetric only in its last interval,
    where R ~ 1.5e-8); FWHM 1e-4 relative (linear interpolation of the half-maximum
    crossing: error ~ h^2 |R''| / (8 |R'|) ~ 2e-5 nm on h = 0.05 nm, sigma = 6.4 nm).
    """
    centre, fwhm = 1500.0, 15.0
    sigma = fwhm / SQRT_8_LN2
    half_count = math.ceil(6 * sigma / 0.05)
    wl = centre + table_offset_nm + 0.05 * np.arange(-half_count, half_count + 1)
    table = TabulatedResponse.from_arrays(wl, np.exp(-0.5 * ((wl - centre) / sigma) ** 2))
    analytic = GaussianResponse(centre, fwhm)
    assert table.centroid_nm == pytest.approx(centre, abs=1e-6)
    assert table.fwhm_nm == pytest.approx(fwhm, rel=1e-4, abs=0)
    wl_grid = GRID_1NM.wavelength_nm
    spectra = np.stack(
        [
            np.ones_like(wl_grid),
            1.0 + 1e-3 * wl_grid,
            np.exp(-0.5 * ((wl_grid - 1503.0) / 8.0) ** 2),
            np.sin(wl_grid / 9.0) + 2.0,
        ]
    )
    np.testing.assert_allclose(
        BandSet([table], GRID_1NM).apply(spectra),
        BandSet([analytic], GRID_1NM).apply(spectra),
        rtol=band_rtol,
    )


# ------------------------------------------------------------------ AC7: closed forms


@HYPOTHESIS
@given(
    centre=st.floats(510.0, 2390.0),  # keeps the ±6 sigma support on the grid
    fwhm=st.floats(3.0, 40.0),
    slope=st.floats(-1.0, 1.0),
    offset=st.floats(0.5, 2.0),
)
def test_symmetric_gaussian_on_linear_spectrum_gives_value_at_centre(
    centre: float, fwhm: float, slope: float, offset: float
) -> None:
    """WP-1.1 AC7: a symmetric response on a linear spectrum returns the value at its centre,
    for any centre (on or between nodes) on a uniform 1 nm grid.

    Tolerance 1e-9 relative to the spectrum's scale. Error sources: the trapezoid rule is
    spectrally accurate for a Gaussian with h <= FWHM/3, and the hard ±6 sigma truncation drops
    asymmetric end weights of ~R(6 sigma)·h ≈ 1.5e-8 h, shifting the centroid by < 1e-8 h nm.
    """
    r = GaussianResponse(centre, fwhm)
    wl = GRID_1NM.wavelength_nm
    scale = 1000.0 * offset
    value = r.band_average(radiance(GRID_1NM, scale + slope * (wl - 1000.0)))
    expected = scale + slope * (centre - 1000.0)
    assert abs(value - expected) <= 1e-9 * scale


def test_symmetric_tabulated_on_linear_spectrum_is_exact() -> None:
    """WP-1.1 AC7: a symmetric triangle with vertices on grid nodes returns exactly the value
    at its centre (to rounding: 64 eps relative)."""
    r = TabulatedResponse.from_arrays([700.0, 715.0, 730.0], [0.0, 1.0, 0.0])
    wl = GRID_1NM.wavelength_nm
    value = r.band_average(radiance(GRID_1NM, 2.0 + 0.003 * wl))
    assert value == pytest.approx(2.0 + 0.003 * 715.0, rel=64 * EPS, abs=0)


@HYPOTHESIS
@given(
    steps=st.lists(st.floats(0.05, 30.0), min_size=1, max_size=30),
    seed=st.integers(0, 2**32 - 1),
)
def test_band_average_is_exact_trapezoid_on_non_uniform_grids(
    steps: list[float], seed: int
) -> None:
    """WP-1.1 AC5: with R = 1 over the whole grid, L·R is piecewise linear on the grid, so the
    band average must equal the exact integral of the interpolant over the span divided by
    the span (scipy's trapezoid, an independent implementation), on any non-uniform grid.
    Tolerance: 1e-12 relative (summation order and width rounding)."""
    wl = 600.0 + np.concatenate(([0.0], np.cumsum(steps)))
    grid = SpectralGrid(wl)
    boxcar = TabulatedResponse.from_arrays(wl, np.ones(wl.size))
    values = np.random.default_rng(seed).uniform(0.5, 2.0, wl.size)
    expected = trapezoid(values, wl) / (wl[-1] - wl[0])
    assert boxcar.band_average(radiance(grid, values)) == pytest.approx(expected, rel=1e-12, abs=0)
    assert boxcar.coverage(grid) == 1.0


@pytest.mark.parametrize("centre", [550.0, 550.03, 1234.567, 2000.01])
@pytest.mark.parametrize("fwhm", [1.0, 5.0, 10.0, 30.0])
@pytest.mark.parametrize(("offset_sigmas", "line_sigma"), [(0.0, 0.5), (1.0, 2.0), (-2.0, 10.0)])
def test_gaussian_response_on_gaussian_line_matches_analytic_convolution(
    centre: float, fwhm: float, offset_sigmas: float, line_sigma: float
) -> None:
    """WP-1.1 AC7: Gaussian response on a Gaussian line on a 0.1 nm grid, 1e-6 relative.

    Oracle: ∫ L R / ∫ R with L = exp(-(λ-mu)^2/(2 s^2)), R of width sigma, is
        s / sqrt(s^2 + sigma^2) · exp(-(c - mu)^2 / (2 (s^2 + sigma^2)))
    (Gaussian convolution, closed form). The tolerance is the AC's; the observed error
    (~6e-9) is dominated by the response's ±6 sigma truncation, erfc(6/√2) ≈ 2e-9.
    """
    sigma = fwhm / SQRT_8_LN2
    total = math.sqrt(line_sigma**2 + sigma**2)
    mu = centre + offset_sigmas * total
    wl = GRID_01NM.wavelength_nm
    line = np.exp(-0.5 * ((wl - mu) / line_sigma) ** 2)
    expected = line_sigma / total * math.exp(-((centre - mu) ** 2) / (2 * total**2))
    got = GaussianResponse(centre, fwhm).band_average(radiance(GRID_01NM, line))
    assert got == pytest.approx(expected, rel=1e-6, abs=0)


# ------------------------------------------------------------------ AC5: coverage


def test_partial_overlap_is_truncated_renormalised_and_reported() -> None:
    """WP-1.1 AC5: a response sticking out of the grid is cut at the grid end, renormalised,
    and its coverage (fraction of its integral inside) is reported.

    Oracle for coverage: the Gaussian CDF via scipy.special.erf (truncated at ±6 sigma).
    """
    grid = SpectralGrid.regular(400.0, 1000.0, 0.5)
    r = GaussianResponse(1001.0, 20.0)
    sigma = 20.0 / SQRT_8_LN2
    z = (1000.0 - 1001.0) / (sigma * math.sqrt(2))
    expected = (erf(z) + erf(6 / math.sqrt(2))) / (2 * erf(6 / math.sqrt(2)))
    assert r.coverage(grid) == pytest.approx(expected, rel=1e-12, abs=0)
    weights = r.weights(grid)
    assert weights.sum() == pytest.approx(1.0, rel=1e-14, abs=0)
    # The band's effective centre on this grid moves inside the grid.
    bands = BandSet([r], grid)
    assert bands.centroid_nm[0] < 1000.0
    assert bands.coverage[0] == pytest.approx(expected, rel=1e-12, abs=0)
    assert GaussianResponse(700.0, 20.0).coverage(grid) == 1.0


def test_tabulated_coverage_matches_quad() -> None:
    """WP-1.1 AC5: tabulated coverage equals the fraction from quad on the interpolant
    (1e-9 relative: quad accuracy on a piecewise-linear integrand with given breakpoints)."""
    wl = [990.0, 995.0, 1005.0, 1012.0]
    resp = [0.0, 1.0, 0.7, 0.0]
    r = TabulatedResponse.from_arrays(wl, resp)
    grid = SpectralGrid.regular(900.0, 1000.0, 1.0)
    inside = quad(lambda x: np.interp(x, wl, resp), 990.0, 1000.0, points=[995.0])[0]
    total = quad(lambda x: np.interp(x, wl, resp), 990.0, 1012.0, points=[995.0, 1005.0])[0]
    assert r.coverage(grid) == pytest.approx(inside / total, rel=1e-9, abs=0)


def test_response_wholly_outside_grid_raises() -> None:
    """WP-1.1 AC5: no overlap at all raises ResponseOutsideGridError, naming the band."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    with pytest.raises(ResponseOutsideGridError, match="does not overlap"):
        GaussianResponse(1200.0, 10.0).weights(grid)
    # Touching the grid only at its end point is still outside (zero overlap).
    with pytest.raises(ResponseOutsideGridError):
        TabulatedResponse.from_arrays([1000.0, 1010.0], [1.0, 1.0]).weights(grid)
    with pytest.raises(ResponseOutsideGridError, match="band 1"):
        BandSet.from_gaussians([500.0, 1200.0], 10.0, grid)
    assert GaussianResponse(1200.0, 10.0).coverage(grid) == 0.0


def test_undersampled_response_raises() -> None:
    """WP-1.1 AC5: a response that falls between grid wavelengths raises."""
    grid = SpectralGrid.regular(400.0, 1000.0, 10.0)
    narrow = TabulatedResponse.from_arrays([501.0, 505.0, 509.0], [0.0, 1.0, 0.0])
    with pytest.raises(ResponseUndersampledError, match="finer grid"):
        narrow.weights(grid)
    with pytest.raises(ResponseUndersampledError, match="band 0"):
        BandSet([narrow], grid)


# ------------------------------------------------------------------ AC5/AC6: NaN rule


def test_band_average_nan_rules() -> None:
    """WP-1.1 AC5: NaN where the weight is zero is ignored; NaN where it is positive gives NaN."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    r = GaussianResponse(700.0, 10.0)  # support ±25.5 nm
    values = np.ones((3, grid.size))
    values[0, 100] = np.nan  # 500 nm: far outside the band
    values[1, 300] = np.nan  # 700 nm: band centre
    values[2, 300 + 25] = np.nan  # 725 nm: inside the ±6 sigma support
    out = r.band_average(radiance(grid, values))
    assert out.shape == (3,)
    assert out[0] == pytest.approx(1.0, rel=1e-14, abs=0)
    assert np.isnan(out[1])
    assert np.isnan(out[2])


def test_nan_just_beyond_the_truncation_is_ignored() -> None:
    """WP-1.1 AC5: a NaN 8 sigma from the centre, where an untruncated Gaussian would still
    be e^-32 ≈ 1e-14 (not zero), does not affect the band; with truncation_sigma = 9 it does."""
    grid = SpectralGrid.regular(400.0, 1000.0, 0.5)
    sigma = 10.0 / SQRT_8_LN2
    values = np.ones(grid.size)
    values[np.argmin(np.abs(grid.wavelength_nm - (700.0 + 8 * sigma)))] = np.nan
    spectrum = radiance(grid, values)
    assert GaussianResponse(700.0, 10.0).band_average(spectrum) == pytest.approx(
        1.0, rel=1e-14, abs=0
    )
    assert np.isnan(GaussianResponse(700.0, 10.0, truncation_sigma=9.0).band_average(spectrum))


def test_nan_at_zero_tabulated_weight_is_ignored() -> None:
    """WP-1.1 AC6: a table value of exactly 0 at a node gives zero weight there."""
    grid = SpectralGrid.regular(500.0, 520.0, 1.0)
    r = TabulatedResponse.from_arrays([505.0, 510.0, 515.0], [0.0, 1.0, 0.0])
    values = np.full(grid.size, 3.0)
    values[5] = np.nan  # 505 nm, R = 0
    values[15] = np.nan  # 515 nm, R = 0
    assert r.band_average(radiance(grid, values)) == pytest.approx(3.0, rel=1e-14, abs=0)


# ------------------------------------------------------------------ AC6: BandSet


@st.composite
def band_sets(draw: st.DrawFn) -> BandSet:
    n_bands = draw(st.integers(1, 8))
    centres = draw(st.lists(st.floats(420.0, 980.0), min_size=n_bands, max_size=n_bands))
    fwhms = draw(st.lists(st.floats(2.0, 60.0), min_size=n_bands, max_size=n_bands))
    step = draw(st.sampled_from([0.5, 1.0, 2.0]))
    return BandSet.from_gaussians(centres, fwhms, SpectralGrid.regular(400.0, 1000.0, step))


@HYPOTHESIS
@given(bands=band_sets())
def test_band_weights_are_non_negative_and_rows_sum_to_one(bands: BandSet) -> None:
    """WP-1.1 AC6: rows of the weight matrix are >= 0 and sum to 1 (to n eps)."""
    weights = bands.weights
    assert weights.shape == (bands.n_bands, bands.grid.size)
    assert np.all(weights >= 0.0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=bands.grid.size * EPS)
    assert not weights.flags.writeable


@HYPOTHESIS
@given(bands=band_sets(), seed=st.integers(0, 2**32 - 1))
def test_apply_is_one_matrix_product_and_matches_each_response(bands: BandSet, seed: int) -> None:
    """WP-1.1 AC6: apply(values) equals the dense product values @ W.T (independent NumPy
    matmul) and each response's own band_average. Tolerance 1e-13 relative: summation order."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.5, 2.0, (2, 3, bands.grid.size))
    out = bands.apply(values)
    assert out.shape == (2, 3, bands.n_bands)
    np.testing.assert_allclose(out, values @ bands.weights.T, rtol=1e-13)
    for b, response in enumerate(bands.responses):
        single = response.band_average(radiance(bands.grid, values))
        np.testing.assert_allclose(out[..., b], single, rtol=1e-13)


@HYPOTHESIS
@given(bands=band_sets(), seed=st.integers(0, 2**32 - 1))
def test_band_average_is_bounded_by_spectrum_over_support(bands: BandSet, seed: int) -> None:
    """WP-1.1 AC6: each band lies within min and max of the spectrum over its support
    (weights are a convex combination); slack 4 n eps for rounding."""
    values = np.random.default_rng(seed).uniform(-5.0, 5.0, bands.grid.size)
    out = bands.apply(values)
    weights = bands.weights
    for b in range(bands.n_bands):
        support = values[weights[b] > 0]
        slack = 4 * bands.grid.size * EPS * 5.0
        assert support.min() - slack <= out[b] <= support.max() + slack


@HYPOTHESIS
@given(bands=band_sets(), seed=st.integers(0, 2**32 - 1))
def test_band_set_invariant_to_dtype_memory_order_and_broadcasting(
    bands: BandSet, seed: int
) -> None:
    """WP-1.1 AC6: float32/int input equals its float64 conversion, Fortran equals C order,
    and a (2, 3, n) stack equals looping over rows - all bit-exact."""
    rng = np.random.default_rng(seed)
    n = bands.grid.size
    as_int = rng.integers(0, 1000, (2, 3, n))
    np.testing.assert_array_equal(bands.apply(as_int), bands.apply(as_int.astype(np.float64)))
    as_f32 = rng.uniform(0, 1, (2, 3, n)).astype(np.float32)
    np.testing.assert_array_equal(bands.apply(as_f32), bands.apply(as_f32.astype(np.float64)))
    as_f64 = rng.uniform(0, 1, (2, 3, n))
    np.testing.assert_array_equal(
        bands.apply(np.asfortranarray(as_f64)), bands.apply(np.ascontiguousarray(as_f64))
    )
    stacked = bands.apply(as_f64)
    for i in range(2):
        for j in range(3):
            np.testing.assert_array_equal(stacked[i, j], bands.apply(as_f64[i, j]))


def test_band_set_apply_shapes_and_inputs() -> None:
    """WP-1.1 AC6: 1-D, empty-leading and Spectrum inputs; wrong inputs raise specific errors."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    bands = BandSet.from_gaussians([500.0, 600.0, 700.0], [10.0, 20.0, 30.0], grid)
    assert len(bands) == bands.n_bands == 3
    assert bands.apply(np.ones(grid.size)).shape == (3,)
    assert bands.apply(np.ones((0, grid.size))).shape == (0, 3)
    np.testing.assert_allclose(
        bands.apply(Spectrum(grid, np.ones((4, grid.size)), "radiance")), 1.0, rtol=1e-14
    )
    with pytest.raises(SpectrumShapeError):
        bands.apply(np.ones(grid.size + 1))
    with pytest.raises(SpectrumShapeError):
        bands.apply(1.0)
    with pytest.raises(InvalidSpectrumError, match="infinities"):
        bands.apply(np.full(grid.size, np.inf))
    with pytest.raises(GridMismatchError, match="resample"):
        bands.apply(Spectrum(GRID_1NM, np.ones(GRID_1NM.size), "radiance"))
    assert "n_bands=3" in repr(bands)


def test_band_set_construction_errors() -> None:
    """WP-1.1 AC6: empty band sets, non-responses and mismatched centre/FWHM shapes raise."""
    with pytest.raises(InvalidResponseError, match="at least one"):
        BandSet([], GRID_1NM)
    with pytest.raises(InvalidResponseError, match="responses\\[1\\]"):
        BandSet([GaussianResponse(500, 10), "not a response"], GRID_1NM)  # type: ignore[list-item]
    with pytest.raises(InvalidResponseError, match="do not match"):
        BandSet.from_gaussians([500.0, 600.0], [10.0, 20.0, 30.0], GRID_1NM)
    with pytest.raises(InvalidResponseError, match="1-D"):
        BandSet.from_gaussians([[500.0]], 10.0, GRID_1NM)
    with pytest.raises(InvalidResponseError, match="fwhm_nm"):
        BandSet.from_gaussians([500.0], -1.0, GRID_1NM)


def test_band_set_exposes_inputs() -> None:
    """WP-1.1 AC6: the grid and responses are available; coverage is per band."""
    responses = [GaussianResponse(500.0, 10.0), GaussianResponse(2499.0, 10.0)]
    bands = BandSet(responses, GRID_1NM)
    assert bands.grid is GRID_1NM
    assert bands.responses == tuple(responses)
    assert bands.coverage.shape == (2,)
    assert bands.coverage[0] == 1.0
    assert 0.5 < bands.coverage[1] < 1.0
    assert isinstance(bands.responses[0], SpectralResponse)


# ------------------------------------------------------------------ AC6: smile


def test_per_band_shift_moves_each_band_centre() -> None:
    """WP-1.1 AC6: shifted() moves band b by shift[b]; on a linear spectrum the band value
    moves to a + b (c + shift) (closed form; tolerance as in the AC7 linear test)."""
    grid = SpectralGrid.regular(400.0, 1000.0, 0.5)
    centres = np.array([500.0, 650.0, 800.0])
    bands = BandSet.from_gaussians(centres, [8.0, 10.0, 12.0], grid)
    shifts = np.array([0.0, 0.37, -1.25])
    smiled = bands.shifted(shifts)
    np.testing.assert_allclose(smiled.centroid_nm, centres + shifts, rtol=0, atol=1e-8)
    linear = 2.0 + 0.01 * grid.wavelength_nm
    np.testing.assert_allclose(smiled.apply(linear), 2.0 + 0.01 * (centres + shifts), rtol=1e-11)
    # Scalar shift applies to all bands; the original band set is unchanged.
    np.testing.assert_allclose(bands.shifted(2.0).centroid_nm, centres + 2.0, atol=1e-8)
    np.testing.assert_allclose(bands.centroid_nm, centres, atol=1e-8)


def test_gaussian_shift_keeps_width_and_truncation() -> None:
    """WP-1.1 AC6: shifting moves only the centre."""
    moved = GaussianResponse(500.0, 10.0, truncation_sigma=4.0).shifted(-2.5)
    assert moved == GaussianResponse(497.5, 10.0, truncation_sigma=4.0)
    with pytest.raises(InvalidResponseError, match="shift_nm"):
        GaussianResponse(500.0, 10.0).shifted("1")  # type: ignore[arg-type]
    with pytest.raises(InvalidResponseError, match="shift_nm"):
        TabulatedResponse.from_arrays([1.0, 2.0], [1.0, 1.0]).shifted(None)  # type: ignore[arg-type]


def test_tabulated_shift_moves_the_table() -> None:
    """WP-1.1 AC6: a shifted tabulated response is the same table moved along λ."""
    r = TabulatedResponse.from_arrays([500.0, 510.0, 540.0], [0.0, 2.0, 0.0])
    moved = r.shifted(3.5)
    np.testing.assert_allclose(moved.wavelength_nm, [503.5, 513.5, 543.5], rtol=1e-15)
    np.testing.assert_array_equal(moved.response, r.response)
    assert moved.centroid_nm == pytest.approx(r.centroid_nm + 3.5, rel=1e-14, abs=0)
    with pytest.raises(InvalidResponseError, match="> 0"):
        r.shifted(-600.0)


@pytest.mark.parametrize(
    ("shift", "error", "match"),
    [
        (np.zeros(2), InvalidResponseError, "shape"),
        (np.zeros((3, 1)), InvalidResponseError, "shape"),
        ([0.0, np.nan, 0.0], InvalidResponseError, "finite"),
        ([0.0, np.inf, 0.0], InvalidResponseError, "finite"),
        ([0.0, 0.0, 1e4], ResponseOutsideGridError, "band 2"),
    ],
)
def test_invalid_shifts_raise(shift: object, error: type[Exception], match: str) -> None:
    """WP-1.1 AC6: shifts must be scalar or (n_bands,), finite, and keep bands on the grid."""
    bands = BandSet.from_gaussians([500.0, 650.0, 800.0], 10.0, GRID_1NM)
    with pytest.raises(error, match=match):
        bands.shifted(shift)  # type: ignore[arg-type]


def test_evaluate_rejects_non_numeric_wavelengths() -> None:
    """WP-1.1 AC5: evaluate() takes real wavelengths only."""
    with pytest.raises(InvalidSpectrumError):
        GaussianResponse(500.0, 10.0).evaluate(["a"])
