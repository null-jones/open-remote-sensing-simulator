"""Tests for orss.core.response: spectral responses and BandSet (WP-1.1 AC5, AC6, AC7)."""

import copy
import math
import pickle
import re
import time

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq
from scipy.special import erf, erfinv

from orss.core import (
    DEFAULT_MIN_COVERAGE,
    DEFAULT_TRUNCATION_SIGMA,
    FWHM_PER_SIGMA,
    BandSet,
    GaussianResponse,
    Quantity,
    SpectralGrid,
    SpectralResponse,
    Spectrum,
    SuperGaussianResponse,
    TabulatedResponse,
    _arrays,
)
from orss.core import response as response_module
from orss.core.response import (
    CENTROID_TOLERANCE_FWHM,
    MAX_TRUNCATION_SIGMA,
    MIN_TRUNCATION_SIGMA,
    RMS_WIDTH_TOLERANCE,
)
from orss.errors import (
    GridMismatchError,
    InvalidGridError,
    InvalidResponseError,
    InvalidSpectrumError,
    ResponseOutsideGridError,
    ResponseTruncatedError,
    ResponseUndersampledError,
    SpectralError,
    SpectrumShapeError,
)

HYPOTHESIS = settings(max_examples=50, deadline=None, database=None, derandomize=True)
EPS = np.finfo(np.float64).eps
# Independent of the implementation: sigma from FWHM by the textbook relation.
SQRT_8_LN2 = math.sqrt(8.0 * math.log(2.0))
RESPONSE_ERRORS = (ResponseOutsideGridError, ResponseTruncatedError, ResponseUndersampledError)

GRID_1NM = SpectralGrid.regular(400.0, 2500.0, 1.0)
GRID_01NM = SpectralGrid.regular(400.0, 2500.0, 0.1)


def radiance(grid: SpectralGrid, values: np.ndarray) -> Spectrum:
    return Spectrum(grid, values, Quantity.RADIANCE)


def quad_integral(
    f: object, response: SpectralResponse, lo: float | None = None, hi: float | None = None
) -> float:
    """∫ f R over the support (or [lo, hi]) by scipy quad, an independent oracle; the support
    ends, the centre and FWHM half points are passed as breakpoints (R has kinks/jumps)."""
    s_lo, s_hi = response.support_nm
    a = s_lo if lo is None else max(lo, s_lo)
    b = s_hi if hi is None else min(hi, s_hi)
    c = response.centroid_nm
    f_w = response.fwhm_nm if math.isfinite(response.fwhm_nm) else 1.0
    points = sorted({p for p in (c - f_w / 2, c, c + f_w / 2) if a < p < b})
    if isinstance(response, TabulatedResponse):
        points = sorted({*points, *(x for x in response.wavelength_nm if a < x < b)})
    value, _ = quad(
        lambda x: f(x) * float(response.evaluate(x)),  # type: ignore[operator]
        a,
        b,
        points=points or None,
        limit=500,
        epsabs=0.0,
        epsrel=1e-12,
    )
    return float(value)


# ------------------------------------------------------------------ AC5: Gaussian


def test_fwhm_sigma_relation() -> None:
    """WP-1.1 AC5: sigma = FWHM / (2 sqrt(2 ln 2)) and R(c ± FWHM/2) = 1/2 (to rounding)."""
    assert pytest.approx(2.3548200450309493, rel=1e-15, abs=0) == FWHM_PER_SIGMA
    r = GaussianResponse(1000.0, 12.0)
    assert r.sigma_nm == pytest.approx(12.0 / SQRT_8_LN2, rel=1e-15, abs=0)
    np.testing.assert_allclose(r.evaluate([994.0, 1006.0]), [0.5, 0.5], rtol=4 * EPS)
    assert r.evaluate(1000.0) == 1.0
    assert r.centroid_nm == 1000.0
    assert r.fwhm_nm == 12.0
    assert r.peak_response == 1.0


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


def test_truncation_sigma_boundary() -> None:
    """WP-1.1 AC5 (item 10): truncation_sigma >= 4 is required; 4 is accepted, just below is
    refused, and from_gaussians passes it through."""
    assert MIN_TRUNCATION_SIGMA == 4.0
    assert GaussianResponse(500.0, 10.0, 4.0).truncation_sigma == 4.0
    with pytest.raises(InvalidResponseError, match=">= 4"):
        GaussianResponse(500.0, 10.0, math.nextafter(4.0, 0.0))
    with pytest.raises(InvalidResponseError, match=">= 4"):
        SuperGaussianResponse(500.0, 10.0, 6.0, 3.0)
    bands = BandSet.from_gaussians(
        GRID_1NM, centre_nm=[500.0, 600.0], fwhm_nm=10.0, truncation_sigma=4.5
    )
    assert all(r.truncation_sigma == 4.5 for r in bands.responses)  # type: ignore[attr-defined]
    sg = BandSet.from_gaussians(
        GRID_1NM, centre_nm=[500.0], fwhm_nm=10.0, order=6.0, truncation_sigma=5.0
    )
    assert sg.responses[0] == SuperGaussianResponse(500.0, 10.0, 6.0, 5.0)


@pytest.mark.parametrize(
    "response",
    [
        GaussianResponse(800.0, 7.0, truncation_sigma=4.0),
        GaussianResponse(1500.0, 25.0),
        SuperGaussianResponse(800.0, 20.0, 8.0),
        SuperGaussianResponse(1200.0, 15.0, 3.3),
        TabulatedResponse.from_arrays([600, 603, 612, 628, 631], [0.0, 0.8, 1.0, 0.9, 0.0]),
        # Strongly skewed: peak at 502 nm, long low tail to 560 nm, so the centroid is neither
        # the peak nor the midpoint of the support and is genuinely computed.
        TabulatedResponse.from_arrays([500.0, 502.0, 520.0, 560.0], [0.0, 3.0, 0.5, 0.0]),
    ],
    ids=["gauss-k4", "gauss", "supergauss8", "supergauss3.3", "table", "skewed-table"],
)
def test_exact_moments_match_quad(response: SpectralResponse) -> None:
    """WP-1.1 AC5: integral, centroid, rms width and equivalent width equal scipy quad of
    evaluate() (an independent integration). Tolerance 1e-10 relative: quad at epsrel 1e-12
    with the kinks and jumps given as breakpoints; the closed forms are ~1e-15."""
    lo, hi = response.support_nm
    m0 = quad_integral(lambda x: 1.0, response)
    m1 = quad_integral(lambda x: x, response) / m0
    var = quad_integral(lambda x: (x - m1) ** 2, response) / m0
    assert response.integral_nm(lo, hi) == pytest.approx(m0, rel=1e-10, abs=0)
    assert response.centroid_nm == pytest.approx(m1, rel=1e-12, abs=0)
    assert response.rms_width_nm == pytest.approx(math.sqrt(var), rel=1e-9, abs=0)
    assert response.equivalent_width_nm == pytest.approx(
        m0 / response.peak_response, rel=1e-10, abs=0
    )
    mid = 0.5 * (lo + response.centroid_nm)
    assert response.integral_nm(mid, 1e9) == pytest.approx(
        quad_integral(lambda x: 1.0, response, lo=mid), rel=1e-10, abs=0
    )
    assert response.integral_nm(hi + 1.0, hi + 5.0) == 0.0
    assert response.integral_nm(mid, mid - 1.0) == 0.0


def test_skewed_table_centroid_is_computed_not_stored() -> None:
    """WP-1.1b item 9: for the skewed table the centroid is the closed-form trapezoid-sum
    ∫ λ R / ∫ R, and differs from the peak (502 nm) and from the support midpoint (530 nm) by
    more than 10 nm, so it cannot be returned from a stored value. Oracle: the area and first
    moment of each linear segment in closed form (tolerance 1e-12 relative: float64)."""
    x = np.array([500.0, 502.0, 520.0, 560.0])
    y = np.array([0.0, 3.0, 0.5, 0.0])
    area = 0.0
    first = 0.0
    for a, b, ya, yb in zip(x[:-1], x[1:], y[:-1], y[1:], strict=True):
        slope = (yb - ya) / (b - a)
        # ∫_a^b (ya + slope (t - a)) dt and ∫_a^b t (ya + slope (t - a)) dt
        area += ya * (b - a) + slope * (b - a) ** 2 / 2
        first += ya * (b**2 - a**2) / 2 + slope * ((b**3 - a**3) / 3 - a * (b**2 - a**2) / 2)
    centroid = TabulatedResponse.from_arrays(x, y).centroid_nm
    assert centroid == pytest.approx(first / area, rel=1e-12, abs=0)
    assert abs(centroid - 502.0) > 10.0
    assert abs(centroid - 530.0) > 10.0


def test_gaussian_rms_and_equivalent_width_closed_forms() -> None:
    """WP-1.1 AC5: the truncated Gaussian's variance is sigma^2 (1 - 2 k phi(k) / (2 Phi(k) - 1))
    and its equivalent width is sigma sqrt(2 pi) erf(k / sqrt 2) (closed forms)."""
    r = GaussianResponse(700.0, 20.0, truncation_sigma=4.0)
    sigma, k = r.sigma_nm, 4.0
    phi = math.exp(-k * k / 2) / math.sqrt(2 * math.pi)
    mass = math.erf(k / math.sqrt(2))
    expected_var = sigma**2 * (1 - 2 * k * phi / mass)
    assert r.rms_width_nm == pytest.approx(math.sqrt(expected_var), rel=1e-13, abs=0)
    assert r.equivalent_width_nm == pytest.approx(
        sigma * math.sqrt(2 * math.pi) * mass, rel=1e-13, abs=0
    )


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((500.0, 0.0), "fwhm_nm"),
        ((500.0, -1.0), "fwhm_nm"),
        ((500.0, math.nan), "fwhm_nm"),
        ((500.0, math.inf), "fwhm_nm"),
        ((math.nan, 10.0), "centre_nm"),
        ((math.inf, 10.0), "centre_nm"),
        ((500.0, 10.0, 3.9), "truncation_sigma"),
        ((500.0, 10.0, math.inf), "truncation_sigma"),
        ((500.0, 10.0, math.nan), "truncation_sigma"),
        (("500", 10.0), "real number"),
        ((500.0, True), "real number"),
        ((500.0, None), "real number"),
        ((500.0, 10.0, "6"), "real number"),
        ((500.0, 10**400), "float64 range"),
        ((500.0, 1e-300), "fwhm_nm must be between"),
        ((1e6, 1e-11), "fwhm_nm must be between"),
        ((500.0, 1e308), "fwhm_nm must be between"),
        ((1e12, 1e-6), "cannot represent"),  # in range, but 1e-6 nm is below the ulp at 1e12
    ],
)
def test_invalid_gaussian_raises(args: tuple[object, ...], match: str) -> None:
    """WP-1.1 AC5 (item 16): invalid, non-numeric or unrepresentable arguments raise
    InvalidResponseError (not ZeroDivisionError or OverflowError)."""
    with pytest.raises(InvalidResponseError, match=match):
        GaussianResponse(*args)  # type: ignore[arg-type]


def test_responses_are_immutable_values() -> None:
    """WP-1.1 AC5: responses compare and hash by value, cannot be changed, have no __dict__,
    and copy to themselves."""
    a = GaussianResponse(500, 10)
    assert a == GaussianResponse(500.0, 10.0)
    assert hash(a) == hash(GaussianResponse(500.0, 10.0))
    assert isinstance(a.centre_nm, float)
    with pytest.raises(AttributeError):
        a.centre_nm = 1.0  # type: ignore[misc]
    assert not hasattr(a, "__dict__")
    assert SpectralResponse.__slots__ == ()
    assert pickle.loads(pickle.dumps(a)) == a  # noqa: S301 - our own bytes
    for r in (a, SuperGaussianResponse(500, 10, 4), TabulatedResponse.from_arrays([1, 2], [1, 1])):
        assert copy.copy(r) is r
        assert copy.deepcopy(r) is r


# ------------------------------------------------------------------ AC5: super-Gaussian


def test_super_gaussian_definition_and_order_two_is_the_gaussian() -> None:
    """WP-1.1 AC5 (item 9): R(c ± FWHM/2) = 1/2 for every order; order 2 reproduces
    GaussianResponse to rounding (values, support, moments and band weights)."""
    for order in (2.0, 4.0, 8.0, 20.0):
        r = SuperGaussianResponse(900.0, 30.0, order)
        np.testing.assert_allclose(r.evaluate([885.0, 915.0]), 0.5, rtol=4 * EPS)
        # Centroid and FWHM from the evaluated function alone (not the stored fields): the
        # centroid by scipy quad (breakpoints at the centre and the half-maximum points), the
        # half-maximum crossings by Brent's root finder on R - 1/2. Tolerance 1e-9 relative:
        # quad at epsrel 1e-12 / brentq at xtol 1e-12 nm.
        lo, hi = r.support_nm
        mass = quad(lambda x: float(r.evaluate(x)), lo, hi, points=[885.0, 900.0, 915.0])[0]
        first = quad(lambda x: x * float(r.evaluate(x)), lo, hi, points=[885.0, 900.0, 915.0])[0]
        assert first / mass == pytest.approx(900.0, rel=1e-9, abs=0)
        left = brentq(lambda x: float(r.evaluate(x)) - 0.5, lo, 900.0, xtol=1e-12)
        right = brentq(lambda x: float(r.evaluate(x)) - 0.5, 900.0, hi, xtol=1e-12)
        assert right - left == pytest.approx(30.0, rel=1e-9, abs=0)
        assert 0.5 * (left + right) == pytest.approx(900.0, rel=1e-9, abs=0)
        assert r.fwhm_nm == pytest.approx(right - left, rel=1e-9, abs=0)
        assert r.centroid_nm == pytest.approx(first / mass, rel=1e-9, abs=0)
    g = GaussianResponse(900.0, 30.0, 5.0)
    s2 = SuperGaussianResponse(900.0, 30.0, 2.0, 5.0)
    wl = np.linspace(850.0, 950.0, 1001)
    np.testing.assert_allclose(s2.evaluate(wl), g.evaluate(wl), rtol=4 * EPS, atol=0)
    assert s2.support_nm == pytest.approx(g.support_nm, rel=1e-15, abs=0)
    assert s2.rms_width_nm == pytest.approx(g.rms_width_nm, rel=1e-14, abs=0)
    np.testing.assert_allclose(
        BandSet([s2], GRID_1NM).weights, BandSet([g], GRID_1NM).weights, rtol=1e-13, atol=1e-18
    )


def test_super_gaussian_is_flat_topped_and_close_to_a_boxcar() -> None:
    """WP-1.1 AC5 (item 9): higher orders approach the FWHM-wide boxcar: equivalent width
    FWHM Γ(1 + 1/p) / (ln 2)^(1/p) (closed form) tends to FWHM, and an order-8 band on a
    sloped, curved spectrum is within 0.3 % of the boxcar average (quad oracle), where a
    Gaussian of the same FWHM is off by about 9 %. The spectrum's edge is deliberately NOT
    centred on the band: a spectrum antisymmetric about the band centre averages to the
    same value for every symmetric response, which would make this test vacuous."""
    for order in (4.0, 8.0, 16.0):
        r = SuperGaussianResponse(1000.0, 40.0, order)
        expected = 40.0 * math.gamma(1 + 1 / order) / math.log(2) ** (1 / order)
        assert r.equivalent_width_nm == pytest.approx(expected, rel=1e-8, abs=0)
    wl = GRID_01NM.wavelength_nm

    def spectrum(x: np.ndarray | float) -> np.ndarray | float:
        return 0.1 + 0.4 * (1 + np.tanh((np.asarray(x) - 1012.0) / 15.0))

    boxcar = quad(spectrum, 980.0, 1020.0)[0] / 40.0
    band = SuperGaussianResponse(1000.0, 40.0, 8.0).band_average(
        radiance(GRID_01NM, np.asarray(spectrum(wl)))
    )
    assert abs(float(band) / boxcar - 1.0) < 3e-3
    gaussian = GaussianResponse(1000.0, 40.0).band_average(
        radiance(GRID_01NM, np.asarray(spectrum(wl)))
    )
    # Measured: order 8 differs from the boxcar by 0.23 %, the Gaussian by 9.2 %. The bounds
    # leave a wide margin on both sides, so the comparison cannot turn on rounding.
    band_error = abs(float(band) / boxcar - 1.0)
    gaussian_error = abs(float(gaussian) / boxcar - 1.0)
    assert band_error > 1e-4
    assert gaussian_error > 0.05
    assert gaussian_error > 10 * band_error


@pytest.mark.parametrize("order", [1.9, 100.5, math.nan, "8"])
def test_super_gaussian_order_bounds(order: object) -> None:
    """WP-1.1 AC5 (item 9): order must be a real number from 2 to 100."""
    with pytest.raises(InvalidResponseError, match="order"):
        SuperGaussianResponse(500.0, 10.0, order)  # type: ignore[arg-type]


# ------------------------------------------------------------------ AC5: tabulated


def test_tabulated_triangle_centroid_and_fwhm_closed_form() -> None:
    """WP-1.1 AC5: for a triangle with vertices a, b, c the centroid is (a + b + c) / 3, the
    FWHM is (c - a) / 2 and the rms width sqrt((a²+b²+c²-ab-ac-bc)/18) (closed forms)."""
    a, b, c = 500.0, 510.0, 540.0
    r = TabulatedResponse.from_arrays([a, b, c], [0.0, 2.0, 0.0])
    assert r.centroid_nm == pytest.approx((a + b + c) / 3, rel=1e-15, abs=0)
    assert r.fwhm_nm == pytest.approx(20.0, rel=1e-14, abs=0)
    rms = math.sqrt((a * a + b * b + c * c - a * b - a * c - b * c) / 18)
    assert r.rms_width_nm == pytest.approx(rms, rel=1e-10, abs=0)
    assert r.equivalent_width_nm == pytest.approx(20.0, rel=1e-14, abs=0)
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


@pytest.mark.parametrize(
    ("wl", "values"),
    [
        ([500, 510, 520], [1.0, 0.8, 0.0]),
        ([500, 510, 520], [0.0, 0.8, 1.0]),
        ([500, 510, 520], [0.5, 1.0, 0.5]),  # ends exactly at half maximum
    ],
)
def test_tabulated_fwhm_is_nan_when_undefined(wl: list[float], values: list[float]) -> None:
    """WP-1.1 AC5: if R is still at or above half maximum at a table end, FWHM is NaN."""
    assert math.isnan(TabulatedResponse.from_arrays(wl, values).fwhm_nm)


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
    assert r.peak_response == 1.0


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
        (np.ma.masked_array([500.0, 510.0], mask=[0, 1]), [0.0, 1.0], "masked"),
        ([500, 510, 520], np.ma.masked_array([0.0, 1.0, 0.0], mask=[0, 1, 0]), "NaN"),
    ],
)
def test_invalid_tabulated_raises(wavelength: object, values: object, match: str) -> None:
    """WP-1.1 AC5: negative, NaN, all-zero, masked or ill-gridded tables raise."""
    with pytest.raises(InvalidResponseError, match=match):
        TabulatedResponse.from_arrays(wavelength, values)  # type: ignore[arg-type]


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
    # Both nodal: the comparison is of the same quadrature applied to the table and to the
    # analytic response (a table defaults to the projected rule, which broadens by h^2/6).
    np.testing.assert_allclose(
        BandSet([table], GRID_1NM, quadrature="nodal").apply(spectra),
        BandSet([analytic], GRID_1NM, quadrature="nodal").apply(spectra),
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
    for any centre (on or between nodes) on a uniform 1 nm grid, with both quadratures.

    Nodal: tolerance 1e-9 relative to the spectrum's scale (the trapezoid rule is spectrally
    accurate for a Gaussian with h <= FWHM/3; the asymmetric ±6 sigma cut shifts the centroid
    by < 1e-8 h nm). Projected: the centroid is exact by construction, so 1e-12.
    """
    r = GaussianResponse(centre, fwhm)
    wl = GRID_1NM.wavelength_nm
    scale = 1000.0 * offset
    spectrum = radiance(GRID_1NM, scale + slope * (wl - 1000.0))
    expected = scale + slope * (centre - 1000.0)
    assert abs(r.band_average(spectrum) - expected) <= 1e-9 * scale
    projected = r.band_average(spectrum, quadrature="projected")
    assert abs(projected - expected) <= 1e-12 * scale


def test_symmetric_tabulated_on_linear_spectrum_is_exact() -> None:
    """WP-1.1 AC7: a symmetric triangle with vertices on grid nodes returns exactly the value
    at its centre (to rounding: 64 eps relative)."""
    r = TabulatedResponse.from_arrays([700.0, 715.0, 730.0], [0.0, 1.0, 0.0])
    wl = GRID_1NM.wavelength_nm
    value = r.band_average(radiance(GRID_1NM, 2.0 + 0.003 * wl))
    assert value == pytest.approx(2.0 + 0.003 * 715.0, rel=64 * EPS, abs=0)


@HYPOTHESIS
@given(
    steps=st.lists(st.floats(0.5, 1.5), min_size=20, max_size=40),
    seed=st.integers(0, 2**32 - 1),
)
def test_boxcar_band_average_is_exact_trapezoid_on_non_uniform_grids(
    steps: list[float], seed: int
) -> None:
    """WP-1.1 AC5: with R = 1 over the whole grid, L·R is piecewise linear on the grid, so the
    nodal band average must equal the exact integral of the interpolant over the span divided
    by the span (scipy's trapezoid, an independent implementation), on any non-uniform grid;
    the projected rule gives the same value (the hat functions integrate R = 1 exactly).
    Tolerance: 1e-12 relative (summation order and width rounding). The table defaults to the
    projected rule; the nodal rule is not exercised here because its multi-offset guard
    (correctly) refuses a hard-edged boxcar whose edge can fall between nodes."""
    wl = 600.0 + np.concatenate(([0.0], np.cumsum(steps)))
    grid = SpectralGrid(wl)
    boxcar = TabulatedResponse.from_arrays(wl, np.ones(wl.size))
    values = np.random.default_rng(seed).uniform(0.5, 2.0, wl.size)
    expected = trapezoid(values, wl) / (wl[-1] - wl[0])
    got = boxcar.band_average(radiance(grid, values))
    assert got == pytest.approx(expected, rel=1e-12, abs=0)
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


# ------------------------------------------------------------------ AC5: projected quadrature


@pytest.mark.parametrize(
    "response",
    [
        GaussianResponse(703.3, 4.0),
        SuperGaussianResponse(703.3, 9.0, 8.0),
        TabulatedResponse.from_arrays([699.2, 700.1, 707.6, 708.3], [0.0, 1.0, 0.7, 0.0]),
    ],
    ids=["gauss", "supergauss", "table"],
)
def test_projected_weights_are_hat_function_integrals(response: SpectralResponse) -> None:
    """WP-1.1 AC5 (item 2): projected weights equal ∫ φ_i R dλ / ∫ R computed node by node
    with scipy quad on a coarse, irregular grid (FWHM/step below 1). Tolerance 1e-9 absolute
    on weights that sum to 1 (quad at epsrel 1e-12 with breakpoints)."""
    wl = np.array([690.0, 694.5, 697.0, 701.7, 702.0, 706.9, 713.0, 716.0, 725.0])
    grid = SpectralGrid(wl)
    got = response.weights(grid, quadrature="projected")
    total = quad_integral(lambda x: 1.0, response)
    expected = np.zeros(wl.size)
    for i in range(wl.size):
        lo = wl[i - 1] if i > 0 else wl[0]
        hi = wl[i + 1] if i < wl.size - 1 else wl[-1]

        def hat(x: float, i: int = i) -> float:
            return float(np.interp(x, wl, np.eye(wl.size)[i]))

        expected[i] = quad_integral(hat, response, lo, hi) / total
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)
    # The realised centroid is exact on any grid.
    assert float(got @ wl) == pytest.approx(response.centroid_nm, rel=1e-13, abs=0)


@pytest.mark.parametrize("kind", ["jittered", "step-doubling"], ids=["jittered", "step-doubling"])
@pytest.mark.parametrize(
    "response",
    [GaussianResponse(1000.3, 6.0), SuperGaussianResponse(1000.3, 12.0, 6.0)],
    ids=["gauss", "supergauss"],
)
def test_non_uniform_grids_against_quad(kind: str, response: SpectralResponse) -> None:
    """WP-1.1 AC5 (item 3): on jittered and abruptly changing grids at FWHM/step about 3, the
    projected rule matches the true band average of a smooth spectrum (scipy quad) to the
    spectrum's own interpolation error, ~h^2 max|L''| / 8 = 4^2 * 2e-4 / 8 = 4e-4 absolute
    (tolerance 1e-3); the nodal rule, only second order there, either matches to 2e-3 or is
    refused by the guard rather than returning a silently wrong value."""
    rng = np.random.default_rng(3)
    if kind == "jittered":
        wl = 900.0 + np.cumsum(rng.uniform(1.0, 3.0, 120))
    else:
        wl = np.concatenate((np.arange(900.0, 1000.0, 1.0), np.arange(1000.0, 1100.0, 2.0)))
    grid = SpectralGrid(wl)

    def spectrum(x: np.ndarray | float) -> np.ndarray | float:
        return 1.0 + 0.5 * np.sin((np.asarray(x) - 990.0) / 15.0)

    truth = quad_integral(spectrum, response) / quad_integral(lambda x: 1.0, response)
    s = radiance(grid, np.asarray(spectrum(wl)))
    assert abs(float(response.band_average(s, quadrature="projected")) - truth) < 1e-3
    try:
        nodal = float(response.band_average(s))
    except ResponseUndersampledError:
        return
    assert abs(nodal - truth) < 2e-3


# ------------------------------------------------------------------ AC5: the guard


@pytest.mark.parametrize("offset", np.linspace(0.0, 1.0, 11)[:-1])
def test_guard_refuses_fwhm_per_step_one_and_accepts_two(offset: float) -> None:
    """WP-1.1 AC5 (item 1): at FWHM/step 1 the nodal band is refused at every grid offset
    (measured value errors up to 2.6 %, centroid 0.65 nm), the message pointing to a finer
    grid or projected quadrature; at FWHM/step 2 it is accepted (errors < 2e-6) and so is
    the projected rule at FWHM/step 1."""
    r = GaussianResponse(710.0, 10.0)
    coarse = SpectralGrid(500.0 + 10.0 * offset + 10.0 * np.arange(40))
    with pytest.raises(ResponseUndersampledError, match="projected"):
        r.weights(coarse)
    r.weights(coarse, quadrature="projected")
    fine = SpectralGrid(500.0 + 5.0 * offset + 5.0 * np.arange(80))
    r.weights(fine)


@pytest.mark.parametrize("offset", [0.0, 1.0, 2.0, 3.0, 4.0])
def test_guard_refuses_steep_tabulated_edges_on_a_coarse_grid(offset: float) -> None:
    """WP-1.1 AC5 (item 1): a 21 nm flat top with 1 nm edges on a 5 nm grid (9.4 % band
    errors measured by the reviewer) is refused by the nodal rule; projected accepts it."""
    r = TabulatedResponse.from_arrays([600.0, 601.0, 621.0, 622.0], [0.0, 1.0, 1.0, 0.0])
    grid = SpectralGrid.regular(400.0 + offset, 1000.0 + offset, 5.0)
    with pytest.raises(ResponseUndersampledError, match="does not resolve"):
        r.weights(grid, quadrature="nodal")
    r.weights(grid)  # a table defaults to the projected rule


@pytest.mark.parametrize("offset", [0.25, 0.75])
def test_guard_refuses_on_centroid_alone(offset: float) -> None:
    """WP-1.1 AC5 (item 1): at FWHM/step 1.5 the rms width is realised within 0.5 % (inside
    the 5 % tolerance) but at these grid offsets the centroid is off by 1.1e-2 nm, above
    1e-3 FWHM = 1e-2 nm: the centroid check alone refuses the band."""
    step = 10.0 / 1.5
    grid = SpectralGrid(500.0 + offset * step + step * np.arange(60))
    with pytest.raises(ResponseUndersampledError, match="realised band centre"):
        GaussianResponse(710.0, 10.0).weights(grid)


def test_far_tail_integrals_keep_relative_precision() -> None:
    """WP-1.1 AC5 (item 2): an interval deep in a Gaussian's tail (5.5 to 6 sigma, 1e-8 of
    the area) is integrated to 1e-12 relative against the erfc closed form; differencing the
    lower incomplete gamma P ≈ 1 there would lose ~1e-8 relative."""
    r = GaussianResponse(1000.0, 10.0)
    sigma = r.sigma_nm
    a, b = 1000.0 + 5.5 * sigma, 1000.0 + 5.9 * sigma
    exact = (
        sigma
        * math.sqrt(math.pi / 2)
        * (math.erfc(5.5 / math.sqrt(2)) - math.erfc(5.9 / math.sqrt(2)))
    )
    assert r.integral_nm(a, b) == pytest.approx(exact, rel=1e-12, abs=0)
    assert r.integral_nm(2000.0 - b, 2000.0 - a) == pytest.approx(exact, rel=1e-12, abs=0)


def test_guard_tolerances_are_documented_values() -> None:
    """WP-1.1 AC5 (item 1): the tolerances named in the documentation."""
    assert CENTROID_TOLERANCE_FWHM == 1e-3
    assert RMS_WIDTH_TOLERANCE == 0.05


def test_narrow_gaussian_between_nodes_is_refused() -> None:
    """WP-1.1 AC5 (item 1): GaussianResponse(502.4, 1.0) on a 10 nm grid used to return the
    value at 500 nm; it is now refused."""
    with pytest.raises(ResponseUndersampledError):
        GaussianResponse(502.4, 1.0).weights(SpectralGrid.regular(400.0, 700.0, 10.0))


def test_response_between_nodes_with_zero_weight_is_undersampled() -> None:
    """WP-1.1 AC5: a response that falls entirely between grid wavelengths has no weight."""
    grid = SpectralGrid.regular(400.0, 1000.0, 10.0)
    narrow = TabulatedResponse.from_arrays([501.0, 505.0, 509.0], [0.0, 1.0, 0.0])
    with pytest.raises(ResponseUndersampledError, match="finer grid"):
        narrow.weights(grid, quadrature="nodal")
    with pytest.raises(ResponseUndersampledError, match="band 0"):
        BandSet([narrow], grid, quadrature="nodal")
    # The projected rule (the table's default) gives the neighbouring nodes their share.
    assert narrow.weights(grid).sum() == pytest.approx(1.0, rel=1e-14, abs=0)


# ------------------------------------------------------------------ AC5: coverage


def test_bands_cut_by_a_grid_end_are_refused_unless_accepted() -> None:
    """WP-1.1 AC5 (item 4): a Gaussian centred on the grid start has coverage 1/2 and is
    refused with the coverage and the needed grid start in the message; that start is
    c - sigma sqrt 2 erfinv(2·0.999 - 1) (closed form, 1e-6 nm). Lowering min_coverage
    accepts it and renormalises."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    r = GaussianResponse(400.0, 10.0)
    assert r.coverage(grid) == pytest.approx(0.5, rel=1e-12, abs=0)
    with pytest.raises(ResponseTruncatedError, match=r"only 0\.5 of the response") as info:
        r.weights(grid)
    sigma = 10.0 / SQRT_8_LN2
    # The response is truncated at 6 sigma; the needed start solves the truncated CDF.
    mass = erf(6 / math.sqrt(2))
    needed = 400.0 - sigma * math.sqrt(2) * float(erfinv(mass * (2 * DEFAULT_MIN_COVERAGE - 1)))
    # Advice is rounded outward (down for a start) at the printed 6 digits: at or below the
    # exact start and within one unit of the last printed digit (1e-3 nm at 387 nm).
    advised = float(re.search(r"start at (\S+) nm", str(info.value)).group(1))  # type: ignore[union-attr]
    assert needed - 1e-3 < advised <= needed + 1e-6
    with pytest.raises(ResponseTruncatedError, match="end at"):
        GaussianResponse(1000.0, 10.0).weights(grid)
    # Accepting the truncation: the projected rule (exact in centroid at a cut). The nodal rule
    # is only second order at a hard cut and is refused here (FWHM/step 10, cut at the peak).
    with pytest.raises(ResponseUndersampledError, match="cut by the grid end"):
        r.weights(grid, min_coverage=0.4)
    weights = r.weights(grid, min_coverage=0.4, quadrature="projected")
    assert weights.sum() == pytest.approx(1.0, rel=1e-14, abs=0)
    bands = BandSet([r], grid, min_coverage=0.4, quadrature="projected")
    assert bands.coverage[0] == pytest.approx(0.5, rel=1e-12, abs=0)
    assert bands.centroid_nm[0] > 400.0
    with pytest.raises(ResponseTruncatedError, match="band 0"):
        BandSet([r], grid)


def test_band_cut_at_both_ends_asks_for_the_whole_support() -> None:
    """WP-1.1 AC5 (item 4): a response wider than the grid is cut at both ends; the message
    asks for a grid spanning its support."""
    grid = SpectralGrid.regular(480.0, 520.0, 1.0)
    with pytest.raises(ResponseTruncatedError, match="must span the response support"):
        GaussianResponse(500.0, 100.0).weights(grid)


def test_partial_coverage_matches_the_gaussian_cdf() -> None:
    """WP-1.1 AC5: coverage equals the truncated Gaussian CDF via scipy.special.erf."""
    grid = SpectralGrid.regular(400.0, 1000.0, 0.5)
    r = GaussianResponse(1001.0, 20.0)
    sigma = 20.0 / SQRT_8_LN2
    z = (1000.0 - 1001.0) / (sigma * math.sqrt(2))
    expected = (erf(z) + erf(6 / math.sqrt(2))) / (2 * erf(6 / math.sqrt(2)))
    assert r.coverage(grid) == pytest.approx(expected, rel=1e-12, abs=0)
    assert GaussianResponse(700.0, 20.0).coverage(grid) == 1.0


def test_tabulated_coverage_matches_quad() -> None:
    """WP-1.1 AC5: tabulated coverage equals the fraction from quad on the interpolant."""
    wl = [990.0, 995.0, 1005.0, 1012.0]
    resp = [0.0, 1.0, 0.7, 0.0]
    r = TabulatedResponse.from_arrays(wl, resp)
    grid = SpectralGrid.regular(900.0, 1000.0, 1.0)
    inside = quad(lambda x: np.interp(x, wl, resp), 990.0, 1000.0, points=[995.0])[0]
    total = quad(lambda x: np.interp(x, wl, resp), 990.0, 1012.0, points=[995.0, 1005.0])[0]
    assert r.coverage(grid) == pytest.approx(inside / total, rel=1e-9, abs=0)


def test_response_wholly_outside_grid_raises_with_the_right_reason() -> None:
    """WP-1.1 AC5 (item 16): no overlap says so; an overlap that carries no response says
    that instead."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    with pytest.raises(ResponseOutsideGridError, match="does not overlap"):
        GaussianResponse(1200.0, 10.0).weights(grid)
    with pytest.raises(ResponseOutsideGridError, match="does not overlap"):
        TabulatedResponse.from_arrays([1000.0, 1010.0], [1.0, 1.0]).weights(grid)
    zero_overlap = TabulatedResponse.from_arrays([990.0, 1000.0, 1010.0], [0.0, 0.0, 1.0])
    with pytest.raises(ResponseOutsideGridError, match="zero or negligible"):
        zero_overlap.weights(grid)
    with pytest.raises(ResponseOutsideGridError, match="band 1"):
        BandSet.from_gaussians(grid, centre_nm=[500.0, 1200.0], fwhm_nm=10.0)
    assert GaussianResponse(1200.0, 10.0).coverage(grid) == 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"quadrature": "simpson"}, "quadrature"),
        ({"min_coverage": 1.5}, "min_coverage"),
        ({"min_coverage": -0.1}, "min_coverage"),
        ({"min_coverage": math.nan}, "min_coverage"),
        ({"min_coverage": "0.9"}, "min_coverage"),
    ],
)
def test_invalid_options_raise(kwargs: dict[str, object], match: str) -> None:
    """WP-1.1 AC5: quadrature must be 'nodal' or 'projected'; min_coverage 0 to 1."""
    r = GaussianResponse(700.0, 10.0)
    with pytest.raises(InvalidResponseError, match=match):
        r.weights(GRID_1NM, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(InvalidResponseError, match=match):
        BandSet([r], GRID_1NM, **kwargs)  # type: ignore[arg-type]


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
    assert r.band_average(radiance(grid, values), quadrature="nodal") == pytest.approx(
        3.0, rel=1e-14, abs=0
    )
    # Under the projected rule the node at 505 nm carries the hat-function share of the ramp.
    assert np.isnan(r.band_average(radiance(grid, values)))


def test_masked_input_is_missing_not_its_fill_value() -> None:
    """WP-1.1 AC6 (item 5): a masked element holding -9999 makes the band NaN (it used to
    give -938.4); bands not touching it are unaffected."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    bands = BandSet.from_gaussians(grid, centre_nm=[600.0, 800.0], fwhm_nm=10.0)
    data = np.ones((2, grid.size))
    data[0, 200] = -9999.0
    masked = np.ma.masked_array(data, mask=data < 0)
    out = bands.apply(masked)
    assert np.isnan(out[0, 0])
    np.testing.assert_allclose(out[0, 1], 1.0, rtol=1e-14)
    np.testing.assert_allclose(out[1], 1.0, rtol=1e-14)
    assert np.isnan(GaussianResponse(600.0, 10.0).band_average(radiance(grid, masked))[0])


# ------------------------------------------------------------------ AC6: BandSet properties


@st.composite
def grids_for_bands(draw: st.DrawFn) -> SpectralGrid:
    """Uniform or jittered grids over 400-1000 nm, steps 0.5 to 20 nm."""
    step = draw(st.sampled_from([0.5, 1.0, 2.0, 5.0, 10.0, 20.0]))
    if draw(st.booleans()):
        return SpectralGrid.regular(400.0, 1000.0, step)
    seed = draw(st.integers(0, 2**32 - 1))
    jitter = np.random.default_rng(seed).uniform(0.5, 1.5, int(600 / step) + 2) * step
    wl = 400.0 + np.concatenate(([0.0], np.cumsum(jitter)))
    return SpectralGrid(wl[wl <= 1000.0])


@st.composite
def responses(draw: st.DrawFn, grid: SpectralGrid) -> SpectralResponse:
    """Gaussian, super-Gaussian or tabulated responses with FWHM/step from 0.1 to 10,
    centred anywhere on the grid (some partly off it)."""
    step = float(np.median(np.diff(grid.wavelength_nm)))
    fwhm = step * draw(st.floats(0.1, 10.0))
    centre = draw(st.floats(grid.start_nm, grid.stop_nm))
    kind = draw(st.sampled_from(["gauss", "super", "table"]))
    if kind == "gauss":
        return GaussianResponse(centre, fwhm)
    if kind == "super":
        return SuperGaussianResponse(centre, fwhm, draw(st.floats(2.0, 12.0)))
    edge = fwhm * draw(st.floats(0.05, 0.5))
    return TabulatedResponse.from_arrays(
        [centre - fwhm / 2 - edge, centre - fwhm / 2, centre + fwhm / 2, centre + fwhm / 2 + edge],
        [0.0, 1.0, 1.0, 0.0],
    )


@HYPOTHESIS
@given(data=st.data())
def test_band_properties_over_widened_space(data: st.DataObject) -> None:
    """WP-1.1 AC5/AC6 (item 19): for Gaussian, super-Gaussian and tabulated responses with
    FWHM/step 0.1-10 on uniform and jittered grids, partly covered or not, both quadratures:
    either a specific Response* error, or weights >= 0 summing to 1 whose band value of a
    smooth quadratic spectrum matches scipy quad to the guard's error bound.

    Bound for L = A + B(λ-c) + C(λ-c)^2: nodal band = A + B dμ' + C (var' + dμ'^2) with the
    realised moments, so |error| <= |B| tol_c FWHM + |C| (|Δvar| + ...): with the guard
    tolerances this is |B| 0.05 FWHM + |C| (0.33 var + 0.0025 FWHM^2) for truncated bands
    (the looser case); projected adds the interpolation term C h^2/4. Plus 1e-9 for quad.
    """
    grid = data.draw(grids_for_bands())
    response = data.draw(responses(grid))
    quadrature = data.draw(st.sampled_from(["nodal", "projected"]))
    min_coverage = data.draw(st.sampled_from([DEFAULT_MIN_COVERAGE, 0.3]))
    try:
        weights = response.weights(grid, quadrature=quadrature, min_coverage=min_coverage)
    except RESPONSE_ERRORS:
        return
    assert np.all(weights >= 0.0)
    assert weights.sum() == pytest.approx(1.0, rel=0, abs=grid.size * EPS)
    c = response.centroid_nm
    b_coef, c_coef = 0.01, 2e-5
    wl = grid.wavelength_nm
    band = float(weights @ (1.0 + b_coef * (wl - c) + c_coef * (wl - c) ** 2))
    lo, hi = max(response.support_nm[0], grid.start_nm), min(response.support_nm[1], grid.stop_nm)
    m0 = quad_integral(lambda x: 1.0, response, lo, hi)
    assume(m0 > 0.0)
    truth = (
        quad_integral(lambda x: 1.0 + b_coef * (x - c) + c_coef * (x - c) ** 2, response, lo, hi)
        / m0
    )
    var = quad_integral(lambda x: (x - c) ** 2, response, lo, hi) / m0
    fwhm = response.fwhm_nm if math.isfinite(response.fwhm_nm) else 2.4 * math.sqrt(var)
    h = float(np.max(np.diff(wl)))
    bound = (
        b_coef * 0.05 * fwhm
        + c_coef * (0.33 * var + 0.0025 * fwhm**2 + 2 * 0.05 * fwhm * abs(fwhm))
        + (c_coef * h * h / 4 if quadrature == "projected" else 0.0)
        + 1e-9
    )
    assert abs(band - truth) <= bound


@st.composite
def band_sets(draw: st.DrawFn) -> BandSet:
    """Resolved band sets (FWHM/step >= 3): Gaussian or super-Gaussian, either quadrature.
    Steep super-Gaussians the guard refuses on the drawn grid are redrawn."""
    n_bands = draw(st.integers(1, 8))
    centres = draw(st.lists(st.floats(460.0, 940.0), min_size=n_bands, max_size=n_bands))
    fwhms = draw(st.lists(st.floats(3.0, 20.0), min_size=n_bands, max_size=n_bands))
    step = draw(st.sampled_from([0.5, 1.0]))
    order = draw(st.sampled_from([2.0, 2.0, 4.0, 8.0]))
    quadrature = draw(st.sampled_from(["nodal", "projected"]))
    try:
        return BandSet.from_gaussians(
            SpectralGrid.regular(400.0, 1000.0, step),
            centre_nm=centres,
            fwhm_nm=fwhms,
            order=order,
            quadrature=quadrature,
        )
    except ResponseUndersampledError:
        assume(False)
        raise  # unreachable: assume(False) aborts the example


@HYPOTHESIS
@given(bands=band_sets())
def test_band_weights_are_non_negative_and_rows_sum_to_one(bands: BandSet) -> None:
    """WP-1.1 AC6: rows of the weight matrix are >= 0 and sum to 1 (to n eps)."""
    weights = bands.weights
    assert weights.shape == (bands.n_bands, bands.grid.size)
    assert np.all(weights >= 0.0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=bands.grid.size * EPS)


@HYPOTHESIS
@given(bands=band_sets(), seed=st.integers(0, 2**32 - 1), nan_count=st.integers(0, 5))
def test_apply_matches_dense_product_and_the_nan_rule(
    bands: BandSet, seed: int, nan_count: int
) -> None:
    """WP-1.1 AC6 (items 11, 19): apply(values) equals the NumPy product values @ W.T where
    no NaN has weight, and is NaN exactly where a NaN meets a positive weight (oracle: the
    pattern of W > 0); each band equals the response's own band_average. Tolerance 1e-13
    relative: summation order in BLAS."""
    rng = np.random.default_rng(seed)
    n = bands.grid.size
    values = rng.uniform(0.5, 2.0, (2, 3, n))
    flat = values.reshape(-1, n)
    for _ in range(nan_count):
        flat[rng.integers(0, flat.shape[0]), rng.integers(0, n)] = np.nan
    out = bands.apply(values)
    assert out.shape == (2, 3, bands.n_bands)
    assert out.dtype == np.float64
    poisoned = (np.isnan(values).astype(float) @ (bands.weights > 0).T.astype(float)) > 0
    np.testing.assert_array_equal(np.isnan(out), poisoned)
    clean = np.where(np.isnan(values), 0.0, values) @ bands.weights.T
    np.testing.assert_allclose(out[~poisoned], clean[~poisoned], rtol=1e-13)
    for b, response in enumerate(bands.responses):
        single = response.band_average(radiance(bands.grid, values), quadrature=bands.quadrature)
        np.testing.assert_allclose(out[..., b], single, rtol=1e-13)


@HYPOTHESIS
@given(bands=band_sets(), seed=st.integers(0, 2**32 - 1))
def test_band_average_is_bounded_by_spectrum_over_support(bands: BandSet, seed: int) -> None:
    """WP-1.1 AC6: each band lies within min and max of the spectrum over its weight's
    support (weights are a convex combination); slack 4 n eps for rounding."""
    values = np.random.default_rng(seed).uniform(-5.0, 5.0, bands.grid.size)
    out = bands.apply(values)
    weights = bands.weights
    for b in range(bands.n_bands):
        support = values[weights[b] > 0]
        slack = 4 * bands.grid.size * EPS * 5.0
        assert support.min() - slack <= out[b] <= support.max() + slack


@HYPOTHESIS
@given(bands=band_sets(), seed=st.integers(0, 2**32 - 1))
def test_band_set_dtype_memory_order_and_broadcasting(bands: BandSet, seed: int) -> None:
    """WP-1.1 AC6 (item 11): int input equals its float64 conversion and Fortran order equals
    C order (bit-exact: each chunk is copied to the same C-ordered float64 block); float32
    input is computed and returned in float32 (within float32 rounding, 1e-5 relative, of
    float64); a (2, 3, n) stack equals looping over rows to 1e-13 (BLAS summation order)."""
    rng = np.random.default_rng(seed)
    n = bands.grid.size
    as_int = rng.integers(0, 1000, (2, 3, n))
    np.testing.assert_array_equal(bands.apply(as_int), bands.apply(as_int.astype(np.float64)))
    as_f64 = rng.uniform(0, 1, (2, 3, n))
    np.testing.assert_array_equal(
        bands.apply(np.asfortranarray(as_f64)), bands.apply(np.ascontiguousarray(as_f64))
    )
    as_f32 = as_f64.astype(np.float32)
    out32 = bands.apply(as_f32)
    assert out32.dtype == np.float32
    np.testing.assert_allclose(out32, bands.apply(as_f32.astype(np.float64)), rtol=1e-5)
    stacked = bands.apply(as_f64)
    for i in range(2):
        for j in range(3):
            np.testing.assert_allclose(stacked[i, j], bands.apply(as_f64[i, j]), rtol=1e-13)


def test_apply_in_small_chunks_equals_one_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.1 AC6 (item 11): chunking does not change results (1e-13: BLAS blocking), with
    NaN in some chunks and not others."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    bands = BandSet.from_gaussians(grid, centre_nm=np.linspace(450, 950, 20), fwhm_nm=8.0)
    values = np.random.default_rng(1).uniform(0, 1, (50, grid.size))
    values[7, 300] = np.nan
    whole = bands.apply(values)
    monkeypatch.setattr(_arrays, "CHUNK_BYTES", 4 * grid.size * 8)
    chunked = bands.apply(values)
    np.testing.assert_array_equal(np.isnan(chunked), np.isnan(whole))
    np.testing.assert_allclose(chunked, whole, rtol=1e-13)


def test_band_set_apply_shapes_and_inputs() -> None:
    """WP-1.1 AC6: 1-D, empty-leading and Spectrum inputs; wrong inputs raise specific errors,
    including a Spectrum on a different grid of the same size (item 8)."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    bands = BandSet.from_gaussians(
        grid, centre_nm=[500.0, 600.0, 700.0], fwhm_nm=[10.0, 20.0, 30.0]
    )
    assert len(bands) == bands.n_bands == 3
    assert bands.apply(np.ones(grid.size)).shape == (3,)
    assert bands.apply(np.ones((0, grid.size))).shape == (0, 3)
    np.testing.assert_allclose(
        bands.apply(Spectrum(grid, np.ones((4, grid.size)), "radiance")), 1.0, rtol=1e-14
    )
    same_size = SpectralGrid.regular(401.0, 1001.0, 1.0)
    assert same_size.size == grid.size
    with pytest.raises(GridMismatchError, match="resample"):
        bands.apply(Spectrum(same_size, np.ones(grid.size), "radiance"))
    with pytest.raises(SpectrumShapeError):
        bands.apply(np.ones(grid.size + 1))
    with pytest.raises(SpectrumShapeError):
        bands.apply(1.0)
    with pytest.raises(InvalidSpectrumError, match="infinities"):
        bands.apply(np.full(grid.size, np.inf))
    with pytest.raises(InvalidSpectrumError, match="real numbers"):
        bands.apply(np.full(grid.size, "x"))
    with pytest.raises(InvalidSpectrumError, match="real numbers"):
        bands.apply([[1.0], [1.0, 2.0]])
    assert "n_bands=3" in repr(bands)


def test_band_set_construction_errors() -> None:
    """WP-1.1 AC6 (item 16): empty band sets, a bare response, non-responses, a non-grid and
    mismatched centre/FWHM shapes raise specific errors."""
    r = GaussianResponse(500, 10)
    with pytest.raises(InvalidResponseError, match="at least one"):
        BandSet([], GRID_1NM)
    with pytest.raises(InvalidResponseError, match=r"BandSet\(\[response\], grid\)"):
        BandSet(r, GRID_1NM)  # type: ignore[arg-type]
    with pytest.raises(InvalidResponseError, match="sequence"):
        BandSet(42, GRID_1NM)  # type: ignore[arg-type]
    with pytest.raises(InvalidResponseError, match=r"responses\[1\]"):
        BandSet([r, "not a response"], GRID_1NM)  # type: ignore[list-item]
    with pytest.raises(InvalidGridError, match="SpectralGrid"):
        BandSet([r], GRID_1NM.wavelength_nm)  # type: ignore[arg-type]
    with pytest.raises(InvalidResponseError, match="do not match"):
        BandSet.from_gaussians(GRID_1NM, centre_nm=[500.0, 600.0], fwhm_nm=[10.0, 20.0, 30.0])
    with pytest.raises(InvalidResponseError, match="1-D"):
        BandSet.from_gaussians(GRID_1NM, centre_nm=[[500.0]], fwhm_nm=10.0)
    with pytest.raises(InvalidResponseError, match="fwhm_nm"):
        BandSet.from_gaussians(GRID_1NM, centre_nm=[500.0], fwhm_nm=-1.0)
    with pytest.raises(TypeError):
        BandSet.from_gaussians([500.0], 10.0, GRID_1NM)  # type: ignore[arg-type,misc]
    with pytest.raises(SpectralError, match="takes a Spectrum"):
        r.band_average(np.ones(GRID_1NM.size))  # type: ignore[arg-type]


def test_band_set_is_frozen_and_exposes_read_only_arrays() -> None:
    """WP-1.1 AC6 (item 13): no attribute can be set or deleted; every array is read-only;
    per-band coverage, centroid, FWHM and equivalent width are exposed; copies are self."""
    responses = [GaussianResponse(500.0, 10.0), SuperGaussianResponse(2497.0, 10.0, 8.0)]
    bands = BandSet(responses, GRID_1NM, min_coverage=0.4, quadrature="projected")
    assert bands.grid is GRID_1NM
    assert bands.responses == tuple(responses)
    assert bands.quadrature == "projected"
    assert bands.quadratures == ("projected", "projected")
    assert bands.min_coverage == 0.4
    with pytest.raises(AttributeError):
        bands._coverage = np.zeros(2)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        bands.anything = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del bands._grid
    for array in (
        bands.weights,
        bands.coverage,
        bands.centroid_nm,
        bands.fwhm_nm,
        bands.equivalent_width_nm,
    ):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        bands.coverage.flags.writeable = True
    assert bands.coverage[0] == 1.0
    assert 0.5 < bands.coverage[1] < 1.0
    np.testing.assert_array_equal(bands.fwhm_nm, [10.0, 10.0])
    np.testing.assert_allclose(
        bands.equivalent_width_nm, [r.equivalent_width_nm for r in responses], rtol=0
    )
    assert copy.copy(bands) is bands
    assert copy.deepcopy(bands) is bands


# ------------------------------------------------------------------ AC6: smile


def test_per_band_shift_moves_each_band_centre() -> None:
    """WP-1.1 AC6: shifted() moves band b by shift[b] and keeps the options; on a linear
    spectrum the band value moves to a + b (c + shift) (closed form)."""
    grid = SpectralGrid.regular(400.0, 1000.0, 0.5)
    centres = np.array([500.0, 650.0, 800.0])
    bands = BandSet.from_gaussians(
        grid, centre_nm=centres, fwhm_nm=[8.0, 10.0, 12.0], quadrature="projected"
    )
    shifts = np.array([0.0, 0.37, -1.25])
    smiled = bands.shifted(shifts)
    assert smiled.quadrature == "projected"
    np.testing.assert_allclose(smiled.centroid_nm, centres + shifts, rtol=0, atol=1e-8)
    linear = 2.0 + 0.01 * grid.wavelength_nm
    np.testing.assert_allclose(smiled.apply(linear), 2.0 + 0.01 * (centres + shifts), rtol=1e-11)
    np.testing.assert_allclose(bands.shifted(2.0).centroid_nm, centres + 2.0, atol=1e-8)
    np.testing.assert_allclose(bands.centroid_nm, centres, atol=1e-8)


def test_response_shifts_keep_shape_and_options() -> None:
    """WP-1.1 AC6: shifting moves only the centre (or table) and validates the shift."""
    assert GaussianResponse(500.0, 10.0, 4.0).shifted(-2.5) == GaussianResponse(497.5, 10.0, 4.0)
    assert SuperGaussianResponse(500.0, 10.0, 8.0, 5.0).shifted(1.0) == SuperGaussianResponse(
        501.0, 10.0, 8.0, 5.0
    )
    r = TabulatedResponse.from_arrays([500.0, 510.0, 540.0], [0.0, 2.0, 0.0])
    moved = r.shifted(3.5)
    np.testing.assert_allclose(moved.wavelength_nm, [503.5, 513.5, 543.5], rtol=1e-15)
    np.testing.assert_array_equal(moved.response, r.response)
    assert moved.centroid_nm == pytest.approx(r.centroid_nm + 3.5, rel=1e-14, abs=0)
    with pytest.raises(InvalidResponseError, match="> 0"):
        r.shifted(-600.0)
    with pytest.raises(InvalidResponseError, match="shift_nm"):
        GaussianResponse(500.0, 10.0).shifted("1")  # type: ignore[arg-type]
    with pytest.raises(InvalidResponseError, match="shift_nm"):
        r.shifted(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("shift", "error", "match"),
    [
        (np.zeros(2), InvalidResponseError, "shape"),
        (np.zeros((3, 1)), InvalidResponseError, "shape"),
        ([0.0, np.nan, 0.0], InvalidResponseError, "finite"),
        ([0.0, np.inf, 0.0], InvalidResponseError, "finite"),
        (np.ma.masked_array([0.0, 0.0, 0.0], mask=[0, 1, 0]), InvalidResponseError, "masked"),
        ([0.0, 0.0, 1e4], ResponseOutsideGridError, "band 2"),
        ([0.0, 0.0, -1e4], ResponseOutsideGridError, "band 2"),
        ([0.0, 0.0, 1e308], ResponseOutsideGridError, "band 2"),
        ([0.0, 0.0, 1695.0], ResponseTruncatedError, "band 2"),
    ],
)
def test_invalid_shifts_raise(shift: object, error: type[Exception], match: str) -> None:
    """WP-1.1 AC6 (item 16): shifts must be scalar or (n_bands,), finite, and keep bands on
    the grid; any shift that moves a band off it raises ResponseOutsideGridError (or
    ResponseTruncatedError when it is only cut), as documented."""
    responses = [
        GaussianResponse(500.0, 10.0),
        GaussianResponse(650.0, 10.0),
        TabulatedResponse.from_arrays([790.0, 800.0, 810.0], [0.0, 1.0, 0.0]),
    ]
    bands = BandSet(responses, GRID_1NM)
    with pytest.raises(error, match=match):
        bands.shifted(shift)  # type: ignore[arg-type]


def test_evaluate_rejects_non_numeric_wavelengths() -> None:
    """WP-1.1 AC5: evaluate() takes real wavelengths only."""
    with pytest.raises(InvalidResponseError):
        GaussianResponse(500.0, 10.0).evaluate(["a"])
    with pytest.raises(InvalidResponseError, match="masked"):
        TabulatedResponse.from_arrays([1, 2], [1, 1]).evaluate(np.ma.masked_array([1.0]))


# ------------------------------------------------------------------ scale (item 11)


@pytest.mark.slow
def test_apply_on_an_image_cube_is_fast() -> None:
    """WP-1.1 AC6 (item 11): a (256, 256, 2101) float32 cube through 200 bands. Measured
    0.14-0.15 s on an Apple-silicon laptop after the change; the sparse implementation took
    12.9 s for 512 x 512 (about 3 s at this size). The 1.5 s bound fails on a regression of
    an order of magnitude."""
    bands = BandSet.from_gaussians(
        GRID_1NM, centre_nm=np.linspace(420.0, 2480.0, 200), fwhm_nm=10.0
    )
    cube = np.random.default_rng(0).random((256, 256, GRID_1NM.size), dtype=np.float32)
    start = time.perf_counter()
    out = bands.apply(cube)
    elapsed = time.perf_counter() - start
    assert out.dtype == np.float32
    assert out.shape == (256, 256, 200)
    assert elapsed < 1.5
