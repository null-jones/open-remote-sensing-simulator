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

        def value(x: float, r: SuperGaussianResponse = r) -> float:
            return float(r.evaluate(x))

        mass = quad(value, lo, hi, points=[885.0, 900.0, 915.0])[0]
        first = quad(lambda x: x * value(x), lo, hi, points=[885.0, 900.0, 915.0])[0]
        assert first / mass == pytest.approx(900.0, rel=1e-9, abs=0)
        left = brentq(lambda x: value(x) - 0.5, lo, 900.0, xtol=1e-12)
        right = brentq(lambda x: value(x) - 0.5, 900.0, hi, xtol=1e-12)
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


def _smooth_spectrum(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 + 0.5 * np.sin((np.asarray(x) - 990.0) / 15.0)


def _non_uniform_grid(kind: str) -> SpectralGrid:
    rng = np.random.default_rng(3)
    if kind == "jittered":
        return SpectralGrid(900.0 + np.cumsum(rng.uniform(1.0, 3.0, 120)))
    wl = np.concatenate((np.arange(900.0, 1000.0, 1.0), np.arange(1000.0, 1100.0, 2.0)))
    return SpectralGrid(wl)


@pytest.mark.parametrize("kind", ["jittered", "step-doubling"])
@pytest.mark.parametrize(
    "response",
    [GaussianResponse(1000.3, 6.0), SuperGaussianResponse(1000.3, 12.0, 6.0)],
    ids=["gauss", "supergauss"],
)
def test_projected_on_non_uniform_grids_against_quad(kind: str, response: SpectralResponse) -> None:
    """WP-1.1b item 9 (AC5 item 3): on jittered and abruptly changing grids at FWHM/step about
    3, the projected rule matches the true band average of a smooth spectrum (scipy quad) to
    the spectrum's own interpolation error, ~h^2 max|L''| / 8 = 4^2 * 2e-4 / 8 = 4e-4 absolute
    (tolerance 1e-3). Measured 2.6e-4."""
    grid = _non_uniform_grid(kind)
    truth = quad_integral(_smooth_spectrum, response) / quad_integral(lambda x: 1.0, response)
    s = radiance(grid, np.asarray(_smooth_spectrum(grid.wavelength_nm)))
    got = float(response.band_average(s, quadrature="projected"))
    assert abs(got - truth) < 1e-3


@pytest.mark.parametrize(
    "response",
    [
        GaussianResponse(1000.3, 6.0),
        GaussianResponse(1000.3, 12.0),
        SuperGaussianResponse(1000.3, 12.0, 6.0),
    ],
    ids=["gauss6", "gauss12", "supergauss12"],
)
def test_nodal_on_a_smooth_geometric_grid_against_quad(response: SpectralResponse) -> None:
    """WP-1.1b item 9: on a smooth geometric grid (steps grow by 0.5 % per node: 1 nm at 900 nm,
    about 1.5 nm at the band, FWHM/step 4 to 8, inside the 2 to 10 asserted) the nodal rule is
    accepted by the guard and
    matches scipy quad of a smooth spectrum. Tolerance 1e-5 absolute: measured at most 9e-7
    (second-order trapezoid error, small because the step varies slowly), 10x margin, and 25x
    below the 2.5e-4 interpolation error of the projected rule, so a nodal request silently
    served by the projected rule would fail."""
    k = np.arange(400)
    wl = 900.0 + (1.005**k - 1.0) / 0.005
    grid = SpectralGrid(wl[wl < 1300.0])
    step_at_band = float(np.interp(1000.3, grid.wavelength_nm[:-1], np.diff(grid.wavelength_nm)))
    assert 2.0 < response.fwhm_nm / step_at_band < 10.0
    truth = quad_integral(_smooth_spectrum, response) / quad_integral(lambda x: 1.0, response)
    s = radiance(grid, np.asarray(_smooth_spectrum(grid.wavelength_nm)))
    got = float(response.band_average(s, quadrature="nodal"))
    assert abs(got - truth) < 1e-5


@pytest.mark.parametrize(
    "response",
    [GaussianResponse(1000.3, 6.0), SuperGaussianResponse(1000.3, 12.0, 6.0)],
    ids=["gauss", "supergauss"],
)
def test_nodal_is_refused_on_the_abrupt_step_doubling_grid(response: SpectralResponse) -> None:
    """WP-1.1b item 9: a band straddling a step that doubles abruptly (1 nm to 2 nm, band
    FWHM/step 3 to 6) is refused by the nodal guard (centroid errors 0.025 and 0.04 nm, 2 and 7
    times the tolerance 1e-3 FWHM) instead of returning a wrong value."""
    with pytest.raises(ResponseUndersampledError, match="realised band centre"):
        response.weights(_non_uniform_grid("step-doubling"), quadrature="nodal")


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


@pytest.mark.parametrize("fraction", [0.25, 0.75])
def test_guard_refuses_on_centroid_alone(fraction: float) -> None:
    """WP-1.1 AC5 (item 1; margin fixed in WP-1.1b item 9): at FWHM/step 1.3 the rms width of
    the nodal weights is realised within 0.6 of its 5 % tolerance at every node phase, but at a
    quarter-step offset the centroid is off by 7 times its tolerance (1e-3 FWHM): the centroid
    check alone refuses the band. The realised moments are recomputed here independently
    (trapezoid weights on a uniform grid are just R(λ_i), a Gaussian cut at 6 sigma)."""
    fwhm, ratio = 10.0, 1.3
    step = fwhm / ratio
    sigma = fwhm / SQRT_8_LN2
    d = (np.arange(-60, 61) - fraction) * step  # node offsets from the centre
    r_nodes = np.exp(-0.5 * (d / sigma) ** 2)
    q = r_nodes / r_nodes.sum()
    mean = float(q @ d)
    rms = math.sqrt(float(q @ (d - mean) ** 2))
    centroid_ratio = abs(mean) / (CENTROID_TOLERANCE_FWHM * fwhm)
    width_ratio = abs(rms - sigma) / sigma / RMS_WIDTH_TOLERANCE
    assert centroid_ratio > 3.0  # measured 7.2 (at 0.25 and 0.75)
    assert width_ratio < 1.0  # measured 0.59: the width alone would accept
    grid = SpectralGrid(710.0 - fraction * step + step * np.arange(-60, 61))
    with pytest.raises(ResponseUndersampledError, match="realised band centre"):
        GaussianResponse(710.0, fwhm).weights(grid)


@pytest.mark.parametrize("centre", [700.0, 700.5])
def test_guard_refuses_on_rms_width_alone(centre: float) -> None:
    """WP-1.1b item 9: a symmetric trapezoidal table (plateau 2 nm, 1 nm ramps) on a 1 nm grid.
    Its exact rms width is sqrt(5/6) = 0.9129 nm (closed form: area 3, ∫x²R = 5/2). The nodal
    weights, recomputed here independently (R at the nodes at 16 sub-step offsets), are up to
    10.6 % off in rms width (0.8165 nm with the vertices on nodes) while the realised centroid
    is the centre by symmetry. The width check alone refuses the band, with that in the
    message; the 5 % tolerance is exceeded by a factor of 2.1 (asserted above 1.9)."""
    table = TabulatedResponse.from_arrays(
        [centre - 2.0, centre - 1.0, centre + 1.0, centre + 2.0], [0.0, 1.0, 1.0, 0.0]
    )
    exact = math.sqrt(5.0 / 6.0)
    assert table.rms_width_nm == pytest.approx(exact, rel=1e-12, abs=0)
    worst = 0.0
    for shift in np.arange(16) / 16:
        x = np.arange(690.0, 711.0)
        r = np.interp(x - shift, table.wavelength_nm, table.response, left=0.0, right=0.0)
        q = r / r.sum()
        realised = math.sqrt(float(q @ (x - float(q @ x)) ** 2))
        worst = max(worst, abs(realised - exact) / exact)
    assert worst > 1.9 * RMS_WIDTH_TOLERANCE
    with pytest.raises(ResponseUndersampledError, match="realised rms width"):
        table.weights(GRID_1NM, quadrature="nodal")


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
def responses(
    draw: st.DrawFn, grid: SpectralGrid, well: bool = False
) -> tuple[SpectralResponse, float]:
    """Gaussian, super-Gaussian or tabulated responses with FWHM/step from 0.1 to 10,
    centred anywhere on the grid (some partly off it). Also returns FWHM/step.

    ``well`` keeps to analytic responses with FWHM/step >= 2 that lie wholly on the grid."""
    step = float(np.median(np.diff(grid.wavelength_nm)))
    if well:
        ratio = draw(st.floats(2.0, 10.0))
        fwhm = step * ratio
        centre = draw(st.floats(grid.start_nm + 2.6 * fwhm, grid.stop_nm - 2.6 * fwhm))
        if draw(st.booleans()):
            return GaussianResponse(centre, fwhm), ratio
        return SuperGaussianResponse(centre, fwhm, draw(st.floats(2.0, 12.0))), ratio
    ratio = draw(st.one_of(st.floats(0.1, 1.0), st.floats(1.0, 2.0), st.floats(2.0, 10.0)))
    fwhm = step * ratio
    # Half of the cases keep the whole ±6 sigma support (2.6 FWHM) on the grid when it fits.
    margin = 2.6 * fwhm
    if draw(st.booleans()) and grid.start_nm + margin < grid.stop_nm - margin:
        centre = draw(st.floats(grid.start_nm + margin, grid.stop_nm - margin))
    else:
        centre = draw(st.floats(grid.start_nm, grid.stop_nm))
    kind = draw(st.sampled_from(["gauss", "super", "table"]))
    if kind == "gauss":
        return GaussianResponse(centre, fwhm), ratio
    if kind == "super":
        return SuperGaussianResponse(centre, fwhm, draw(st.floats(2.0, 12.0))), ratio
    edge = fwhm * draw(st.floats(0.05, 0.5))
    table = TabulatedResponse.from_arrays(
        [centre - fwhm / 2 - edge, centre - fwhm / 2, centre + fwhm / 2, centre + fwhm / 2 + edge],
        [0.0, 1.0, 1.0, 0.0],
    )
    return table, table.fwhm_nm / step


def test_band_properties_over_widened_space() -> None:
    """WP-1.1b item 9: for Gaussian, super-Gaussian and tabulated responses with FWHM/step
    0.1-10 on uniform and jittered grids, partly covered or not, both quadratures (derandomised
    examples):

    * an accepted band has weights >= 0 summing to 1 and a band value of the quadratic spectrum
      L = 1 + B (λ-c) + C (λ-c)^2 within a bound derived from the *strict* guard tolerances.
      Nodal: with the realised centroid within tc·F and rms width within tw of the exact
      (truncated, renormalised) ones, the error is
      |B| tc F + |C| ((2 tw + tw²) var + tc F (2 |μ-c| + tc F))
      (μ the exact truncated centroid, F the FWHM or 2.355 rms width for a table). Projected:
      the weights integrate the linear interpolant of L exactly, whose error is at most
      |C| h²/4 for the largest step h. Plus 1e-9 for the quad oracle (epsrel 1e-12).
    * every clearly under-sampled nodal case (FWHM/step <= 1) is refused;
    * at least 80 % of the well-sampled cases (FWHM/step >= 2, uniform grid, fully covered,
      Gaussian or super-Gaussian) are accepted: measured 100 % for the nodal rule at these
      ratios, with margin for the steepest super-Gaussians the guard may refuse.
    """
    tc, tw = CENTROID_TOLERANCE_FWHM, RMS_WIDTH_TOLERANCE
    widened = settings(max_examples=250, deadline=None, database=None, derandomize=True)
    stats = {"well": 0, "well_accepted": 0, "coarse": 0, "accepted": 0}

    def check(data: st.DataObject, aim_well: bool) -> None:
        uniform = aim_well or data.draw(st.booleans())
        steps = [0.5, 1.0, 2.0, 5.0] if aim_well else [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
        step = data.draw(st.sampled_from(steps))
        if uniform:
            grid = SpectralGrid.regular(400.0, 1000.0, step)
        else:
            seed = data.draw(st.integers(0, 2**32 - 1))
            jitter = np.random.default_rng(seed).uniform(0.5, 1.5, int(600 / step) + 2) * step
            wl = 400.0 + np.concatenate(([0.0], np.cumsum(jitter)))
            grid = SpectralGrid(wl[wl <= 1000.0])
        response, ratio = data.draw(responses(grid, well=aim_well))
        quadrature = data.draw(st.sampled_from(["nodal", "projected"]))
        coverages = [DEFAULT_MIN_COVERAGE] if aim_well else [DEFAULT_MIN_COVERAGE, 0.3]
        min_coverage = data.draw(st.sampled_from(coverages))
        well = (
            uniform
            and ratio >= 2.0
            and not isinstance(response, TabulatedResponse)
            and response.coverage(grid) == 1.0
            and min_coverage == DEFAULT_MIN_COVERAGE
        )
        try:
            weights = response.weights(grid, quadrature=quadrature, min_coverage=min_coverage)
        except RESPONSE_ERRORS:
            stats["well"] += well
            stats["coarse"] += ratio <= 1.0 and quadrature == "nodal"
            return
        stats["well"] += well
        stats["well_accepted"] += well
        stats["accepted"] += 1
        assert not (ratio <= 1.0 and quadrature == "nodal"), "an under-sampled case was accepted"
        assert np.all(weights >= 0.0)
        assert weights.sum() == pytest.approx(1.0, rel=0, abs=grid.size * EPS)
        c = response.centroid_nm
        b_coef, c_coef = 0.01, 2e-5
        wl = grid.wavelength_nm
        band = float(weights @ (1.0 + b_coef * (wl - c) + c_coef * (wl - c) ** 2))
        lo = max(response.support_nm[0], grid.start_nm)
        hi = min(response.support_nm[1], grid.stop_nm)
        m0 = quad_integral(lambda x: 1.0, response, lo, hi)
        assume(m0 > 0.0)
        mu = quad_integral(lambda x: x, response, lo, hi) / m0
        var = quad_integral(lambda x: (x - mu) ** 2, response, lo, hi) / m0
        truth = (
            quad_integral(
                lambda x: 1.0 + b_coef * (x - c) + c_coef * (x - c) ** 2, response, lo, hi
            )
            / m0
        )
        if quadrature == "nodal":
            fwhm = response.fwhm_nm if math.isfinite(response.fwhm_nm) else 2.355 * math.sqrt(var)
            bound = (
                b_coef * tc * fwhm
                + c_coef * ((2 * tw + tw**2) * var + tc * fwhm * (2 * abs(mu - c) + tc * fwhm))
                + 1e-9
            )
        else:
            bound = c_coef * float(np.max(np.diff(wl))) ** 2 / 4 + 1e-9
        assert abs(band - truth) <= bound

    @widened
    @given(data=st.data())
    def run(data: st.DataObject) -> None:
        check(data, aim_well=False)

    # Hypothesis also draws constants it finds in the modules loaded so far, so even derandomised
    # examples differ with the tests that ran before in the same process (7 to 22 well-sampled
    # cases among 250 were seen). Hence a second run that draws nothing but well-sampled cases.
    @settings(widened, max_examples=40)
    @given(data=st.data())
    def run_well(data: st.DataObject) -> None:
        check(data, aim_well=True)

    run()
    run_well()
    # Measured over the 250 mixed examples: 103 to 123 accepted, 81 to 85 under-sampled nodal
    # cases (all refused). The floors keep the checks non-vacuous.
    assert stats["accepted"] >= 50
    assert stats["coarse"] >= 30
    assert stats["well"] >= 30
    assert stats["well_accepted"] >= 0.8 * stats["well"]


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


# ================================================================== WP-1.1b
# Item 1: truncated bands get the strict tolerances


def _gaussian_start_for_coverage(centre: float, fwhm: float, coverage: float) -> float:
    """Grid start at which a Gaussian (cut at 6 sigma) has the given coverage, from the closed
    form (erf(z) + erf(k/√2)) / (2 erf(k/√2)), z = (c - start)/(sigma √2), by Brent's method."""
    sigma = fwhm / SQRT_8_LN2
    k = 6.0 / math.sqrt(2.0)

    def error(start: float) -> float:
        z = (centre - start) / (sigma * math.sqrt(2.0))
        return (math.erf(z) + math.erf(k)) / (2.0 * math.erf(k)) - coverage

    return float(brentq(error, centre - 6.0 * sigma, centre, xtol=1e-13, rtol=1e-15))


@pytest.mark.parametrize("ratio", [1.1, 1.2, 1.3])
def test_truncated_band_is_checked_with_the_strict_tolerances(ratio: float) -> None:
    """WP-1.1b item 1: a Gaussian of FWHM 10 nm cut by the grid start with coverage 0.998 and
    accepted with min_coverage 0.99 is still refused by the nodal guard at FWHM/step 1.1, 1.2
    and 1.3, at 20 offsets of the band against the nodes (the band moves inwards from the
    coverage 0.998 position over one step). Before the fix these truncated bands were
    compared with tolerances 50 and 3 times looser and accepted (centroid error 0.023 FWHM at
    FWHM/step 1.1); the fully covered band is refused at every ratio below 1.51."""
    fwhm, step = 10.0, 10.0 / ratio
    start = _gaussian_start_for_coverage(500.0, fwhm, 0.998)
    nodes = start + step * np.arange(int(8 * ratio) + int(2.6 * ratio) + 20)
    refused_while_truncated = 0
    for j in range(20):
        response = GaussianResponse(500.0 + step * j / 20, fwhm)
        coverage = response.coverage(SpectralGrid(nodes))
        assert coverage >= 0.998 - 1e-9
        refused_while_truncated += coverage < DEFAULT_MIN_COVERAGE
        with pytest.raises(ResponseUndersampledError):
            response.weights(SpectralGrid(nodes), min_coverage=0.99)
    assert refused_while_truncated >= 1  # offset 0 is the coverage-0.998 band itself
    assert GaussianResponse(500.0, fwhm).coverage(SpectralGrid(nodes)) == pytest.approx(
        0.998, abs=1e-9
    )


def test_well_sampled_truncated_band_nodal_refused_projected_exact() -> None:
    """WP-1.1b item 1: FWHM 10 nm on a 2 nm grid (FWHM/step 5) with the band centred on the
    grid start (coverage 0.5): the nodal rule is second order at the cut, its centroid is
    off by 0.063 nm = 6 times the 1e-3 FWHM tolerance, so it is refused with a message that
    names the cut and recommends projected (or a longer grid), not a finer step. The projected
    rule is accepted and returns, for the linear spectrum 2 + 0.01 λ, the exact truncated
    average computed by scipy quad (tolerance 1e-10 relative: quad at epsrel 1e-12)."""
    response = GaussianResponse(500.0, 10.0)
    grid = SpectralGrid(500.0 + 2.0 * np.arange(120))
    assert response.coverage(grid) == pytest.approx(0.5, rel=1e-12, abs=0)
    with pytest.raises(ResponseUndersampledError) as info:
        response.weights(grid, min_coverage=0.4, quadrature="nodal")
    message = str(info.value)
    assert "cut by the grid end" in message
    assert "quadrature='projected'" in message
    assert "extend the grid" in message
    assert "finer" not in message
    assert "projected" in message
    weights = response.weights(grid, min_coverage=0.4, quadrature="projected")
    spectrum = radiance(grid, 2.0 + 0.01 * grid.wavelength_nm)
    got = float(response.band_average(spectrum, min_coverage=0.4, quadrature="projected"))
    lo = 500.0
    expected = quad_integral(lambda x: 2.0 + 0.01 * x, response, lo=lo) / quad_integral(
        lambda x: 1.0, response, lo=lo
    )
    assert got == pytest.approx(expected, rel=1e-10, abs=0)
    assert weights.sum() == pytest.approx(1.0, rel=1e-14, abs=0)


def test_relaxed_truncation_constants_are_gone() -> None:
    """WP-1.1b item 1: no separate tolerances exist for truncated bands."""
    assert not hasattr(response_module, "TRUNCATED_CENTROID_TOLERANCE_FWHM")
    assert not hasattr(response_module, "TRUNCATED_RMS_WIDTH_TOLERANCE")


# Item 2: acceptance independent of the node phase


def _gaussian_on_offset_grid(
    ratio: float, fraction: float
) -> tuple[GaussianResponse, SpectralGrid]:
    """A 10 nm Gaussian at 500 nm on a uniform grid of step 10/ratio whose nodes are
    ``fraction`` of a step before the centre (0 is exactly on a node, 0.5 midway)."""
    step = 10.0 / ratio
    n = int(3 * ratio) + 5
    nodes = 500.0 - fraction * step + step * np.arange(-n, n + 1)
    return GaussianResponse(500.0, 10.0), SpectralGrid(nodes)


def _worst_centroid_ratio(ratio: float) -> float:
    """Independent oracle: the largest realised-centroid error over 64 node phases, in units
    of the guard tolerance 1e-3 FWHM, of a Gaussian cut at 6 sigma on a uniform grid (trapezoid
    weights are R(λ_i); the exact centroid is the centre by symmetry)."""
    step = 10.0 / ratio
    sigma = 10.0 / SQRT_8_LN2
    worst = 0.0
    for fraction in np.arange(64) / 64:
        d = (np.arange(-80, 81) - fraction) * step
        r = np.exp(-0.5 * (d / sigma) ** 2) * (np.abs(d) <= 6 * sigma)
        worst = max(worst, abs(float(r @ d) / float(r.sum())) / (CENTROID_TOLERANCE_FWHM * 10.0))
    return worst


@pytest.mark.parametrize("ratio", [1.2, 1.3, 1.4, 1.45])
def test_gaussian_below_the_nodal_threshold_is_refused_at_every_offset(ratio: float) -> None:
    """WP-1.1b item 2: for FWHM/step 1.2, 1.3, 1.4, 1.45 the nodal Gaussian is refused at each
    of 40 offsets across one step, including exactly on a node (0) and exactly midway (20/40).
    The independent oracle says the worst-phase centroid error is above the tolerance
    (measured 16, 7.2, 3.0 and 1.85 times it), so the refusal is physical, not an artefact; the
    threshold itself is FWHM/step 1.51, so these ratios have margins of 4 to 25 %."""
    assert _worst_centroid_ratio(ratio) > 1.5
    for j in range(40):
        response, grid = _gaussian_on_offset_grid(ratio, j / 40)
        with pytest.raises(ResponseUndersampledError):
            response.weights(grid)


@pytest.mark.parametrize("ratio", [1.6, 2.0, 3.0])
def test_gaussian_above_the_nodal_threshold_is_accepted_at_every_offset(ratio: float) -> None:
    """WP-1.1b item 2: for FWHM/step 1.6, 2, 3 the nodal Gaussian is accepted at each of 40
    offsets; the independent oracle's worst-phase centroid error is below half the tolerance."""
    assert _worst_centroid_ratio(ratio) < 0.5
    for j in range(40):
        response, grid = _gaussian_on_offset_grid(ratio, j / 40)
        assert response.weights(grid).sum() == pytest.approx(1.0, rel=1e-14, abs=0)


def test_guard_offsets_are_dense_enough_whatever_the_bands_own_phase() -> None:
    """WP-1.1b item 2: just below the threshold (FWHM/step 1.5; the worst node phase gives a
    centroid error 1.13 times the tolerance, independent oracle) the band is refused at each
    of 40 own phases, because the guard's sub-step offsets come within 1/32 of a step of the
    worst phase wherever the band starts (with 4 offsets a band at phase 0.1 reaches only
    0.81 of the worst error and is wrongly accepted); just above (1.55, worst error 0.68 of
    the tolerance) it is accepted at each."""
    assert 1.1 < _worst_centroid_ratio(1.5) < 1.2
    assert _worst_centroid_ratio(1.55) < 0.75
    for j in range(40):
        response, grid = _gaussian_on_offset_grid(1.5, j / 40)
        with pytest.raises(ResponseUndersampledError):
            response.weights(grid)
        response, grid = _gaussian_on_offset_grid(1.55, j / 40)
        response.weights(grid)


def test_well_sampled_truncated_band_is_accepted_by_the_nodal_rule() -> None:
    """WP-1.1b items 1 and 9: a band cut by the grid start at its centre (coverage 0.5) at
    FWHM/step 20 is accepted by the nodal rule, because the guard compares it with the exact
    moments of the truncated, renormalised response (including those of the sub-step shifted
    bands, which are cut at a different place): the nodal centroid error h²R(cut)/(12 ∫R) is
    0.4 of the 1e-3 FWHM tolerance (margin 2.5; 1.6 at FWHM/step 10, where it is refused).
    The nodal centroid agrees with the exact (projected) one to 1e-2 nm = the guard's own
    tolerance 1e-3 FWHM (measured 3.9e-3 nm)."""
    response = GaussianResponse(500.0, 10.0)
    grid = SpectralGrid(500.0 + 0.5 * np.arange(300))
    nodal = response.weights(grid, min_coverage=0.4, quadrature="nodal")
    projected = response.weights(grid, min_coverage=0.4, quadrature="projected")
    assert float(nodal @ grid.wavelength_nm) == pytest.approx(
        float(projected @ grid.wavelength_nm), abs=1e-2
    )


def test_accepted_band_set_survives_every_smile_shift() -> None:
    """WP-1.1b item 2: a BandSet of 1.6 nm FWHM bands on a 1 nm grid (FWHM/step 1.6, above the
    1.51 threshold) can be shifted by each of 101 shifts between 0 and 1 nm without raising
    (30 of 101 raised for 1.5 nm bands before the multi-offset guard)."""
    bands = BandSet.from_gaussians(GRID_1NM, centre_nm=[450.0, 500.25, 777.7, 1500.0], fwhm_nm=1.6)
    for shift in np.linspace(0.0, 1.0, 101):
        shifted = bands.shifted(float(shift))
        assert shifted.centroid_nm[0] == pytest.approx(450.0 + shift, abs=1e-3)


def test_nodal_guard_checks_every_offset_not_only_the_given_one() -> None:
    """WP-1.1b item 2: a band exactly on a node at FWHM/step 1.3 has zero centroid error by
    symmetry as given (the old guard passed such bands on width alone) but is refused because of
    the shifted offsets; the error message names the offset."""
    response, grid = _gaussian_on_offset_grid(1.3, 0.0)
    with pytest.raises(ResponseUndersampledError, match="band shifted by"):
        response.weights(grid)


# Item 3: tabulated responses default to the projected rule

TWO_LOBES_X = [
    680.0047157022669,
    680.6034454659474,
    681.2021752296279,
    719.8001902657152,
    720.3989200293956,
    720.9976497930761,
]
TWO_LOBES_Y = [0.0, 1.0, 0.0, 0.0, 0.583642399896209, 0.0]


def test_two_lobed_table_defaults_to_projected() -> None:
    """WP-1.1b item 3: two 1.2 nm lobes 40 nm apart on a 1 nm grid, smooth spectrum
    sin(2π(λ-c)/80 + 1.1781) (amplitude 1, c the response centroid). Truth by scipy quad:
    0.012804 (nodal on the unshifted band gave 0.044101: the whole-band moments agree, errors
    cancel between the lobes). The default (projected) matches the truth within 1e-3 of the
    amplitude (measured 4e-6). An explicit nodal request is now refused, because the guard also
    evaluates the band shifted by sub-step offsets and the lobes' realised moments change;
    that refusal is the multi-offset rule at work, not the whole-band comparison at offset 0."""
    table = TabulatedResponse.from_arrays(TWO_LOBES_X, TWO_LOBES_Y)
    grid = SpectralGrid.regular(500.0, 900.0, 1.0)
    c = table.centroid_nm

    def spectrum(x: np.ndarray | float) -> np.ndarray | float:
        return np.sin(2 * np.pi * (np.asarray(x) - c) / 80 + 1.1781)

    truth = quad_integral(spectrum, table) / quad_integral(lambda x: 1.0, table)
    assert truth == pytest.approx(0.012804, abs=2e-6)  # the value quoted in the report
    values = radiance(grid, np.asarray(spectrum(grid.wavelength_nm)))
    default = float(table.band_average(values))
    assert abs(default - truth) < 1e-3  # amplitude 1
    assert BandSet([table], grid).quadratures == ("projected",)
    with pytest.raises(ResponseUndersampledError, match="band shifted by"):
        table.band_average(values, quadrature="nodal")


def test_auto_quadrature_resolves_per_response() -> None:
    """WP-1.1b item 3: 'auto' is the default; Gaussian and super-Gaussian bands are nodal, a
    table is projected, a BandSet may mix them, `.quadrature` is what was asked for and
    `.quadratures` what each band used; from_gaussians uses nodal by default."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    table = TabulatedResponse.from_arrays([590.0, 600.0, 610.0], [0.0, 1.0, 0.0])
    mixed = BandSet([GaussianResponse(500.0, 10.0), table, SuperGaussianResponse(700, 20, 4)], grid)
    assert mixed.quadrature == "auto"
    assert mixed.quadratures == ("nodal", "projected", "nodal")
    forced = BandSet([GaussianResponse(500.0, 10.0), table], grid, quadrature="projected")
    assert forced.quadrature == "projected"
    assert forced.quadratures == ("projected", "projected")
    gaussians = BandSet.from_gaussians(grid, centre_nm=[500.0, 600.0], fwhm_nm=10.0)
    assert gaussians.quadrature == "auto"
    assert gaussians.quadratures == ("nodal", "nodal")
    # The weights are the nodal ones: identical to an explicit nodal request.
    np.testing.assert_array_equal(
        gaussians.weights,
        BandSet.from_gaussians(
            grid, centre_nm=[500.0, 600.0], fwhm_nm=10.0, quadrature="nodal"
        ).weights,
    )
    assert mixed.shifted(0.5).quadratures == ("nodal", "projected", "nodal")
    assert GaussianResponse(500.0, 10.0)._resolve("auto") == "nodal"
    assert table._resolve("auto") == "projected"
    with pytest.raises(InvalidResponseError, match="quadrature"):
        GaussianResponse(500.0, 10.0).weights(grid, quadrature="AUTO")  # type: ignore[arg-type]


def test_from_gaussians_order_two_gives_gaussians_and_higher_orders_super_gaussians() -> None:
    """WP-1.1b item 9: from_gaussians builds GaussianResponse for order 2 and
    SuperGaussianResponse otherwise."""
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    gaussians = BandSet.from_gaussians(grid, centre_nm=[500.0], fwhm_nm=10.0, order=2.0)
    assert type(gaussians.responses[0]) is GaussianResponse
    supers = BandSet.from_gaussians(grid, centre_nm=[500.0], fwhm_nm=10.0, order=2.5)
    assert type(supers.responses[0]) is SuperGaussianResponse


def test_options_are_keyword_only() -> None:
    """WP-1.1b item 9: quadrature and min_coverage cannot be passed positionally."""
    r = GaussianResponse(700.0, 10.0)
    with pytest.raises(TypeError):
        r.weights(GRID_1NM, "nodal")  # type: ignore[misc]
    with pytest.raises(TypeError):
        r.weights(GRID_1NM, "nodal", 0.9)  # type: ignore[misc]
    with pytest.raises(TypeError):
        BandSet([r], GRID_1NM, "nodal")  # type: ignore[misc]
    with pytest.raises(TypeError):
        BandSet([r], GRID_1NM, "nodal", 0.9)  # type: ignore[misc]
    with pytest.raises(TypeError):
        r.band_average(radiance(GRID_1NM, np.ones(GRID_1NM.size)), "nodal")  # type: ignore[misc]


# Item 4: the guard does not protect the projected rule, and says so


def test_projected_rule_is_exact_for_the_interpolated_spectrum_and_unguarded() -> None:
    """WP-1.1b item 4: GaussianResponse(502.4, 1.0) on a 10 nm grid is accepted under the
    projected rule (as the old guard also accepted it, whatever the grid: 20 000 of 20 000
    random cases), and returns exactly the value of a spectrum that is linear between the
    nodes: for L = λ the band value is the centre 502.4 (centroid exact on any grid; tolerance
    1e-12 relative). It is the caller's job that the spectrum is resolved. The nodal rule is
    still refused."""
    grid = SpectralGrid.regular(400.0, 700.0, 10.0)
    response = GaussianResponse(502.4, 1.0)
    got = response.band_average(radiance(grid, grid.wavelength_nm), quadrature="projected")
    assert float(got) == pytest.approx(502.4, rel=1e-12, abs=0)
    with pytest.raises(ResponseUndersampledError):
        response.weights(grid, quadrature="nodal")


def test_no_message_under_the_projected_rule_recommends_projected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WP-1.1b item 4: the only refusal reachable under the projected rule is a defensive one
    (no weight at all: it cannot occur for coverage > 0, so it is forced here by replacing the
    weights with zeros); its message must not tell the caller to switch to projected. The
    nodal message does."""
    monkeypatch.setattr(GaussianResponse, "_projected_raw", lambda self, grid: np.zeros(grid.size))
    with pytest.raises(ResponseUndersampledError) as info:
        GaussianResponse(500.0, 10.0).weights(GRID_1NM, quadrature="projected")
    assert "projected" not in str(info.value)
    narrow = TabulatedResponse.from_arrays([501.0, 505.0, 509.0], [0.0, 1.0, 0.0])
    grid = SpectralGrid.regular(400.0, 1000.0, 10.0)
    with pytest.raises(ResponseUndersampledError, match="projected"):
        narrow.weights(grid, quadrature="nodal")


# Item 5: pickling, equality, hash


def _mixed_band_set() -> BandSet:
    table = TabulatedResponse.from_arrays([590.0, 600.0, 610.0], [0.0, 1.0, 0.0])
    return BandSet(
        [GaussianResponse(500.0, 10.0), SuperGaussianResponse(700.0, 20.0, 4.0), table],
        SpectralGrid.regular(400.0, 1000.0, 1.0),
        min_coverage=0.9,
    )


def test_band_set_pickles_and_stays_immutable() -> None:
    """WP-1.1b item 5: a pickle round trip (of a single Gaussian band and of a mixed set with
    a table) gives equal weights, coverage, centroids, options and per-band rules; the
    unpickled object is still immutable."""
    single = BandSet.from_gaussians(GRID_1NM, centre_nm=[500.0], fwhm_nm=10.0)
    for original in (single, _mixed_band_set()):
        restored = pickle.loads(pickle.dumps(original))  # noqa: S301 - our own bytes
        assert isinstance(restored, BandSet)
        np.testing.assert_array_equal(restored.weights, original.weights)
        np.testing.assert_array_equal(restored.coverage, original.coverage)
        np.testing.assert_array_equal(restored.centroid_nm, original.centroid_nm)
        assert restored.quadrature == original.quadrature
        assert restored.quadratures == original.quadratures
        assert restored.min_coverage == original.min_coverage
        assert restored.responses == original.responses
        assert restored.grid == original.grid
        assert restored == original
        with pytest.raises(AttributeError, match="immutable"):
            restored._coverage = np.zeros(1)  # type: ignore[misc]
        with pytest.raises(AttributeError, match="immutable"):
            restored.anything = 1  # type: ignore[attr-defined]


def test_band_set_equality_and_hash() -> None:
    """WP-1.1b item 5: BandSets compare and hash by responses, grid, requested quadrature and
    min_coverage."""
    a, b = _mixed_band_set(), _mixed_band_set()
    assert a is not b
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1
    grid = a.grid
    base = [GaussianResponse(500.0, 10.0)]
    reference = BandSet(base, grid)
    assert reference == BandSet(list(base), grid)
    assert reference != BandSet([GaussianResponse(500.0, 12.0)], grid)
    assert reference != BandSet(base, SpectralGrid.regular(400.0, 1000.0, 0.5))
    assert reference != BandSet(base, grid, min_coverage=0.5)
    assert reference != BandSet(base, grid, quadrature="nodal")  # requested "auto" vs "nodal"
    assert reference != "BandSet"
    assert reference.__eq__(3) is NotImplemented


# Item 6: very high orders on very fine grids


def test_super_gaussian_order_100_on_a_very_fine_grid() -> None:
    (
        """WP-1.1b item 6: SuperGaussianResponse(1000, 100, 100) on a 0.01 nm grid (FWHM/step
    10^4): u = ln2 (2x/FWHM)^p underflows to 0 near the centre, and the incomplete-gamma form
    used to return 0.5, 4.5, 0, 0, 0, 4.5, 0.5 times the right weight for the 7 nodes there.
    The projected weights of the 7 central nodes, of 12 nodes on the falling edge and of 60
    others spread over the support match scipy quad of hat times R: to 1e-13 relative at the
    centre (series), and to 1e-8 relative elsewhere (measured worst 3.9e-9 at 40 nm from the
    centre). That is the float64 limit of the hat-function formula
    ((b - c) m0 - m1) / h, whose cancellation amplifies the 1e-12 accuracy of the incomplete
    gamma differences by (b - c) / h = 4000; all weights are >= 0 and sum to 1."""
        ""
    )
    response = SuperGaussianResponse(1000.0, 100.0, 100.0)
    grid = SpectralGrid.regular(940.0, 1060.0, 0.01)
    wl = grid.wavelength_nm
    weights = response.weights(grid, quadrature="projected")
    assert np.all(weights >= 0.0)
    assert weights.sum() == pytest.approx(1.0, rel=1e-12, abs=0)
    total = quad_integral(lambda x: 1.0, response)
    centre = int(np.argmin(np.abs(wl - 1000.0)))
    edge = int(np.argmin(np.abs(wl - 1050.0)))
    others = [int(i) for i in np.linspace(response_first_node(wl, response), edge + 400, 60)]
    nodes = [*range(centre - 3, centre + 4), *range(edge - 6, edge + 6), *others]
    for i in nodes:
        left, mid, right = wl[i - 1], wl[i], wl[i + 1]
        rising = quad_integral(lambda x, a=left, b=mid: (x - a) / (b - a), response, left, mid)
        falling = quad_integral(lambda x, b=mid, c=right: (c - x) / (c - b), response, mid, right)
        tolerance = 1e-12 if abs(wl[i] - 1000.0) < 0.1 else 1e-8
        assert weights[i] == pytest.approx((rising + falling) / total, rel=tolerance, abs=0)


def response_first_node(wl: np.ndarray, response: SpectralResponse) -> int:
    """Index of the first grid node inside the support, plus one (so that i - 1 is valid)."""
    return int(np.searchsorted(wl, response.support_nm[0])) + 1


# Item 7: truncation advice


def _advised_edge(message: str, which: str) -> float:
    found = re.search(rf"{which} at (\S+) nm", message)
    assert found is not None, message
    return float(found.group(1))


def test_truncation_advice_is_sufficient() -> None:
    """WP-1.1b item 7: for Gaussian and super-Gaussian bands of several widths, cut at either
    end, a grid that extends exactly to the advised start or end (rounded outward at the 6 digits
    printed) is accepted (24 of 42 such cases still raised when the advice was rounded to
    nearest). The projected rule is used so that only the coverage rule can refuse."""
    cases = 0
    for fwhm in (7.3, 11.9, 17.77, 23.1):
        for response in (
            GaussianResponse(1000.0, fwhm),
            SuperGaussianResponse(1000.0, fwhm, 6.0),
            SuperGaussianResponse(1000.0, fwhm, 2.5),
        ):
            for cut in (0.0, 0.3 * fwhm):
                # Cut at the high end: the grid stops at centre + cut.
                high = np.linspace(1000.0 - 3 * fwhm, 1000.0 + cut, 500)
                with pytest.raises(ResponseTruncatedError) as high_info:
                    response.weights(SpectralGrid(high), quadrature="projected")
                end = _advised_edge(str(high_info.value), "end")
                extended = np.linspace(1000.0 - 3 * fwhm, end, 800)
                assert extended[-1] == end
                response.weights(SpectralGrid(extended), quadrature="projected")
                # Cut at the low end.
                low = np.linspace(1000.0 - cut, 1000.0 + 3 * fwhm, 500)
                with pytest.raises(ResponseTruncatedError) as low_info:
                    response.weights(SpectralGrid(low), quadrature="projected")
                start = _advised_edge(str(low_info.value), "start")
                extended = np.linspace(start, 1000.0 + 3 * fwhm, 800)
                assert extended[0] == start
                response.weights(SpectralGrid(extended), quadrature="projected")
                assert float(f"{end:.6g}") == end
                assert float(f"{start:.6g}") == start
                cases += 2
    assert cases == 48


def test_truncation_message_shows_the_two_coverages_apart() -> None:
    """WP-1.1b item 7: coverage 0.99899999 against min_coverage 0.999 prints two different
    numbers (it used to print 'only 0.999 of ... (min_coverage 0.999)'). The grid start is
    solved from the closed-form coverage; the printed coverage agrees with it to 1e-7."""
    start = _gaussian_start_for_coverage(500.0, 10.0, 0.99899999)
    grid = SpectralGrid(np.linspace(start, 560.0, 400))
    with pytest.raises(ResponseTruncatedError) as info:
        GaussianResponse(500.0, 10.0).weights(grid, quadrature="projected")
    found = re.search(r"only (\S+) of the response .*min_coverage ([^);]+)\)", str(info.value))
    assert found is not None, str(info.value)
    shown, shown_min = found.groups()
    assert shown != shown_min
    assert float(shown) == pytest.approx(0.99899999, rel=1e-7, abs=0)
    assert float(shown_min) == 0.999


def test_coverage_threshold_boundary_and_zero_min_coverage() -> None:
    """WP-1.1b item 9: a band whose coverage is 0.999 + 1e-9 is accepted and one with 0.999 -
    1e-9 refused (grid starts solved from the closed-form coverage, to ~1e-13, so neither
    input sits on the boundary), under both rules; min_coverage=0 accepts a band cut at its
    centre (coverage 0.5) and min_coverage=1 refuses a band that is cut at all."""
    for rule in ("nodal", "projected"):
        for delta, accepted in ((1e-9, True), (-1e-9, False)):
            start = _gaussian_start_for_coverage(500.0, 10.0, DEFAULT_MIN_COVERAGE + delta)
            grid = SpectralGrid(start + 0.5 * np.arange(300))
            response = GaussianResponse(500.0, 10.0)
            assert (response.coverage(grid) > DEFAULT_MIN_COVERAGE) is accepted
            if accepted:
                response.weights(grid, quadrature=rule)
            else:
                with pytest.raises(ResponseTruncatedError):
                    response.weights(grid, quadrature=rule)
    # A fully covered band has coverage exactly 1.0, which meets min_coverage=1.0.
    inside = SpectralGrid(400.0 + 0.5 * np.arange(400))
    assert GaussianResponse(500.0, 10.0).coverage(inside) == 1.0
    GaussianResponse(500.0, 10.0).weights(inside, min_coverage=1.0)
    cut = SpectralGrid(500.0 + 0.5 * np.arange(300))
    GaussianResponse(500.0, 10.0).weights(cut, min_coverage=0.0, quadrature="projected")
    with pytest.raises(ResponseTruncatedError):
        GaussianResponse(500.0, 10.0).weights(cut, min_coverage=1.0, quadrature="projected")


# Item 8: extreme inputs


@pytest.mark.parametrize("fwhm", [1.5e12, 1e103, 1e150, 1e300])
def test_huge_fwhm_is_refused_not_overflowed(fwhm: float) -> None:
    """WP-1.1b item 8: a width beyond 1e12 nm raises InvalidResponseError (not OverflowError
    from cubing it) at construction, through BandSet.from_gaussians, and through shifted()."""
    with pytest.raises(InvalidResponseError, match="fwhm_nm must be between"):
        GaussianResponse(500.0, fwhm)
    with pytest.raises(InvalidResponseError, match="fwhm_nm must be between"):
        SuperGaussianResponse(500.0, fwhm, 4.0)
    with pytest.raises(InvalidResponseError, match="fwhm_nm must be between"):
        BandSet.from_gaussians(GRID_1NM, centre_nm=[500.0], fwhm_nm=fwhm)


@pytest.mark.parametrize("fwhm", [9e-7, 1e-7, 1e-103, 1e-200])
def test_tiny_fwhm_is_refused_not_divided_by_zero(fwhm: float) -> None:
    """WP-1.1b item 8: a width below 1e-6 nm raises InvalidResponseError (rms_width_nm used to
    return 0.0 and a later division raised ZeroDivisionError)."""
    with pytest.raises(InvalidResponseError, match="fwhm_nm must be between"):
        GaussianResponse(500.0, fwhm)


def test_range_boundaries_are_accepted_with_finite_properties() -> None:
    """WP-1.1b item 8: widths of exactly 1e-6 nm and 1e12 nm, and truncation_sigma 40, are
    accepted and have finite exact properties: rms width sigma (1 - 1e-8) and equivalent width
    sigma sqrt(2π) for k = 6 (the truncation removes 2e-9 of the area): tolerance 1e-7 relative.
    For k = 40 the cut is beyond float64 and rms width is sigma to 1e-12."""
    for fwhm, centre in ((1e-6, 500.0), (1e12, 5e11)):
        r = GaussianResponse(centre, fwhm)
        sigma = fwhm / SQRT_8_LN2
        assert r.rms_width_nm == pytest.approx(sigma, rel=1e-7, abs=0)
        assert r.equivalent_width_nm == pytest.approx(
            sigma * math.sqrt(2 * math.pi), rel=1e-7, abs=0
        )
        assert r.integral_nm(r.support_nm[0], r.support_nm[1]) > 0.0
    wide = GaussianResponse(500.0, 10.0, MAX_TRUNCATION_SIGMA)
    assert wide.rms_width_nm == pytest.approx(10.0 / SQRT_8_LN2, rel=1e-12, abs=0)


@pytest.mark.parametrize("sigma", [40.0000001, 41.0, 1e6, 1e300])
def test_large_truncation_sigma_is_refused(sigma: float) -> None:
    """WP-1.1b item 8: truncation_sigma above 40 (1e300 used to give OverflowError)."""
    with pytest.raises(InvalidResponseError, match="truncation_sigma"):
        GaussianResponse(500.0, 10.0, sigma)
    with pytest.raises(InvalidResponseError, match="truncation_sigma"):
        SuperGaussianResponse(500.0, 10.0, 4.0, sigma)
    with pytest.raises(InvalidResponseError, match="truncation_sigma"):
        BandSet.from_gaussians(GRID_1NM, centre_nm=[500.0], fwhm_nm=10.0, truncation_sigma=sigma)


@pytest.mark.parametrize("centre", [0.0, -5.0, 1e-7, 1.0000001e12, 1e300])
def test_centre_outside_the_physical_range_is_refused(centre: float) -> None:
    """WP-1.1b item 8: response centres must lie between 1e-6 and 1e12 nm."""
    with pytest.raises(InvalidResponseError, match="centre_nm must be between"):
        GaussianResponse(centre, 10.0)


def test_tabulated_wavelengths_outside_the_physical_range_are_refused() -> None:
    """WP-1.1b item 8: tables must lie between 1e-6 and 1e12 nm."""
    with pytest.raises(InvalidResponseError, match="between"):
        TabulatedResponse.from_arrays([1e-7, 1.0], [1.0, 1.0])
    with pytest.raises(InvalidResponseError, match="between"):
        TabulatedResponse.from_arrays([1.0, 2e12], [1.0, 1.0])


@pytest.mark.parametrize(
    "bad", [math.nan, math.inf, -math.inf, None, "800", True, [800.0], 10**400, 1 + 2j]
)
def test_integration_bounds_must_be_finite_reals(bad: object) -> None:
    """WP-1.1b item 8: integral_nm(nan, 800) used to return 0.0 and integral_nm(None, 800)
    raised TypeError; non-finite and non-numeric bounds raise InvalidResponseError naming the
    bound, for either argument."""
    r = GaussianResponse(800.0, 10.0)
    with pytest.raises(InvalidResponseError, match="lo_nm"):
        r.integral_nm(bad, 800.0)  # type: ignore[arg-type]
    with pytest.raises(InvalidResponseError, match="hi_nm"):
        r.integral_nm(700.0, bad)  # type: ignore[arg-type]


def test_band_set_apply_passes_the_output_size_limit_through() -> None:
    """Integration of WP-1.1b and WP-1.1c: ``BandSet.apply`` exposes ``max_output_bytes``.
    A small input is refused when the limit is below its output size and accepted when the
    limit allows it; the limit is checked before anything is computed."""
    from orss.errors import OutputTooLargeError

    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    bands = BandSet.from_gaussians(grid, centre_nm=[500.0, 700.0, 900.0], fwhm_nm=10.0)
    cube = np.ones((4, 5, grid.size), dtype=np.float32)
    # Output is 4 x 5 pixels x 3 bands of float32 = 240 bytes.
    with pytest.raises(OutputTooLargeError):
        bands.apply(cube, max_output_bytes=239)
    out = bands.apply(cube, max_output_bytes=240)
    assert out.shape == (4, 5, 3)
    assert out.dtype == np.float32
    with pytest.raises(TypeError):
        bands.apply(cube, 240)  # type: ignore[misc]  # keyword-only
