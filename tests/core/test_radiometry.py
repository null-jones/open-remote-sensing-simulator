"""Tests for orss.core.radiometry: Planck and photon conversion (WP-1.1 AC8).

Oracles use CODATA values typed in here (h, c, k, e are exact in the 2019 SI, so CODATA
2018 and 2022 agree; the Stefan-Boltzmann and Wien constants are quoted to 10 significant
figures), so the tests are independent of both the implementation and scipy.constants
(which carries CODATA 2022 in the installed SciPy).
"""

import math
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from orss.core import (
    Quantity,
    SpectralGrid,
    Spectrum,
    photon_radiance_to_radiance,
    planck_spectral_radiance,
    radiance_to_photon_radiance,
)
from orss.errors import InvalidPhysicalInputError, InvalidSpectrumError, SpectrumShapeError

HYPOTHESIS = settings(max_examples=60, deadline=None, database=None, derandomize=True)

# CODATA 2018 (Tiesinga et al., Rev. Mod. Phys. 93, 025010, 2021); unchanged in CODATA 2022.
H = 6.62607015e-34  # J s, exact
C = 299792458.0  # m s^-1, exact
K = 1.380649e-23  # J K^-1, exact
E_CHARGE = 1.602176634e-19  # C, exact
STEFAN_BOLTZMANN = 5.670374419e-8  # W m^-2 K^-4, 10 significant figures
WIEN_B = 2.897771955e-3  # m K, 10 significant figures
HC_EV_NM = 1239.841984  # eV nm, 10 significant figures


def planck_from_frequency_form(wavelength_nm: float, temperature_k: float) -> float:
    """Independent oracle: B_nu = 2 h nu^3 / c^2 / (e^(h nu / k T) - 1) per Hz, converted to
    per nm with |d nu / d lambda| = c / lambda^2 and 1e-9 m per nm."""
    lam_m = wavelength_nm * 1e-9
    nu = C / lam_m
    b_nu = 2.0 * H * nu**3 / C**2 / math.expm1(H * nu / (K * temperature_k))
    return b_nu * C / lam_m**2 * 1e-9


@pytest.mark.parametrize("temperature_k", [300.0, 5772.0])
def test_wien_displacement_peak(temperature_k: float) -> None:
    """WP-1.1 AC8: the peak of B(λ) is at b / T (Wien), within 0.1 % (AC) and in fact 1e-6.

    The peak is located numerically from B values by a bounded scalar minimiser; locating
    a quadratic maximum from function values is limited to ~sqrt(eps) ≈ 1.5e-8 relative, so
    1e-6 is a safe bound that still catches any wrong exponent or constant.
    """
    expected_nm = WIEN_B / temperature_k * 1e9
    result = minimize_scalar(
        lambda lam: -float(planck_spectral_radiance(lam, temperature_k)) / 1e3,
        bounds=(0.5 * expected_nm, 2.0 * expected_nm),
        method="bounded",
        options={"xatol": 1e-9 * expected_nm},
    )
    assert result.x == pytest.approx(expected_nm, rel=1e-3, abs=0)
    assert result.x == pytest.approx(expected_nm, rel=1e-6, abs=0)


@pytest.mark.parametrize("temperature_k", [300.0, 5772.0])
def test_stefan_boltzmann_integral(temperature_k: float) -> None:
    """WP-1.1 AC8: π ∫ B dλ = sigma T^4 within 0.1 % (AC) and in fact 1e-9.

    quad over ln λ from λ_peak/30 to 3000 λ_peak. Truncation: below, x > 149 so the tail is
    < e^-140; above, the Rayleigh-Jeans tail fraction is (15/π^4) x^3/3 = 2.3e-10 at
    x = 4.965/3000. quad's relative accuracy is set to 1e-12, and sigma is quoted to 10
    digits (relative rounding up to 1e-10), so 1e-9 bounds the sum with margin.
    """
    peak_nm = WIEN_B / temperature_k * 1e9

    def integrand(log_lam: float) -> float:
        lam = math.exp(log_lam)
        return float(planck_spectral_radiance(lam, temperature_k)) * lam

    integral, _ = quad(
        integrand, math.log(peak_nm / 30), math.log(peak_nm * 3000), epsrel=1e-12, limit=200
    )
    expected = STEFAN_BOLTZMANN * temperature_k**4
    assert math.pi * integral == pytest.approx(expected, rel=1e-3, abs=0)
    assert math.pi * integral == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.parametrize(
    ("wavelength_nm", "temperature_k"),
    [(400.0, 5772.0), (550.0, 5772.0), (1000.0, 3000.0), (2500.0, 300.0), (10000.0, 300.0)],
)
def test_planck_matches_frequency_form(wavelength_nm: float, temperature_k: float) -> None:
    """WP-1.1 AC8: equals the frequency-form Planck law converted to per nm (independent
    formula and constants). Tolerance 1e-12 relative: a few roundings in each evaluation."""
    got = planck_spectral_radiance(wavelength_nm, temperature_k)
    assert got == pytest.approx(
        planck_from_frequency_form(wavelength_nm, temperature_k), rel=1e-12, abs=0
    )


def test_planck_reference_magnitude_at_500_nm_5772_k() -> None:
    """WP-1.1 AC8: unit sanity: the 5772 K blackbody at 500 nm is 2.624e13 W m^-2 sr^-1 m^-1
    (hand evaluation: x = 4.985, 2hc^2/λ^5 = 3.811e15, e^x - 1 = 145.3), i.e. 2.624e4 per
    nm. 1 % tolerance: a check of the per-nm scaling, not a precision test."""
    assert planck_spectral_radiance(500.0, 5772.0) == pytest.approx(2.624e4, rel=1e-2, abs=0)


@pytest.mark.parametrize("wavelength_nm", [1e9, 1e10, 1e11, 1e12])
def test_rayleigh_jeans_limit_is_accurate(wavelength_nm: float) -> None:
    """WP-1.1 AC8: for x = hc/(λkT) << 1, B = (2 c k T / λ^4)(1 - x/2 + x^2/12) to O(x^4).

    Wavelengths 1 m to 1 km at 300 K give x from 4.8e-5 to 4.8e-8. Tolerance 1e-11
    relative: the series truncation is < x^4/720 and rounding is ~1e-15; computing e^x - 1
    instead of expm1 loses ~eps/x, i.e. 5e-12 to 5e-9 here, and fails.
    """
    temp_k = 300.0
    lam_m = wavelength_nm * 1e-9
    x = H * C / (lam_m * K * temp_k)
    expected = 2 * C * K * temp_k / lam_m**4 * (1 - x / 2 + x * x / 12) * 1e-9
    assert planck_spectral_radiance(wavelength_nm, temp_k) == pytest.approx(
        expected, rel=1e-11, abs=0
    )


@pytest.mark.parametrize("x_target", [650.0, 699.9, 700.1, 720.0])
def test_wien_limit_on_both_sides_of_the_branch(x_target: float) -> None:
    """WP-1.1 AC8: near and beyond x = 700 (the switch to log form) B equals the Wien form
    2 h c^2 λ^-5 e^-x (exact to < e^-650). Tolerance 1e-10 relative: log-form rounding on
    exponents of ~700 (700 eps ≈ 1.6e-13) with margin."""
    lam_nm = 100.0
    lam_m = lam_nm * 1e-9
    temp_k = H * C / (lam_m * K * x_target)
    x = H * C / (lam_m * K * temp_k)
    expected = 2 * H * C**2 / lam_m**5 * math.exp(-x) * 1e-9
    assert planck_spectral_radiance(lam_nm, temp_k) == pytest.approx(expected, rel=1e-10, abs=0)


def test_planck_broadcasts_and_has_no_warnings_at_extremes() -> None:
    """WP-1.1 AC8 (item 16): (k, 1) temperatures by (n,) wavelengths give (k, n); extreme but
    valid inputs produce finite non-negative values without warnings (the suite turns
    warnings into errors); a radiance beyond float64 raises instead of returning inf;
    shapes that do not broadcast raise SpectrumShapeError."""
    wavelengths = np.array([1e-6, 1e-3, 1.0, 500.0, 1e6, 1e11, 1e12])
    temperatures = np.array([1e-300, 1e-3, 1.0, 300.0, 5772.0, 1e8])[:, None]
    values = planck_spectral_radiance(wavelengths, temperatures)
    assert values.shape == (6, 7)
    assert values.dtype == np.float64
    assert np.all(np.isfinite(values))
    assert np.all(values >= 0.0)
    with pytest.raises(InvalidPhysicalInputError, match="overflows"):
        planck_spectral_radiance(500.0, 1e300)
    with pytest.raises(SpectrumShapeError, match="broadcast"):
        planck_spectral_radiance([500.0, 600.0, 700.0], [300.0, 400.0])
    with pytest.raises(InvalidPhysicalInputError, match="masked"):
        planck_spectral_radiance(np.ma.masked_array([500.0]), 300.0)


@pytest.mark.parametrize(
    ("wavelength_nm", "temperature_k"),
    [(1e12, 1e308), (1e12, 1e306), (1e12, 1e303)],
)
def test_rayleigh_jeans_branch_at_extreme_arguments(
    wavelength_nm: float, temperature_k: float
) -> None:
    """WP-1.1 AC8 (item 18): where x = hc/(λkT) is a subnormal (λT above ~1e312 nm K; the
    largest accepted wavelength is 1e12 nm), B is the Rayleigh-Jeans value
    2 c k T / λ^4 (closed form, exact to O(x)), not inf or NaN.
    Tolerance 1e-11: the log form's rounding on exponents near 500."""
    lam_m = wavelength_nm * 1e-9
    expected = 2 * C * K * temperature_k / lam_m**4 * 1e-9
    got = planck_spectral_radiance(wavelength_nm, temperature_k)
    assert got == pytest.approx(expected, rel=1e-11, abs=0)


@HYPOTHESIS
@given(
    wavelength_nm=st.floats(100.0, 1e5),
    t_low=st.floats(50.0, 6000.0),
    factor=st.floats(1.001, 10.0),
)
def test_planck_increases_with_temperature(
    wavelength_nm: float, t_low: float, factor: float
) -> None:
    """WP-1.1 AC8: ∂B/∂T > 0 at every wavelength (a property of Planck's law)."""
    low = planck_spectral_radiance(wavelength_nm, t_low)
    high = planck_spectral_radiance(wavelength_nm, t_low * factor)
    assert high > low or (low == 0.0 and high >= 0.0)


@pytest.mark.parametrize(
    ("wavelength", "temperature", "match"),
    [
        (500.0, 0.0, "temperature_k"),
        (500.0, -10.0, "temperature_k"),
        (500.0, math.nan, "temperature_k"),
        (500.0, math.inf, "temperature_k"),
        (0.0, 300.0, "wavelength_nm"),
        (-500.0, 300.0, "wavelength_nm"),
        ([500.0, math.nan], 300.0, "wavelength_nm"),
        ("500", 300.0, "real numbers"),
    ],
)
def test_planck_rejects_invalid_input(wavelength: object, temperature: object, match: str) -> None:
    """WP-1.1 AC8: non-positive or non-finite wavelength or temperature raises."""
    with pytest.raises(InvalidPhysicalInputError, match=match):
        planck_spectral_radiance(wavelength, temperature)  # type: ignore[arg-type]


# ------------------------------------------------------------------ photons


def test_photon_radiance_against_photon_energy_in_ev() -> None:
    """WP-1.1 AC8: 1 W m^-2 sr^-1 nm^-1 at 1000 nm is 1 / E_photon photons per second, with
    E_photon = 1239.841984 eV nm / 1000 nm (CODATA, 10 digits, so 1e-9 relative)."""
    photon_energy_j = HC_EV_NM / 1000.0 * E_CHARGE
    assert radiance_to_photon_radiance(radiance=1.0, wavelength_nm=1000.0) == pytest.approx(
        1 / photon_energy_j, rel=1e-9, abs=0
    )
    assert photon_radiance_to_radiance(
        photon_radiance=1 / photon_energy_j, wavelength_nm=1000.0
    ) == pytest.approx(1.0, rel=1e-9, abs=0)


@HYPOTHESIS
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 20))
def test_photon_round_trip_and_broadcasting(seed: int, n: int) -> None:
    """WP-1.1 AC8: (..., n) radiance with (n,) wavelengths; the round trip is the identity to
    4 eps; the factor is linear in λ (independent check: ratio of two wavelengths)."""
    rng = np.random.default_rng(seed)
    wl = np.sort(rng.uniform(300.0, 3000.0, n))
    radiance = rng.uniform(0.0, 100.0, (3, n))
    photons = radiance_to_photon_radiance(radiance=radiance, wavelength_nm=wl)
    assert photons.shape == (3, n)
    np.testing.assert_allclose(
        photon_radiance_to_radiance(photon_radiance=photons, wavelength_nm=wl),
        radiance,
        rtol=4e-16 * 4,
    )
    per_watt = radiance_to_photon_radiance(radiance=np.ones(n), wavelength_nm=wl)
    np.testing.assert_allclose(per_watt / per_watt[0], wl / wl[0], rtol=1e-15)


def test_photon_conversion_propagates_nan_and_rejects_bad_input() -> None:
    """WP-1.1 AC8 (items 6, 14, 16): NaN and masked values stay missing; invalid
    wavelengths, Spectrum arguments, positional calls, non-broadcasting shapes, infinities
    and overflow raise specific errors."""
    out = radiance_to_photon_radiance(radiance=[1.0, np.nan], wavelength_nm=[500.0, 600.0])
    assert np.isfinite(out[0])
    assert np.isnan(out[1])
    masked = np.ma.masked_array([1.0, -9999.0], mask=[False, True])
    assert np.isnan(radiance_to_photon_radiance(radiance=masked, wavelength_nm=500.0)[1])
    with pytest.raises(TypeError):
        radiance_to_photon_radiance(1.0, 500.0)  # type: ignore[misc]
    with pytest.raises(TypeError):
        photon_radiance_to_radiance(1.0, 500.0)  # type: ignore[misc]
    with pytest.raises(InvalidPhysicalInputError):
        radiance_to_photon_radiance(radiance=1.0, wavelength_nm=0.0)
    with pytest.raises(InvalidPhysicalInputError):
        photon_radiance_to_radiance(photon_radiance=1.0, wavelength_nm=-1.0)
    with pytest.raises(InvalidPhysicalInputError):
        photon_radiance_to_radiance(photon_radiance=1.0, wavelength_nm=np.inf)
    with pytest.raises(InvalidPhysicalInputError, match="masked"):
        radiance_to_photon_radiance(radiance=1.0, wavelength_nm=np.ma.masked_array([500.0]))
    grid = SpectralGrid([500.0, 600.0])
    spectrum = Spectrum(grid, [1.0, 2.0], Quantity.RADIANCE)
    with pytest.raises(InvalidSpectrumError, match=r"spectrum\.values"):
        radiance_to_photon_radiance(radiance=spectrum, wavelength_nm=grid.wavelength_nm)  # type: ignore[arg-type]
    with pytest.raises(InvalidSpectrumError, match=r"spectrum\.values"):
        photon_radiance_to_radiance(photon_radiance=[1.0, 2.0], wavelength_nm=spectrum)  # type: ignore[arg-type]
    with pytest.raises(SpectrumShapeError, match="broadcast"):
        radiance_to_photon_radiance(radiance=np.ones((2, 3)), wavelength_nm=[500.0, 600.0])
    with pytest.raises(InvalidSpectrumError, match="infinities"):
        radiance_to_photon_radiance(radiance=[np.inf], wavelength_nm=500.0)
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        radiance_to_photon_radiance(radiance=1e300, wavelength_nm=1e6)


# ------------------------------------------------------------------ extreme wavelengths


def test_ordinary_inputs_are_unchanged_by_the_range_check() -> None:
    """WP-1.1c item 6: on 200 nm to 100 um and 150 K to 6000 K the result equals an independent
    Planck expression (frequency form, written above) to 1e-10 relative. Tolerance: the two
    forms differ by a few roundings (~1e-15); 1e-10 leaves room for exp(-x) at x up to 480."""
    wavelengths = np.geomspace(200.0, 1e5, 25)
    temperatures = np.geomspace(150.0, 6000.0, 13)
    got = planck_spectral_radiance(wavelengths, temperatures[:, None])
    expected = np.array(
        [[planck_from_frequency_form(w, t) for w in wavelengths] for t in temperatures]
    )
    assert expected.min() > 0.0  # no point is trivially 0 == 0
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("bad_nm", [1e-320, 1e-300, 1e-7, 1e13, 1e300, 5e-324])
def test_out_of_range_wavelengths_are_refused_without_warnings(bad_nm: float) -> None:
    """WP-1.1c item 6: wavelengths outside 1e-6 to 1e12 nm raise InvalidPhysicalInputError in
    all three functions, and no path emits a warning (the cases that used to give a
    divide-by-zero warning, a misleading overflow error or a silent NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(InvalidPhysicalInputError, match="1e-06 to 1e\\+12 nm"):
            planck_spectral_radiance(bad_nm, 300.0)
        for photon in (1.0, 1e-320, 0.0):
            with pytest.raises(InvalidPhysicalInputError, match="1e-06 to 1e\\+12 nm"):
                photon_radiance_to_radiance(photon_radiance=photon, wavelength_nm=bad_nm)
            with pytest.raises(InvalidPhysicalInputError, match="1e-06 to 1e\\+12 nm"):
                radiance_to_photon_radiance(radiance=photon, wavelength_nm=bad_nm)
        # an array with one bad element is refused as a whole
        with pytest.raises(InvalidPhysicalInputError):
            planck_spectral_radiance([500.0, bad_nm], 300.0)


def test_range_ends_are_accepted_and_warning_free() -> None:
    """WP-1.1c item 6: the documented end points 1e-6 nm and 1e12 nm (inclusive) give finite
    values in all three functions, with no warning, also for subnormal inputs."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for nm in (1e-6, 1e12):
            assert np.isfinite(planck_spectral_radiance(nm, 300.0))
            for value in (1.0, 1e-320):
                assert np.isfinite(
                    photon_radiance_to_radiance(photon_radiance=value, wavelength_nm=nm)
                )
                assert np.isfinite(radiance_to_photon_radiance(radiance=value, wavelength_nm=nm))
        assert np.isfinite(photon_radiance_to_radiance(photon_radiance=1e300, wavelength_nm=1e12))
        # tiny value times tiny conversion factor underflows to 0, not a warning or NaN
        assert photon_radiance_to_radiance(photon_radiance=1e-320, wavelength_nm=1e12) == 0.0
        # 0 photons stay 0, NaN stays NaN
        assert photon_radiance_to_radiance(photon_radiance=0.0, wavelength_nm=500.0) == 0.0
        assert np.isnan(photon_radiance_to_radiance(photon_radiance=np.nan, wavelength_nm=500.0))


def test_extreme_but_accepted_planck_inputs_do_not_warn() -> None:
    """WP-1.1c item 6: the corners of the accepted range with extreme temperatures raise no
    warning: the Wien tail underflows to exactly 0 (a value, not an error), the far
    Rayleigh-Jeans corner equals 2 c k T / λ^4 (closed form, 1e-11 relative), and a radiance
    beyond float64 raises the specific error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert planck_spectral_radiance(1e-6, 5e-324) == 0.0
        assert planck_spectral_radiance(1e12, 5e-324) == 0.0
        corner = planck_spectral_radiance(1e12, 1e308)
        with pytest.raises(InvalidPhysicalInputError, match="overflows"):
            planck_spectral_radiance(1e-6, 1e308)
    expected = 2 * C * K * 1e308 / (1e12 * 1e-9) ** 4 * 1e-9
    assert corner == pytest.approx(expected, rel=1e-11, abs=0)
