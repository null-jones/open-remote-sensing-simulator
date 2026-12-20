"""Tests for orss.core.units: micrometre and wavenumber conversions (WP-1.1 AC8)."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import trapezoid

from orss.core import (
    Quantity,
    density_per_cm1_to_per_nm,
    density_per_um_to_per_nm,
    nm_to_um,
    nm_to_wavenumber_cm1,
    planck_spectral_radiance,
    spectrum_from_um,
    spectrum_from_wavenumber_cm1,
    um_to_nm,
    wavenumber_cm1_to_nm,
)
from orss.errors import (
    InvalidGridError,
    InvalidPhysicalInputError,
    InvalidSpectrumError,
    SpectrumShapeError,
)

HYPOTHESIS = settings(max_examples=60, deadline=None, database=None, derandomize=True)

H = 6.62607015e-34  # J s, CODATA 2018 exact
C = 299792458.0  # m s^-1, exact
K = 1.380649e-23  # J K^-1, exact


def test_coordinate_conversions_by_hand() -> None:
    """WP-1.1 AC8: 1.5 µm = 1500 nm; 10000 cm^-1 = 1000 nm; 4000 cm^-1 = 2500 nm."""
    np.testing.assert_array_equal(um_to_nm([0.4, 1.5, 2.5]), [400.0, 1500.0, 2500.0])
    np.testing.assert_allclose(nm_to_um([400.0, 1500.0]), [0.4, 1.5], rtol=1e-15)
    np.testing.assert_array_equal(
        wavenumber_cm1_to_nm([25000.0, 10000.0, 4000.0]), [400, 1000, 2500]
    )
    np.testing.assert_array_equal(nm_to_wavenumber_cm1([400.0, 2500.0]), [25000.0, 4000.0])


def test_wavenumber_conversion_reverses_order() -> None:
    """WP-1.1 AC8: increasing wavenumbers map to decreasing wavelengths (element-wise)."""
    wl = wavenumber_cm1_to_nm([4000.0, 5000.0, 10000.0])
    assert np.all(np.diff(wl) < 0)


@HYPOTHESIS
@given(st.lists(st.floats(1e-3, 1e7), min_size=1, max_size=20))
def test_round_trips(values: list[float]) -> None:
    """WP-1.1 AC8: um<->nm and cm^-1<->nm round trips to 2 eps relative."""
    x = np.array(values)
    np.testing.assert_allclose(nm_to_um(um_to_nm(x)), x, rtol=4.5e-16)
    np.testing.assert_allclose(nm_to_wavenumber_cm1(wavenumber_cm1_to_nm(x)), x, rtol=4.5e-16)


@pytest.mark.parametrize(
    "function", [um_to_nm, nm_to_um, wavenumber_cm1_to_nm, nm_to_wavenumber_cm1]
)
@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, [1.0, -2.0]])
def test_coordinate_conversions_reject_invalid(function: object, bad: object) -> None:
    """WP-1.1 AC8: wavelengths and wavenumbers must be finite and > 0."""
    with pytest.raises(InvalidPhysicalInputError):
        function(bad)  # type: ignore[operator]


def test_density_per_um_to_per_nm() -> None:
    """WP-1.1 AC8: 1000 W m^-2 sr^-1 µm^-1 = 1 W m^-2 sr^-1 nm^-1; NaN propagates."""
    out = density_per_um_to_per_nm([1000.0, np.nan])
    assert out[0] == 1.0
    assert np.isnan(out[1])


@pytest.mark.parametrize(
    ("wavelength_nm", "temperature_k"), [(500.0, 5772.0), (1600.0, 3000.0), (10000.0, 300.0)]
)
def test_density_jacobian_converts_planck_per_wavenumber_to_per_nm(
    wavelength_nm: float, temperature_k: float
) -> None:
    """WP-1.1 AC8: Planck's law per cm^-1, B_nu = 2 h c^2 nu^3 / (e^(h c nu / k T) - 1) (nu in
    m^-1, x 100 for per cm^-1; an independent formula), converted with the Jacobian, equals
    planck_spectral_radiance per nm. Tolerance 1e-12 relative: rounding."""
    nu_cm1 = 1e7 / wavelength_nm
    nu_m1 = nu_cm1 * 100.0
    per_m1 = 2 * H * C**2 * nu_m1**3 / math.expm1(H * C * nu_m1 / (K * temperature_k))
    per_cm1 = per_m1 * 100.0
    converted = density_per_cm1_to_per_nm(per_cm1, nu_cm1)
    assert converted == pytest.approx(
        planck_spectral_radiance(wavelength_nm, temperature_k), rel=1e-12, abs=0
    )


def test_density_jacobian_conserves_the_integral_of_a_line() -> None:
    """WP-1.1 AC8: a Gaussian line in wavenumber, area A·s·sqrt(2π) (closed form), keeps its
    area after conversion to a per-nm density on the wavelength axis.

    Trapezoid on 20001 points across ±8 s: relative quadrature error ~1e-9 (the integrand is
    smooth; the Jacobian makes it mildly asymmetric). Tolerance 1e-7.
    """
    centre_cm1, s_cm1, amplitude = 6500.0, 15.0, 3.0
    nu = np.linspace(centre_cm1 - 8 * s_cm1, centre_cm1 + 8 * s_cm1, 20001)
    per_cm1 = amplitude * np.exp(-0.5 * ((nu - centre_cm1) / s_cm1) ** 2)
    spectrum = spectrum_from_wavenumber_cm1(nu, per_cm1, Quantity.RADIANCE)
    area_nm = trapezoid(spectrum.values, spectrum.wavelength_nm)
    assert area_nm == pytest.approx(amplitude * s_cm1 * math.sqrt(2 * math.pi), rel=1e-7, abs=0)


def test_jacobian_rejects_bad_wavenumbers_and_propagates_nan() -> None:
    """WP-1.1 AC8: NaN values stay NaN; wavenumbers must be valid."""
    out = density_per_cm1_to_per_nm([1.0, np.nan], [1e4, 1e4])
    assert out[0] == pytest.approx(1e4 * 1e4 / 1e7, rel=1e-15, abs=0)
    assert np.isnan(out[1])
    with pytest.raises(InvalidPhysicalInputError):
        density_per_cm1_to_per_nm(1.0, 0.0)


# ------------------------------------------------------------------ building spectra


def test_spectrum_from_wavenumber_reverses_and_applies_jacobian_only_to_densities() -> None:
    """WP-1.1 AC8: increasing wavenumber input is reversed; densities get x nu^2/1e7; point
    samples (reflectance) are unchanged apart from the reversal."""
    nu = np.array([4000.0, 5000.0, 10000.0])
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    refl = spectrum_from_wavenumber_cm1(nu, values, Quantity.REFLECTANCE)
    np.testing.assert_array_equal(refl.wavelength_nm, [1000.0, 2000.0, 2500.0])
    np.testing.assert_array_equal(refl.values, values[:, ::-1])
    rad = spectrum_from_wavenumber_cm1(nu, values, "radiance")
    expected = (values * nu**2 / 1e7)[:, ::-1]
    np.testing.assert_allclose(rad.values, expected, rtol=1e-15)
    assert rad.quantity is Quantity.RADIANCE


def test_spectrum_from_decreasing_wavenumbers_keeps_order() -> None:
    """WP-1.1 AC8: decreasing wavenumbers are already increasing wavelengths."""
    s = spectrum_from_wavenumber_cm1([10000.0, 5000.0], [1.0, 2.0], Quantity.TRANSMITTANCE)
    np.testing.assert_array_equal(s.wavelength_nm, [1000.0, 2000.0])
    np.testing.assert_array_equal(s.values, [1.0, 2.0])


@pytest.mark.parametrize(
    ("nu", "values", "error"),
    [
        ([4000.0, 6000.0, 5000.0], [1.0, 2.0, 3.0], InvalidGridError),
        ([4000.0, 4000.0], [1.0, 2.0], InvalidGridError),
        ([4000.0], [1.0], InvalidGridError),
        ([[4000.0, 5000.0]], [1.0, 2.0], InvalidGridError),
        ([4000.0, 5000.0], [1.0, 2.0, 3.0], SpectrumShapeError),
        ([4000.0, 5000.0], [1.0, np.inf], InvalidSpectrumError),
        ([0.0, 5000.0], [1.0, 2.0], InvalidPhysicalInputError),
    ],
)
def test_spectrum_from_wavenumber_rejects_invalid(
    nu: object, values: object, error: type[Exception]
) -> None:
    """WP-1.1 AC8: non-monotonic, duplicated, short, mis-shaped or invalid input raises."""
    with pytest.raises(error):
        spectrum_from_wavenumber_cm1(nu, values, Quantity.RADIANCE)  # type: ignore[arg-type]


def test_spectrum_from_um() -> None:
    """WP-1.1 AC8: µm axis x 1000; densities / 1000; point samples unchanged."""
    irr = spectrum_from_um([0.5, 1.0, 2.0], [1500.0, 800.0, 100.0], Quantity.IRRADIANCE)
    np.testing.assert_array_equal(irr.wavelength_nm, [500.0, 1000.0, 2000.0])
    np.testing.assert_allclose(irr.values, [1.5, 0.8, 0.1], rtol=1e-15)
    emis = spectrum_from_um([8.0, 9.0], [0.95, 0.97], "emissivity")
    np.testing.assert_array_equal(emis.values, [0.95, 0.97])
    with pytest.raises(InvalidGridError):
        spectrum_from_um([2.0, 1.0], [1.0, 1.0], Quantity.RADIANCE)
    with pytest.raises(SpectrumShapeError):
        spectrum_from_um([1.0, 2.0], [1.0], Quantity.RADIANCE)
    with pytest.raises(InvalidSpectrumError, match="valid quantities"):
        spectrum_from_um([1.0, 2.0], [1.0, 1.0], "photons")


# ------------------------------------------------------------------ hygiene (items 5, 16)


@pytest.mark.parametrize(
    ("function", "value"),
    [
        (um_to_nm, 1e306),
        (wavenumber_cm1_to_nm, 1e-310),
        (nm_to_wavenumber_cm1, 1e-310),
        (nm_to_um, 5e-324),
    ],
)
def test_coordinate_overflow_raises(function: object, value: float) -> None:
    """WP-1.1 AC8 (item 16): conversions that leave the float64 range raise instead of
    returning inf (or 0)."""
    with pytest.raises(InvalidPhysicalInputError, match="float64 range"):
        function(value)  # type: ignore[operator]


@pytest.mark.parametrize(
    "function", [um_to_nm, nm_to_um, wavenumber_cm1_to_nm, nm_to_wavenumber_cm1]
)
def test_masked_coordinates_are_refused(function: object) -> None:
    """WP-1.1 AC8 (item 5): a masked axis cannot be silently unmasked."""
    with pytest.raises(InvalidPhysicalInputError, match="masked"):
        function(np.ma.masked_array([1.0, 2.0], mask=[False, True]))  # type: ignore[operator]


def test_density_conversions_handle_masks_shapes_and_overflow() -> None:
    """WP-1.1 AC8 (items 5, 16): masked values become NaN; non-broadcasting shapes and
    overflow raise specific errors."""
    masked = np.ma.masked_array([1000.0, -9999.0], mask=[False, True])
    out = density_per_um_to_per_nm(masked)
    assert out[0] == 1.0
    assert np.isnan(out[1])
    out = density_per_cm1_to_per_nm(masked, [1e4, 1e4])
    assert np.isnan(out[1])
    with pytest.raises(SpectrumShapeError, match="broadcast"):
        density_per_cm1_to_per_nm(np.ones((2, 3)), [1e4, 2e4])
    with pytest.raises(InvalidSpectrumError, match="overflows"):
        density_per_cm1_to_per_nm(1e300, 1e10)


def test_errors_are_reported_in_the_callers_units() -> None:
    """WP-1.1 AC8 (item 16): spectrum_from_um and spectrum_from_wavenumber_cm1 name the
    argument the caller passed and quote its values in µm or cm^-1, not converted nm."""
    with pytest.raises(InvalidGridError, match=r"wavelength_um\[1\] = 2\.0 um") as info:
        spectrum_from_um([1.0, 2.0, 1.5], [1.0, 1.0, 1.0], Quantity.RADIANCE)
    assert "2000" not in str(info.value)
    with pytest.raises(InvalidGridError, match=r"wavenumber_cm1\[1\] = 6000\.0 cm\^-1"):
        spectrum_from_wavenumber_cm1([4000.0, 6000.0, 5000.0], [1, 1, 1], Quantity.RADIANCE)
    with pytest.raises(InvalidGridError, match="wavenumber_cm1 must be 1-D"):
        spectrum_from_wavenumber_cm1([[4000.0, 5000.0]], [1.0, 2.0], Quantity.RADIANCE)
    with pytest.raises(InvalidPhysicalInputError, match="wavelength_um"):
        spectrum_from_um([0.0, 1.0], [1.0, 1.0], Quantity.RADIANCE)
    masked = np.ma.masked_array([1.0, -9999.0], mask=[False, True])
    assert np.isnan(spectrum_from_um([1.0, 2.0], masked, Quantity.REFLECTANCE).values[1])
    # Distinct in µm but one nm-ulp apart after conversion: said in the caller's terms.
    with pytest.raises(InvalidGridError, match="wavelength_um, after conversion to nm"):
        spectrum_from_um([3.0, np.nextafter(3.0, 4.0)], [1.0, 1.0], Quantity.REFLECTANCE)
