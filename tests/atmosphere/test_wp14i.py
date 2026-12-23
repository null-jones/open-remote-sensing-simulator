"""WP-1.4i: the corrections from the scientific re-review of the atmosphere package.

Two guards (analytic solar spectra are synthetic; delta T is bounded by the year) and the
accuracy note that the analytic backend puts in ``AtmosphereTables.approximation``.
"""

import math
import re
from datetime import UTC, datetime

import pytest

from orss.atmosphere.analytic import MAX_SLANT_OPTICAL_DEPTH, AnalyticBackend, layer_optics
from orss.atmosphere.model import AtmosphereState, SunViewGeometry
from orss.atmosphere.solar_irradiance import SolarSpectrum, synthetic_solar_irradiance
from orss.atmosphere.sun import solar_position
from orss.core import SpectralGrid
from orss.errors import InvalidDeltaTError, InvalidSolarSpectrumError


def test_analytic_solar_spectrum_must_be_synthetic() -> None:
    """WP-1.4i guard: a Planck spectrum cannot claim to be measured."""
    with pytest.raises(InvalidSolarSpectrumError, match="is_synthetic must be True"):
        SolarSpectrum(
            None,
            "claims to be measured",
            False,
            planck_temperature_k=5772.0,
            planck_total_solar_irradiance_w_m2=1361.0,
        )
    assert synthetic_solar_irradiance().is_synthetic


def _date(year: int) -> datetime:
    return datetime(year, 6, 21, 12, tzinfo=UTC)


@pytest.mark.parametrize("year", [1900, 2000, 2026, 2100])
def test_delta_t_in_milliseconds_is_refused_for_a_modern_date(year: int) -> None:
    """WP-1.4i guard: 69 s written as 69000 is a unit mistake."""
    with pytest.raises(InvalidDeltaTError, match="not milliseconds"):
        solar_position(_date(year), 0.0, 0.0, delta_t_s=69_000.0)
    with pytest.raises(InvalidDeltaTError):
        solar_position(_date(year), 0.0, 0.0, delta_t_s=-69_000.0)


def _published_delta_t_s(year: int) -> float:
    """The long-term parabola of the NASA eclipse site (Espenak and Meeus), used there before
    -500 and after 2150: https://eclipse.gsfc.nasa.gov/SEhelp/deltatpoly2004.html"""
    u = (year - 1820) / 100.0
    return -20.0 + 32.0 * u * u


@pytest.mark.parametrize(
    ("year", "delta_t_s"),
    [
        (1, 10_583.6),  # the page's -500..+500 polynomial at y = 0
        (1000, 1574.2),  # the page's +500..+1600 polynomial at y = 1000
        (3000, _published_delta_t_s(3000)),
        (6000, _published_delta_t_s(6000)),
    ],
)
def test_delta_t_for_historical_and_far_future_dates_is_accepted(
    year: int, delta_t_s: float
) -> None:
    """WP-1.4i guard: the published values stay inside the envelope."""
    solar_position(_date(year), 0.0, 0.0, delta_t_s=delta_t_s)


def test_delta_t_limit_is_set_by_the_most_recent_of_several_dates() -> None:
    """WP-1.4i guard: one delta T applies to all times, so the strictest date decides."""
    solar_position([_date(100), _date(200)], 0.0, 0.0, delta_t_s=10_000.0)
    with pytest.raises(InvalidDeltaTError):
        solar_position([_date(100), _date(2026)], 0.0, 0.0, delta_t_s=10_000.0)


def _state(aod_550nm: float) -> AtmosphereState:
    return AtmosphereState(
        surface_pressure_hpa=1013.25,
        aod_550nm=aod_550nm,
        angstrom_exponent=1.3,
        aerosol_single_scattering_albedo=0.95,
        aerosol_asymmetry=0.7,
    )


def _note(aod_550nm: float, wavelengths_nm: list[float]) -> tuple[str, int, float]:
    geometry = SunViewGeometry(
        solar_zenith_deg=30.0,
        solar_azimuth_deg=0.0,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
    )
    backend = AnalyticBackend(solar_1au=synthetic_solar_irradiance())
    text = backend.compute(_state(aod_550nm), geometry, SpectralGrid(wavelengths_nm)).approximation
    match = re.search(r"about (\d+)% low at slant optical depth ([\d.]+)", text)
    assert match is not None, text
    assert text.startswith("single-scattering; estimated accuracy (not a bound)")
    return text, int(match[1]), float(match[2])


@pytest.mark.parametrize(
    ("aod_550nm", "wavelength_nm", "measured_percent"),
    # Path radiance shortfall against multiple scattering, project review of 2026-12-20
    # (the table in docs/science/physics/atmosphere.md section 5): sun 30 degrees, nadir.
    [
        (0.1, 865.0, 11.0),
        (0.1, 550.0, 21.0),
        (0.2, 550.0, 31.0),
        (0.1, 450.0, 30.0),
        (0.5, 550.0, 52.0),
        (0.75, 550.0, 64.0),
    ],
)
def test_accuracy_note_follows_the_slant_depth(
    aod_550nm: float, wavelength_nm: float, measured_percent: float
) -> None:
    """WP-1.4i: the note is near the measured shortfall. 6 points: the estimate is a single
    curve in the slant depth and the measured cases scatter about it by up to 5."""
    _, percent, slant = _note(aod_550nm, [wavelength_nm, wavelength_nm + 1.0])
    assert percent == pytest.approx(measured_percent, abs=6.0, rel=0)
    tau = layer_optics([wavelength_nm], _state(aod_550nm)).optical_depth[0]
    # Nadir view, so the sun sets the slant path: tau / cos(30). 0.01: the note prints 2 places.
    assert slant == pytest.approx(tau / math.cos(math.radians(30.0)), abs=0.01, rel=0)
    assert slant <= MAX_SLANT_OPTICAL_DEPTH


def test_accuracy_note_uses_the_largest_slant_depth_of_the_grid() -> None:
    """WP-1.4i: the blue end of a grid sets the estimate."""
    wide, _, _ = _note(0.1, [450.0, 865.0])
    blue, _, _ = _note(0.1, [450.0, 451.0])
    red, _, _ = _note(0.1, [864.0, 865.0])
    assert wide == blue
    assert wide != red
