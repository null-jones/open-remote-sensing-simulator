"""WP-1.4m: the atmosphere of each profile, as the gases see it."""

import numpy as np
import pytest

from orss.atmosphere.gas import (
    PROFILE_COLUMNS,
    profile_atmosphere,
    profile_columns,
    standard_profile,
)
from orss.atmosphere.gas.afgl import AFGL_PROFILES, ALTITUDE_KM, afgl_table
from orss.errors import InvalidGasProfileError

# Column water vapour (cm) and ozone (DU) of Anderson et al. (1986) as listed in the MODTRAN 6
# help page "Model Atmosphere" (atm-cm; water x 18.015 / 22414).
LISTED = {
    "tropical": (5119.4, 0.27727),
    "midlatitude_summer": (3635.9, 0.33176),
    "midlatitude_winter": (1059.7, 0.37681),
    "subarctic_summer": (2589.4, 0.34492),
    "subarctic_winter": (517.73, 0.37550),
}


@pytest.mark.parametrize("name", sorted(LISTED))
def test_wp14m_columns_are_those_published_and_the_tables_agree_with_them(name: str) -> None:
    water_atm_cm, ozone_atm_cm = LISTED[name]
    water, ozone = PROFILE_COLUMNS[name]
    # rounded to 0.01 cm and 1 DU
    assert water == pytest.approx(water_atm_cm * 18.015 / 22414.0, abs=0.006)
    assert ozone == pytest.approx(ozone_atm_cm * 1000.0, abs=0.6)
    own = profile_atmosphere(name)
    assert own.water_vapour_cm() == pytest.approx(water, rel=1e-9, abs=0)
    assert own.ozone_du() == pytest.approx(ozone, rel=1e-9, abs=0)
    # the AFGL table itself, integrated by the trapezium rule in pressure (independent of the
    # library), gives the listed columns to the 3 % that rule and the interpolation allow
    pressure, _, water_ppmv, ozone_ppmv = afgl_table(name)
    air_per_cm2 = -np.diff(pressure) * 100.0 / (9.80665 * 28.9644e-3) * 6.02214076e23 / 1e4
    columns = [
        float(np.sum(air_per_cm2 * 0.5 * (x[1:] + x[:-1]) * 1e-6)) for x in (water_ppmv, ozone_ppmv)
    ]
    assert columns[0] * 18.015 / 6.02214076e23 == pytest.approx(water, rel=0.04, abs=0)
    assert columns[1] / 2.6867e16 == pytest.approx(ozone, rel=0.04, abs=0)


@pytest.mark.parametrize("name", sorted(AFGL_PROFILES))
def test_wp14m_tables_are_transcribed_consistently(name: str) -> None:
    """Pressures agree with the hypsometric equation at the tabulated temperatures (4 %: the
    water vapour's lightness is left out), so no pressure or temperature is mistyped."""
    pressure, temperature, water, ozone = afgl_table(name)
    height = np.array(ALTITUDE_KM) * 1000.0
    assert pressure.size == height.size
    mean_k = 0.5 * (temperature[1:] + temperature[:-1])
    thickness_m = 287.05 * mean_k / 9.75 * np.log(pressure[:-1] / pressure[1:])
    assert thickness_m == pytest.approx(np.diff(height), rel=0.04, abs=0)
    assert (water > 0).all()
    assert (water < 3e4).all()
    assert (ozone > 0).all()
    assert ozone.max() < 11


def test_wp14m_us_standard_is_what_it_was() -> None:
    for kwargs in ({}, {"water_vapour_cm": 2.5}, {"ozone_du": 290.0}):
        for pressure in (1013.25, 700.0, 1040.0):
            old = standard_profile(surface_pressure_hpa=pressure, **kwargs)
            new = profile_atmosphere("us_standard_1976", surface_pressure_hpa=pressure, **kwargs)
            for name in ("altitude_m", "pressure_hpa", "temperature_k"):
                assert np.array_equal(getattr(old, name), getattr(new, name))
            for gas, values in old.mole_fraction.items():
                assert np.array_equal(values, new.mole_fraction[gas])


@pytest.mark.parametrize("name", sorted(AFGL_PROFILES))
def test_wp14m_high_ground_has_less_water_and_the_surface_pressure_asked_for(name: str) -> None:
    sea, high = (profile_atmosphere(name, surface_pressure_hpa=p) for p in (1013.25, 701.2))
    assert high.pressure_hpa[0] == pytest.approx(701.2, rel=1e-12, abs=0)
    water, ozone = profile_columns(name, surface_pressure_hpa=701.2)
    assert high.water_vapour_cm() == pytest.approx(water, rel=1e-9, abs=0)
    assert high.ozone_du() == pytest.approx(ozone, rel=1e-9, abs=0)
    assert water < 0.4 * sea.water_vapour_cm()
    assert 0.9 * sea.ozone_du() < ozone < 0.999 * sea.ozone_du()
    # the US Standard atmosphere keeps its columns at any height, as before
    assert profile_columns("us_standard_1976", surface_pressure_hpa=701.2) == (1.42, 344.0)


def test_wp14m_below_sea_level_the_lowest_layer_continues() -> None:
    low = profile_atmosphere("tropical", surface_pressure_hpa=1075.0)
    assert low.pressure_hpa[0] == pytest.approx(1075.0, rel=1e-12, abs=0)
    assert low.temperature_k[0] > 299.7 + 2.0
    assert low.water_vapour_cm() > 4.2


@pytest.mark.parametrize(
    ("name", "pressure", "message"),
    [("martian", 1000.0, "valid:"), ("tropical", 200.0, r"\[300, 1100\]")],
)
def test_wp14m_bad_requests_say_what_is_valid(name: str, pressure: float, message: str) -> None:
    with pytest.raises(InvalidGasProfileError, match=message):
        profile_atmosphere(name, surface_pressure_hpa=pressure)
