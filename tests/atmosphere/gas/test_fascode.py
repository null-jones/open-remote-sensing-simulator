"""WP-1.4n: the AFGL tables against a second transcription."""

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.atmosphere.gas.fascode_rfm import FASCODE

from orss.atmosphere.gas import standard_profile
from orss.atmosphere.gas.afgl import ALTITUDE_KM, afgl_table
from orss.atmosphere.gas.profiles import _afgl_above

FloatArray = NDArray[np.float64]


def reference(name: str) -> list[FloatArray]:
    return [np.array(column.split(), dtype=np.float64) for column in FASCODE[name]]


def agree(ours: tuple[FloatArray, ...], name: str) -> None:
    pressure, temperature, water, ozone = reference(name)
    # the two copies print 3 or 4 significant digits: half a unit of the third is 5e-3
    assert ours[0] == pytest.approx(pressure, rel=2e-3, abs=0)
    # temperatures are printed to 0.05 or 0.1 K
    assert ours[1] == pytest.approx(temperature, rel=0, abs=0.051)
    assert ours[2] == pytest.approx(water, rel=5.1e-3, abs=0)
    assert ours[3] == pytest.approx(ozone, rel=5.1e-3, abs=0)


@pytest.mark.parametrize("name", sorted(FASCODE))
def test_wp14n_every_table_value_agrees_with_the_second_transcription(name: str) -> None:
    agree(afgl_table(name), name)


@pytest.mark.parametrize("name", sorted(set(FASCODE) - {"us_standard_1976"}))
def test_wp14n_the_air_of_each_profile_is_that_of_its_table(name: str) -> None:
    air = _afgl_above(name, 0.0)
    assert air.altitude_m == pytest.approx(np.array(ALTITUDE_KM) * 1e3, rel=1e-12, abs=0)
    water, ozone = (air.mole_fraction[gas] * 1e6 for gas in ("H2O", "O3"))
    agree((air.pressure_hpa, air.temperature_k, water, ozone), name)


def test_wp14n_us_standard_has_the_water_and_ozone_shapes_of_table_1f() -> None:
    air = standard_profile()
    _, _, water, ozone = reference("us_standard_1976")
    levels = list(air.altitude_m)
    table = np.array(ALTITUDE_KM) * 1e3
    at = [levels.index(z) for z in table if z in levels]
    assert len(at) > 30
    for gas, column in (("H2O", water), ("O3", ozone)):
        ratio = air.mole_fraction[gas][at] / np.interp(air.altitude_m[at], table, column)
        # one factor for the whole column (the scaling to 1.42 cm or 344 DU); the standard's
        # pressure and the table's differ by 1e-3 and the copies are rounded, so 8e-3
        assert ratio == pytest.approx(ratio[0], rel=8e-3, abs=0)
