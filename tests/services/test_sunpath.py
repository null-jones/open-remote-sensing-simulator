"""The sun's path against closed forms of spherical astronomy (WP-2.4d).

Oracle: at solar noon the zenith is ``|latitude - declination|``; the declination is +23.44
degrees at the June solstice and -23.44 at the December one, and the half day ``H`` obeys
``cos H = (cos z0 - sin phi sin delta) / (cos phi cos delta)`` with ``z0 = 90.833`` degrees.
Tolerances: 0.1 degrees for noon (the 10 minute sampling and the declination's change in a day),
3 minutes for the day's length (linear interpolation of a curve).
"""

from datetime import date
from math import acos, cos, degrees, radians, sin

import pytest

from orss.services.sunpath import HORIZON_ZENITH_DEG, sun_path

JUNE = date(2024, 6, 21)
DECEMBER = date(2024, 12, 21)


def _minutes(clock: str) -> int:
    return int(clock[:2]) * 60 + int(clock[3:])


def _day_length_min(latitude_deg: float, declination_deg: float) -> float:
    phi, delta = radians(latitude_deg), radians(declination_deg)
    half = acos(
        (cos(radians(HORIZON_ZENITH_DEG)) - sin(phi) * sin(delta)) / (cos(phi) * cos(delta))
    )
    return degrees(half) * 2 * 4  # 4 minutes of time per degree of hour angle


@pytest.mark.parametrize(
    ("day", "latitude_deg", "declination_deg"),
    [(JUNE, 51.5, 23.44), (DECEMBER, 51.5, -23.44), (JUNE, -33.9, 23.44), (JUNE, 0.0, 23.44)],
)
def test_noon_height_and_day_length(day, latitude_deg, declination_deg):
    path = sun_path(day, latitude_deg, 0.0)
    noon = min(path.points, key=lambda p: p.zenith_deg)
    assert noon.zenith_deg == pytest.approx(abs(latitude_deg - declination_deg), abs=0.1)
    assert path.sunrise_utc is not None
    assert path.sunset_utc is not None
    length = _minutes(path.sunset_utc) - _minutes(path.sunrise_utc)
    assert length == pytest.approx(_day_length_min(latitude_deg, declination_deg), abs=3)
    assert path.polar is None


def test_polar_day_and_night():
    day = sun_path(JUNE, 80.0, 0.0)
    night = sun_path(DECEMBER, 80.0, 0.0)
    assert (day.polar, day.sunrise_utc, day.sunset_utc) == ("day", None, None)
    assert (night.polar, night.sunrise_utc, night.sunset_utc) == ("night", None, None)


def test_samples_cover_the_day_every_ten_minutes():
    path = sun_path(JUNE, 51.5, -0.1)
    assert len(path.points) == 145
    assert [p.time_utc for p in path.points[:2]] == ["00:00", "00:10"]
    assert path.points[-1].time_utc == "24:00"
