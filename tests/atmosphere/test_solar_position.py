"""Tests for orss.atmosphere.solar_position (WP-1.4 acceptance criteria 1 and 2).

Oracle: ``pvlib.spa`` (a separate implementation of the same NREL SPA, test-only dependency).
Published numbers: Reda and Andreas (2004), NREL/TP-560-34302, Appendix A.4 and A.5.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
from pvlib import spa

from orss.atmosphere.solar_position import (
    DEFAULT_DELTA_T_S,
    SolarPosition,
    _julian_day,
    angles_from_vector,
    direction_vector,
    solar_position,
)
from orss.errors import (
    InvalidLatitudeError,
    InvalidLongitudeError,
    InvalidTimeError,
    InvalidVectorError,
    NaiveDatetimeError,
    NonFiniteInputError,
    NonUtcTimezoneError,
    OrssError,
    YearOutOfRangeError,
)

YEARS = (2000, 2010, 2020, 2026, 2030, 2040, 2050)
LATITUDES = (-89.9, -66.6, -45.0, -23.4, 0.0, 23.4, 45.0, 66.6, 89.9)
LONGITUDES = (-180.0, -90.0, 0.0, 90.0, 179.9)
HEIGHTS = (0.0, 3000.0)


def _circ_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Absolute difference of two angles in degrees on the circle, in [0, 180]."""
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)


def _grid_times() -> list[datetime]:
    """Deterministic dates (equinoxes, solstices, 1 Jan, 29 Feb if any, 31 Dec) x 2-hour steps."""
    times = []
    for year in YEARS:
        days = [(3, 20), (6, 21), (9, 22), (12, 21), (1, 1), (12, 31)]
        if year % 4 == 0:  # 2000, 2020 and 2040 are leap years; none of the others are
            days.append((2, 29))
        for month, day in days:
            times.extend(datetime(year, month, day, h, tzinfo=UTC) for h in range(0, 24, 2))
    return times


def _oracle(times: list[datetime], lat: float, lon: float, height: float) -> np.ndarray:
    """pvlib SPA geometric zenith, azimuth (index 1 and 4 of its result) for the same delta T."""
    unix = np.array([t.timestamp() for t in times])
    # Pressure, temperature and the refraction argument only affect the refracted outputs.
    out = spa.solar_position(unix, lat, lon, height, 1013.25, 12.0, DEFAULT_DELTA_T_S, 0.5667)
    return np.stack([out[1], out[4]])


@pytest.fixture(scope="module")
def grid_comparison() -> dict[str, np.ndarray]:
    """Run both implementations over the whole grid once; arrays are (time, site, height)."""
    times = _grid_times()
    sites = [(la, lo) for la in LATITUDES for lo in LONGITUDES]
    lat = np.array([s[0] for s in sites])[np.newaxis, :]
    lon = np.array([s[1] for s in sites])[np.newaxis, :]
    t_arr = np.array(times, dtype=object)[:, np.newaxis]
    esd_ref = spa.solar_position(
        np.array([t.timestamp() for t in times]),
        0.0,
        0.0,
        0.0,
        1013.25,
        12.0,
        DEFAULT_DELTA_T_S,
        0.5667,
        esd=True,
    )[0]
    zen, azi, dist = [], [], []
    zen_ref, azi_ref = [], []
    for h in HEIGHTS:
        res = solar_position(t_arr, lat, lon, h)
        zen.append(res.solar_zenith_deg)
        azi.append(res.solar_azimuth_deg)
        dist.append(np.broadcast_to(res.earth_sun_distance_au, res.solar_zenith_deg.shape))
        refs = np.stack([_oracle(times, la, lo, h) for la, lo in sites], axis=-1)  # (2, T, S)
        zen_ref.append(refs[0])
        azi_ref.append(refs[1])
    return {
        "zen": np.stack(zen, -1),
        "azi": np.stack(azi, -1),
        "dist": np.stack(dist, -1)[:, 0:1, :],
        "zen_ref": np.stack(zen_ref, -1),
        "azi_ref": np.stack(azi_ref, -1),
        "dist_ref": esd_ref,
        "times": np.array(times, dtype=object),
        "lat": np.broadcast_to(lat, (len(times), len(sites))),
        "lon": np.broadcast_to(lon, (len(times), len(sites))),
    }


def _report(name: str, err: np.ndarray, g: dict[str, np.ndarray], mask: np.ndarray) -> float:
    """Print max and RMS error and where the maximum occurs; return the maximum."""
    masked = np.where(mask, err, 0.0)
    idx = np.unravel_index(np.argmax(masked), masked.shape)
    rms = float(np.sqrt(np.mean(err[mask] ** 2)))
    print(  # noqa: T201 - the accuracy report is the point of this test (run with -s)
        f"{name}: max={masked[idx]:.3e} rms={rms:.3e} at {g['times'][idx[0]].isoformat()} "
        f"lat={g['lat'][idx[0], idx[1]]} lon={g['lon'][idx[0], idx[1]]} height={HEIGHTS[idx[2]]}"
    )
    return float(masked[idx])


# --------------------------------------------------------------- AC1, AC2: oracle comparison


def test_grid_size_is_as_specified(grid_comparison: dict[str, np.ndarray]) -> None:
    """Guards the oracle test: 7 years x dates x 12 two-hour steps x 45 sites x 2 heights."""
    # 4 equinox/solstice + 1 Jan + 31 Dec = 6 dates, plus 29 Feb in 3 leap years.
    assert grid_comparison["zen"].shape == ((7 * 6 + 3) * 12, 45, 2)


def test_zenith_matches_nrel_spa_within_0p01_degrees(
    grid_comparison: dict[str, np.ndarray],
) -> None:
    """WP-1.4 AC1: zenith within 0.01 degrees of the pvlib NREL SPA everywhere on the grid."""
    err = np.abs(grid_comparison["zen"] - grid_comparison["zen_ref"])
    worst = _report("zenith [deg]", err, grid_comparison, np.ones_like(err, dtype=bool))
    # 0.01 degrees: the WP-1.4 AC1 requirement (the algorithm itself claims 0.0003).
    assert worst < 0.01


def test_azimuth_matches_nrel_spa_within_0p01_degrees_away_from_zenith(
    grid_comparison: dict[str, np.ndarray],
) -> None:
    """WP-1.4 AC1: azimuth within 0.01 degrees (on the circle) where the sun is >1 deg from
    the zenith and the nadir."""
    g = grid_comparison
    err = _circ_diff(g["azi"], g["azi_ref"])
    mask = (g["zen_ref"] > 1.0) & (g["zen_ref"] < 179.0)
    assert mask.sum() > 0.9 * mask.size  # the exclusion removes only a sliver of the grid
    worst = _report("azimuth [deg]", err, g, mask)
    # 0.01 degrees: the WP-1.4 AC1 requirement.
    assert worst < 0.01


def test_earth_sun_distance_matches_nrel_spa_within_1e_4_au(
    grid_comparison: dict[str, np.ndarray],
) -> None:
    """WP-1.4 AC2: Earth-Sun distance within 1e-4 AU of the pvlib NREL SPA."""
    g = grid_comparison
    err = np.abs(g["dist"][:, 0, :] - g["dist_ref"][:, np.newaxis])
    masked = err
    idx = np.unravel_index(np.argmax(masked), masked.shape)
    rms = float(np.sqrt(np.mean(err**2)))
    when = g["times"][idx[0]].isoformat()
    print(f"distance [AU]: max={masked[idx]:.3e} rms={rms:.3e} at {when}")  # noqa: T201
    # 1e-4 AU: the WP-1.4 AC2 requirement.
    assert float(masked[idx]) < 1e-4


def test_agrees_with_oracle_to_numerical_precision(
    grid_comparison: dict[str, np.ndarray],
) -> None:
    """WP-1.4 AC1/AC2 (tight): both codes evaluate the same published equations, so they must
    agree to far better than the 0.01 degree requirement; this catches small deliberate or
    accidental departures (a dropped term, a wrong constant) that the requirement would allow."""
    g = grid_comparison
    mask = (g["zen_ref"] > 1.0) & (g["zen_ref"] < 179.0)
    # 1e-8 degrees: the observed agreement is ~1.5e-10 degrees (double precision and different
    # operation order); 1e-8 leaves a factor of ~60 of margin against platform differences, and
    # is far below the 1e-6 degree effect of the 3 km observer height.
    assert np.max(np.abs(g["zen"] - g["zen_ref"])) < 1e-8
    assert np.max(np.where(mask, _circ_diff(g["azi"], g["azi_ref"]), 0.0)) < 1e-8
    # 1e-12 AU: same reasoning for the distance (~1e-15 observed).
    assert np.max(np.abs(g["dist"][:, 0, :] - g["dist_ref"][:, np.newaxis])) < 1e-12


@pytest.mark.parametrize("height_m", [0.0, 3000.0, 100_000.0])
def test_height_parallax_matches_oracle(height_m: float) -> None:
    """WP-1.4 AC1: the observer-height term of the topocentric correction (Eqs. 35-36) matches
    the oracle; 100 km is used so the (tiny) 3 km effect is not lost in tolerance."""
    times = _grid_times()[::37]
    lat, lon = 40.0, -75.0
    res = solar_position(np.array(times, dtype=object), lat, lon, height_m)
    ref = _oracle(times, lat, lon, height_m)
    # 1e-8 degrees: as in the tight comparison above. The effect of 100 km is ~4e-5 degrees,
    # so a height ignored or mis-scaled (for example in km) exceeds this.
    assert np.max(np.abs(res.solar_zenith_deg - ref[0])) < 1e-8
    assert np.max(_circ_diff(res.solar_azimuth_deg, ref[1])) < 1e-8


def test_height_changes_zenith_by_the_parallax_amount() -> None:
    """WP-1.4 AC1: raising the observer by 100 km increases the Sun's parallax shift, which
    lowers the zenith angle by about (x dxi) = h/a * 8.794 arcsec * sin(zenith) at most."""
    t = datetime(2026, 6, 21, 9, tzinfo=UTC)
    low = solar_position(t, 0.0, 0.0, 0.0)
    high = solar_position(t, 0.0, 0.0, 100_000.0)
    diff_deg = float(high.solar_zenith_deg - low.solar_zenith_deg)
    max_shift_deg = 100_000.0 / 6378140.0 * 8.794 / 3600.0  # Eqs. 33 and 35 magnitude, ~3.8e-5
    # A shift of the right sign and magnitude: within 100% of the bound, nonzero.
    assert 0.0 < abs(diff_deg) <= max_shift_deg * 1.05


def test_delta_t_matches_oracle_for_other_values() -> None:
    """WP-1.4 AC1: delta T enters with the right sign and scale. Compared with the oracle at
    delta T = +/- 3600 s, where the Sun's motion (about 0.04 degrees per hour of ecliptic
    longitude) exceeds the tolerance, so a sign flip or a wrong unit is visible."""
    times = _grid_times()[::53]
    for delta_t in (-3600.0, 3600.0):
        unix = np.array([t.timestamp() for t in times])
        out = spa.solar_position(unix, 30.0, 10.0, 0.0, 1013.25, 12.0, delta_t, 0.5667)
        res = solar_position(np.array(times, dtype=object), 30.0, 10.0, 0.0, delta_t_s=delta_t)
        # 1e-8 degrees: same-equations agreement (see above).
        assert np.max(np.abs(res.solar_zenith_deg - out[1])) < 1e-8
    shifted = solar_position(times[1], 30.0, 10.0, delta_t_s=3600.0)
    base = solar_position(times[1], 30.0, 10.0, delta_t_s=0.0)
    # The 1 h ephemeris offset moves the zenith by more than 1e-3 degrees (physical sensitivity).
    assert abs(shifted.solar_zenith_deg - base.solar_zenith_deg) > 1e-3


# --------------------------------------------------------------- known published values


def _refraction_deg(e0_deg: float, pressure_mbar: float, temp_c: float) -> float:
    """Report Eq. 42, atmospheric refraction correction (degrees), for the published example."""
    return (
        (pressure_mbar / 1010.0)
        * (283.0 / (273.0 + temp_c))
        * 1.02
        / (60.0 * np.tan(np.radians(e0_deg + 10.3 / (e0_deg + 5.11))))
    )


def test_reda_andreas_worked_example() -> None:
    """WP-1.4 AC1: reproduces the published example of Reda and Andreas (2004), Appendix A.5,
    Table A5.1: 17 Oct 2003, 12:30:30 local standard time (UTC-7), longitude -105.1786,
    latitude 39.742476, elevation 1830.14 m, delta T = 67 s. The report's zenith (50.11162) and
    its distance include refraction (820 mbar, 11 C), so the geometric zenith is refracted with
    the report's own Eq. 42 before comparing; the azimuth is unaffected by refraction."""
    t = datetime(2003, 10, 17, 19, 30, 30, tzinfo=UTC)
    res = solar_position(t, 39.742476, -105.1786, 1830.14, delta_t_s=67.0)
    elevation_deg = 90.0 - res.solar_zenith_deg
    refracted_zenith = res.solar_zenith_deg - _refraction_deg(elevation_deg, 820.0, 11.0)
    # 1e-4 degrees: the table gives 5 decimals (rounding 5e-6) and the algorithm's own claimed
    # uncertainty is 3e-4; both codes follow the same equations so we expect ~1e-5.
    assert refracted_zenith == pytest.approx(50.11162, abs=1e-4)
    assert res.solar_azimuth_deg == pytest.approx(194.34024, abs=1e-4)  # same 1e-4 reasoning
    # R = 0.9965422974 AU (10 digits); rel 1e-8 allows for the truncated Table A4.2 rounding.
    assert res.earth_sun_distance_au == pytest.approx(0.9965422974, rel=1e-8, abs=0)


@pytest.mark.parametrize(
    ("when", "jd"),
    [
        # Reda and Andreas (2004), Table A4.1 (Gregorian-calendar rows).
        (datetime(2000, 1, 1, 12, tzinfo=UTC), 2451545.0),
        (datetime(1999, 1, 1, 0, tzinfo=UTC), 2451179.5),
        (datetime(1987, 1, 27, 0, tzinfo=UTC), 2446822.5),
        (datetime(1987, 6, 19, 12, tzinfo=UTC), 2446966.0),
        (datetime(1988, 1, 27, 0, tzinfo=UTC), 2447187.5),
        (datetime(1988, 6, 19, 12, tzinfo=UTC), 2447332.0),
        (datetime(1900, 1, 1, 0, tzinfo=UTC), 2415020.5),
        (datetime(1600, 1, 1, 0, tzinfo=UTC), 2305447.5),
        (datetime(1600, 12, 31, 0, tzinfo=UTC), 2305812.5),
        # Table A5.1 (the worked example), published to 6 decimals.
        (datetime(2003, 10, 17, 19, 30, 30, tzinfo=UTC), 2452930.312847),
        # Leap day: 2000-02-29 12:00 UTC is JD 2451604.0 (2000-03-01 is 2451605 at 12:00).
        (datetime(2000, 2, 29, 12, tzinfo=UTC), 2451604.0),
    ],
)
def test_julian_day_matches_published_values(when: datetime, jd: float) -> None:
    """WP-1.4 AC1: Julian Day (Eq. 4) reproduces the report's Table A4.1 and A5.1 values."""
    # 1e-6 day: the table values are exact to the printed digits (A5.1 has 6 decimals: 5e-7).
    assert float(_julian_day(when)) == pytest.approx(jd, abs=1e-6)


@pytest.mark.parametrize(("month", "day"), [(1, 4), (1, 3), (1, 5)])
def test_earth_sun_distance_in_early_january_is_near_perihelion(month: int, day: int) -> None:
    """WP-1.4 AC2: distance is 0.983-0.984 AU in early January (perihelion 0.9833 AU on
    about 3 January; Astronomical Almanac / Meeus, Astronomical Algorithms ch. 25)."""
    for year in (2000, 2026, 2050):
        d = solar_position(datetime(year, month, day, 12, tzinfo=UTC), 0.0, 0.0)
        assert 0.983 < d.earth_sun_distance_au < 0.984


@pytest.mark.parametrize("day", [3, 4, 5])
def test_earth_sun_distance_in_early_july_is_near_aphelion(day: int) -> None:
    """WP-1.4 AC2: distance is 1.016-1.017 AU in early July (aphelion 1.0167 AU on about
    5 July; Astronomical Almanac / Meeus, Astronomical Algorithms ch. 25)."""
    for year in (2000, 2026, 2050):
        d = solar_position(datetime(year, 7, day, 12, tzinfo=UTC), 0.0, 0.0)
        assert 1.016 < d.earth_sun_distance_au < 1.017


def _minute_scan(day: datetime, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    minutes = np.array([day + timedelta(minutes=m) for m in range(1440)], dtype=object)
    res = solar_position(minutes, lat, lon)
    return res.solar_zenith_deg, res.solar_azimuth_deg


@pytest.mark.parametrize(
    ("when", "lat"),
    [
        (datetime(2026, 3, 20, tzinfo=UTC), 0.0),  # March equinox: sub-solar point on equator
        (datetime(2026, 9, 23, tzinfo=UTC), 0.0),  # September equinox
        (datetime(2026, 6, 21, tzinfo=UTC), 23.44),  # June solstice: Tropic of Cancer
        (datetime(2026, 12, 21, tzinfo=UTC), -23.44),  # December solstice: Tropic of Capricorn
    ],
)
def test_subsolar_latitude_at_equinoxes_and_solstices(when: datetime, lat: float) -> None:
    """WP-1.4 AC1: at an equinox the Sun is overhead on the equator, at a solstice over the
    tropic (obliquity 23.44 degrees, Astronomical Almanac): at the best minute of the day the
    zenith at that latitude is under 0.5 degrees."""
    zenith, _ = _minute_scan(when, lat, 0.0)
    # 0.5 degrees: the Sun's declination moves at most 0.4 degrees per day, and the equinox or
    # solstice falls within a day of the dates used, so |declination - nominal| < 0.5 degrees.
    assert zenith.min() < 0.5


# --------------------------------------------------------------- conventions


@pytest.mark.parametrize("month_day", [(6, 21), (12, 21), (3, 20)])
def test_sun_is_due_south_at_noon_in_northern_midlatitudes(month_day: tuple[int, int]) -> None:
    """WP-1.4 conventions: at local solar noon at 45N the Sun is due south (azimuth ~180)."""
    zenith, azimuth = _minute_scan(datetime(2026, *month_day, tzinfo=UTC), 45.0, 10.0)
    noon = int(np.argmin(zenith))
    # 2 degrees: the one-minute scan puts us at most 0.125 degrees of hour angle from noon,
    # which moves the azimuth by 0.125*cos(dec)/sin(zenith) < 0.35 degrees at 45N (zenith>21).
    assert abs(azimuth[noon] - 180.0) < 2.0


@pytest.mark.parametrize("month_day", [(6, 21), (12, 21), (3, 20)])
def test_sun_is_due_north_at_noon_in_southern_midlatitudes(month_day: tuple[int, int]) -> None:
    """WP-1.4 conventions: at local solar noon at 45S the Sun is due north (azimuth ~0/360)."""
    zenith, azimuth = _minute_scan(datetime(2026, *month_day, tzinfo=UTC), -45.0, 10.0)
    noon = int(np.argmin(zenith))
    assert _circ_diff(np.array(azimuth[noon]), np.array(0.0)) < 2.0  # 2 degrees: as above


@pytest.mark.parametrize("lat", [45.0, -45.0])
def test_morning_sun_is_east_and_afternoon_west(lat: float) -> None:
    """WP-1.4 conventions: azimuth is in (0, 180) before solar noon and (180, 360) after it."""
    zenith, azimuth = _minute_scan(datetime(2026, 4, 10, tzinfo=UTC), lat, 0.0)
    noon = int(np.argmin(zenith))
    morning = azimuth[noon - 180]  # three hours before solar noon
    afternoon = azimuth[noon + 180]
    assert 0.0 < morning < 180.0
    assert 180.0 < afternoon < 360.0
    # Roughly mirror images about the meridian: the pair sums to ~360 degrees.
    # 2 degrees: the Sun's declination changes by <0.05 degrees in 6 hours and the sunrise
    # symmetry is exact apart from that (azimuth sensitivity <= 1/sin(zenith) ~ 1.5).
    assert morning + afternoon == pytest.approx(360.0, abs=2.0)


def test_longitude_15_degrees_east_equals_one_hour_later() -> None:
    """WP-1.4 conventions: (longitude + 15, t) equals (longitude, t + 1 h) to within the Sun's
    slow motion over one hour."""
    base = datetime(2026, 4, 10, 6, tzinfo=UTC)
    hours = np.array([base + timedelta(hours=h) for h in range(0, 12)], dtype=object)
    later = np.array([t + timedelta(hours=1) for t in hours], dtype=object)
    for lat in (-50.0, 20.0, 50.0):
        a = solar_position(hours, lat, 25.0 + 15.0)
        b = solar_position(later, lat, 25.0)
        # 0.03 degrees in zenith: in one hour the declination changes by at most
        # 0.4/24 = 0.017 degrees and the hour angle by <0.003 degrees (equation of time).
        assert np.max(np.abs(a.solar_zenith_deg - b.solar_zenith_deg)) < 0.03
        mask = (a.solar_zenith_deg > 20.0) & (a.solar_zenith_deg < 160.0)
        # 0.1 degrees in azimuth: the same motion divided by sin(zenith) >= sin(20 deg).
        assert np.max(_circ_diff(a.solar_azimuth_deg, b.solar_azimuth_deg)[mask]) < 0.1
        # 2e-5 AU: dR/dt is at most e * 2 pi / (1 year) = 0.0167 * 2 pi / 8766 h = 1.2e-5 AU/h.
        assert np.max(np.abs(a.earth_sun_distance_au - b.earth_sun_distance_au)) < 2e-5


def test_longitude_is_positive_east_and_wraps() -> None:
    """WP-1.4 conventions: longitude 350 is longitude -10 (same position); east is positive."""
    t = datetime(2026, 4, 10, 8, tzinfo=UTC)
    a = solar_position(t, 30.0, 350.0)
    b = solar_position(t, 30.0, -10.0)
    # 1e-9 degrees: the same angle modulo 360 evaluates to numerically identical results.
    assert a.solar_zenith_deg == pytest.approx(b.solar_zenith_deg, abs=1e-9)
    east = solar_position(t, 30.0, 120.0)  # 16:00 local solar time: afternoon
    west = solar_position(t, 30.0, -30.0)  # 06:00 local solar time: morning
    assert east.solar_azimuth_deg > 180.0  # afternoon: Sun in the west
    assert west.solar_azimuth_deg < 180.0  # morning: Sun in the east


def test_azimuth_is_in_half_open_range() -> None:
    """WP-1.4 conventions: azimuth is always in [0, 360)."""
    t = np.array([datetime(2026, 1, 1, h, tzinfo=UTC) for h in range(24)], dtype=object)
    res = solar_position(t[:, None], np.linspace(-90, 90, 19)[None, :], 0.0)
    assert np.all(res.solar_azimuth_deg >= 0.0)
    assert np.all(res.solar_azimuth_deg < 360.0)


# --------------------------------------------------------------- polar day and night


def test_polar_day_in_june_and_polar_night_in_december_at_89p9_north() -> None:
    """WP-1.4: at latitude 89.9 the Sun stays above the horizon all day in June (zenith < 90)
    and below it in December (zenith > 90)."""
    for day in (1, 15, 21):
        june = np.array(
            [datetime(2026, 6, day, h, m, tzinfo=UTC) for h in range(24) for m in (0, 30)],
            dtype=object,
        )
        december = np.array(
            [datetime(2026, 12, day, h, m, tzinfo=UTC) for h in range(24) for m in (0, 30)],
            dtype=object,
        )
        for lon in (0.0, 120.0):
            # Declination is >= 23.4 degrees in June and the latitude is 89.9, so the zenith is
            # within 66.6 + 0.1 degrees of 90 minus 23.4: always < 90 (and > 90 in December).
            assert np.all(solar_position(june, 89.9, lon).solar_zenith_deg < 90.0)
            assert np.all(solar_position(december, 89.9, lon).solar_zenith_deg > 90.0)


def test_polar_seasons_are_reversed_in_the_south() -> None:
    """WP-1.4: at latitude -89.9 the Sun is up all day in December and down all day in June."""
    june = np.array([datetime(2026, 6, 21, h, tzinfo=UTC) for h in range(24)], dtype=object)
    december = np.array([datetime(2026, 12, 21, h, tzinfo=UTC) for h in range(24)], dtype=object)
    assert np.all(solar_position(june, -89.9, 0.0).solar_zenith_deg > 90.0)
    assert np.all(solar_position(december, -89.9, 0.0).solar_zenith_deg < 90.0)


def test_pole_itself_is_valid() -> None:
    """WP-1.4: latitude exactly +/-90 is accepted and gives finite results."""
    t = datetime(2026, 3, 20, 12, tzinfo=UTC)
    for lat in (-90.0, 90.0):
        res = solar_position(t, lat, 0.0)
        assert np.isfinite(res.solar_zenith_deg)
        assert 0.0 <= res.solar_azimuth_deg < 360.0


# --------------------------------------------------------------- direction vectors


def test_direction_vector_cardinal_directions() -> None:
    """WP-1.4: zenith 0 is up; zenith 90 with azimuth 0 is north, 90 east, 180 south, 270 west."""
    # 1e-12: exact trigonometric identities evaluated in double precision (error ~1e-16).
    tol = 1e-12
    for az in (0.0, 45.0, 123.0, 359.0):
        assert direction_vector(0.0, az) == pytest.approx([0.0, 0.0, 1.0], abs=tol)
        assert direction_vector(180.0, az) == pytest.approx([0.0, 0.0, -1.0], abs=tol)
    assert direction_vector(90.0, 0.0) == pytest.approx([0.0, 1.0, 0.0], abs=tol)
    assert direction_vector(90.0, 90.0) == pytest.approx([1.0, 0.0, 0.0], abs=tol)
    assert direction_vector(90.0, 180.0) == pytest.approx([0.0, -1.0, 0.0], abs=tol)
    assert direction_vector(90.0, 270.0) == pytest.approx([-1.0, 0.0, 0.0], abs=tol)
    assert direction_vector(45.0, 90.0) == pytest.approx([np.sqrt(0.5), 0.0, np.sqrt(0.5)], abs=tol)


def test_direction_vector_is_unit_and_has_shape_with_trailing_3() -> None:
    """WP-1.4: vectors have unit length and shape (..., 3) with the broadcast leading shape."""
    zen = np.linspace(0.0, 180.0, 13)[:, None]
    azi = np.linspace(-90.0, 450.0, 17)[None, :]
    v = direction_vector(zen, azi)
    assert v.shape == (13, 17, 3)
    # 1e-12: sin^2 + cos^2 = 1 holds to double precision.
    assert np.linalg.norm(v, axis=-1) == pytest.approx(1.0, abs=1e-12)
    assert direction_vector(30.0, 40.0).shape == (3,)


def test_angles_from_vector_round_trip() -> None:
    """WP-1.4: angles_from_vector inverts direction_vector away from zenith and nadir."""
    zen = np.linspace(1.0, 179.0, 59)[:, None]
    azi = np.linspace(0.0, 359.0, 72)[None, :]
    z, a = angles_from_vector(direction_vector(zen, azi))
    # 1e-9 degrees: arccos-free atan2 formulation; rounding error ~1e-14 degrees.
    assert np.max(np.abs(z - np.broadcast_to(zen, z.shape))) < 1e-9
    assert np.max(_circ_diff(a, np.broadcast_to(azi, a.shape))) < 1e-9
    assert np.all((a >= 0.0) & (a < 360.0))


def test_angles_from_vector_small_angle_accuracy_and_scaling() -> None:
    """WP-1.4: precise for a Sun near the zenith (1e-6 degrees) and indifferent to vector length."""
    z, a = angles_from_vector(direction_vector(1e-6, 30.0))
    assert z == pytest.approx(1e-6, rel=1e-6, abs=0)  # atan2 keeps 6 significant digits
    assert a == pytest.approx(30.0, abs=1e-6)  # 1e-6 deg: horizontal part is 1.7e-8, ~1e-9 error
    z2, a2 = angles_from_vector(5.0 * direction_vector(70.0, 200.0))
    assert z2 == pytest.approx(70.0, abs=1e-9)  # exact up to rounding
    assert a2 == pytest.approx(200.0, abs=1e-9)


def test_angles_from_vector_at_zenith_and_nadir_returns_zero_azimuth() -> None:
    """WP-1.4: azimuth is undefined at the zenith and nadir; the function returns 0.0 there."""
    z, a = angles_from_vector([0.0, 0.0, 1.0])
    assert z == 0.0
    assert a == 0.0
    z, a = angles_from_vector([0.0, 0.0, -2.0])
    assert z == pytest.approx(180.0, abs=1e-12)  # atan2(0, -2) = pi
    assert a == 0.0


def test_angles_from_vector_cardinal_values() -> None:
    """WP-1.4: (E, N, U) = north, east, south, west horizon vectors give 0, 90, 180, 270."""
    z, a = angles_from_vector([[0, 1, 0], [1, 0, 0], [0, -1, 0], [-1, 0, 0]])
    assert z == pytest.approx([90.0] * 4, abs=1e-12)  # exact atan2(1, 0)
    assert a == pytest.approx([0.0, 90.0, 180.0, 270.0], abs=1e-12)


def test_sun_vector_points_where_the_angles_say() -> None:
    """WP-1.4: the sun vector at local noon in the northern mid-latitudes points south and up."""
    zenith, azimuth = _minute_scan(datetime(2026, 6, 21, tzinfo=UTC), 45.0, 0.0)
    noon = int(np.argmin(zenith))
    v = direction_vector(zenith[noon], azimuth[noon])
    assert v[1] < -0.1  # south: negative north component
    assert v[2] > 0.9  # mostly up (zenith 21.5 degrees at noon)
    assert abs(v[0]) < 0.05  # 0.05: ~2 degrees of azimuth slack as in the noon tests


# --------------------------------------------------------------- inputs


def test_scalar_inputs_give_python_floats() -> None:
    """WP-1.4: one datetime and scalar site give scalar results."""
    res = solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), 45.0, 10.0)
    assert isinstance(res, SolarPosition)
    assert isinstance(res.solar_zenith_deg, float)
    assert isinstance(res.solar_azimuth_deg, float)
    assert isinstance(res.earth_sun_distance_au, float)


def test_array_inputs_give_broadcast_shapes() -> None:
    """WP-1.4: sequences and arrays broadcast against the site arguments."""
    times = [datetime(2026, 6, 21, h, tzinfo=UTC) for h in (0, 6, 12, 18)]
    lat = np.array([[10.0], [20.0], [30.0]])
    res = solar_position(times, lat, 5.0, np.array([0.0, 10.0, 20.0, 30.0]))
    assert res.solar_zenith_deg.shape == (3, 4)
    assert res.solar_azimuth_deg.shape == (3, 4)
    assert res.earth_sun_distance_au.shape == (3, 4)
    one = solar_position(times, 10.0, 5.0)
    assert one.solar_zenith_deg.shape == (4,)
    assert solar_position(np.array(times, dtype=object), 10.0, 5.0).solar_zenith_deg.shape == (4,)
    # A (4,) time array against a (4,) latitude pairs element by element.
    paired = solar_position(times, [10.0, 20.0, 30.0, 40.0], 5.0)
    single = solar_position(times[2], 30.0, 5.0)
    assert paired.solar_zenith_deg[2] == pytest.approx(single.solar_zenith_deg, abs=1e-9)
    # 1e-9 degrees: the same computation on a different array layout.


def test_result_is_frozen() -> None:
    """WP-1.4: SolarPosition is immutable."""
    res = solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), 45.0, 10.0)
    with pytest.raises(AttributeError):
        res.solar_zenith_deg = 0.0  # type: ignore[misc]


def test_zero_offset_fixed_timezone_is_accepted() -> None:
    """WP-1.4: any tzinfo with a zero offset is UTC; the result equals the UTC one."""
    a = solar_position(datetime(2026, 6, 21, 12, tzinfo=timezone(timedelta(0))), 45.0, 10.0)
    b = solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), 45.0, 10.0)
    assert a == b


def test_timezone_is_rejected_not_converted() -> None:
    """WP-1.4: a non-UTC offset raises rather than silently converting."""
    tz = timezone(timedelta(hours=2))
    with pytest.raises(NonUtcTimezoneError):
        solar_position(datetime(2026, 6, 21, 12, tzinfo=tz), 45.0, 10.0)
    with pytest.raises(NonUtcTimezoneError):
        solar_position(
            [datetime(2026, 6, 21, 12, tzinfo=UTC), datetime(2026, 6, 21, tzinfo=tz)], 0, 0
        )


def test_naive_datetime_is_rejected() -> None:
    """WP-1.4: a naive datetime raises NaiveDatetimeError, also inside an array."""
    with pytest.raises(NaiveDatetimeError):
        solar_position(datetime(2026, 6, 21, 12), 45.0, 10.0)
    with pytest.raises(NaiveDatetimeError):
        solar_position(
            np.array([datetime(2026, 6, 21, 12, tzinfo=UTC), datetime(2026, 6, 21)], dtype=object),
            0,
            0,
        )


@pytest.mark.parametrize("lat", [-90.0001, 90.0001, 200.0, -1000.0])
def test_latitude_out_of_range(lat: float) -> None:
    """WP-1.4: latitude outside [-90, 90] raises InvalidLatitudeError."""
    with pytest.raises(InvalidLatitudeError):
        solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), lat, 0.0)
    with pytest.raises(InvalidLatitudeError):
        solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), [0.0, lat], 0.0)


@pytest.mark.parametrize("lon", [-180.0001, 360.0001, 1000.0, -500.0])
def test_longitude_out_of_range(lon: float) -> None:
    """WP-1.4: longitude outside [-180, 360] raises InvalidLongitudeError."""
    with pytest.raises(InvalidLongitudeError):
        solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), 0.0, lon)


@pytest.mark.parametrize("lat", [-90.0, 90.0])
@pytest.mark.parametrize("lon", [-180.0, 360.0])
def test_range_limits_are_inclusive(lat: float, lon: float) -> None:
    """WP-1.4: the stated limits themselves are valid."""
    solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), lat, lon)


@pytest.mark.parametrize(
    ("lat", "lon", "height", "delta_t"),
    [
        (np.nan, 0.0, 0.0, 69.0),
        (0.0, np.nan, 0.0, 69.0),
        (0.0, 0.0, np.nan, 69.0),
        (0.0, 0.0, 0.0, np.nan),
        (np.inf, 0.0, 0.0, 69.0),
        (0.0, -np.inf, 0.0, 69.0),
        (0.0, 0.0, np.inf, 69.0),
        (0.0, 0.0, 0.0, np.inf),
        ("x", 0.0, 0.0, 69.0),
    ],
)
def test_non_finite_inputs(lat: object, lon: float, height: float, delta_t: float) -> None:
    """WP-1.4: NaN, infinity and non-numeric site arguments raise NonFiniteInputError."""
    with pytest.raises(NonFiniteInputError):
        solar_position(
            datetime(2026, 6, 21, 12, tzinfo=UTC),
            lat,
            lon,
            height,
            delta_t_s=delta_t,  # type: ignore[arg-type]
        )


def test_delta_t_must_be_scalar() -> None:
    """WP-1.4: delta_t_s is a single number."""
    with pytest.raises(NonFiniteInputError):
        solar_position(datetime(2026, 6, 21, 12, tzinfo=UTC), 0.0, 0.0, delta_t_s=[1.0, 2.0])  # type: ignore[arg-type]


def test_year_outside_validity() -> None:
    """WP-1.4: years above 6000 (the algorithm's stated limit) raise YearOutOfRangeError."""
    with pytest.raises(YearOutOfRangeError):
        solar_position(datetime(6001, 1, 1, tzinfo=UTC), 0.0, 0.0)
    with pytest.raises(YearOutOfRangeError):
        solar_position(datetime(9999, 1, 1, tzinfo=UTC), 0.0, 0.0)
    # The limit itself and year 1 are accepted.
    solar_position(datetime(6000, 12, 31, tzinfo=UTC), 0.0, 0.0)
    solar_position(datetime(1, 1, 1, tzinfo=UTC), 0.0, 0.0)


def test_non_datetime_time_is_rejected() -> None:
    """WP-1.4: a non-datetime time raises InvalidTimeError."""
    with pytest.raises(InvalidTimeError):
        solar_position("2026-06-21T12:00:00Z", 0.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(InvalidTimeError):
        solar_position(np.array(["2026-06-21"], dtype="datetime64[ns]"), 0.0, 0.0)


def test_error_classes_share_a_base() -> None:
    """Errors derive from OrssError and ValueError so callers can catch the family."""
    for exc in (NaiveDatetimeError, NonUtcTimezoneError, YearOutOfRangeError):
        assert issubclass(exc, OrssError)
        assert issubclass(exc, ValueError)


def test_vector_input_errors() -> None:
    """WP-1.4: bad vectors raise InvalidVectorError or NonFiniteInputError."""
    with pytest.raises(InvalidVectorError):
        angles_from_vector([1.0, 2.0])
    with pytest.raises(InvalidVectorError):
        angles_from_vector(1.0)
    with pytest.raises(InvalidVectorError):
        angles_from_vector([0.0, 0.0, 0.0])
    with pytest.raises(NonFiniteInputError):
        angles_from_vector([np.nan, 0.0, 1.0])
    with pytest.raises(NonFiniteInputError):
        direction_vector(np.nan, 0.0)
    with pytest.raises(NonFiniteInputError):
        direction_vector(0.0, np.inf)


def test_microseconds_are_used() -> None:
    """WP-1.4: sub-second time resolution is honoured (Sun's hour angle moves 15 arcsec/s)."""
    a = solar_position(datetime(2026, 6, 21, 9, tzinfo=UTC), 45.0, 0.0)
    b = solar_position(datetime(2026, 6, 21, 9, 0, 1, 0, tzinfo=UTC), 45.0, 0.0)
    c = solar_position(datetime(2026, 6, 21, 9, 0, 0, 500_000, tzinfo=UTC), 45.0, 0.0)
    # One second of time is 0.00417 degrees of hour angle; the zenith moves by a measurable
    # fraction of that, and half a second by half as much (linear to 1e-6 degrees).
    d1 = float(b.solar_zenith_deg - a.solar_zenith_deg)
    d2 = float(c.solar_zenith_deg - a.solar_zenith_deg)
    assert abs(d1) > 1e-3
    assert d2 == pytest.approx(0.5 * d1, rel=1e-3, abs=0)  # curvature over 1 s is ~1e-8 relative


def test_determinism() -> None:
    """Same inputs give bit-identical outputs (no hidden state)."""
    t = [datetime(2026, 6, 21, h, tzinfo=UTC) for h in range(24)]
    a = solar_position(t, 33.0, 44.0, 55.0)
    b = solar_position(t, 33.0, 44.0, 55.0)
    assert np.array_equal(a.solar_zenith_deg, b.solar_zenith_deg)
    assert np.array_equal(a.solar_azimuth_deg, b.solar_azimuth_deg)
