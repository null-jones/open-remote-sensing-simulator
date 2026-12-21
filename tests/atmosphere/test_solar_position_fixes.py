"""Tests for the WP-1.4g review fixes to solar position input handling (findings B1 to B7).

The algorithm's numbers are covered by test_solar_position.py (independent oracle: pvlib.spa);
these tests cover input handling only.
"""

from __future__ import annotations

import warnings
from datetime import UTC, date, datetime
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from pvlib import spa

from orss.atmosphere.solar_position import (
    DEFAULT_DELTA_T_S,
    MAX_ABS_DELTA_T_S,
    MAX_HEIGHT_M,
    MIN_HEIGHT_M,
    angles_from_vector,
    direction_vector,
    solar_position,
)
from orss.errors import (
    InputShapeError,
    InvalidDeltaTError,
    InvalidHeightError,
    InvalidTimeError,
    InvalidVectorError,
    NaiveDatetimeError,
    NonFiniteInputError,
    SolarPositionError,
)

T = datetime(2026, 6, 21, 12, tzinfo=UTC)


# ------------------------------------------------------------------ B1


class TestB1BuiltInExceptions:
    def test_time_and_site_shapes_that_do_not_broadcast(self) -> None:
        """WP-1.4g B1: a ValueError from broadcasting becomes InputShapeError naming shapes."""
        with pytest.raises(InputShapeError, match=r"time_utc \(3,\).*latitude_deg \(2,\)"):
            solar_position([T, T, T], np.array([1.0, 2.0]), 10)

    def test_site_shapes_that_do_not_broadcast(self) -> None:
        """WP-1.4g B1: the height and longitude shapes are named too."""
        with pytest.raises(InputShapeError, match=r"longitude_deg \(3,\).*height_m \(2,\)"):
            solar_position(T, 0.0, [1.0, 2.0, 3.0], [1.0, 2.0])

    def test_direction_vector_shapes(self) -> None:
        """WP-1.4g B1: direction_vector([1, 2], [1, 2, 3]) raises InputShapeError."""
        with pytest.raises(InputShapeError, match=r"zenith_deg \(2,\).*azimuth_deg \(3,\)"):
            direction_vector([1, 2], [1, 2, 3])

    def test_compatible_shapes_still_broadcast(self) -> None:
        """WP-1.4g B1: the check does not refuse shapes that do broadcast."""
        res = solar_position([T, T, T], np.array([[1.0], [2.0]]), 10)
        assert np.shape(res.solar_zenith_deg) == (2, 3)
        assert direction_vector([1, 2], [[1], [2], [3]]).shape == (3, 2, 3)

    @pytest.mark.parametrize(
        "bad", [None, "x", b"x", [1.0, "a"], 1 + 2j, object(), {"a": 1}, [[1.0], [1.0, 2.0]]]
    )
    def test_wrong_types_raise_the_package_error(self, bad: Any) -> None:
        """WP-1.4g B1: no built-in exception escapes any numeric argument of any public
        function; a wrong type is a SolarPositionError."""
        calls = [
            lambda: solar_position(T, bad, 0.0),
            lambda: solar_position(T, 0.0, bad),
            lambda: solar_position(T, 0.0, 0.0, bad),
            lambda: solar_position(T, 0.0, 0.0, delta_t_s=bad),
            lambda: direction_vector(bad, 0.0),
            lambda: direction_vector(0.0, bad),
            lambda: angles_from_vector(bad),
        ]
        for call in calls:
            with pytest.raises(SolarPositionError):
                call()

    @pytest.mark.parametrize("bad", [None, 5, 1.5, "2026-06-21", date(2026, 6, 21), object(), b"x"])
    def test_wrong_time_types(self, bad: Any) -> None:
        """WP-1.4g B1: a time that is not a datetime is InvalidTimeError."""
        with pytest.raises(InvalidTimeError):
            solar_position(bad, 0.0, 0.0)
        with pytest.raises(InvalidTimeError):
            solar_position([T, bad], 0.0, 0.0)

    def test_huge_python_int_is_not_an_overflow_error(self) -> None:
        """WP-1.4g B1: an int too large for a float raises NonFiniteInputError, not
        OverflowError."""
        with pytest.raises(NonFiniteInputError, match="too large"):
            solar_position(T, 0.0, 0.0, 10**400)
        with pytest.raises(NonFiniteInputError, match="too large"):
            angles_from_vector([10**400, 0, 1])

    @pytest.mark.parametrize("ok", [Fraction(1, 2), np.float32(0.5), np.int64(3), 2])
    def test_real_numbers_of_other_types_are_accepted(self, ok: Any) -> None:
        """WP-1.4g B1: the type check does not refuse numpy scalars, Fractions or ints."""
        solar_position(T, ok, ok, ok)


# ------------------------------------------------------------------ B2


class TestB2Ranges:
    @pytest.mark.parametrize("height", [1e12, -6.4e6, MAX_HEIGHT_M + 1.0, MIN_HEIGHT_M - 1.0])
    def test_height_out_of_range(self, height: float) -> None:
        """WP-1.4g B2: heights beyond the documented range raise InvalidHeightError naming the
        argument and the range, also inside an array."""
        with pytest.raises(InvalidHeightError, match=r"height_m.*-500.*100000"):
            solar_position(T, 0.0, 0.0, height)
        with pytest.raises(InvalidHeightError):
            solar_position(T, 0.0, 0.0, [0.0, height])

    @pytest.mark.parametrize("height", [MIN_HEIGHT_M, -430.0, 0.0, 8849.0, 21_000.0, MAX_HEIGHT_M])
    def test_height_limits_are_inclusive(self, height: float) -> None:
        """WP-1.4g B2: the limits and the heights the range is justified by are accepted."""
        solar_position(T, 0.0, 0.0, height)

    @pytest.mark.parametrize("delta_t", [1e12, -1e12, 1e300, MAX_ABS_DELTA_T_S + 1.0, -90_000.0])
    def test_delta_t_out_of_range(self, delta_t: float) -> None:
        """WP-1.4g B2: delta_t_s beyond the range raises InvalidDeltaTError (and 1e300 no longer
        overflows with a RuntimeWarning)."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(InvalidDeltaTError, match=r"delta_t_s.*86400"):
                solar_position(T, 0.0, 0.0, delta_t_s=delta_t)

    @pytest.mark.parametrize("delta_t", [-MAX_ABS_DELTA_T_S, -3600.0, 0.0, 69.0, 56_000.0])
    def test_delta_t_range_includes_the_algorithms_years(self, delta_t: float) -> None:
        """WP-1.4g B2: the range covers the long-term parabola's delta T at years 1 to 6000
        (about 1.1e4 s and 5.6e4 s) and the limits themselves."""
        solar_position(T, 0.0, 0.0, delta_t_s=delta_t)
        for year in (1, 6000):
            u = (year - 1820) / 100.0
            assert abs(-20.0 + 32.0 * u * u) < MAX_ABS_DELTA_T_S

    @pytest.mark.parametrize("bad", [True, False, np.True_, "1", "x", [True], ["1.5"], b"1"])
    def test_bools_and_strings_are_refused_everywhere(self, bad: Any) -> None:
        """WP-1.4g B2: bools and strings (which numpy would convert) are refused for latitude,
        longitude, height, delta_t_s and the angles and vector components."""
        calls = [
            lambda: solar_position(T, bad, 0.0),
            lambda: solar_position(T, 0.0, bad),
            lambda: solar_position(T, 0.0, 0.0, bad),
            lambda: solar_position(T, 0.0, 0.0, delta_t_s=bad),
            lambda: direction_vector(bad, 0.0),
            lambda: direction_vector(0.0, bad),
            lambda: angles_from_vector([bad, 0.0, 1.0]),
        ]
        for call in calls:
            with pytest.raises(NonFiniteInputError, match=r"boolean|string|not"):
                call()

    @pytest.mark.parametrize(
        "bad", [np.array([True, False]), np.array(["1.5", "2"]), np.array([1 + 1j])]
    )
    def test_bool_string_and_complex_arrays_are_refused(self, bad: Any) -> None:
        """WP-1.4g B2: numpy arrays of bool, str or complex dtype are refused as well (their
        dtype, not just Python scalars, is checked)."""
        with pytest.raises(NonFiniteInputError):
            solar_position(T, bad, 0.0)
        with pytest.raises(NonFiniteInputError):
            direction_vector(bad, 0.0)
        with pytest.raises(NonFiniteInputError):
            angles_from_vector(np.stack([bad, bad, bad], axis=-1))


# ------------------------------------------------------------------ B3


class TestB3AzimuthAtZenith:
    @pytest.mark.parametrize("azimuth", [0.0, 180.0, 200.0, 270.0])
    def test_azimuth_is_exactly_zero_at_zenith(self, azimuth: float) -> None:
        """WP-1.4g B3: angles_from_vector(direction_vector(0, a)) is (0.0, 0.0) whatever the
        sign of the zeros in the horizontal components."""
        zenith, az = angles_from_vector(direction_vector(0.0, azimuth))
        assert float(zenith) == 0.0
        assert float(az) == 0.0
        assert not np.signbit(az)

    def test_azimuth_is_exactly_zero_at_nadir(self) -> None:
        """WP-1.4g B3: the same at the nadir, for an exact vector with every sign of zero
        (direction_vector(180, a) is not exact: sin(pi) is 1.2e-16, not zero)."""
        for e in (0.0, -0.0):
            for n in (0.0, -0.0):
                z, a = angles_from_vector([e, n, -1.0])
                assert float(z) == 180.0
                assert float(a) == 0.0
                assert not np.signbit(a)

    def test_signed_zero_vectors(self) -> None:
        """WP-1.4g B3: all four sign combinations of zero horizontal components give 0.0."""
        for e in (0.0, -0.0):
            for n in (0.0, -0.0):
                _, a = angles_from_vector([e, n, 1.0])
                assert float(a) == 0.0
                assert not np.signbit(a)

    def test_array_with_mixed_vectors(self) -> None:
        """WP-1.4g B3: only the zenith vector is changed in an array of vectors."""
        _, a = angles_from_vector([[-0.0, -0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
        assert a.tolist() == [0.0, 180.0, 90.0]


# ------------------------------------------------------------------ B4


class TestB4Overflow:
    @pytest.mark.parametrize(
        ("vector", "zenith", "azimuth"),
        [
            ([1.7e308, 1.7e308, 0.0], 90.0, 45.0),
            ([1.7e308, 0.0, 1.7e308], 45.0, 90.0),
            ([-1.7e308, -1.7e308, -1.7e308], 125.264389682754654, 225.0),
            ([1.0e-320, 1.0e-320, 0.0], 90.0, 45.0),
        ],
    )
    def test_no_warning_and_correct_result(
        self, vector: list[float], zenith: float, azimuth: float
    ) -> None:
        """WP-1.4g B4: huge (and subnormal) vectors give the right angles with no
        RuntimeWarning (closed forms: 45 and 90 degrees; acos(1/sqrt 3) = 54.7356 degrees
        from the vertical, so 125.2644 below)."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            z, a = angles_from_vector(vector)
        assert float(z) == pytest.approx(zenith, rel=1e-12, abs=0)
        assert float(a) == pytest.approx(azimuth, rel=1e-12, abs=0)

    def test_scaling_does_not_change_ordinary_results(self) -> None:
        """WP-1.4g B4: scaling by a power of two is exact: the angles of a vector are bitwise
        those of its multiple by 2**k."""
        base = np.array([[0.3, -0.7, 0.2], [1.0, 2.0, 3.0]])
        z0, a0 = angles_from_vector(base)
        z1, a1 = angles_from_vector(base * 2.0**-30)
        z2, a2 = angles_from_vector(base * 2.0**900)
        assert np.array_equal(z0, z1)
        assert np.array_equal(a0, a1)
        assert np.array_equal(z0, z2)
        assert np.array_equal(a0, a2)


# ------------------------------------------------------------------ B5


class TestB5DefaultDeltaT:
    def test_default_equals_oracle_with_69_seconds(self) -> None:
        """WP-1.4g B5: calling without delta_t_s agrees with the oracle (pvlib.spa) called with
        69 s explicitly to 1e-6 degrees, and that tolerance catches a default changed by 10 s.

        Sensitivity: 10 s of delta T moves zenith or azimuth by up to 1.5e-4 degrees (the
        Sun's ecliptic longitude moves 1.14e-5 degrees per second); same-equations agreement
        with the oracle is 1e-11. 1e-6 is 100 times below the effect and 1e5 times above the
        agreement, so it is a wide margin both ways. The effect is asserted below so a
        tolerance that ever stops catching the change is itself caught.
        """
        assert DEFAULT_DELTA_T_S == 69.0
        times = [
            datetime(2026, m, 21, h, tzinfo=UTC) for m in (3, 6, 9, 12) for h in (3, 9, 15, 21)
        ]
        unix = np.array([t.timestamp() for t in times])
        tol = 1e-6
        worst_effect = 0.0
        for lat, lon in ((45.0, 10.0), (-30.0, 150.0), (0.0, 0.0)):

            def oracle(delta_t: float, lat: float = lat, lon: float = lon) -> Any:
                return spa.solar_position(unix, lat, lon, 0.0, 1013.25, 12.0, delta_t, 0.5667)

            ref = oracle(69.0)
            res = solar_position(np.array(times, dtype=object), lat, lon)
            assert np.max(np.abs(res.solar_zenith_deg - ref[1])) < tol
            assert np.max(np.abs(res.solar_azimuth_deg - ref[4])) < tol
            worst_effect = max(
                worst_effect,
                float(np.max(np.abs(oracle(79.0)[4] - ref[4]))),
                float(np.max(np.abs(oracle(79.0)[1] - ref[1]))),
            )
        assert worst_effect > 100 * tol  # a default of 79 s would exceed the tolerance


# ------------------------------------------------------------------ B6


class TestB6AzimuthWrap:
    def test_vector_guard_is_exercised(self) -> None:
        """WP-1.4g B6: a tiny negative east component makes ``atan2 % 360`` round up to
        exactly 360.0; the guard in angles_from_vector maps it to 0.0."""
        assert float(np.degrees(np.arctan2(-1e-300, 1.0)) % 360.0) == 360.0  # the hazard
        _, a = angles_from_vector([-1e-300, 1.0, 0.0])
        assert float(a) == 0.0

    def test_solar_position_cannot_round_up_to_360(self) -> None:
        """WP-1.4g B6: in solar_position the modulo argument is degrees(gamma) + 180 with gamma
        an atan2 result in [-pi, pi]; the endpoints give exactly 0.0 and 360.0 and degrees()
        is monotone, so the argument is never negative and the round-up to 360.0 (which needs a
        tiny negative argument) is unreachable; the guard was removed."""
        pi = float(np.pi)
        assert float(np.degrees(-pi)) + 180.0 == 0.0
        assert float(np.degrees(pi)) + 180.0 == 360.0
        # Every float within 1000 ulp of both endpoints: argument in [0, 360], result in [0, 360).
        gammas = [-pi, pi]
        for start in (-pi, pi):
            g = start
            for _ in range(1000):
                g = float(np.nextafter(g, 0.0))
                gammas.append(g)
        arg = np.degrees(np.array(gammas)) + 180.0
        assert np.all(arg >= 0.0)
        assert np.all(arg <= 360.0)
        assert np.all(arg % 360.0 < 360.0)

    def test_solar_azimuth_stays_below_360_in_a_dense_sweep(self) -> None:
        """WP-1.4g B6: azimuths near north from both sides (polar sites, one-minute steps)
        are all in [0, 360)."""
        times = np.array(
            [datetime(2026, 6, 21, h, m, tzinfo=UTC) for h in range(24) for m in range(60)],
            dtype=object,
        )
        for lat in (89.9, 60.0, 45.0, -45.0, 0.0):
            azi = solar_position(times, lat, 0.0).solar_azimuth_deg
            assert np.all(azi >= 0.0)
            assert np.all(azi < 360.0)


# ------------------------------------------------------------------ B7


class TestB7DatetimeTypeMessage:
    @pytest.mark.parametrize(
        "value",
        [
            np.datetime64("2026-06-21T12:00:00"),
            np.array(["2026-06-21T12:00:00"], dtype="datetime64[ns]"),
            np.array(["2026-06-21T12:00:00"], dtype="datetime64[us]"),
            np.array(["2026-06-21"], dtype="datetime64[D]"),
            [np.datetime64("2026-06-21T12:00:00")],
            np.array([np.datetime64("2026-06-21T12:00:00")], dtype=object),
        ],
        ids=["scalar", "array-ns", "array-us", "array-D", "list", "object-array"],
    )
    def test_datetime64_has_its_own_message(self, value: Any) -> None:
        """WP-1.4g B7: numpy.datetime64 is not reported as a naive datetime; the message says
        what is accepted."""
        with pytest.raises(InvalidTimeError) as info:
            solar_position(value, 0.0, 0.0)
        message = str(info.value)
        assert "datetime64" in message
        assert "naive" not in message
        assert "timezone-aware" in message
        assert "UTC" in message

    def test_a_naive_datetime_keeps_its_message(self) -> None:
        """WP-1.4g B7: the naive-datetime message is unchanged for naive datetimes."""
        with pytest.raises(NaiveDatetimeError, match="naive"):
            solar_position(datetime(2026, 6, 21, 12), 0.0, 0.0)

    def test_other_type_message_lists_accepted_types(self) -> None:
        """WP-1.4g B7: a wrong type names itself and what is accepted."""
        with pytest.raises(InvalidTimeError, match=r"got int.*timezone-aware"):
            solar_position(5, 0.0, 0.0)

    @pytest.mark.parametrize("value", [np.array([1, 2]), np.array([1.5]), [[T], [T, T]]])
    def test_other_arrays_are_a_plain_type_error(self, value: Any) -> None:
        """WP-1.4g B7: non-datetime arrays are InvalidTimeError and never say datetime64."""
        with pytest.raises(InvalidTimeError) as info:
            solar_position(value, 0.0, 0.0)
        assert "datetime64" not in str(info.value)

    def test_empty_time_array_is_fine(self) -> None:
        """WP-1.4g B7: the datetime64 check does not misfire on an empty array."""
        res = solar_position(np.array([], dtype=object), 0.0, 0.0)
        assert np.shape(res.solar_zenith_deg) == (0,)


def test_zero_length_vector_still_refused() -> None:
    """WP-1.4g B4: the zero-length check survives the rescaling, including in arrays."""
    with pytest.raises(InvalidVectorError):
        angles_from_vector([[0.0, 0.0, 1.0], [0.0, -0.0, 0.0]])
