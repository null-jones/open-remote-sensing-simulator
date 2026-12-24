"""WP-1.4 AC4, AC5, AC6 and WP-1.4e: atmosphere state, geometry, sky bases, tables and the
backend protocol."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import textwrap
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, ClassVar

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import dblquad

import orss.atmosphere.model as model_module
from orss.atmosphere.model import (
    TABLE_ARRAY_FIELDS,
    AtmosphereState,
    AtmosphereTables,
    Backend,
    IsotropicSky,
    NoAtmosphereBackend,
    SkyBasis,
    SunViewGeometry,
    register_sky_basis,
    sky_basis_from_spec,
)
from orss.atmosphere.solar_irradiance import (
    solar_irradiance_from_arrays,
    synthetic_solar_irradiance,
)
from orss.atmosphere.sun import SolarPosition, solar_position
from orss.core import SpectralGrid
from orss.errors import (
    AtmosphereError,
    InvalidAtmosphereStateError,
    InvalidGeometryError,
    InvalidSkyBasisSpecError,
    InvalidSolarSpectrumError,
    SkyBasisRegistryError,
    TableConsistencyError,
    TableShapeError,
    TableValueError,
    UnsupportedArrayTypeError,
    UnsupportedSkyBasisError,
)

FloatArray = NDArray[np.float64]

# Values that are not finite real scalars: every validated number must refuse all of them.
NOT_REAL_SCALARS: list[object] = [
    float("nan"),
    np.float64("nan"),
    float("inf"),
    -float("inf"),
    True,
    False,
    np.bool_(True),
    "0.1",
    b"1",
    None,
    1j,
    complex(0.5, 0.0),
    np.array([0.1]),
    np.array(0.1),
    [0.1],
    10**400,
    -(10**400),
    object(),
]


# ----------------------------------------------------------------------------- state


def state(**overrides: object) -> AtmosphereState:
    values: dict[str, object] = {
        "surface_pressure_hpa": 1013.25,
        "aod_550nm": 0.1,
        "angstrom_exponent": 1.3,
        "aerosol_single_scattering_albedo": 0.95,
        "aerosol_asymmetry": 0.7,
    }
    values.update(overrides)
    return AtmosphereState(**values)  # type: ignore[arg-type]


# the fields of pairs are not numbers; they have tests of their own
STATE_NUMBERS = [
    f for f in dataclasses.asdict(state()) if not f.endswith(("_measured", "_spectrum"))
]


class TestAtmosphereState:
    def test_valid_state_and_immutability(self) -> None:
        """WP-1.4 AC4: a valid state is frozen."""
        s = state()
        assert s.surface_pressure_hpa == 1013.25
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.aod_550nm = 0.2  # type: ignore[misc]

    def test_integers_become_floats(self) -> None:
        """WP-1.4 AC4: integer and NumPy scalars are accepted and stored as float."""
        s = state(surface_pressure_hpa=1000, aod_550nm=np.float32(0.5))
        assert isinstance(s.surface_pressure_hpa, float)
        assert isinstance(s.aod_550nm, float)

    def test_keyword_only(self) -> None:
        """Item 4: positional construction is refused (a transposed argument cannot pass)."""
        with pytest.raises(TypeError, match="positional"):
            AtmosphereState(1013.25, 0.1, 1.3, 0.95, 0.7)  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("field", "ok", "bad"),
        [
            ("surface_pressure_hpa", [300.0, 1100.0], [299.999, 1100.001]),
            ("aod_550nm", [0.0, 5.0], [-0.001, 5.001]),
            ("angstrom_exponent", [-0.5, 3.0], [-0.501, 3.001]),
            ("aerosol_single_scattering_albedo", [0.0, 1.0], [-0.001, 1.001]),
            # g is strictly between -1 and 1: the end points are rejected.
            ("aerosol_asymmetry", [-0.999, 0.999, 0.0], [-1.0, 1.0, 1.5]),
        ],
    )
    def test_bounds(self, field: str, ok: list[float], bad: list[float]) -> None:
        """WP-1.4 AC4: each bound is inclusive or exclusive as specified."""
        for value in ok:
            assert getattr(state(**{field: value}), field) == value
        for value in bad:
            with pytest.raises(InvalidAtmosphereStateError, match=field):
                state(**{field: value})

    @pytest.mark.parametrize(
        "field",
        [f for f in dataclasses.asdict(state()) if not f.endswith(("_measured", "_spectrum"))],
    )
    @pytest.mark.parametrize("bad", NOT_REAL_SCALARS)
    def test_non_finite_and_non_numeric(self, field: str, bad: object) -> None:
        """Item 4/7: NaN, infinity, bool, strings, complex, None, arrays and values too large
        to convert (10**400) are rejected with the package's error, naming the field."""
        with pytest.raises(InvalidAtmosphereStateError, match=field):
            state(**{field: bad})

    def test_negative_zero_is_normalised(self) -> None:
        """Item 4: -0.0 is stored as +0.0, so equal states have equal hashes and keys."""
        s = state(aod_550nm=-0.0)
        assert not np.signbit(s.aod_550nm)
        assert s == state(aod_550nm=0.0)
        assert hash(s) == hash(state(aod_550nm=0.0))
        assert s.canonical_bytes() == state(aod_550nm=0.0).canonical_bytes()

    def test_error_family(self) -> None:
        """WP-1.4 AC4: the specific error is an AtmosphereError and a ValueError."""
        with pytest.raises(AtmosphereError):
            state(aod_550nm=-1.0)
        with pytest.raises(ValueError, match="aod_550nm"):
            state(aod_550nm=-1.0)

    def test_pickle_round_trip(self) -> None:
        """Item 5: pickling preserves equality and the value is still frozen."""
        s = state()
        loaded = pickle.loads(pickle.dumps(s))  # noqa: S301
        assert loaded == s
        with pytest.raises(dataclasses.FrozenInstanceError):
            loaded.aod_550nm = 0.2

    def test_tampered_pickle_fails_validation(self) -> None:
        """Item 5: a pickle whose pressure was edited to 5000 hPa (out of range) is refused on
        load: unpickling goes through the validating constructor."""
        payload = pickle.dumps(state())
        original, forged = struct.pack(">d", 1013.25), struct.pack(">d", 5000.0)
        assert payload.count(original) == 1
        with pytest.raises(InvalidAtmosphereStateError, match="surface_pressure_hpa"):
            pickle.loads(payload.replace(original, forged))  # noqa: S301

    def test_copy_returns_the_same_object(self) -> None:
        """Item 5: copy and deepcopy of an immutable value return the object itself."""
        s = state()
        assert copy.copy(s) is s
        assert copy.deepcopy(s) is s


# --------------------------------------------------------------------------- geometry


def geometry(**overrides: object) -> SunViewGeometry:
    values: dict[str, object] = {
        "solar_zenith_deg": 60.0,
        "solar_azimuth_deg": 120.0,
        "view_zenith_deg": 30.0,
        "view_azimuth_deg": 200.0,
        "earth_sun_distance_au": 1.0,
    }
    values.update(overrides)
    return SunViewGeometry(**values)  # type: ignore[arg-type]


def theta(sz: float, sa: float, vz: float, va: float) -> float:
    return geometry(
        solar_zenith_deg=sz, solar_azimuth_deg=sa, view_zenith_deg=vz, view_azimuth_deg=va
    ).scattering_angle_deg


class TestDirectionVectors:
    CASES: ClassVar[list[tuple[float, float, tuple[float, float, float]]]] = [
        (0.0, 0.0, (0.0, 0.0, 1.0)),  # straight up
        (30.0, 90.0, (0.5, 0.0, math.sqrt(3) / 2)),  # sin 30 = 1/2 east, cos 30 up
        (60.0, 0.0, (0.0, math.sqrt(3) / 2, 0.5)),  # north
        (60.0, 180.0, (0.0, -math.sqrt(3) / 2, 0.5)),  # south
        (30.0, 270.0, (-0.5, 0.0, math.sqrt(3) / 2)),  # west
        (45.0, 45.0, (0.5, 0.5, math.sqrt(2) / 2)),  # north-east: sin45 sin45 = 1/2
    ]

    @pytest.mark.parametrize(("zenith", "azimuth", "expected"), CASES)
    def test_east_north_up_convention(
        self, zenith: float, azimuth: float, expected: tuple[float, float, float]
    ) -> None:
        """WP-1.4 AC4, item 4: sun_vector and view_vector are (east, north, up) =
        (sin z sin a, sin z cos a, cos z), hand-computed above (azimuth clockwise from north)."""
        # Components are products of sin/cos: rounding ~1e-16 absolute, zeros are expected
        # exactly zero to 1e-15, so compare with an absolute tolerance of 1e-15.
        sun = geometry(solar_zenith_deg=zenith, solar_azimuth_deg=azimuth)
        assert sun.sun_vector == pytest.approx(expected, rel=0, abs=1e-15)
        view = geometry(view_zenith_deg=zenith, view_azimuth_deg=azimuth)
        assert view.view_vector == pytest.approx(expected, rel=0, abs=1e-15)

    def test_vectors_are_unit_and_distinct_for_sun_and_view(self) -> None:
        """Item 4: both are unit vectors, and the sun and view vectors are not swapped."""
        g = geometry()
        assert float(np.linalg.norm(g.sun_vector)) == pytest.approx(1.0, rel=1e-15, abs=0)
        assert float(np.linalg.norm(g.view_vector)) == pytest.approx(1.0, rel=1e-15, abs=0)
        # up components are the cosines of the respective zeniths: 60 -> 1/2, 30 -> sqrt(3)/2
        assert g.sun_vector[2] == pytest.approx(0.5, rel=1e-14, abs=0)
        assert g.view_vector[2] == pytest.approx(math.sqrt(3) / 2, rel=1e-14, abs=0)

    def test_private_helper_is_gone(self) -> None:
        """Item 4: the private _unit_vector was deleted; the properties replace it."""
        assert not hasattr(model_module, "_unit_vector")


class TestSunViewGeometry:
    def test_valid_and_frozen(self) -> None:
        """WP-1.4 AC4: a valid geometry is frozen."""
        g = geometry()
        with pytest.raises(dataclasses.FrozenInstanceError):
            g.solar_zenith_deg = 10.0  # type: ignore[misc]

    def test_keyword_only(self) -> None:
        """Item 4: positional construction is refused."""
        with pytest.raises(TypeError, match="positional"):
            SunViewGeometry(60.0, 120.0, 30.0, 200.0, 1.0)  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("field", "ok", "bad"),
        [
            ("solar_zenith_deg", [0.0, 89.999], [90.0, -0.001, 91.0]),
            ("view_zenith_deg", [0.0, 89.999], [90.0, -0.001, 91.0]),
            ("solar_azimuth_deg", [0.0, 359.999], [360.0, -0.001, 400.0]),
            ("view_azimuth_deg", [0.0, 359.999], [360.0, -0.001, 400.0]),
            ("earth_sun_distance_au", [0.97, 1.03, 1.0], [0.9699, 1.0301]),
            ("sensor_altitude_m", [0.0, 705_000.0, 1e12, None], [-0.001, -1.0]),
        ],
    )
    def test_bounds(self, field: str, ok: list[float | None], bad: list[float]) -> None:
        """WP-1.4 AC4, item 4: zenith 90 and azimuth 360 are rejected, 89.999 accepted,
        negatives rejected, the distance bounds are inclusive, the sensor altitude is
        non-negative or None."""
        for value in ok:
            assert getattr(geometry(**{field: value}), field) == value
        for value in bad:
            with pytest.raises(InvalidGeometryError, match=field):
                geometry(**{field: value})

    @pytest.mark.parametrize(
        "field",
        [
            "solar_zenith_deg",
            "solar_azimuth_deg",
            "view_zenith_deg",
            "view_azimuth_deg",
            "earth_sun_distance_au",
            "sensor_altitude_m",
        ],
    )
    @pytest.mark.parametrize("bad", NOT_REAL_SCALARS)
    def test_non_finite_and_non_numeric(self, field: str, bad: object) -> None:
        """Item 4/7: NaN, infinity, bool, strings, complex, arrays and 10**400 are rejected
        in every field, the sensor altitude included (only None is a valid non-number, and
        only for the altitude)."""
        if bad is None and field == "sensor_altitude_m":
            assert geometry(sensor_altitude_m=None).sensor_altitude_m is None
            return
        with pytest.raises(InvalidGeometryError, match=field):
            geometry(**{field: bad})

    def test_default_altitude_is_none(self) -> None:
        """Item 4: the sensor is above the whole atmosphere unless stated."""
        assert geometry().sensor_altitude_m is None

    def test_negative_zero_is_normalised(self) -> None:
        """Item 4: -0.0 becomes 0.0 in every numeric field, so equal geometries hash equally."""
        g = geometry(view_zenith_deg=-0.0, sensor_altitude_m=-0.0)
        assert not np.signbit(g.view_zenith_deg)
        assert g.sensor_altitude_m is not None
        assert not np.signbit(g.sensor_altitude_m)
        reference = geometry(view_zenith_deg=0.0, sensor_altitude_m=0.0)
        assert g == reference
        assert g.canonical_bytes() == reference.canonical_bytes()

    def test_altitude_is_part_of_equality(self) -> None:
        """Item 4: sensor altitude takes part in equality (None != 0 != 100)."""
        assert geometry() != geometry(sensor_altitude_m=0.0)
        assert geometry(sensor_altitude_m=100.0) != geometry(sensor_altitude_m=101.0)
        assert geometry(sensor_altitude_m=100.0) == geometry(sensor_altitude_m=100.0)

    def test_canonical_bytes_layout(self) -> None:
        """Item 4: five float64 then an altitude presence byte (and a float64 if present)."""
        head = b"".join(struct.pack("<d", v) for v in (60.0, 120.0, 30.0, 200.0, 1.0))
        assert geometry().canonical_bytes() == head + b"\x00"
        assert geometry(sensor_altitude_m=700.0).canonical_bytes() == (
            head + b"\x01" + struct.pack("<d", 700.0)
        )

    def test_cosines(self) -> None:
        """WP-1.4 AC4: cos(60 deg) = 1/2 and cos(30 deg) = sqrt(3)/2."""
        g = geometry(solar_zenith_deg=60.0, view_zenith_deg=30.0)
        # cos of the radian conversion of an exact degree value is accurate to ~1e-16.
        assert g.cos_solar_zenith == pytest.approx(0.5, rel=1e-14, abs=0)
        assert g.cos_view_zenith == pytest.approx(math.sqrt(3) / 2, rel=1e-14, abs=0)

    @pytest.mark.parametrize(
        ("sz", "sa", "vz", "va", "expected"),
        [
            # s = (0,0,1) and v = (0,0,1): s.v = 1, cos(Theta) = -1: pure backscatter.
            (0.0, 0.0, 0.0, 0.0, 180.0),
            # s = v = (1/2, 0, sqrt3/2): s.v = 1/4 + 3/4 = 1 -> 180 (sensor on the sun's side).
            (30.0, 90.0, 30.0, 90.0, 180.0),
            # s = (1/2, 0, sqrt3/2), v = (-1/2, 0, sqrt3/2): s.v = -1/4 + 3/4 = 1/2 ->
            # cos(Theta) = -1/2 -> 120 = 180 - 60.
            (30.0, 90.0, 30.0, 270.0, 120.0),
            # s = (0,0,1), v with zenith 60: s.v = cos 60 = 1/2 -> Theta = 120, any view azimuth.
            (0.0, 0.0, 60.0, 77.0, 120.0),
            # s = (0, sqrt3/2, 1/2), v = (0, -sqrt3/2, 1/2): s.v = -3/4 + 1/4 = -1/2 -> 60.
            (60.0, 0.0, 60.0, 180.0, 60.0),
            # s = (0, sqrt3/2, 1/2), v = (sqrt3/2, 0, 1/2): s.v = 1/4 -> cos(Theta) = -1/4.
            (60.0, 0.0, 60.0, 90.0, math.degrees(math.acos(-0.25))),
            # s = v = (0, 1, 0)-ish horizon is excluded; use zenith 45 same azimuth: s.v = 1.
            (45.0, 10.0, 45.0, 10.0, 180.0),
            # s = (0,0,1), v = (1,0,0)*sin80 + cos80 up: s.v = cos 80 -> Theta = 180 - 80 = 100.
            (0.0, 0.0, 80.0, 0.0, 100.0),
        ],
    )
    def test_scattering_angle_hand_cases(
        self, sz: float, sa: float, vz: float, va: float, expected: float
    ) -> None:
        """WP-1.4 AC4: scattering angles worked out by hand from the unit vectors."""
        # Evaluated with atan2 of the cross and dot products: accurate to ~1e-15 relative.
        assert theta(sz, sa, vz, va) == pytest.approx(expected, rel=1e-12, abs=0)

    def test_near_forward_scattering_is_accurate(self) -> None:
        """WP-1.4 AC4: with the sun and the sensor both 0.001 deg above opposite horizons
        the light travels on within 2 * 0.001 = 0.002 deg of the sensor direction (forward)."""
        # s = (0, cos e, sin e), v = (0, -cos e, sin e) with e = 0.001 deg; -s and v differ by
        # 2e. arccos would lose ~half its digits here (1e-9 relative at best); atan2 does not.
        assert theta(89.999, 0.0, 89.999, 180.0) == pytest.approx(0.002, rel=1e-9, abs=0)

    @pytest.mark.parametrize(
        ("sz", "sa", "vz", "va"),
        [(20.0, 15.0, 35.0, 190.0), (55.0, 300.0, 10.0, 20.0), (70.0, 90.0, 70.0, 45.0)],
    )
    def test_matches_closed_form_in_azimuth_difference(
        self, sz: float, sa: float, vz: float, va: float
    ) -> None:
        """WP-1.4 AC4: cos(Theta) = -(cos zs cos zv + sin zs sin zv cos(phi)), phi = sa - va."""
        zs, zv, phi = math.radians(sz), math.radians(vz), math.radians(sa - va)
        expected = math.degrees(
            math.acos(-(math.cos(zs) * math.cos(zv) + math.sin(zs) * math.sin(zv) * math.cos(phi)))
        )
        # These angles are far from 0 and 180, where arccos is well conditioned: 1e-12.
        assert theta(sz, sa, vz, va) == pytest.approx(expected, rel=1e-12, abs=0)

    @pytest.mark.parametrize("offset", [10.0, 37.5, 123.0, 300.0])
    def test_azimuth_offset_invariance(self, offset: float) -> None:
        """WP-1.4 AC4: adding the same offset to both azimuths leaves Theta unchanged."""
        base = theta(40.0, 100.0, 25.0, 250.0)
        shifted = theta(40.0, (100.0 + offset) % 360.0, 25.0, (250.0 + offset) % 360.0)
        # Rotation changes the vectors by rounding only: 1e-12.
        assert shifted == pytest.approx(base, rel=1e-12, abs=0)

    def test_azimuth_difference_symmetry(self) -> None:
        """WP-1.4 AC4: swapping the sign of the relative azimuth gives the same Theta."""
        assert theta(40.0, 100.0, 25.0, 250.0) == pytest.approx(
            theta(40.0, 250.0, 25.0, 100.0), rel=1e-12, abs=0
        )

    # ------------------------------------------------------- from_solar_position

    NOON = datetime(2024, 6, 21, 10, 0, tzinfo=UTC)

    def test_from_solar_position_uses_the_position(self) -> None:
        """Item 4: zenith, azimuth and distance come from the solar position, the view and
        sensor height from the arguments; the sun is where a summer morning at 48 N 11 E puts it
        (zenith 25-40 deg, south-east)."""
        position = solar_position(self.NOON, 48.0, 11.0)
        g = SunViewGeometry.from_solar_position(
            position, view_zenith_deg=12.0, view_azimuth_deg=250.0, sensor_altitude_m=3000.0
        )
        assert g.solar_zenith_deg == position.solar_zenith_deg
        assert g.solar_azimuth_deg == position.solar_azimuth_deg
        assert g.earth_sun_distance_au == position.earth_sun_distance_au
        assert (g.view_zenith_deg, g.view_azimuth_deg, g.sensor_altitude_m) == (12.0, 250.0, 3000.0)
        # Independent sanity (not the SPA oracle, which is tested in test_sun):
        # solar noon at 48 N on the solstice has zenith 48 - 23.44 = 24.6 deg; 1.3 h before it
        # the sun is still within 25-40 deg, in the south-east (azimuth 90-180).
        assert 25.0 < g.solar_zenith_deg < 40.0
        assert 90.0 < g.solar_azimuth_deg < 180.0
        assert 0.98 < g.earth_sun_distance_au < 1.02

    def test_from_solar_position_default_altitude(self) -> None:
        """Item 4: the sensor altitude defaults to None (above the atmosphere)."""
        g = SunViewGeometry.from_solar_position(
            solar_position(self.NOON, 48.0, 11.0), view_zenith_deg=0.0, view_azimuth_deg=0.0
        )
        assert g.sensor_altitude_m is None

    def test_from_solar_position_rejects_array_results(self) -> None:
        """Item 4: the result of a vectorised solar_position call is refused with a clear
        message, not broadcast or truncated."""
        later = datetime(2024, 6, 21, 11, 0, tzinfo=UTC)
        position = solar_position([self.NOON, later], 48.0, 11.0)
        with pytest.raises(InvalidGeometryError, match=r"scalar.*shape \(2,\)"):
            SunViewGeometry.from_solar_position(position, view_zenith_deg=0.0, view_azimuth_deg=0.0)
        # one field being an array is enough
        mixed = SolarPosition(30.0, 100.0, np.array([1.0, 1.0]))
        with pytest.raises(InvalidGeometryError, match="earth_sun_distance_au"):
            SunViewGeometry.from_solar_position(mixed, view_zenith_deg=0.0, view_azimuth_deg=0.0)

    def test_from_solar_position_rejects_the_sun_below_the_horizon(self) -> None:
        """Item 4: at night (22:00 UTC at 48 N 11 E the sun is far below the horizon) the
        geometry is refused with a message that says so."""
        night = solar_position(datetime(2024, 6, 21, 22, 0, tzinfo=UTC), 48.0, 11.0)
        assert float(night.solar_zenith_deg) > 100.0  # the premise: really below the horizon
        with pytest.raises(InvalidGeometryError, match="below the horizon"):
            SunViewGeometry.from_solar_position(night, view_zenith_deg=0.0, view_azimuth_deg=0.0)

    @pytest.mark.parametrize("zenith", [90.0, 90.5, 120.0])
    def test_from_solar_position_rejects_sun_at_the_horizon(self, zenith: float) -> None:
        """Item 4: a solar zenith of 90 degrees or more is refused ('at or below')."""
        with pytest.raises(InvalidGeometryError, match="at or below the horizon"):
            SunViewGeometry.from_solar_position(
                SolarPosition(zenith, 100.0, 1.0), view_zenith_deg=0.0, view_azimuth_deg=0.0
            )

    def test_from_solar_position_accepts_the_sun_just_above_the_horizon(self) -> None:
        """Item 4: zenith 89.5 is fine."""
        g = SunViewGeometry.from_solar_position(
            SolarPosition(89.5, 100.0, 1.0), view_zenith_deg=0.0, view_azimuth_deg=0.0
        )
        assert g.solar_zenith_deg == 89.5

    def test_from_solar_position_rejects_other_types_and_bad_view(self) -> None:
        """Item 4/7: a non-SolarPosition, a bad view angle and positional view arguments."""
        with pytest.raises(InvalidGeometryError, match="solar_position"):
            SunViewGeometry.from_solar_position(
                (30.0, 100.0, 1.0),  # type: ignore[arg-type]
                view_zenith_deg=0.0,
                view_azimuth_deg=0.0,
            )
        with pytest.raises(InvalidGeometryError, match="view_zenith_deg"):
            SunViewGeometry.from_solar_position(
                SolarPosition(30.0, 100.0, 1.0), view_zenith_deg=95.0, view_azimuth_deg=0.0
            )
        with pytest.raises(TypeError):
            SunViewGeometry.from_solar_position(  # type: ignore[misc]
                SolarPosition(30.0, 100.0, 1.0), 10.0, 20.0
            )

    # ------------------------------------------------------------------ pickling

    def test_pickle_round_trip_and_copy(self) -> None:
        """Item 5: pickling keeps every field (the sensor altitude included); copies are the
        object itself."""
        for g in (geometry(), geometry(sensor_altitude_m=700.0)):
            assert pickle.loads(pickle.dumps(g)) == g  # noqa: S301
            assert copy.copy(g) is g
            assert copy.deepcopy(g) is g

    def test_tampered_pickle_fails_validation(self) -> None:
        """Item 5: a pickle whose solar zenith was edited from 60 to 95 degrees (sun below the
        horizon) fails validation on load."""
        payload = pickle.dumps(geometry())
        original, forged = struct.pack(">d", 60.0), struct.pack(">d", 95.0)
        assert payload.count(original) == 1
        with pytest.raises(InvalidGeometryError, match="solar_zenith_deg"):
            pickle.loads(payload.replace(original, forged))  # noqa: S301

    def test_tampered_pickle_altitude_fails_validation(self) -> None:
        """Item 5: a negative sensor altitude forged into a pickle is refused on load."""
        payload = pickle.dumps(geometry(sensor_altitude_m=700.0))
        original, forged = struct.pack(">d", 700.0), struct.pack(">d", -5.0)
        assert payload.count(original) == 1
        with pytest.raises(InvalidGeometryError, match="sensor_altitude_m"):
            pickle.loads(payload.replace(original, forged))  # noqa: S301

    def test_unknown_field_in_a_pickle_is_a_package_error(self) -> None:
        """Item 7: rebuilding from a bad kwargs dict raises the package's error, not TypeError."""
        with pytest.raises(InvalidGeometryError, match="rebuild"):
            model_module._rebuild_geometry({"bogus": 1.0})
        with pytest.raises(InvalidAtmosphereStateError, match="rebuild"):
            model_module._rebuild_state({"bogus": 1.0})


# ------------------------------------------------------------------------------- sky


class TestIsotropicSky:
    def test_horizontal_irradiance_factor_is_pi(self) -> None:
        """WP-1.4 AC5: factor = integral of cos z sin z dz da over the hemisphere = pi."""
        # dblquad of a smooth integrand: error estimate ~1e-14; 1e-12 is safe.
        numeric, _ = dblquad(
            lambda z, a: math.cos(z) * math.sin(z), 0.0, 2 * math.pi, 0.0, math.pi / 2
        )
        assert IsotropicSky().horizontal_irradiance_factor == pytest.approx(
            numeric, rel=1e-12, abs=0
        )
        assert IsotropicSky().horizontal_irradiance_factor == pytest.approx(
            math.pi, rel=1e-15, abs=0
        )

    def test_evaluate_broadcasts(self) -> None:
        """WP-1.4 AC5: the basis is 1 everywhere and broadcasts its arguments."""
        zenith = np.array([[0.0], [45.0], [90.0]])
        azimuth = np.array([0.0, 90.0, 180.0, 270.0])
        values = IsotropicSky().evaluate(zenith, azimuth)
        assert values.shape == (3, 4)
        assert (values == 1.0).all()
        assert IsotropicSky().evaluate(10.0, 20.0).shape == ()

    @pytest.mark.parametrize("zenith", [-1.0, 90.5, float("nan")])
    def test_evaluate_rejects_bad_directions(self, zenith: float) -> None:
        """WP-1.4 AC5: below the horizon or non-finite directions are refused."""
        with pytest.raises(InvalidGeometryError):
            IsotropicSky().evaluate(zenith, 0.0)
        with pytest.raises(InvalidGeometryError):
            IsotropicSky().evaluate(10.0, float("inf"))

    def test_name_protocol_and_value_semantics(self) -> None:
        """WP-1.4 AC5: IsotropicSky is a SkyBasis with a name, equal to another instance."""
        assert IsotropicSky().name == "isotropic"
        assert isinstance(IsotropicSky(), SkyBasis)
        assert IsotropicSky() == IsotropicSky()
        assert not isinstance(object(), SkyBasis)

    def test_spec_is_empty(self) -> None:
        """Item 6: the isotropic basis has no parameters, so its spec is empty."""
        assert IsotropicSky().to_spec() == {}

    def test_evaluate_rejects_non_real_and_overflowing_input(self) -> None:
        """Item 7: strings and 10**400 give the package's error, not ValueError/OverflowError."""
        with pytest.raises(InvalidGeometryError, match="real"):
            IsotropicSky().evaluate("a", 0.0)
        with pytest.raises(InvalidGeometryError, match="real"):
            IsotropicSky().evaluate(10**400, 0.0)

    def test_abstract_base_class_is_gone(self) -> None:
        """Item 6: the protocol is the single mechanism; SkyBasisBase was dropped."""
        assert not hasattr(model_module, "SkyBasisBase")


# ----------------------------------------------------------- registry and basis identity

GRID2 = SpectralGrid(np.array([500.0, 600.0]))


@dataclasses.dataclass(frozen=True)
class OtherSky:
    """A second basis (constant factor 2), used to show that a different basis changes
    equality and the hash."""

    name: str = "other"
    horizontal_irradiance_factor: float = 2.0

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        return np.ones(np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg)))

    def to_spec(self) -> dict[str, Any]:
        return {}


@dataclasses.dataclass(frozen=True)
class ZonalSky:
    """A parameterised basis ``cos(zenith)**power`` whose factor does not depend on the
    parameter, so that only the spec distinguishes two instances."""

    power: float
    name: str = "zonal"
    horizontal_irradiance_factor: float = 2.0

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        zenith = np.asarray(zenith_deg, dtype=float)
        shape = np.broadcast_shapes(zenith.shape, np.shape(azimuth_deg))
        result: FloatArray = np.broadcast_to(np.cos(np.radians(zenith)) ** self.power, shape)
        return result.copy()

    def to_spec(self) -> dict[str, Any]:
        return {"power": self.power}


@dataclasses.dataclass(frozen=True)
class CosineSky:
    """``cos(zenith)``: integral of cos^2 sin over the hemisphere is 2 pi / 3."""

    name: str = "cosine"
    horizontal_irradiance_factor: float = 2.0 * math.pi / 3.0

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        zenith = np.asarray(zenith_deg, dtype=float)
        shape = np.broadcast_shapes(zenith.shape, np.shape(azimuth_deg))
        result: FloatArray = np.broadcast_to(np.cos(np.radians(zenith)), shape).copy()
        return result

    def to_spec(self) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A private registry per test (the global one is restored afterwards), holding the
    built-in basis and the test bases above."""
    monkeypatch.setattr(
        model_module, "_SKY_BASIS_FACTORIES", {"isotropic": model_module._isotropic_factory}
    )
    register_sky_basis("other", lambda spec: OtherSky())
    register_sky_basis("zonal", lambda spec: ZonalSky(power=spec["power"]))
    register_sky_basis("cosine", lambda spec: CosineSky())


class TestRegistry:
    def test_isotropic_is_registered_by_default(self) -> None:
        """Item 6: the built-in basis is in the registry with an empty spec."""
        assert sky_basis_from_spec("isotropic", {}) == IsotropicSky()

    def test_isotropic_takes_no_parameters(self) -> None:
        """Item 6: a non-empty spec for the isotropic basis is refused."""
        with pytest.raises(InvalidSkyBasisSpecError, match="no parameters"):
            sky_basis_from_spec("isotropic", {"x": 1})

    def test_register_and_rebuild_a_parameterised_basis(self) -> None:
        """Item 6: a registered factory rebuilds a basis from its spec, by value."""
        basis = sky_basis_from_spec("zonal", {"power": 2.0})
        assert basis == ZonalSky(power=2.0)
        assert basis.to_spec() == {"power": 2.0}

    def test_registering_the_same_factory_twice_is_a_no_op(self) -> None:
        """Item 6: registering the identical factory again does nothing."""
        factory = model_module._SKY_BASIS_FACTORIES["other"]
        register_sky_basis("other", factory)
        assert model_module._SKY_BASIS_FACTORIES["other"] is factory

    def test_registering_a_different_factory_under_a_taken_name_raises(self) -> None:
        """Item 6: a name cannot be hijacked by a different factory (not even 'isotropic')."""
        with pytest.raises(SkyBasisRegistryError, match="already registered"):
            register_sky_basis("isotropic", lambda spec: IsotropicSky())
        with pytest.raises(SkyBasisRegistryError, match="other"):
            register_sky_basis("other", lambda spec: OtherSky())

    @pytest.mark.parametrize("name", ["", "   ", None, 3])
    def test_bad_names_are_refused(self, name: object) -> None:
        """Item 6/7: the name must be a non-empty string."""
        with pytest.raises(SkyBasisRegistryError, match="name"):
            register_sky_basis(name, lambda spec: OtherSky())  # type: ignore[arg-type]

    def test_factory_must_be_callable(self) -> None:
        """Item 6/7: a non-callable factory is refused."""
        with pytest.raises(SkyBasisRegistryError, match="callable"):
            register_sky_basis("new", "not callable")  # type: ignore[arg-type]

    def test_unknown_name_tells_the_caller_to_register(self) -> None:
        """Item 6: an unregistered name is refused with a message naming register_sky_basis."""
        with pytest.raises(UnsupportedSkyBasisError, match=r"'nope'.*register_sky_basis"):
            sky_basis_from_spec("nope", {})
        with pytest.raises(UnsupportedSkyBasisError):
            sky_basis_from_spec(3, {})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "spec",
        [
            [1, 2],
            "text",
            None,
            {"a": float("nan")},
            {"a": float("inf")},
            {1: 2},
            {"a": object()},
            {"a": {"b": {3: 4}}},
            {"a": [object()]},
        ],
    )
    def test_specs_must_be_json_dicts(self, spec: object) -> None:
        """Item 6: a spec that is not a JSON-serialisable dict with string keys is refused."""
        with pytest.raises(InvalidSkyBasisSpecError):
            sky_basis_from_spec("zonal", spec)  # type: ignore[arg-type]

    def test_the_factory_gets_a_normalised_copy(self) -> None:
        """Item 6: the factory receives a JSON-normalised deep copy (tuples are lists) and
        cannot damage the caller's dict."""
        seen: list[dict[str, Any]] = []

        def factory(spec: dict[str, Any]) -> SkyBasis:
            seen.append(spec)
            spec["power"] = 99.0
            spec.get("tags", []).append("x")
            return ZonalSky(power=1.0, name="copying")

        register_sky_basis("copying", factory)
        original = {"power": 1.0, "tags": (1, 2)}
        sky_basis_from_spec("copying", original)
        assert original == {"power": 1.0, "tags": (1, 2)}
        assert isinstance(seen[0]["tags"], list)

    def test_a_failing_factory_is_a_package_error(self) -> None:
        """Item 6/7: a KeyError inside a factory (missing parameter) becomes
        InvalidSkyBasisSpecError naming the basis."""
        with pytest.raises(InvalidSkyBasisSpecError, match="zonal"):
            sky_basis_from_spec("zonal", {})

    def test_factory_returning_a_non_basis_or_a_different_name(self) -> None:
        """Item 6: a factory must return a basis carrying the name it is registered under."""
        register_sky_basis("junk", lambda spec: 5)  # type: ignore[arg-type,return-value]
        with pytest.raises(UnsupportedSkyBasisError, match="not a SkyBasis"):
            sky_basis_from_spec("junk", {})
        register_sky_basis("alias", lambda spec: IsotropicSky())
        with pytest.raises(UnsupportedSkyBasisError, match="named 'isotropic'"):
            sky_basis_from_spec("alias", {})

    def test_public_api_is_exported(self) -> None:
        """Item 6/8: the registry functions are public in model.__all__."""
        assert {"register_sky_basis", "sky_basis_from_spec"} <= set(model_module.__all__)


# ----------------------------------------------------------------------------- tables


def table_kwargs(**overrides: Any) -> dict[str, Any]:
    """A valid tiny two-wavelength example (solar zenith 60, so cos = 1/2)."""
    kwargs: dict[str, Any] = {
        "grid": GRID2,
        "solar_irradiance_toa_w_m2_nm": np.array([2.0, 1.5]),
        "direct_irradiance_normal_w_m2_nm": np.array([1.6, 1.2]),
        "sky_bases": (IsotropicSky(),),
        "sky_radiance_coeff_w_m2_sr_nm": np.array([[0.3, 0.2]]),
        "transmittance_up": np.array([0.8, 0.5]),
        "transmittance_up_diffuse": np.array([0.1, 0.2]),  # T_dir + t_d = 0.9, 0.7 <= 1
        "path_radiance_w_m2_sr_nm": np.array([0.05, 0.04]),
        "spherical_albedo": np.array([0.1, 0.2]),
        "two_way_direct_w_m2_nm": np.array([1.28, 0.6]),  # T_dir * E_dir = 0.8*1.6, 0.5*1.2
        "two_way_sky_w_m2_sr_nm": np.array([[0.24, 0.1]]),  # T_dir * coeff = 0.8*0.3, 0.5*0.2
        "two_way_resolved": False,
        "state": state(),
        "geometry": geometry(solar_zenith_deg=60.0, view_zenith_deg=30.0),
        "backend_name": "test-backend",
        "backend_version": "1.0",
        "solar_label": "synthetic test spectrum",
        "solar_is_synthetic": True,
        "approximation": "none",
    }
    kwargs.update(overrides)
    return kwargs


def tables(**overrides: Any) -> AtmosphereTables:
    return AtmosphereTables(**table_kwargs(**overrides))


ARRAY_FIELDS = list(TABLE_ARRAY_FIELDS)


def two_basis_tables(**overrides: Any) -> AtmosphereTables:
    kwargs = {
        "sky_bases": (IsotropicSky(), CosineSky()),
        "sky_radiance_coeff_w_m2_sr_nm": np.array([[0.3, 0.2], [0.1, 0.1]]),
        "two_way_sky_w_m2_sr_nm": np.array([[0.24, 0.1], [0.08, 0.05]]),
    }
    kwargs.update(overrides)
    return tables(**kwargs)


class TestTablesConstruction:
    def test_valid(self) -> None:
        """WP-1.4 AC5: a valid set constructs."""
        t = tables()
        assert t.grid == GRID2
        assert t.backend_name == "test-backend"
        assert t.two_way_resolved is False
        assert t.solar_label == "synthetic test spectrum"
        assert t.solar_is_synthetic is True
        assert t.approximation == "none"

    def test_keyword_only(self) -> None:
        """Item 5: the constructor takes keywords only."""
        with pytest.raises(TypeError, match="positional"):
            AtmosphereTables(GRID2)  # type: ignore[misc]
        # Every field is keyword-only (a missing-argument TypeError would also mention
        # 'positional' if the class took positional arguments, so check the fields themselves).
        assert all(f.kw_only for f in dataclasses.fields(AtmosphereTables))

    def test_lists_are_accepted_and_converted_to_float64(self) -> None:
        """WP-1.4 AC5: array-likes, including ints, are stored as float64 arrays."""
        t = tables(
            transmittance_up=[1, 0], transmittance_up_diffuse=[0, 0], spherical_albedo=[0, 1]
        )
        assert t.transmittance_up.dtype == np.float64
        assert t.spherical_albedo.tolist() == [0.0, 1.0]

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    def test_arrays_are_read_only(self, field: str) -> None:
        """WP-1.4 AC5: stored arrays cannot be written to or made writeable."""
        array = getattr(tables(), field)
        assert array.dtype == np.float64
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 0.0
        with pytest.raises(ValueError, match=r"(?i)writeable"):
            array.flags.writeable = True

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    def test_inputs_are_not_aliased(self, field: str) -> None:
        """WP-1.4 AC5: mutating the caller's array afterwards leaves the tables unchanged."""
        kwargs = table_kwargs()
        t = AtmosphereTables(**kwargs)
        before = getattr(t, field).copy()
        hash_before = t.content_hash()
        kwargs[field][...] = 0.123  # differs from every original element
        assert (getattr(t, field) == before).all()
        assert t.content_hash() == hash_before

    def test_frozen_fields(self) -> None:
        """WP-1.4 AC5: fields cannot be reassigned."""
        with pytest.raises(dataclasses.FrozenInstanceError):
            tables().backend_name = "x"  # type: ignore[misc]

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    def test_wrong_shape(self, field: str) -> None:
        """WP-1.4 AC5: an array of the wrong shape raises TableShapeError naming the field."""
        good = table_kwargs()[field]
        bad = np.append(good, 0.5) if good.ndim == 1 else np.hstack([good, [[0.1]]])
        with pytest.raises(TableShapeError, match=field):
            tables(**{field: bad})

    @pytest.mark.parametrize("field", ["sky_radiance_coeff_w_m2_sr_nm", "two_way_sky_w_m2_sr_nm"])
    def test_coefficient_rows_must_equal_number_of_bases(self, field: str) -> None:
        """WP-1.4 AC5: two coefficient rows for one basis is a shape error."""
        with pytest.raises(TableShapeError, match=field):
            tables(**{field: np.array([[0.1, 0.1], [0.1, 0.1]])})

    def test_two_bases_with_two_rows(self) -> None:
        """WP-1.4 AC5: n bases need exactly n coefficient rows; the diffuse irradiance is the
        sum of coefficient times the basis's factor."""
        t = two_basis_tables()
        # diffuse = 0.3 pi + 0.1 * 2 pi / 3, 0.2 pi + 0.1 * 2 pi / 3 (cosine factor 2 pi / 3)
        assert t.diffuse_horizontal_irradiance_w_m2_nm() == pytest.approx(
            [0.3 * math.pi + 0.1 * 2 * math.pi / 3, 0.2 * math.pi + 0.1 * 2 * math.pi / 3],
            rel=1e-14,
            abs=0,
        )

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite(self, field: str, bad: float) -> None:
        """WP-1.4 AC5: NaN and infinity raise TableValueError naming the field."""
        array = np.array(table_kwargs()[field])
        array.flat[0] = bad
        with pytest.raises(TableValueError, match=field):
            tables(**{field: array})

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    def test_negative(self, field: str) -> None:
        """WP-1.4 AC5: a negative value raises TableValueError naming the field."""
        array = np.array(table_kwargs()[field])
        array.flat[0] = -0.01
        with pytest.raises(TableValueError, match=field):
            tables(**{field: array})

    @pytest.mark.parametrize(
        "field", ["transmittance_up", "transmittance_up_diffuse", "spherical_albedo"]
    )
    def test_fractions_above_one(self, field: str) -> None:
        """WP-1.4 AC5, item 5: fractions above 1 are rejected; 1 itself is allowed (with the
        other transmittance 0, so that the sum rule holds)."""
        with pytest.raises(TableValueError, match=field):
            tables(**{field: np.array([0.5, 1.01])})
        zero = np.zeros(2)
        others = {"transmittance_up": zero, "transmittance_up_diffuse": zero}
        others.pop(field, None)
        ok = tables(**{field: np.array([0.5, 1.0]), **others})
        assert getattr(ok, field)[1] == 1.0

    def test_non_numeric_array(self) -> None:
        """WP-1.4 AC5: an array of strings is refused."""
        with pytest.raises(TableValueError, match="transmittance_up"):
            tables(transmittance_up=["a", "b"])
        with pytest.raises(TableValueError, match="transmittance_up"):
            tables(transmittance_up=["0.5", "0.5"])  # numeric text is not a number either

    def test_ragged_array(self) -> None:
        """Item 7: a ragged nested list is a TableValueError, not a bare ValueError."""
        with pytest.raises(TableValueError, match="transmittance_up"):
            tables(transmittance_up=[[1.0, 0.5], [0.2]])

    def test_too_large_integer_in_an_array(self) -> None:
        """Item 7: an integer too large for a float is a TableValueError, not an OverflowError."""
        with pytest.raises(TableValueError, match="path_radiance"):
            tables(path_radiance_w_m2_sr_nm=[10**400, 1])

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    def test_masked_arrays_are_refused(self, field: str) -> None:
        """Item 5: a masked array (whose hidden values were silently used) raises the specific
        error; the hidden element here is NaN, which would otherwise have passed unnoticed."""
        good = np.array(table_kwargs()[field], dtype=float)
        mask = np.zeros(good.shape, dtype=bool)
        mask.flat[0] = True
        masked = np.ma.array(good, mask=mask)
        masked.data.flat[0] = good.flat[0]  # the hidden value is a perfectly valid number
        with pytest.raises(UnsupportedArrayTypeError, match=rf"{field}.*masked"):
            tables(**{field: masked})

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    def test_complex_arrays_are_refused(self, field: str) -> None:
        """Item 5: a complex array (whose imaginary part was silently dropped) raises the
        specific error, even when the imaginary part is zero."""
        good = np.array(table_kwargs()[field], dtype=float)
        with pytest.raises(UnsupportedArrayTypeError, match=rf"{field}.*complex"):
            tables(**{field: good + 0j})
        with pytest.raises(UnsupportedArrayTypeError, match=rf"{field}.*complex"):
            tables(**{field: good + 0.01j})

    def test_unsupported_array_error_is_a_table_value_error(self) -> None:
        """Item 5/7: the specific error is a TableValueError, an AtmosphereError, a ValueError."""
        assert issubclass(UnsupportedArrayTypeError, TableValueError)
        assert issubclass(UnsupportedArrayTypeError, AtmosphereError)

    def test_direct_above_toa(self) -> None:
        """WP-1.4 AC5: E_dir > E_toa at one wavelength raises TableConsistencyError."""
        with pytest.raises(TableConsistencyError, match="direct_irradiance_normal_w_m2_nm"):
            tables(direct_irradiance_normal_w_m2_nm=np.array([2.1, 1.2]))

    def test_direct_equal_to_toa_is_allowed(self) -> None:
        """WP-1.4 AC5: equality is allowed (no atmosphere)."""
        toa = np.array([2.0, 1.5])
        t = tables(
            direct_irradiance_normal_w_m2_nm=toa,
            two_way_direct_w_m2_nm=toa * np.array([0.8, 0.5]),
        )
        assert (t.direct_irradiance_normal_w_m2_nm == t.solar_irradiance_toa_w_m2_nm).all()

    def test_rounding_level_excess_is_tolerated_but_real_excess_is_not(self) -> None:
        """WP-1.4 AC5: a relative excess of 1e-15 (rounding) passes, 1e-6 does not."""
        # The documented tolerance is 1e-12; test values are 3 orders below and above it.
        toa = np.array([2.0, 1.5])
        tables(direct_irradiance_normal_w_m2_nm=toa * (1 + 1e-15))
        with pytest.raises(TableConsistencyError):
            tables(direct_irradiance_normal_w_m2_nm=toa * (1 + 1e-6))

    def test_two_way_direct_above_direct(self) -> None:
        """WP-1.4 AC5: two-way direct may not exceed E_dir."""
        with pytest.raises(TableConsistencyError, match="two_way_direct_w_m2_nm"):
            tables(two_way_direct_w_m2_nm=np.array([1.7, 0.6]))

    def test_two_way_sky_above_coefficients(self) -> None:
        """WP-1.4 AC5: two-way sky may not exceed the sky coefficients."""
        with pytest.raises(TableConsistencyError, match="two_way_sky_w_m2_sr_nm"):
            tables(two_way_sky_w_m2_sr_nm=np.array([[0.24, 0.21]]))

    def test_direct_plus_diffuse_upward_transmittance_cannot_exceed_one(self) -> None:
        """Item 5: T_dir + t_d <= 1. Here T_dir = 0.8 and t_d = 0.25 are each valid fractions
        but sum to 1.05 at the first wavelength: TableConsistencyError naming both fields."""
        with pytest.raises(TableConsistencyError, match=r"transmittance_up_diffuse"):
            tables(transmittance_up_diffuse=np.array([0.25, 0.1]))
        # and the second wavelength alone (0.5 + 0.55) is enough
        with pytest.raises(TableConsistencyError, match=r"transmittance_up \+"):
            tables(transmittance_up_diffuse=np.array([0.1, 0.55]))

    def test_sum_rule_slack_is_rounding_only(self) -> None:
        """Item 5: a sum 1e-15 (relative) above 1 is rounding and passes; 1e-6 above does not
        (the documented slack is 1e-12)."""
        tables(transmittance_up_diffuse=np.array([0.2 * (1 + 1e-15), 0.1]))
        with pytest.raises(TableConsistencyError):
            tables(transmittance_up_diffuse=np.array([0.2 * (1 + 1e-5), 0.1]))

    @pytest.mark.parametrize(
        ("field", "bad", "error"),
        [
            ("grid", "not a grid", TableValueError),
            ("state", None, TableValueError),
            ("geometry", None, TableValueError),
            ("backend_name", "", TableValueError),
            ("backend_version", "  ", TableValueError),
            ("backend_name", 3, TableValueError),
            ("solar_label", "", TableValueError),
            ("solar_label", None, TableValueError),
            ("approximation", "  ", TableValueError),
            ("approximation", 1, TableValueError),
            ("two_way_resolved", 1, TableValueError),
            ("solar_is_synthetic", 1, TableValueError),
            ("solar_is_synthetic", "yes", TableValueError),
            ("solar_is_synthetic", np.bool_(True), TableValueError),
            ("sky_bases", (object(),), TableValueError),
            ("sky_bases", 5, TableValueError),
        ],
    )
    def test_other_fields(self, field: str, bad: object, error: type[Exception]) -> None:
        """WP-1.4 AC5, item 5: wrong types of the non-array fields raise the specific error."""
        with pytest.raises(error, match=field):
            tables(**{field: bad})


class TestSkyBasisIdentity:
    def test_name_collision_is_refused(self) -> None:
        """Item 6: a basis that reports the name 'isotropic' but behaves differently (the
        reviewer's example: 3.14 times too bright) is refused at construction, with a message
        telling the caller to register it."""

        @dataclasses.dataclass(frozen=True)
        class Impostor(IsotropicSky):
            def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
                return math.pi * super().evaluate(zenith_deg, azimuth_deg)

        with pytest.raises(UnsupportedSkyBasisError, match=r"Impostor.*register_sky_basis"):
            tables(sky_bases=(Impostor(),))

    def test_equal_by_value_but_other_type_is_refused(self) -> None:
        """Item 6: the rebuilt basis must also be of the same type, even if __eq__ says equal."""

        @dataclasses.dataclass(frozen=True)
        class LyingEquality(IsotropicSky):
            def __eq__(self, other: object) -> bool:
                return True

            __hash__ = IsotropicSky.__hash__

        with pytest.raises(UnsupportedSkyBasisError, match="LyingEquality"):
            tables(sky_bases=(LyingEquality(),))

    def test_unregistered_basis_is_refused(self) -> None:
        """Item 6: a basis whose name is not registered cannot be used in tables."""
        with pytest.raises(UnsupportedSkyBasisError, match=r"'new-basis'.*register_sky_basis"):
            tables(sky_bases=(OtherSky(name="new-basis"),))

    def test_registered_parameterised_basis_is_accepted(self) -> None:
        """Item 6: once registered with a factory that rebuilds it exactly, a basis with
        parameters is accepted."""
        t = tables(sky_bases=(ZonalSky(power=2.0),))
        assert t.sky_bases == (ZonalSky(power=2.0),)

    def test_basis_not_rebuilt_exactly_from_its_spec_is_refused(self) -> None:
        """Item 6: a basis with state that is not in its spec (here a second field) is not
        reproduced by factory(spec) and is refused."""

        @dataclasses.dataclass(frozen=True)
        class Hidden:
            power: float
            tilt: float
            name: str = "zonal"
            horizontal_irradiance_factor: float = 2.0

            def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
                return np.ones(np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg)))

            def to_spec(self) -> dict[str, Any]:
                return {"power": self.power}

        with pytest.raises(UnsupportedSkyBasisError, match="Hidden"):
            tables(sky_bases=(Hidden(power=1.0, tilt=0.3),))

    def test_a_basis_whose_comparison_raises_is_refused(self) -> None:
        """Item 6: if comparing the rebuilt basis with the original fails, the basis is not
        reproduced exactly: refused, not crashed."""

        @dataclasses.dataclass(frozen=True)
        class Unorderable(OtherSky):
            def __eq__(self, other: object) -> bool:
                raise RuntimeError("cannot compare")

            __hash__ = OtherSky.__hash__

        # registered so that the rebuilt basis has the same type and the comparison is reached
        register_sky_basis("unorderable", lambda spec: Unorderable(name="unorderable"))
        with pytest.raises(UnsupportedSkyBasisError, match="Unorderable"):
            tables(sky_bases=(Unorderable(name="unorderable"),))

    @pytest.mark.parametrize("name", ["", "   ", 3, None])
    def test_basis_name_must_be_a_non_empty_string(self, name: object) -> None:
        """Item 6: an empty or non-string basis name is a TableValueError."""
        with pytest.raises(TableValueError, match="name"):
            tables(sky_bases=(OtherSky(name=name),))  # type: ignore[arg-type]

    @pytest.mark.parametrize("factor", [float("nan"), float("inf"), "2", None, True])
    def test_basis_factor_must_be_a_finite_number(self, factor: object) -> None:
        """Item 6: the irradiance factor enters the hash, so it must be a finite real."""
        with pytest.raises(TableValueError, match="horizontal_irradiance_factor"):
            tables(sky_bases=(OtherSky(horizontal_irradiance_factor=factor),))  # type: ignore[arg-type]

    def test_basis_spec_must_be_json(self) -> None:
        """Item 6: a basis whose to_spec is not a JSON dict is refused."""

        @dataclasses.dataclass(frozen=True)
        class BadSpec(OtherSky):
            def to_spec(self) -> dict[str, Any]:
                return {"x": object()}

        with pytest.raises(InvalidSkyBasisSpecError):
            tables(sky_bases=(BadSpec(),))

    def test_the_spec_enters_the_hash_and_equality(self) -> None:
        """Item 6: two tables that differ only in a basis parameter (the factor and the name
        are equal) have different content hashes and are not equal."""
        a = tables(sky_bases=(ZonalSky(power=1.0),))
        b = tables(sky_bases=(ZonalSky(power=2.0),))
        assert (
            a.sky_bases[0].horizontal_irradiance_factor
            == b.sky_bases[0].horizontal_irradiance_factor
        )
        assert a != b
        assert a.content_hash() != b.content_hash()


class TestSimpleProducts:
    def make(self, **overrides: Any) -> AtmosphereTables:
        kwargs = table_kwargs()
        for name in ("two_way_direct_w_m2_nm", "two_way_sky_w_m2_sr_nm", "two_way_resolved"):
            del kwargs[name]
        kwargs.update(overrides)
        return AtmosphereTables.from_simple_products(**kwargs)

    def test_products_are_elementwise(self) -> None:
        """WP-1.4 AC5: two-way direct = T_dir * E_dir and two-way sky = T_dir * coeff."""
        t = self.make()
        # Independent products by hand: 0.8*1.6 = 1.28, 0.5*1.2 = 0.6; 0.8*0.3, 0.5*0.2.
        assert t.two_way_direct_w_m2_nm == pytest.approx([1.28, 0.6], rel=1e-15, abs=0)
        assert t.two_way_sky_w_m2_sr_nm.shape == (1, 2)
        assert t.two_way_sky_w_m2_sr_nm[0] == pytest.approx([0.24, 0.1], rel=1e-15, abs=0)
        assert t.two_way_resolved is False

    def test_new_fields_are_passed_through(self) -> None:
        """Item 5: the diffuse transmittance, solar label, flag and approximation are kept."""
        t = self.make(
            solar_label="measured X", solar_is_synthetic=False, approximation="single-scattering"
        )
        assert t.transmittance_up_diffuse.tolist() == [0.1, 0.2]
        assert (t.solar_label, t.solar_is_synthetic, t.approximation) == (
            "measured X",
            False,
            "single-scattering",
        )

    def test_shape_errors(self) -> None:
        """WP-1.4 AC5: inputs that do not multiply are a TableShapeError; text is a value error."""
        with pytest.raises(TableShapeError):
            self.make(transmittance_up=np.array([0.5, 0.5, 0.5]))
        with pytest.raises(TableValueError, match="transmittance_up"):
            self.make(transmittance_up=["a", "b"])

    def test_validation_still_applies(self) -> None:
        """WP-1.4 AC5: the constructor's checks run on products too."""
        with pytest.raises(TableValueError, match="transmittance_up"):
            self.make(transmittance_up=np.array([0.5, 1.5]))

    @pytest.mark.parametrize(
        "field",
        [
            "solar_irradiance_toa_w_m2_nm",
            "direct_irradiance_normal_w_m2_nm",
            "sky_radiance_coeff_w_m2_sr_nm",
            "transmittance_up",
            "transmittance_up_diffuse",
            "path_radiance_w_m2_sr_nm",
            "spherical_albedo",
        ],
    )
    def test_masked_and_complex_arrays_are_refused(self, field: str) -> None:
        """Item 5: from_simple_products refuses masked and complex input too (complex input
        would otherwise lose its imaginary part in the product)."""
        good = np.array(table_kwargs()[field], dtype=float)
        with pytest.raises(UnsupportedArrayTypeError, match="masked"):
            self.make(**{field: np.ma.array(good, mask=np.zeros(good.shape, dtype=bool))})
        with pytest.raises(UnsupportedArrayTypeError, match="complex"):
            self.make(**{field: good + 1e-3j})

    def test_docstring_states_when_it_is_valid(self) -> None:
        """Item 5: the docstring says plainly that it is correct only without structure finer
        than the grid and that assembly must use the two-way fields."""
        doc = inspect.getdoc(AtmosphereTables.from_simple_products) or ""
        flat = " ".join(doc.split())
        assert "correct only for a backend with no spectral structure finer than" in flat
        assert "assembly must always use the two-way fields" in flat

    def test_no_type_ignores_remain_for_array_likes(self) -> None:
        """Item 5: the six 'type: ignore[arg-type]' comments are gone from model.py."""
        source = inspect.getsource(model_module)
        assert "type: ignore[arg-type]" not in source.replace(
            "position.solar_zenith_deg,  # type: ignore[arg-type]", ""
        ).replace("position.solar_azimuth_deg,  # type: ignore[arg-type]", "").replace(
            "position.earth_sun_distance_au,  # type: ignore[arg-type]", ""
        )


class TestIrradianceMethods:
    def test_hand_computed_values(self) -> None:
        """WP-1.4 AC5: diffuse, direct and global horizontal irradiance on the tiny example."""
        t = tables()
        # direct horizontal = E_dir * cos(60 deg) = [1.6, 1.2] * 0.5 = [0.8, 0.6]
        # diffuse = coeff * pi = [0.3 pi, 0.2 pi]; global = direct + diffuse
        # Products of two doubles and one cos: rounding ~1e-16; 1e-14 is margin.
        assert t.direct_horizontal_irradiance_w_m2_nm() == pytest.approx(
            [0.8, 0.6], rel=1e-14, abs=0
        )
        assert t.diffuse_horizontal_irradiance_w_m2_nm() == pytest.approx(
            [0.3 * math.pi, 0.2 * math.pi], rel=1e-14, abs=0
        )
        assert t.global_horizontal_irradiance_w_m2_nm() == pytest.approx(
            [0.8 + 0.3 * math.pi, 0.6 + 0.2 * math.pi], rel=1e-14, abs=0
        )

    def test_direct_uses_solar_not_view_zenith(self) -> None:
        """WP-1.4 AC5: with solar zenith 0 and view zenith 80 the direct factor is 1."""
        t = tables(geometry=geometry(solar_zenith_deg=0.0, view_zenith_deg=80.0))
        assert t.direct_horizontal_irradiance_w_m2_nm() == pytest.approx(
            [1.6, 1.2], rel=1e-14, abs=0
        )

    def test_cosine_basis_factor_matches_numerical_integral(self) -> None:
        """Item 5 (support): the test basis's declared factor is the hemisphere integral of
        basis * cos(z), so the diffuse irradiance below is a real integral, not an input."""
        numeric, _ = dblquad(
            lambda z, a: (
                float(CosineSky().evaluate(math.degrees(z), 0.0)) * math.cos(z) * math.sin(z)
            ),
            0.0,
            2 * math.pi,
            0.0,
            math.pi / 2,
        )
        # dblquad of a smooth integrand: ~1e-14.
        assert CosineSky().horizontal_irradiance_factor == pytest.approx(numeric, rel=1e-12, abs=0)


class TestSkyRadiance:
    def test_isotropic_sky_radiance_is_the_coefficient(self) -> None:
        """Item 5: with one isotropic basis the sky radiance in any direction is the
        coefficient, shape (n,) for a scalar direction."""
        t = tables()
        result = t.sky_radiance_w_m2_sr_nm(40.0, 10.0)
        assert result.shape == (2,)
        assert result.tolist() == [0.3, 0.2]

    def test_two_bases_by_hand(self) -> None:
        """Item 5: L = coeff0 * 1 + coeff1 * cos(zenith): at zenith 60 deg (cos = 1/2) and at the
        zenith (cos = 1), with coefficients [0.3, 0.2] and [0.1, 0.1]."""
        t = two_basis_tables()
        # 0.3 + 0.1 * 0.5 = 0.35, 0.2 + 0.1 * 0.5 = 0.25; and 0.4, 0.3 at the zenith.
        # cos(60 deg) = 0.5 to 1e-16: 1e-14 relative is margin.
        assert t.sky_radiance_w_m2_sr_nm(60.0, 0.0) == pytest.approx([0.35, 0.25], rel=1e-14, abs=0)
        assert t.sky_radiance_w_m2_sr_nm(0.0, 123.0) == pytest.approx([0.4, 0.3], rel=1e-14, abs=0)

    def test_broadcasting_over_directions(self) -> None:
        """Item 5: directions broadcast: (3, 1) zeniths against (4,) azimuths give (3, 4, n)."""
        t = two_basis_tables()
        zenith = np.array([[0.0], [60.0], [90.0]])
        azimuth = np.array([0.0, 90.0, 180.0, 270.0])
        result = t.sky_radiance_w_m2_sr_nm(zenith, azimuth)
        assert result.shape == (3, 4, 2)
        # cos(zenith) = 1, 1/2, 0 (cos 90 deg = 6e-17: absolute 1e-16 on values ~0.3).
        expected_first = 0.3 + 0.1 * np.array([1.0, 0.5, 0.0])
        assert result[:, 0, 0] == pytest.approx(expected_first, rel=1e-14, abs=1e-15)
        assert np.allclose(result[:, 0, :], result[:, 3, :], rtol=0, atol=0)  # no azimuth term

    def test_a_vector_of_directions(self) -> None:
        """Item 5: a 1-D list of directions gives shape (m, n)."""
        t = two_basis_tables()
        assert t.sky_radiance_w_m2_sr_nm([0.0, 30.0], [0.0, 0.0]).shape == (2, 2)

    def test_horizon_is_included_and_below_is_refused(self) -> None:
        """Item 5: the upper hemisphere only (the basis refuses a zenith above 90 degrees)."""
        t = tables()
        assert t.sky_radiance_w_m2_sr_nm(89.0, 0.0).shape == (2,)
        with pytest.raises(InvalidGeometryError):
            t.sky_radiance_w_m2_sr_nm(100.0, 0.0)

    def test_horizontal_irradiance_is_the_integral_of_the_radiance(self) -> None:
        """Item 5: integrating sky_radiance * cos(z) over the hemisphere (an independent
        quadrature of the new method) reproduces diffuse_horizontal_irradiance."""
        t = two_basis_tables()
        for i in range(2):
            numeric, _ = dblquad(
                lambda z, a, i=i: (
                    float(t.sky_radiance_w_m2_sr_nm(math.degrees(z), a)[i])
                    * math.cos(z)
                    * math.sin(z)
                ),
                0.0,
                2 * math.pi,
                0.0,
                math.pi / 2,
            )
            # smooth integrand: dblquad ~1e-14; 1e-11 allows for the cos(90 deg) rounding.
            assert t.diffuse_horizontal_irradiance_w_m2_nm()[i] == pytest.approx(
                numeric, rel=1e-11, abs=0
            )

    def test_basis_returning_the_wrong_shape_is_refused(self) -> None:
        """Item 5/7: a basis that returns the wrong shape is a TableShapeError."""
        t = tables()
        object.__setattr__(
            t,
            "sky_bases",
            (
                type(
                    "Bad",
                    (),
                    {
                        "name": "isotropic",
                        "horizontal_irradiance_factor": 1.0,
                        "to_spec": lambda self: {},
                        "evaluate": lambda self, z, a: np.ones(7),
                    },
                )(),
            ),
        )
        with pytest.raises(TableShapeError, match="shape"):
            t.sky_radiance_w_m2_sr_nm(10.0, 10.0)


# ------------------------------------------------------------------------ serialisation


def jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value))


class TestSerialisation:
    def example(self) -> AtmosphereTables:
        return two_basis_tables(
            two_way_resolved=True,
            geometry=geometry(sensor_altitude_m=700.0),
            solar_is_synthetic=False,
            approximation="single-scattering",
        )

    def test_to_arrays_has_the_nine_fields(self) -> None:
        """Item 5: to_arrays returns exactly the nine arrays, by name, read-only."""
        arrays = self.example().to_arrays()
        assert list(arrays) == ARRAY_FIELDS
        assert len(ARRAY_FIELDS) == 9
        assert all(not a.flags.writeable for a in arrays.values())

    def test_to_metadata_is_json_and_complete(self) -> None:
        """Item 5: to_metadata survives json.dumps/loads unchanged and holds state, geometry,
        backend name and version, basis specs, flags and labels."""
        meta = self.example().to_metadata()
        assert jsonable(meta) == meta
        assert meta["backend_name"] == "test-backend"
        assert meta["backend_version"] == "1.0"
        assert meta["state"] == dataclasses.asdict(state())
        assert meta["geometry"] == {
            "solar_zenith_deg": 60.0,
            "solar_azimuth_deg": 120.0,
            "view_zenith_deg": 30.0,
            "view_azimuth_deg": 200.0,
            "earth_sun_distance_au": 1.0,
            "sensor_altitude_m": 700.0,
        }
        assert meta["sky_bases"] == [
            {"name": "isotropic", "spec": {}},
            {"name": "cosine", "spec": {}},
        ]
        assert meta["two_way_resolved"] is True
        assert meta["solar_label"] == "synthetic test spectrum"
        assert meta["solar_is_synthetic"] is False
        assert meta["approximation"] == "single-scattering"

    def test_round_trip_gives_equal_tables_and_hash(self) -> None:
        """Item 5: arrays + JSON metadata + grid rebuild equal tables with an equal hash."""
        t = self.example()
        rebuilt = AtmosphereTables.from_arrays_and_metadata(
            {k: np.array(v) for k, v in t.to_arrays().items()},
            jsonable(t.to_metadata()),
            t.grid,
        )
        assert rebuilt == t
        assert rebuilt.content_hash() == t.content_hash()
        assert rebuilt is not t

    def test_round_trip_of_a_parameterised_basis_and_none_altitude(self) -> None:
        """Item 5/6: a basis with a spec and a None altitude (JSON null) round trip."""
        t = tables(sky_bases=(ZonalSky(power=2.5),))
        meta = jsonable(t.to_metadata())
        assert meta["sky_bases"] == [{"name": "zonal", "spec": {"power": 2.5}}]
        assert meta["geometry"]["sensor_altitude_m"] is None
        rebuilt = AtmosphereTables.from_arrays_and_metadata(t.to_arrays(), meta, t.grid)
        assert rebuilt == t
        assert rebuilt.content_hash() == t.content_hash()

    def test_rebuilding_validates(self) -> None:
        """Item 5: the rebuild goes through the constructor: a forged array is refused."""
        t = tables()
        arrays = {k: np.array(v) for k, v in t.to_arrays().items()}
        arrays["transmittance_up"] = np.array([1.5, 0.5])
        with pytest.raises(TableValueError, match="transmittance_up"):
            AtmosphereTables.from_arrays_and_metadata(arrays, t.to_metadata(), t.grid)

    @pytest.mark.parametrize(
        "edit",
        [
            lambda m: m.pop("solar_label"),
            lambda m: m.update(extra=1),
            lambda m: m.update(metadata_version=2),
            lambda m: m.update(state={"surface_pressure_hpa": 1013.25}),
            lambda m: m["state"].update(bogus=1.0),
            lambda m: m.update(geometry=[1, 2]),
            lambda m: m.update(sky_bases=[{"name": "isotropic"}]),
            lambda m: m.update(sky_bases="isotropic"),
            lambda m: m.update(two_way_resolved="yes"),
            lambda m: m.update(solar_is_synthetic=1),
            lambda m: m.update(approximation=""),
        ],
    )
    def test_bad_metadata_is_refused(self, edit: Callable[[dict[str, Any]], object]) -> None:
        """Item 5/7: missing, extra or ill-typed metadata raises a package error."""
        t = tables()
        meta = jsonable(t.to_metadata())
        edit(meta)
        with pytest.raises(AtmosphereError):
            AtmosphereTables.from_arrays_and_metadata(t.to_arrays(), meta, t.grid)

    def test_bad_arrays_mapping_is_refused(self) -> None:
        """Item 5: a missing or extra array, or a non-mapping, is a TableValueError."""
        t = tables()
        arrays = dict(t.to_arrays())
        del arrays["spherical_albedo"]
        with pytest.raises(TableValueError, match="exactly the keys"):
            AtmosphereTables.from_arrays_and_metadata(arrays, t.to_metadata(), t.grid)
        with pytest.raises(TableValueError, match="exactly the keys"):
            AtmosphereTables.from_arrays_and_metadata(
                [1, 2],
                t.to_metadata(),
                t.grid,  # type: ignore[arg-type]
            )
        with pytest.raises(TableValueError, match="exactly the keys"):
            AtmosphereTables.from_arrays_and_metadata(
                t.to_arrays(),
                None,
                t.grid,  # type: ignore[arg-type]
            )

    def test_unregistered_basis_in_metadata_is_refused(self) -> None:
        """Item 5/6: metadata naming a basis that is not registered cannot be rebuilt."""
        t = tables()
        meta = jsonable(t.to_metadata())
        meta["sky_bases"] = [{"name": "ghost", "spec": {}}]
        with pytest.raises(UnsupportedSkyBasisError, match="ghost"):
            AtmosphereTables.from_arrays_and_metadata(t.to_arrays(), meta, t.grid)

    # ------------------------------------------------------- pickle and copy

    def test_pickle_preserves_equality_and_immutability(self) -> None:
        """Item 5: unpickled tables are equal, have an equal hash, and their arrays are
        read-only and cannot be made writeable (default unpickling made them writable)."""
        t = self.example()
        loaded = pickle.loads(pickle.dumps(t))  # noqa: S301
        assert loaded == t
        assert loaded.content_hash() == t.content_hash()
        for name in ARRAY_FIELDS:
            array = getattr(loaded, name)
            assert not array.flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                array.flat[0] = 0.0
            with pytest.raises(ValueError, match=r"(?i)writeable"):
                array.flags.writeable = True
        assert not loaded.grid.wavelength_nm.flags.writeable
        with pytest.raises(dataclasses.FrozenInstanceError):
            loaded.backend_name = "x"

    def test_pickle_is_validated_on_load(self) -> None:
        """Item 5: a pickle whose transmittance_up was edited from [0.8, 0.5] to [1.5, 0.5]
        (above 1) is refused on load: unpickled tables are validated."""
        payload = pickle.dumps(tables())
        original = struct.pack("<2d", 0.8, 0.5)
        forged = struct.pack("<2d", 1.5, 0.5)
        assert payload.count(original) == 1
        with pytest.raises(TableValueError, match="transmittance_up"):
            pickle.loads(payload.replace(original, forged))  # noqa: S301

    def test_pickled_grid_is_validated_on_load(self) -> None:
        """Item 5/7: a pickle whose grid was edited to be decreasing (600, 500) is refused with
        the package's error, not a core error."""
        payload = pickle.dumps(tables())
        original, forged = struct.pack("<2d", 500.0, 600.0), struct.pack("<2d", 600.0, 500.0)
        assert payload.count(original) >= 1
        with pytest.raises(TableValueError, match="grid"):
            pickle.loads(payload.replace(original, forged))  # noqa: S301

    def test_copy_and_deepcopy_return_the_same_immutable_object(self) -> None:
        """Item 5: copy and deepcopy return the object itself, so no mutable copy can exist."""
        t = self.example()
        assert copy.copy(t) is t
        duplicate = copy.deepcopy(t)
        assert duplicate is t
        assert not duplicate.transmittance_up.flags.writeable
        assert copy.deepcopy([t])[0] is t


# ------------------------------------------------------------------------------ hash

# SHA-256 of the canonical encoding of the tiny example `tables()` (recorded once and also
# checked against an independent re-encoding in test_hash_matches_independent_encoding).
FIXED_HASH = "8d3270a46ab2538869ca7156b6aa70a35e6b0a3f09eb44e3489e6ba0295e935b"


def encode_independently(t: AtmosphereTables) -> str:
    """The documented encoding (orss.atmosphere.tables.v2), written again from the docstring
    of ``content_hash``."""
    h = hashlib.sha256()

    def text(s: str) -> None:
        b = s.encode()
        h.update(len(b).to_bytes(8, "big") + b)

    def arr(a: FloatArray) -> None:
        h.update(a.ndim.to_bytes(8, "big"))
        for e in a.shape:
            h.update(e.to_bytes(8, "big"))
        h.update(b"".join(struct.pack("<d", float(x) + 0.0) for x in a.ravel()))

    text("orss.atmosphere.tables.v2")
    arr(t.grid.wavelength_nm)
    for name in ARRAY_FIELDS:
        arr(getattr(t, name))
    h.update(len(t.sky_bases).to_bytes(8, "big"))
    for b in t.sky_bases:
        text(b.name)
        text(json.dumps(b.to_spec(), sort_keys=True, separators=(",", ":")))
        h.update(struct.pack("<d", b.horizontal_irradiance_factor))
    h.update(b"\x01" if t.two_way_resolved else b"\x00")
    h.update(b"\x01" if t.solar_is_synthetic else b"\x00")
    for value in dataclasses.astuple(t.state):
        if value is None:  # aod_measured, only in the encoding when given
            continue
        h.update(struct.pack("<d", value))
    g = t.geometry
    for value in (
        g.solar_zenith_deg,
        g.solar_azimuth_deg,
        g.view_zenith_deg,
        g.view_azimuth_deg,
        g.earth_sun_distance_au,
    ):
        h.update(struct.pack("<d", value))
    if g.sensor_altitude_m is None:
        h.update(b"\x00")
    else:
        h.update(b"\x01" + struct.pack("<d", g.sensor_altitude_m))
    text(t.backend_name)
    text(t.backend_version)
    text(t.solar_label)
    text(t.approximation)
    return h.hexdigest()


class TestEqualityAndHash:
    def test_equal_tables(self) -> None:
        """WP-1.4 AC5: equal tables are equal and share a content hash and a hash()."""
        a, b = tables(), tables()
        assert a == b
        assert a is not b
        assert a.content_hash() == b.content_hash()
        assert hash(a) == hash(b)
        assert len({a, b}) == 1

    def test_not_equal_to_other_types(self) -> None:
        """WP-1.4 AC5: comparison with a non-table is False."""
        assert tables() != 3
        assert tables() != "x"

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    def test_single_array_element_changes_hash_and_equality(self, field: str) -> None:
        """WP-1.4 AC5: changing one element of any array changes equality and the hash."""
        # Change the last element by 10 % in the direction that keeps every validation rule
        # satisfied: up for the top-of-atmosphere irradiance (the upper bound of E_dir), down
        # for everything else (the examples have > 10 % headroom above each lower bound).
        base = tables()
        array = np.array(table_kwargs()[field])
        array.flat[-1] *= 1.1 if field == "solar_irradiance_toa_w_m2_nm" else 0.9
        changed = tables(**{field: array})
        assert changed != base
        assert changed.content_hash() != base.content_hash()

    @pytest.mark.parametrize(
        "overrides",
        [
            {"state": state(aod_550nm=0.11)},
            {"state": state(surface_pressure_hpa=1000.0)},
            {"state": state(angstrom_exponent=1.4)},
            {"state": state(aerosol_single_scattering_albedo=0.9)},
            {"state": state(aerosol_asymmetry=0.6)},
            {"geometry": geometry(solar_zenith_deg=60.0, view_zenith_deg=31.0)},
            {"geometry": geometry(solar_zenith_deg=61.0, view_zenith_deg=30.0)},
            {"geometry": geometry(solar_zenith_deg=60.0, view_zenith_deg=30.0, view_azimuth_deg=1)},
            {
                "geometry": geometry(
                    solar_zenith_deg=60.0, view_zenith_deg=30.0, solar_azimuth_deg=1
                )
            },
            {
                "geometry": geometry(
                    solar_zenith_deg=60.0, view_zenith_deg=30.0, earth_sun_distance_au=1.01
                )
            },
            {
                "geometry": geometry(
                    solar_zenith_deg=60.0, view_zenith_deg=30.0, sensor_altitude_m=0.0
                )
            },
            {
                "geometry": geometry(
                    solar_zenith_deg=60.0, view_zenith_deg=30.0, sensor_altitude_m=700.0
                )
            },
            {"backend_version": "1.1"},
            {"backend_name": "other-backend"},
            {"two_way_resolved": True},
            {"solar_label": "another spectrum"},
            {"solar_is_synthetic": False},
            {"approximation": "single-scattering"},
            {"sky_bases": (OtherSky(),)},
            {"sky_bases": (ZonalSky(power=1.0),)},
            {"grid": SpectralGrid(np.array([500.0, 601.0]))},
        ],
    )
    def test_every_other_field_changes_hash_and_equality(self, overrides: dict[str, Any]) -> None:
        """WP-1.4 AC5, items 4-6: changing the state, geometry (the sensor altitude included),
        backend, flags, labels, approximation, basis (name or spec) or grid changes equality
        and the hash."""
        base = tables()
        changed = tables(**overrides)
        assert changed != base
        assert changed.content_hash() != base.content_hash()

    def test_altitude_none_and_zero_are_different(self) -> None:
        """Item 4: None (above the atmosphere) and 0 m are different sensor positions and so
        have different hashes (the presence byte)."""
        a = tables(geometry=geometry(sensor_altitude_m=None))
        b = tables(geometry=geometry(sensor_altitude_m=0.0))
        assert a.content_hash() != b.content_hash()

    def test_negative_zero_equals_zero(self) -> None:
        """WP-1.4 AC5, item 4: -0.0 == 0.0, so equal tables must hash equally, in arrays and
        in the geometry."""
        a = tables(path_radiance_w_m2_sr_nm=np.array([0.0, 0.04]))
        b = tables(path_radiance_w_m2_sr_nm=np.array([-0.0, 0.04]))
        assert a == b
        assert a.content_hash() == b.content_hash()
        c = tables(geometry=geometry(view_zenith_deg=-0.0, sensor_altitude_m=-0.0))
        d = tables(geometry=geometry(view_zenith_deg=0.0, sensor_altitude_m=0.0))
        assert c == d
        assert c.content_hash() == d.content_hash()

    def test_hash_matches_independent_encoding(self) -> None:
        """WP-1.4 AC5, items 4-6: the digest is the SHA-256 of the documented encoding, for
        tables with and without a sensor altitude, with a parameterised basis and with
        several bases."""
        cases = [
            tables(two_way_resolved=True),
            tables(),
            tables(geometry=geometry(sensor_altitude_m=700.0)),
            tables(sky_bases=(ZonalSky(power=2.5),), solar_is_synthetic=False),
            two_basis_tables(approximation="single-scattering"),
        ]
        for t in cases:
            assert t.content_hash() == encode_independently(t)

    def test_fixed_hash_literal(self) -> None:
        """WP-1.4 AC5: a recorded digest: a change of encoding is noticed."""
        assert tables().content_hash() == FIXED_HASH

    def test_hash_is_independent_of_pythonhashseed(self) -> None:
        """WP-1.4 AC5: the digest is the same in processes with different PYTHONHASHSEED."""
        script = textwrap.dedent(
            """
            import numpy as np
            from orss.atmosphere.model import *
            from orss.core import SpectralGrid
            grid = SpectralGrid(np.array([500.0, 600.0]))
            state = AtmosphereState(
                surface_pressure_hpa=1013.25, aod_550nm=0.1, angstrom_exponent=1.3,
                aerosol_single_scattering_albedo=0.95, aerosol_asymmetry=0.7)
            geometry = SunViewGeometry(
                solar_zenith_deg=60.0, solar_azimuth_deg=120.0, view_zenith_deg=30.0,
                view_azimuth_deg=200.0, earth_sun_distance_au=1.0)
            t = AtmosphereTables(
                grid=grid,
                solar_irradiance_toa_w_m2_nm=np.array([2.0, 1.5]),
                direct_irradiance_normal_w_m2_nm=np.array([1.6, 1.2]),
                sky_bases=(IsotropicSky(),),
                sky_radiance_coeff_w_m2_sr_nm=np.array([[0.3, 0.2]]),
                transmittance_up=np.array([0.8, 0.5]),
                transmittance_up_diffuse=np.array([0.1, 0.2]),
                path_radiance_w_m2_sr_nm=np.array([0.05, 0.04]),
                spherical_albedo=np.array([0.1, 0.2]),
                two_way_direct_w_m2_nm=np.array([1.28, 0.6]),
                two_way_sky_w_m2_sr_nm=np.array([[0.24, 0.1]]),
                two_way_resolved=False,
                state=state,
                geometry=geometry,
                backend_name="test-backend",
                backend_version="1.0",
                solar_label="synthetic test spectrum",
                solar_is_synthetic=True,
                approximation="none",
            )
            print(t.content_hash())
            """
        )
        results = set()
        for seed in ("1", "12345"):
            env = {**os.environ, "PYTHONHASHSEED": seed}
            out = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            results.add(out.stdout.strip())
        assert results == {tables().content_hash()}


# ---------------------------------------------------------------------------- backend

SOLAR_GRID = SpectralGrid.regular(400.0, 900.0, 1.0)


class TestNoAtmosphereBackend:
    def make_tables(self, distance: float = 0.983) -> tuple[AtmosphereTables, FloatArray]:
        solar = synthetic_solar_irradiance()
        geom = geometry(solar_zenith_deg=35.0, earth_sun_distance_au=distance)
        t = NoAtmosphereBackend(solar).compute(state(), geom, SOLAR_GRID)
        return t, solar.on_grid(SOLAR_GRID).values

    def test_satisfies_protocol(self) -> None:
        """WP-1.4 AC6: the backend has a name, a version and compute (runtime and static)."""
        backend: Backend = NoAtmosphereBackend(synthetic_solar_irradiance())
        assert isinstance(backend, Backend)
        assert backend.name == "no-atmosphere"
        assert not isinstance(object(), Backend)

    def test_distance_is_applied_exactly_once(self) -> None:
        """Item 1: with d = 0.983 the top-of-atmosphere irradiance is the 1 AU spectrum times
        1/0.983^2 = 1.0349, not 1/0.983^4 = 1.0709 (the silent double scaling)."""
        t, e_1au = self.make_tables(distance=0.983)
        ratio = t.solar_irradiance_toa_w_m2_nm / e_1au
        # One division by d^2: rounding 1e-16 per element; 1e-14 is margin.
        assert ratio == pytest.approx(np.full(SOLAR_GRID.size, 1.0 / 0.983**2), rel=1e-14, abs=0)
        # the doubly scaled value 1/d^4 = 1.0709 would be 3.5 % higher than the correct 1/d^2
        assert ratio[0] != pytest.approx(1.0 / 0.983**4, rel=1e-2, abs=0)

    def test_limits(self) -> None:
        """WP-1.4 AC5/AC6: E_dir = E_toa = E_1AU / d^2; no sky, no path radiance, T_dir = 1,
        t_d = 0."""
        t, e_1au = self.make_tables()
        expected = e_1au / 0.983**2
        # one division: rounding 1e-16.
        assert t.solar_irradiance_toa_w_m2_nm == pytest.approx(expected, rel=1e-14, abs=0)
        assert (t.direct_irradiance_normal_w_m2_nm == t.solar_irradiance_toa_w_m2_nm).all()
        assert not t.sky_radiance_coeff_w_m2_sr_nm.any()
        assert t.sky_radiance_coeff_w_m2_sr_nm.shape == (1, SOLAR_GRID.size)
        assert t.sky_bases == (IsotropicSky(),)
        assert not t.path_radiance_w_m2_sr_nm.any()
        assert not t.spherical_albedo.any()
        assert (t.transmittance_up == 1.0).all()
        assert not t.transmittance_up_diffuse.any()
        assert not t.two_way_sky_w_m2_sr_nm.any()
        assert (t.two_way_direct_w_m2_nm == t.direct_irradiance_normal_w_m2_nm).all()
        assert t.two_way_resolved is False
        assert t.backend_name == "no-atmosphere"

    def test_provenance_fields(self) -> None:
        """Item 9: the tables carry the solar label and synthetic flag and approximation 'none'."""
        solar = synthetic_solar_irradiance()
        t = NoAtmosphereBackend(solar).compute(state(), geometry(), SOLAR_GRID)
        assert t.solar_label == solar.label
        assert t.solar_is_synthetic is True
        assert t.approximation == "none"
        measured = solar_irradiance_from_arrays([200.0, 3000.0], [1.0, 1.0], label="Measured 1")
        t2 = NoAtmosphereBackend(measured).compute(state(), geometry(), SOLAR_GRID)
        assert (t2.solar_label, t2.solar_is_synthetic) == ("Measured 1", False)
        assert t2.backend_version != t.backend_version

    def test_global_horizontal_irradiance(self) -> None:
        """WP-1.4 AC5/AC6: GHI = E0 * cos(solar zenith) with no atmosphere."""
        t, e_1au = self.make_tables(distance=1.0)
        expected = e_1au * math.cos(math.radians(35.0))
        # cos of 35 deg to 1e-16 relative; one multiplication: 1e-14.
        assert t.global_horizontal_irradiance_w_m2_nm() == pytest.approx(expected, rel=1e-14, abs=0)

    def test_sensor_altitude_does_not_matter(self) -> None:
        """Item 9: with no atmosphere any sensor altitude is accepted, and gives the same
        arrays as a sensor above the atmosphere."""
        backend = NoAtmosphereBackend(synthetic_solar_irradiance())
        high = backend.compute(state(), geometry(), SOLAR_GRID)
        low = backend.compute(state(), geometry(sensor_altitude_m=500.0), SOLAR_GRID)
        for name in ARRAY_FIELDS:
            assert np.array_equal(getattr(high, name), getattr(low, name))
        assert low.geometry.sensor_altitude_m == 500.0

    def test_resamples_a_finer_solar_spectrum(self) -> None:
        """WP-1.4 AC6, item 2: a 0.1 nm solar spectrum is bin-averaged onto a 1 nm grid, end
        points included (the bins are full bins)."""
        fine = SpectralGrid.regular(390.0, 910.0, 0.1)
        analytic = synthetic_solar_irradiance()
        coarse_values = analytic.on_grid(SOLAR_GRID).values
        tabulated = solar_irradiance_from_arrays(
            fine.wavelength_nm, analytic.on_grid(fine).values, label="fine Planck"
        )
        t = NoAtmosphereBackend(tabulated).compute(
            state(), geometry(earth_sun_distance_au=1.0), SOLAR_GRID
        )
        # The solar spectrum is smooth on 1 nm (relative curvature ~1e-6 per nm^2 at most):
        # bin average and point value differ by < 1e-5 at every point, the ends included.
        assert t.solar_irradiance_toa_w_m2_nm == pytest.approx(coarse_values, rel=1e-5, abs=0)

    def test_grid_not_covered(self) -> None:
        """WP-1.4 AC6: a solar spectrum that does not cover the grid's bins is refused."""
        narrow = SpectralGrid.regular(500.0, 600.0, 1.0)
        tabulated = solar_irradiance_from_arrays(
            narrow.wavelength_nm, synthetic_solar_irradiance().on_grid(narrow).values, label="n"
        )
        with pytest.raises(InvalidSolarSpectrumError, match="needs"):
            NoAtmosphereBackend(tabulated).compute(state(), geometry(), SOLAR_GRID)

    def test_spectrum_spanning_only_the_points_is_refused(self) -> None:
        """Item 2: a solar spectrum that spans the grid's points but not the half step beyond
        them is refused (its end bins would be uncovered)."""
        exact = SpectralGrid.regular(400.0, 900.0, 0.5)
        tabulated = solar_irradiance_from_arrays(
            exact.wavelength_nm, synthetic_solar_irradiance().on_grid(exact).values, label="e"
        )
        with pytest.raises(InvalidSolarSpectrumError, match=r"399\.5"):
            NoAtmosphereBackend(tabulated).compute(state(), geometry(), SOLAR_GRID)

    def test_version_depends_on_the_solar_spectrum(self) -> None:
        """WP-1.4 AC6, item 9: the version is the algorithm version plus the spectrum digest, so
        a different spectrum gives a different version (cache key)."""
        solar = synthetic_solar_irradiance()
        a = NoAtmosphereBackend(solar)
        b = NoAtmosphereBackend(synthetic_solar_irradiance(temperature_k=5800.0))
        same = NoAtmosphereBackend(synthetic_solar_irradiance())
        assert a.version != b.version
        assert a.version == same.version
        assert a.version == f"2+{solar.digest()[:12]}"

    def test_bad_arguments_are_package_errors(self) -> None:
        """Item 7: wrong types raise the package's errors, not AttributeError."""
        backend = NoAtmosphereBackend(synthetic_solar_irradiance())
        with pytest.raises(InvalidAtmosphereStateError, match="AtmosphereState"):
            backend.compute(None, geometry(), SOLAR_GRID)  # type: ignore[arg-type]
        with pytest.raises(InvalidGeometryError, match="SunViewGeometry"):
            backend.compute(state(), None, SOLAR_GRID)  # type: ignore[arg-type]
        with pytest.raises(InvalidSolarSpectrumError, match="SpectralGrid"):
            backend.compute(state(), geometry(), None)  # type: ignore[arg-type]
        with pytest.raises(InvalidSolarSpectrumError, match="SolarSpectrum"):
            NoAtmosphereBackend(np.ones(3))  # type: ignore[arg-type]


def test_backend_protocol_accepts_a_custom_class() -> None:
    """WP-1.4 AC6: any class with name, version and compute is a Backend."""

    class Custom:
        name = "custom"
        version = "0"

        def compute(
            self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
        ) -> AtmosphereTables:
            raise NotImplementedError

    assert isinstance(Custom(), Backend)
    assert inspect.signature(Backend.compute).parameters.keys() >= {"state", "geometry", "grid"}
    _: Callable[..., Any] = Custom().compute
