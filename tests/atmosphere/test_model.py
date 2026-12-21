"""WP-1.4 AC4, AC5, AC6: atmosphere state, geometry, sky bases, tables and the backend protocol."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import math
import os
import struct
import subprocess
import sys
import textwrap
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import dblquad

from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    Backend,
    IsotropicSky,
    NoAtmosphereBackend,
    SkyBasis,
    SunViewGeometry,
    _unit_vector,
)
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.errors import (
    AtmosphereError,
    InvalidAtmosphereStateError,
    InvalidGeometryError,
    InvalidSolarSpectrumError,
    TableConsistencyError,
    TableShapeError,
    TableValueError,
)

FloatArray = NDArray[np.float64]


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

    @pytest.mark.parametrize("field", list(dataclasses.asdict(state())))
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "0.1", None])
    def test_non_finite_and_non_numeric(self, field: str, bad: object) -> None:
        """WP-1.4 AC4: NaN, infinity, bool and non-numbers are rejected, naming the field."""
        with pytest.raises(InvalidAtmosphereStateError, match=field):
            state(**{field: bad})

    def test_error_family(self) -> None:
        """WP-1.4 AC4: the specific error is an AtmosphereError and a ValueError."""
        with pytest.raises(AtmosphereError):
            state(aod_550nm=-1.0)
        with pytest.raises(ValueError, match="aod_550nm"):
            state(aod_550nm=-1.0)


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


class TestUnitVector:
    @pytest.mark.parametrize(
        ("zenith", "azimuth", "expected"),
        [
            (0.0, 0.0, (0.0, 0.0, 1.0)),  # straight up
            (90.0, 0.0, (0.0, 1.0, 0.0)),  # horizon, north
            (90.0, 90.0, (1.0, 0.0, 0.0)),  # horizon, east (azimuth clockwise from north)
            (90.0, 180.0, (0.0, -1.0, 0.0)),  # south
            (90.0, 270.0, (-1.0, 0.0, 0.0)),  # west
            (30.0, 90.0, (0.5, 0.0, math.sqrt(3) / 2)),  # sin 30 = 1/2 east, cos 30 up
            (60.0, 0.0, (0.0, math.sqrt(3) / 2, 0.5)),
        ],
    )
    def test_east_north_up_convention(
        self, zenith: float, azimuth: float, expected: tuple[float, float, float]
    ) -> None:
        """WP-1.4 AC4: (east, north, up) = (sin z sin a, sin z cos a, cos z)."""
        # Components are products of sin/cos: rounding ~1e-16 absolute, zeros are expected
        # exactly zero to 1e-15, so compare with an absolute tolerance of 1e-15.
        assert _unit_vector(zenith, azimuth) == pytest.approx(expected, rel=0, abs=1e-15)


class TestSunViewGeometry:
    def test_valid_and_frozen(self) -> None:
        """WP-1.4 AC4: a valid geometry is frozen."""
        g = geometry()
        with pytest.raises(dataclasses.FrozenInstanceError):
            g.solar_zenith_deg = 10.0  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("field", "ok", "bad"),
        [
            ("solar_zenith_deg", [0.0, 89.999], [90.0, -0.001, 91.0]),
            ("view_zenith_deg", [0.0, 89.999], [90.0, -0.001, 91.0]),
            ("solar_azimuth_deg", [0.0, 359.999], [360.0, -0.001, 400.0]),
            ("view_azimuth_deg", [0.0, 359.999], [360.0, -0.001, 400.0]),
            ("earth_sun_distance_au", [0.97, 1.03], [0.969, 1.031]),
        ],
    )
    def test_bounds(self, field: str, ok: list[float], bad: list[float]) -> None:
        """WP-1.4 AC4: zenith 90 and azimuth 360 are rejected, 89.999 accepted, negatives
        rejected, the distance bounds are inclusive."""
        for value in ok:
            assert getattr(geometry(**{field: value}), field) == value
        for value in bad:
            with pytest.raises(InvalidGeometryError, match=field):
                geometry(**{field: value})

    @pytest.mark.parametrize("field", list(dataclasses.asdict(geometry())))
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1", None])
    def test_non_finite_and_non_numeric(self, field: str, bad: object) -> None:
        """WP-1.4 AC4: NaN, infinity, bool and non-numbers are rejected."""
        with pytest.raises(InvalidGeometryError, match=field):
            geometry(**{field: bad})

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


# ----------------------------------------------------------------------------- tables

GRID2 = SpectralGrid(np.array([500.0, 600.0]))


@dataclasses.dataclass(frozen=True)
class OtherSky:
    """A second basis, used to show a different basis changes equality and the hash."""

    name: str = "other"
    horizontal_irradiance_factor: float = 2.0

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        return np.ones(np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg)))


def table_kwargs(**overrides: Any) -> dict[str, Any]:
    """A valid tiny two-wavelength example (solar zenith 60, so cos = 1/2)."""
    kwargs: dict[str, Any] = {
        "grid": GRID2,
        "solar_irradiance_toa_w_m2_nm": np.array([2.0, 1.5]),
        "direct_irradiance_normal_w_m2_nm": np.array([1.6, 1.2]),
        "sky_bases": (IsotropicSky(),),
        "sky_radiance_coeff_w_m2_sr_nm": np.array([[0.3, 0.2]]),
        "transmittance_up": np.array([0.8, 0.5]),
        "path_radiance_w_m2_sr_nm": np.array([0.05, 0.04]),
        "spherical_albedo": np.array([0.1, 0.2]),
        "two_way_direct_w_m2_nm": np.array([1.28, 0.6]),  # T_up * E_dir = 0.8*1.6, 0.5*1.2
        "two_way_sky_w_m2_sr_nm": np.array([[0.24, 0.1]]),  # T_up * coeff = 0.8*0.3, 0.5*0.2
        "two_way_resolved": False,
        "state": state(),
        "geometry": geometry(solar_zenith_deg=60.0, view_zenith_deg=30.0),
        "backend_name": "test-backend",
        "backend_version": "1.0",
    }
    kwargs.update(overrides)
    return kwargs


def tables(**overrides: Any) -> AtmosphereTables:
    return AtmosphereTables(**table_kwargs(**overrides))


ARRAY_FIELDS = [
    "solar_irradiance_toa_w_m2_nm",
    "direct_irradiance_normal_w_m2_nm",
    "sky_radiance_coeff_w_m2_sr_nm",
    "transmittance_up",
    "path_radiance_w_m2_sr_nm",
    "spherical_albedo",
    "two_way_direct_w_m2_nm",
    "two_way_sky_w_m2_sr_nm",
]


class TestTablesConstruction:
    def test_valid(self) -> None:
        """WP-1.4 AC5: a valid set constructs."""
        t = tables()
        assert t.grid == GRID2
        assert t.backend_name == "test-backend"
        assert t.two_way_resolved is False

    def test_lists_are_accepted_and_converted_to_float64(self) -> None:
        """WP-1.4 AC5: array-likes, including ints, are stored as float64 arrays."""
        t = tables(transmittance_up=[1, 0], spherical_albedo=[0, 1])
        assert t.transmittance_up.dtype == np.float64
        # two_way arrays remain valid: 0.6 <= 1.2 etc. already; T_up here only changes input.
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
        """WP-1.4 AC5: n bases need exactly n coefficient rows."""
        t = tables(
            sky_bases=(IsotropicSky(), OtherSky()),
            sky_radiance_coeff_w_m2_sr_nm=np.array([[0.3, 0.2], [0.1, 0.1]]),
            two_way_sky_w_m2_sr_nm=np.array([[0.24, 0.1], [0.08, 0.05]]),
        )
        # diffuse = 0.3 pi + 0.1 * 2, 0.2 pi + 0.1 * 2 (OtherSky factor is 2)
        assert t.diffuse_horizontal_irradiance_w_m2_nm() == pytest.approx(
            [0.3 * math.pi + 0.2, 0.2 * math.pi + 0.2], rel=1e-14, abs=0
        )

    @pytest.mark.parametrize("field", ARRAY_FIELDS)
    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite(self, field: str, bad: float) -> None:
        """WP-1.4 AC5: NaN and infinity raise TableValueError naming the field."""
        array = np.array(table_kwargs()[field])
        array.flat[0] = bad
        with pytest.raises(TableValueError, match=field):
            tables(**{field: array})

    @pytest.mark.parametrize(
        "field",
        [
            "solar_irradiance_toa_w_m2_nm",
            "direct_irradiance_normal_w_m2_nm",
            "sky_radiance_coeff_w_m2_sr_nm",
            "transmittance_up",
            "path_radiance_w_m2_sr_nm",
            "spherical_albedo",
            "two_way_direct_w_m2_nm",
            "two_way_sky_w_m2_sr_nm",
        ],
    )
    def test_negative(self, field: str) -> None:
        """WP-1.4 AC5: a negative value raises TableValueError naming the field."""
        array = np.array(table_kwargs()[field])
        array.flat[0] = -0.01
        with pytest.raises(TableValueError, match=field):
            tables(**{field: array})

    @pytest.mark.parametrize("field", ["transmittance_up", "spherical_albedo"])
    def test_fractions_above_one(self, field: str) -> None:
        """WP-1.4 AC5: transmittance and spherical albedo above 1 are rejected; 1 is allowed."""
        with pytest.raises(TableValueError, match=field):
            tables(**{field: np.array([0.5, 1.01])})
        ok = tables(**{field: np.array([0.5, 1.0])})
        assert getattr(ok, field)[1] == 1.0

    def test_non_numeric_array(self) -> None:
        """WP-1.4 AC5: an array of strings is refused."""
        with pytest.raises(TableValueError, match="transmittance_up"):
            tables(transmittance_up=["a", "b"])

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

    @pytest.mark.parametrize(
        ("field", "bad", "error"),
        [
            ("grid", "not a grid", TableValueError),
            ("state", None, TableValueError),
            ("geometry", None, TableValueError),
            ("backend_name", "", TableValueError),
            ("backend_version", "  ", TableValueError),
            ("backend_name", 3, TableValueError),
            ("two_way_resolved", 1, TableValueError),
            ("sky_bases", (object(),), TableValueError),
        ],
    )
    def test_other_fields(self, field: str, bad: object, error: type[Exception]) -> None:
        """WP-1.4 AC5: wrong types of the non-array fields raise the specific error."""
        with pytest.raises(error, match=field):
            tables(**{field: bad})


class TestSimpleProducts:
    def make(self, **overrides: Any) -> AtmosphereTables:
        kwargs = table_kwargs()
        for name in ("two_way_direct_w_m2_nm", "two_way_sky_w_m2_sr_nm", "two_way_resolved"):
            del kwargs[name]
        kwargs.update(overrides)
        return AtmosphereTables.from_simple_products(**kwargs)

    def test_products_are_elementwise(self) -> None:
        """WP-1.4 AC5: two-way direct = T_up * E_dir and two-way sky = T_up * coeff."""
        t = self.make()
        # Independent products by hand: 0.8*1.6 = 1.28, 0.5*1.2 = 0.6; 0.8*0.3, 0.5*0.2.
        assert t.two_way_direct_w_m2_nm == pytest.approx([1.28, 0.6], rel=1e-15, abs=0)
        assert t.two_way_sky_w_m2_sr_nm.shape == (1, 2)
        assert t.two_way_sky_w_m2_sr_nm[0] == pytest.approx([0.24, 0.1], rel=1e-15, abs=0)
        assert t.two_way_resolved is False

    def test_shape_errors(self) -> None:
        """WP-1.4 AC5: inputs that do not multiply are a TableShapeError."""
        with pytest.raises(TableShapeError):
            self.make(transmittance_up=np.array([0.5, 0.5, 0.5]))
        with pytest.raises(TableShapeError):
            self.make(transmittance_up=["a", "b"])

    def test_validation_still_applies(self) -> None:
        """WP-1.4 AC5: the constructor's checks run on products too."""
        with pytest.raises(TableValueError, match="transmittance_up"):
            self.make(transmittance_up=np.array([0.5, 1.5]))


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


# ------------------------------------------------------------------------------ hash

# SHA-256 of the canonical encoding of the tiny example `tables()` (recorded once and also
# checked against an independent re-encoding in test_hash_matches_independent_encoding).
FIXED_HASH = "c2c8971cc0d59400fcd7c56c2303882f6b09f43a64309fa7e01cfb145a7f728a"


def encode_independently(t: AtmosphereTables) -> str:
    """The documented encoding, written again from the docstring of ``content_hash``."""
    h = hashlib.sha256()

    def text(s: str) -> None:
        b = s.encode()
        h.update(len(b).to_bytes(8, "big") + b)

    def arr(a: FloatArray) -> None:
        h.update(a.ndim.to_bytes(8, "big"))
        for e in a.shape:
            h.update(e.to_bytes(8, "big"))
        h.update(b"".join(struct.pack("<d", float(x) + 0.0) for x in a.ravel()))

    text("orss.atmosphere.tables.v1")
    arr(t.grid.wavelength_nm)
    for name in ARRAY_FIELDS:
        arr(getattr(t, name))
    h.update(len(t.sky_bases).to_bytes(8, "big"))
    for b in t.sky_bases:
        text(b.name)
    h.update(b"\x01" if t.two_way_resolved else b"\x00")
    for value in dataclasses.astuple(t.state) + dataclasses.astuple(t.geometry):
        h.update(struct.pack("<d", value))
    text(t.backend_name)
    text(t.backend_version)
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
            {"backend_version": "1.1"},
            {"backend_name": "other-backend"},
            {"two_way_resolved": True},
            {"sky_bases": (OtherSky(),)},
            {"grid": SpectralGrid(np.array([500.0, 601.0]))},
        ],
    )
    def test_every_other_field_changes_hash_and_equality(self, overrides: dict[str, Any]) -> None:
        """WP-1.4 AC5: changing the state, geometry, backend, flag, basis or grid changes
        the hash."""
        base = tables()
        changed = tables(**overrides)
        assert changed != base
        assert changed.content_hash() != base.content_hash()

    def test_negative_zero_equals_zero(self) -> None:
        """WP-1.4 AC5: -0.0 == 0.0, so equal tables must hash equally."""
        a = tables(path_radiance_w_m2_sr_nm=np.array([0.0, 0.04]))
        b = tables(path_radiance_w_m2_sr_nm=np.array([-0.0, 0.04]))
        assert a == b
        assert a.content_hash() == b.content_hash()

    def test_hash_matches_independent_encoding(self) -> None:
        """WP-1.4 AC5: the digest is the SHA-256 of the documented encoding."""
        t = tables(two_way_resolved=True)
        assert t.content_hash() == encode_independently(t)
        t2 = tables()
        assert t2.content_hash() == encode_independently(t2)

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
            state = AtmosphereState(1013.25, 0.1, 1.3, 0.95, 0.7)
            geometry = SunViewGeometry(60.0, 120.0, 30.0, 200.0, 1.0)
            t = AtmosphereTables(
                grid=grid,
                solar_irradiance_toa_w_m2_nm=np.array([2.0, 1.5]),
                direct_irradiance_normal_w_m2_nm=np.array([1.6, 1.2]),
                sky_bases=(IsotropicSky(),),
                sky_radiance_coeff_w_m2_sr_nm=np.array([[0.3, 0.2]]),
                transmittance_up=np.array([0.8, 0.5]),
                path_radiance_w_m2_sr_nm=np.array([0.05, 0.04]),
                spherical_albedo=np.array([0.1, 0.2]),
                two_way_direct_w_m2_nm=np.array([1.28, 0.6]),
                two_way_sky_w_m2_sr_nm=np.array([[0.24, 0.1]]),
                two_way_resolved=False,
                state=state,
                geometry=geometry,
                backend_name="test-backend",
                backend_version="1.0",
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
        solar = synthetic_solar_irradiance(SOLAR_GRID)
        geom = geometry(solar_zenith_deg=35.0, earth_sun_distance_au=distance)
        t = NoAtmosphereBackend(solar).compute(state(), geom, SOLAR_GRID)
        return t, solar.spectrum.values

    def test_satisfies_protocol(self) -> None:
        """WP-1.4 AC6: the backend has a name, a version and compute (runtime and static)."""
        backend: Backend = NoAtmosphereBackend(synthetic_solar_irradiance(SOLAR_GRID))
        assert isinstance(backend, Backend)
        assert backend.name == "no-atmosphere"
        assert backend.version.startswith("1+")
        assert not isinstance(object(), Backend)

    def test_limits(self) -> None:
        """WP-1.4 AC5/AC6: E_dir = E_toa = E_1AU / d^2; no sky, no path radiance, T_up = 1."""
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
        assert not t.two_way_sky_w_m2_sr_nm.any()
        assert (t.two_way_direct_w_m2_nm == t.direct_irradiance_normal_w_m2_nm).all()
        assert t.two_way_resolved is False
        assert t.backend_name == "no-atmosphere"

    def test_global_horizontal_irradiance(self) -> None:
        """WP-1.4 AC5/AC6: GHI = E0 * cos(solar zenith) with no atmosphere."""
        t, e_1au = self.make_tables(distance=1.0)
        expected = e_1au * math.cos(math.radians(35.0))
        # cos of 35 deg to 1e-16 relative; one multiplication: 1e-14.
        assert t.global_horizontal_irradiance_w_m2_nm() == pytest.approx(expected, rel=1e-14, abs=0)

    def test_resamples_a_finer_solar_spectrum(self) -> None:
        """WP-1.4 AC6: a 0.1 nm solar spectrum is bin-averaged onto a 1 nm grid."""
        fine = SpectralGrid.regular(390.0, 910.0, 0.1)
        coarse_values = synthetic_solar_irradiance(SOLAR_GRID).spectrum.values
        t = NoAtmosphereBackend(synthetic_solar_irradiance(fine)).compute(
            state(), geometry(earth_sun_distance_au=1.0), SOLAR_GRID
        )
        # The solar spectrum is smooth on 1 nm (relative curvature ~1e-6 per nm^2): bin
        # average and point value differ by < 1e-5. The two end bins are half bins, biased by
        # the slope (~1e-3 here, see docs/physics/spectral.md), so only the interior is compared.
        assert t.solar_irradiance_toa_w_m2_nm[1:-1] == pytest.approx(
            coarse_values[1:-1], rel=1e-5, abs=0
        )

    def test_grid_not_covered(self) -> None:
        """WP-1.4 AC6: a solar spectrum that does not span the grid is refused."""
        narrow = SpectralGrid.regular(500.0, 600.0, 1.0)
        with pytest.raises(InvalidSolarSpectrumError, match="spans"):
            NoAtmosphereBackend(synthetic_solar_irradiance(narrow)).compute(
                state(), geometry(), SOLAR_GRID
            )

    def test_version_depends_on_the_solar_spectrum(self) -> None:
        """WP-1.4 AC6: a different solar spectrum gives a different version (cache key)."""
        a = NoAtmosphereBackend(synthetic_solar_irradiance(SOLAR_GRID))
        b = NoAtmosphereBackend(synthetic_solar_irradiance(SOLAR_GRID, temperature_k=5800.0))
        same = NoAtmosphereBackend(synthetic_solar_irradiance(SOLAR_GRID))
        assert a.version != b.version
        assert a.version == same.version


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
