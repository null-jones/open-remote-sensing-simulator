"""Vertical profiles of pressure, temperature and gases, and layer column amounts.

:func:`standard_profile` has the pressure and temperature of the U.S. Standard Atmosphere,
1976, with water vapour and ozone shaped as table 1f of Anderson et al. (1986). The other five
atmospheres of :func:`profile_atmosphere` take pressure, temperature, water vapour and ozone
against height from the AFGL tables of Anderson et al. (1986)
(:mod:`orss.atmosphere.gas.afgl`). See ``docs/science/physics/gas-absorption.md``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import constants

from orss.atmosphere.gas.afgl import AFGL_PROFILES, ALTITUDE_KM, afgl_table
from orss.errors import InvalidGasProfileError

__all__ = [
    "DOBSON_UNIT_PER_CM2",
    "GASES",
    "PROFILE_COLUMNS",
    "AtmosphereProfile",
    "LayerColumns",
    "layer_columns",
    "profile_atmosphere",
    "profile_columns",
    "profile_pressure_hpa",
    "profile_sea_level_pressure_hpa",
    "saturation_vapour_pressure_hpa",
    "standard_profile",
    "wettest_level",
]

FloatArray = NDArray[np.float64]

#: The gases a profile and a table may hold.
GASES = ("H2O", "CO2", "O3", "CH4", "N2O", "CO", "O2")

#: Molecules per cm2 in one Dobson unit: 0.01 mm of gas at 273.15 K and 1013.25 hPa.
DOBSON_UNIT_PER_CM2 = 101325.0 / (constants.k * 273.15) * 1e-5 * 1e-4

_MOLAR_MASS_DRY_AIR_KG = 0.0289644
_MOLAR_MASS_WATER_KG = 0.01801528
_EARTH_RADIUS_M = 6356766.0  # U.S. Standard Atmosphere 1976

# Precipitable water (cm) per molecule/cm2: mass per cm2 over a density of 1 g/cm3.
_CM_WATER_PER_MOLECULE_CM2 = _MOLAR_MASS_WATER_KG * 1e3 / constants.N_A

# U.S. Standard Atmosphere 1976: base geopotential height (m) and lapse rate (K/m).
_USSA_LAYERS = (
    (0.0, -6.5e-3),
    (11e3, 0.0),
    (20e3, 1.0e-3),
    (32e3, 2.8e-3),
    (47e3, 0.0),
    (51e3, -2.8e-3),
    (71e3, -2.0e-3),
)
_USSA_GM_OVER_R = 9.80665 * _MOLAR_MASS_DRY_AIR_KG / 8.31432  # K/m
_USSA_P0_HPA = 1013.25
_USSA_T0_K = 288.15

#: Well-mixed gases: nominal dry-air mole fractions of the 2020s (O2: the standard value).
_WELL_MIXED = {"CO2": 420e-6, "CH4": 1.9e-6, "N2O": 0.335e-6, "CO": 0.1e-6, "O2": 0.20946}

#: Default columns, the nominal values of the U.S. Standard profile.
_DEFAULT_WATER_CM = 1.42
_DEFAULT_OZONE_DU = 344.0

#: Profile name to ``(water vapour, cm; ozone, Dobson units)`` above sea level: what a run uses
#: when the document gives no column. The values are those listed for the model atmospheres
#: (in atm-cm) in the MODTRAN 6 help page "Model Atmosphere",
#: http://modtran.spectral.com/static/modtran6/html/help_atmosphere_model.html, with water
#: converted by ``18.015 / 22414``; integrating the AFGL tables themselves gives columns
#: within 2.5 % of them. The US Standard pair is ORSS's long-standing default.
PROFILE_COLUMNS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "tropical": (4.11, 277.0),
        "midlatitude_summer": (2.92, 332.0),
        "midlatitude_winter": (0.85, 377.0),
        "subarctic_summer": (2.08, 345.0),
        "subarctic_winter": (0.42, 376.0),
        "us_standard_1976": (_DEFAULT_WATER_CM, _DEFAULT_OZONE_DU),
    }
)

_DEFAULT_LEVELS_M = np.concatenate(
    [np.arange(0.0, 5000.0, 500.0), np.arange(5000.0, 30000.0, 1000.0),
     np.arange(30000.0, 50000.0, 2500.0), np.arange(50000.0, 80001.0, 5000.0)]
)  # fmt: skip


def _frozen(name: str, value: ArrayLike) -> FloatArray:
    array = np.array(value, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise InvalidGasProfileError(f"{name} must be a 1-D array of finite numbers")
    array.flags.writeable = False
    return array


def _standard_pt(geopotential_m: float) -> tuple[float, float]:
    """Pressure (hPa) and temperature (K) of the U.S. Standard Atmosphere 1976. Heights below
    zero extend the first layer."""
    pressure, temperature = _USSA_P0_HPA, _USSA_T0_K
    for index, (base, lapse) in enumerate(_USSA_LAYERS):
        upper = _USSA_LAYERS[index + 1][0] if index + 1 < len(_USSA_LAYERS) else math.inf
        step = min(geopotential_m, upper) - base
        if lapse == 0.0:
            pressure *= math.exp(-_USSA_GM_OVER_R * step / temperature)
        else:
            top = temperature + lapse * step
            pressure *= (temperature / top) ** (_USSA_GM_OVER_R / lapse)
            temperature = top
        if geopotential_m <= upper:
            break
    return pressure, temperature


def _geopotential_of_pressure(pressure_hpa: float) -> float:
    """Height in the first (tropospheric) layer of the standard atmosphere with this pressure."""
    lapse = _USSA_LAYERS[0][1]
    temperature = _USSA_T0_K * (pressure_hpa / _USSA_P0_HPA) ** (-lapse / _USSA_GM_OVER_R)
    return float((temperature - _USSA_T0_K) / lapse)


@dataclass(frozen=True)
class AtmosphereProfile:
    """Pressure, temperature and gas mole fractions at levels, from the surface upwards.

    Between levels, temperature and mole fractions are taken as **linear in pressure**.

    Attributes:
        altitude_m: height of each level above the surface, m, strictly increasing from 0.
        pressure_hpa: hPa, > 0, strictly decreasing.
        temperature_k: K, > 0.
        mole_fraction: gas name (one of :data:`GASES`) to mole fraction of moist air at each
            level, in [0, 1].
        surface_elevation_m: height of the surface above sea level, m.

    Raises:
        InvalidGasProfileError: any condition above fails.
    """

    altitude_m: FloatArray
    pressure_hpa: FloatArray
    temperature_k: FloatArray
    mole_fraction: Mapping[str, FloatArray]
    surface_elevation_m: float = 0.0

    def __post_init__(self) -> None:
        for name in ("altitude_m", "pressure_hpa", "temperature_k"):
            object.__setattr__(self, name, _frozen(name, getattr(self, name)))
        n = self.altitude_m.size
        if n < 2 or self.pressure_hpa.size != n or self.temperature_k.size != n:
            raise InvalidGasProfileError("a profile needs at least 2 levels of equal length")
        if self.altitude_m[0] != 0.0 or not (np.diff(self.altitude_m) > 0).all():
            raise InvalidGasProfileError("altitude_m must start at 0 and strictly increase")
        if not (np.diff(self.pressure_hpa) < 0).all() or self.pressure_hpa[-1] <= 0:
            raise InvalidGasProfileError("pressure_hpa must be positive and strictly decrease")
        if not (self.temperature_k > 0).all():
            raise InvalidGasProfileError("temperature_k must be positive")
        fractions: dict[str, FloatArray] = {}
        for gas, values in self.mole_fraction.items():
            if gas not in GASES:
                raise InvalidGasProfileError(f"unknown gas {gas!r}; valid: {', '.join(GASES)}")
            array = _frozen(f"mole_fraction[{gas!r}]", values)
            if array.size != n or not ((array >= 0) & (array <= 1)).all():
                raise InvalidGasProfileError(
                    f"mole_fraction[{gas!r}] must hold {n} values in [0, 1]"
                )
            fractions[gas] = array
        object.__setattr__(self, "mole_fraction", MappingProxyType(fractions))

    def with_levels(self, altitude_m: ArrayLike) -> AtmosphereProfile:
        """The same atmosphere with extra levels inserted.

        ``ln p`` is linear in height between the old levels, and temperature and mole fractions
        linear in pressure, so layer column amounts are unchanged. Heights outside the profile
        are clipped to its ends.
        """
        extra = np.clip(_frozen("altitude_m", altitude_m), 0.0, self.altitude_m[-1])
        merged = np.union1d(self.altitude_m, extra)
        # Drop inserted levels within 1 mm of another (an empty layer has no mean state).
        keep = np.concatenate([[True], np.diff(merged) > 1e-3])
        merged = merged[keep]
        merged[-1] = self.altitude_m[-1]
        pressure = np.exp(np.interp(merged, self.altitude_m, np.log(self.pressure_hpa)))
        old_p = self.pressure_hpa[::-1]

        def linear_in_p(values: FloatArray) -> FloatArray:
            return np.asarray(np.interp(pressure, old_p, values[::-1]), dtype=np.float64)

        return AtmosphereProfile(
            merged,
            pressure,
            linear_in_p(self.temperature_k),
            {gas: linear_in_p(v) for gas, v in self.mole_fraction.items()},
            self.surface_elevation_m,
        )

    def column_per_cm2(self, gas: str) -> float:
        """Total column of ``gas`` above the surface, molecules per cm2."""
        return float(layer_columns(self).gas_per_cm2[gas].sum())

    def water_vapour_cm(self) -> float:
        """Precipitable water above the surface, cm (g cm-2)."""
        return self.column_per_cm2("H2O") * _CM_WATER_PER_MOLECULE_CM2

    def ozone_du(self) -> float:
        """Ozone column above the surface, Dobson units."""
        return self.column_per_cm2("O3") / DOBSON_UNIT_PER_CM2

    def scaled(
        self, *, water_vapour_cm: float | None = None, ozone_du: float | None = None
    ) -> AtmosphereProfile:
        """This profile with the water vapour and/or ozone mole fractions multiplied by one
        factor each so that the total column equals the request.

        Raises:
            InvalidGasProfileError: a negative or non-finite request, a gas absent from the
                profile, or a factor that would take a mole fraction above 1.
        """
        profile = self
        for gas, target, unit in (
            ("H2O", water_vapour_cm, _CM_WATER_PER_MOLECULE_CM2),
            ("O3", ozone_du, 1.0 / DOBSON_UNIT_PER_CM2),
        ):
            if target is None:
                continue
            if not (math.isfinite(target) and target >= 0):
                raise InvalidGasProfileError(f"the {gas} column must be finite and >= 0")
            if gas not in profile.mole_fraction:
                raise InvalidGasProfileError(f"the profile holds no {gas} to scale")
            values = profile.mole_fraction[gas]
            factor = 1.0
            # The column is linear in the factor except through the molar mass of moist air
            # (water only), so a few fixed-point steps converge to rounding.
            for _ in range(8):
                trial = AtmosphereProfile(
                    profile.altitude_m,
                    profile.pressure_hpa,
                    profile.temperature_k,
                    {**profile.mole_fraction, gas: np.minimum(values * factor, 1.0)},
                    profile.surface_elevation_m,
                )
                current = trial.column_per_cm2(gas) * unit
                if target == 0.0:
                    factor = 0.0
                elif current > 0:
                    factor *= target / current
                else:
                    raise InvalidGasProfileError(f"the profile's {gas} column is zero")
            if values.max() * factor > 1.0:
                raise InvalidGasProfileError(f"the requested {gas} column needs a fraction > 1")
            profile = AtmosphereProfile(
                profile.altitude_m,
                profile.pressure_hpa,
                profile.temperature_k,
                {**profile.mole_fraction, gas: values * factor},
                profile.surface_elevation_m,
            )
        return profile


@dataclass(frozen=True)
class LayerColumns:
    """Column amounts of each layer, surface layer first.

    Attributes:
        air_per_cm2: molecules of air per cm2.
        gas_per_cm2: gas name to molecules per cm2.
        pressure_hpa: gas name to the absorber-weighted mean pressure (Curtis-Godson).
        temperature_k: gas name to the absorber-weighted mean temperature.
        mole_fraction: gas name to the layer's mean mole fraction.
    """

    air_per_cm2: FloatArray
    gas_per_cm2: Mapping[str, FloatArray]
    pressure_hpa: Mapping[str, FloatArray]
    temperature_k: Mapping[str, FloatArray]
    mole_fraction: Mapping[str, FloatArray]


def layer_columns(profile: AtmosphereProfile) -> LayerColumns:
    """Column amounts from hydrostatic balance.

    ``N_air = dp / (g M) * N_A`` with ``g = g0 (R / (R + z))^2`` at the layer's middle height and
    ``M`` the molar mass of moist air; ``N_gas = N_air * x_mean``. With ``x`` and ``T`` linear in
    ``p``, the absorber-weighted mean of a quantity ``q`` (``p`` or ``T``) over a layer with end
    values ``1`` and ``2`` is exactly
    ``(q1 (2 x1 + x2) + q2 (x1 + 2 x2)) / (3 (x1 + x2))``.
    """
    p = profile.pressure_hpa
    z = profile.altitude_m + profile.surface_elevation_m
    gravity = constants.g * (_EARTH_RADIUS_M / (_EARTH_RADIUS_M + 0.5 * (z[:-1] + z[1:]))) ** 2
    water = profile.mole_fraction.get("H2O", np.zeros_like(p))
    mean_water = 0.5 * (water[:-1] + water[1:])
    molar = _MOLAR_MASS_DRY_AIR_KG * (1 - mean_water) + _MOLAR_MASS_WATER_KG * mean_water
    air = -np.diff(p) * 100.0 / (gravity * molar) * constants.N_A * 1e-4

    columns: dict[str, FloatArray] = {}
    pressures: dict[str, FloatArray] = {}
    temperatures: dict[str, FloatArray] = {}
    means: dict[str, FloatArray] = {}
    for gas, x in profile.mole_fraction.items():
        x1, x2 = x[:-1], x[1:]
        total = x1 + x2
        present = total > 0
        safe = np.where(present, total, 1.0)
        w1 = np.where(present, (2 * x1 + x2) / (3 * safe), 0.5)
        means[gas] = 0.5 * total
        columns[gas] = air * means[gas]
        pressures[gas] = w1 * p[:-1] + (1 - w1) * p[1:]
        t = profile.temperature_k
        temperatures[gas] = w1 * t[:-1] + (1 - w1) * t[1:]
    return LayerColumns(air, columns, pressures, temperatures, means)


def standard_profile(
    *,
    surface_pressure_hpa: float = _USSA_P0_HPA,
    water_vapour_cm: float = _DEFAULT_WATER_CM,
    ozone_du: float = _DEFAULT_OZONE_DU,
) -> AtmosphereProfile:
    """U.S. Standard Atmosphere 1976 pressure and temperature with parametric gases.

    The surface is where the standard atmosphere has ``surface_pressure_hpa``; levels reach
    80 km above it (the standard's geopotential height is used as the geometric height, a
    1.3 % difference at 80 km, and extrapolated below sea level).

    Water vapour and ozone have the shapes of table 1f of Anderson et al. (1986) against height
    above sea level (:func:`orss.atmosphere.gas.afgl.afgl_table`; mole fraction linear in
    pressure between its levels), so high ground has less of them above it. CO2 420, CH4 1.9,
    N2O 0.335, CO 0.1 ppm and O2 20.946 % are at all heights. Water and ozone are then scaled
    to the requested columns (cm of precipitable water, Dobson units).

    Raises:
        InvalidGasProfileError: surface pressure outside [300, 1100] hPa, or a bad column.
    """
    if not (math.isfinite(surface_pressure_hpa) and 300 <= surface_pressure_hpa <= 1100):
        raise InvalidGasProfileError("surface_pressure_hpa must be in [300, 1100]")
    ground = _geopotential_of_pressure(surface_pressure_hpa)
    z = _DEFAULT_LEVELS_M
    states = [_standard_pt(ground + float(h)) for h in z]
    pressure = np.array([s[0] for s in states])
    temperature = np.array([s[1] for s in states])

    height = np.array(ALTITUDE_KM, dtype=np.float64) * 1e3
    table_p, _, table_water, table_ozone = afgl_table("us_standard_1976")
    # the table's pressure at each level's height, then mole fraction linear in pressure
    at = np.exp(np.interp(ground + z, height, np.log(table_p)))
    water = np.interp(at, table_p[::-1], table_water[::-1]) * 1e-6
    ozone = np.interp(at, table_p[::-1], table_ozone[::-1]) * 1e-6
    fractions = {gas: np.full(z.size, value) for gas, value in _WELL_MIXED.items()}
    fractions["H2O"] = water
    fractions["O3"] = ozone
    profile = AtmosphereProfile(z, pressure, temperature, fractions, ground)
    return profile.scaled(water_vapour_cm=water_vapour_cm, ozone_du=ozone_du)


def _above(
    height_m: FloatArray,
    pressure_hpa: FloatArray,
    temperature_k: FloatArray,
    mole_fraction: Mapping[str, FloatArray],
    ground_m: float,
) -> AtmosphereProfile:
    """The atmosphere tabulated at ``height_m`` above sea level, from ``ground_m`` upwards.
    ``ln p`` is linear in height between the levels and temperature and mole fractions linear
    in pressure; below sea level pressure and temperature continue the lowest layer and the
    mole fractions are those of sea level."""
    log_p = np.log(pressure_hpa)
    others = [temperature_k, *mole_fraction.values()]
    if ground_m >= 0:
        ground_p = float(np.exp(np.interp(ground_m, height_m, log_p)))
        ground = [float(np.interp(ground_p, pressure_hpa[::-1], v[::-1])) for v in others]
    else:
        share = ground_m / (height_m[1] - height_m[0])
        ground_p = float(np.exp(log_p[0] + share * (log_p[1] - log_p[0])))
        ground = [float(v[0]) for v in others]
        ground[0] += float(share * (temperature_k[1] - temperature_k[0]))
    above = height_m > ground_m + 1.0  # no layer thinner than 1 m

    def cut(at_ground: float, values: FloatArray) -> FloatArray:
        return np.concatenate([[at_ground], values[above]])

    fractions = {
        gas: cut(value, values)
        for (gas, values), value in zip(mole_fraction.items(), ground[1:], strict=True)
    }
    return AtmosphereProfile(
        cut(0.0, height_m - ground_m),
        cut(ground_p, pressure_hpa),
        cut(ground[0], temperature_k),
        fractions,
        ground_m,
    )


def _afgl_above(name: str, ground_m: float) -> AtmosphereProfile:
    """The AFGL atmosphere ``name`` from ``ground_m`` above sea level upwards (:func:`_above`),
    with its own pressures and amounts of water vapour and ozone."""
    height = np.array(ALTITUDE_KM, dtype=np.float64) * 1e3
    pressure, temperature, water, ozone = afgl_table(name)
    fractions = {gas: np.full(height.size, value) for gas, value in _WELL_MIXED.items()}
    fractions["H2O"] = water * 1e-6
    fractions["O3"] = ozone * 1e-6
    return _above(height, pressure, temperature, fractions, ground_m)


def profile_sea_level_pressure_hpa(name: str) -> float:
    """Sea-level pressure of the profile ``name``, hPa: that of the AFGL table (Anderson et al.
    1986), and 1013.25 for ``us_standard_1976``.

    Raises:
        InvalidGasProfileError: unknown name.
    """
    _require_profile(name)
    if name not in AFGL_PROFILES:
        return _USSA_P0_HPA
    return float(afgl_table(name)[0][0])


def profile_pressure_hpa(name: str, elevation_m: float) -> float:
    """Pressure of the profile ``name`` at ``elevation_m`` above sea level, hPa.

    For the five AFGL atmospheres ``ln p`` is linear in height between the levels of the table
    (1 km apart near the ground), which is the hydrostatic pressure of the profile's own
    temperatures to within the change of temperature over a level; below sea level the lowest
    layer is continued. ``us_standard_1976`` is the standard's closed form.

    Args:
        name: a profile of :data:`PROFILE_COLUMNS`.
        elevation_m: height above sea level, m, in [-500, 9000].

    Raises:
        InvalidGasProfileError: unknown name, or a height outside the range.

    Reference: Anderson et al. (1986), AFGL-TR-86-0110; U.S. Standard Atmosphere, 1976.
    """
    _require_profile(name)
    if not (math.isfinite(elevation_m) and -500.0 <= elevation_m <= 9000.0):
        raise InvalidGasProfileError("elevation_m must be in [-500, 9000]")
    if name not in AFGL_PROFILES:
        # H = r z / (r + z), troposphere
        height = _EARTH_RADIUS_M * elevation_m / (_EARTH_RADIUS_M + elevation_m)
        return float(_standard_pt(height)[0])
    return float(_afgl_above(name, elevation_m).pressure_hpa[0])


def _require_profile(name: str) -> None:
    if name not in PROFILE_COLUMNS:
        raise InvalidGasProfileError(
            f"unknown profile {name!r}; valid: {', '.join(PROFILE_COLUMNS)}"
        )


def _ground_m(name: str, surface_pressure_hpa: float) -> float:
    """The height above sea level, m, at which the profile ``name`` has the pressure."""
    _require_profile(name)
    if not (math.isfinite(surface_pressure_hpa) and 300 <= surface_pressure_hpa <= 1100):
        raise InvalidGasProfileError("surface_pressure_hpa must be in [300, 1100]")
    if name not in AFGL_PROFILES:
        return _geopotential_of_pressure(surface_pressure_hpa)
    height = np.array(ALTITUDE_KM, dtype=np.float64) * 1e3
    log_p = np.log(afgl_table(name)[0])
    target = math.log(surface_pressure_hpa)
    if target >= log_p[0]:  # below sea level: the lowest layer continued
        return float((target - log_p[0]) / (log_p[1] - log_p[0]) * (height[1] - height[0]))
    return float(np.interp(target, log_p[::-1], height[::-1]))


def _us_share(ground_m: float) -> tuple[float, float]:
    """The shares of the water vapour and ozone columns of :func:`standard_profile` over sea
    level that lie above ``ground_m``."""
    sea = standard_profile()
    cut = _above(sea.altitude_m, sea.pressure_hpa, sea.temperature_k, sea.mole_fraction, ground_m)
    return (
        cut.column_per_cm2("H2O") / sea.column_per_cm2("H2O"),
        cut.column_per_cm2("O3") / sea.column_per_cm2("O3"),
    )


def profile_columns(name: str, *, surface_pressure_hpa: float | None = None) -> tuple[float, float]:
    """Water vapour (cm) and ozone (Dobson units) above the surface that the profile ``name``
    brings when none are asked for.

    At the profile's own sea-level pressure (the default) these are :data:`PROFILE_COLUMNS`.
    Over higher or lower ground each is multiplied by the share of the profile's column that
    lies above the ground, at the height where the profile has ``surface_pressure_hpa``: the
    AFGL tables for the five atmospheres of Anderson et al. (1986), and the gas shapes of
    :func:`standard_profile` over sea level for ``us_standard_1976``.

    Raises:
        InvalidGasProfileError: unknown name, or surface pressure outside [300, 1100] hPa.
    """
    sea_level = profile_sea_level_pressure_hpa(name)
    pressure = sea_level if surface_pressure_hpa is None else surface_pressure_hpa
    ground = _ground_m(name, pressure)
    water, ozone = PROFILE_COLUMNS[name]
    if pressure == sea_level:
        return water, ozone
    if name not in AFGL_PROFILES:
        water_share, ozone_share = _us_share(ground)
        return water * water_share, ozone * ozone_share
    here, sea = _afgl_above(name, ground), _afgl_above(name, 0.0)
    return (
        water * here.column_per_cm2("H2O") / sea.column_per_cm2("H2O"),
        ozone * here.column_per_cm2("O3") / sea.column_per_cm2("O3"),
    )


def profile_atmosphere(
    name: str,
    *,
    surface_pressure_hpa: float | None = None,
    water_vapour_cm: float | None = None,
    ozone_du: float | None = None,
) -> AtmosphereProfile:
    """The atmosphere a run's gas absorption uses for the profile ``name``.

    The ground is at the height where the profile has ``surface_pressure_hpa`` (default: its
    sea-level pressure, :func:`profile_sea_level_pressure_hpa`). ``us_standard_1976`` is
    :func:`standard_profile`; the others are the AFGL atmosphere from the ground upwards, with
    the other gases well mixed as in :func:`standard_profile`. Water vapour (cm of
    precipitable water) and ozone (Dobson units) are scaled to the columns given, else to those
    of :func:`profile_columns`.

    Raises:
        InvalidGasProfileError: unknown name, surface pressure outside [300, 1100] hPa, or a
            bad column.

    Reference: Anderson et al. (1986), AFGL-TR-86-0110.
    """
    if surface_pressure_hpa is None:
        surface_pressure_hpa = profile_sea_level_pressure_hpa(name)
    ground = _ground_m(name, surface_pressure_hpa)
    water, ozone = profile_columns(name, surface_pressure_hpa=surface_pressure_hpa)
    water = water if water_vapour_cm is None else water_vapour_cm
    ozone = ozone if ozone_du is None else ozone_du
    if name not in AFGL_PROFILES:
        return standard_profile(
            surface_pressure_hpa=surface_pressure_hpa, water_vapour_cm=water, ozone_du=ozone
        )
    profile = _afgl_above(name, ground)
    scaled = AtmosphereProfile(
        profile.altitude_m,
        # the same but for rounding; the surface gets exactly the pressure asked for
        profile.pressure_hpa * (surface_pressure_hpa / profile.pressure_hpa[0]),
        profile.temperature_k,
        profile.mole_fraction,
        ground,
    )
    return scaled.scaled(water_vapour_cm=water, ozone_du=ozone)


#: Levels up to this height above the surface are looked at for saturation: the troposphere,
#: where the water is. Above it the profiles hold a few ppm.
_SATURATION_TOP_M = 12_000.0


def saturation_vapour_pressure_hpa(temperature_k: ArrayLike) -> FloatArray:
    """Saturation pressure of water vapour over a flat surface of liquid water, hPa.

    Equation (Pa, K): ``ln e = 54.842763 - 6763.22/T - 4.210 ln T + 0.000367 T +
    tanh(0.0415 (T - 218.8)) (53.878 - 1331.22/T - 9.44523 ln T + 0.014025 T)``.
    Supercooled water is meant below 273.15 K, not ice.

    Args:
        temperature_k: K, in [123, 332].

    Reference: Murphy, D.M. and Koop, T. (2005), Q. J. R. Meteorol. Soc. 131, 1539, eq. (10),
    doi:10.1256/qj.04.94.
    """
    t = np.asarray(temperature_k, dtype=np.float64)
    ln_t = np.log(t)
    log_e = (
        54.842763 - 6763.22 / t - 4.210 * ln_t + 0.000367 * t
        + np.tanh(0.0415 * (t - 218.8))
        * (53.878 - 1331.22 / t - 9.44523 * ln_t + 0.014025 * t)
    )  # fmt: skip
    result: FloatArray = np.exp(log_e) / 100.0
    return result


def wettest_level(profile: AtmosphereProfile) -> tuple[float, float]:
    """The highest relative humidity (fraction, over liquid water) of the levels of ``profile``
    up to 12 km above the surface, and that level's height above the surface, m.

    ``RH = x p / e_s(T)`` with ``x`` the mole fraction of water vapour in moist air
    (:func:`saturation_vapour_pressure_hpa`). A profile without water gives ``(0, 0)``.
    """
    water = profile.mole_fraction.get("H2O")
    if water is None:
        return 0.0, 0.0
    low = profile.altitude_m <= _SATURATION_TOP_M
    humidity = (
        water[low]
        * profile.pressure_hpa[low]
        / saturation_vapour_pressure_hpa(profile.temperature_k[low])
    )
    worst = int(np.argmax(humidity))
    return float(humidity[worst]), float(profile.altitude_m[low][worst])
