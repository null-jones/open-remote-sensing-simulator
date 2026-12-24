"""Vertical profiles of pressure, temperature and gases, and layer column amounts.

:func:`standard_profile` has the pressure and temperature of the U.S. Standard Atmosphere,
1976, with gas profiles that are **parametric approximations chosen by ORSS**. The other five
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
    "standard_profile",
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

_WATER_SCALE_HEIGHT_M = 2000.0
_WATER_FLOOR = 4e-6  # stratospheric mole fraction
_OZONE_PEAK_M = 22_000.0  # Green (1964) form of the ozone number density, above sea level
_OZONE_WIDTH_M = 4_500.0
_OZONE_FLOOR = 3e-8  # tropospheric mole fraction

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

    Gases (ORSS approximations, see the module docstring): water vapour exponential with a
    2 km scale height above the surface plus 4 ppm; ozone the Green form
    ``e^u / (1 + e^u)^2``, ``u = (z - 22 km) / 4.5 km``, in number density above sea level plus
    30 ppb; CO2 420, CH4 1.9, N2O 0.335, CO 0.1 ppm and O2 20.946 % at all heights. Water and
    ozone are then scaled to the requested columns (cm of precipitable water, Dobson units).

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

    air_density = pressure / temperature  # up to a constant
    u = (ground + z - _OZONE_PEAK_M) / _OZONE_WIDTH_M
    shape = np.exp(-np.abs(u)) / (1 + np.exp(-np.abs(u))) ** 2
    ozone = shape / air_density
    ozone = 8e-6 * ozone / ozone.max() + _OZONE_FLOOR
    water = 8e-3 * np.exp(-z / _WATER_SCALE_HEIGHT_M) + _WATER_FLOOR

    fractions = {gas: np.full(z.size, value) for gas, value in _WELL_MIXED.items()}
    fractions["H2O"] = water
    fractions["O3"] = ozone
    profile = AtmosphereProfile(z, pressure, temperature, fractions, ground)
    return profile.scaled(water_vapour_cm=water_vapour_cm, ozone_du=ozone_du)


def _afgl_above(name: str, ground_m: float) -> AtmosphereProfile:
    """The AFGL atmosphere ``name`` from ``ground_m`` above sea level upwards, with its own
    pressures and amounts of water vapour and ozone. ``ln p`` is linear in height between the
    tabulated levels and temperature and mole fractions linear in pressure; below sea level
    pressure and temperature continue the lowest layer and the mole fractions are those of
    sea level."""
    height = np.array(ALTITUDE_KM, dtype=np.float64) * 1e3
    pressure, temperature, water, ozone = afgl_table(name)
    log_p = np.log(pressure)
    if ground_m >= 0:
        ground_p = float(np.exp(np.interp(ground_m, height, log_p)))
        ground_t, ground_w, ground_o = (
            float(np.interp(ground_p, pressure[::-1], v[::-1])) for v in (temperature, water, ozone)
        )
    else:
        share = ground_m / (height[1] - height[0])
        ground_p = float(np.exp(log_p[0] + share * (log_p[1] - log_p[0])))
        ground_t = float(temperature[0] + share * (temperature[1] - temperature[0]))
        ground_w, ground_o = float(water[0]), float(ozone[0])
    above = height > ground_m + 1.0  # no layer thinner than 1 m

    def cut(at_ground: float, values: FloatArray) -> FloatArray:
        return np.concatenate([[at_ground], values[above]])

    levels = cut(0.0, height - ground_m)
    fractions = {gas: np.full(levels.size, value) for gas, value in _WELL_MIXED.items()}
    fractions["H2O"] = cut(ground_w, water) * 1e-6
    fractions["O3"] = cut(ground_o, ozone) * 1e-6
    return AtmosphereProfile(
        levels, cut(ground_p, pressure), cut(ground_t, temperature), fractions, ground_m
    )


def _ground_m(name: str, surface_pressure_hpa: float) -> float:
    if name not in PROFILE_COLUMNS:
        raise InvalidGasProfileError(
            f"unknown profile {name!r}; valid: {', '.join(PROFILE_COLUMNS)}"
        )
    if not (math.isfinite(surface_pressure_hpa) and 300 <= surface_pressure_hpa <= 1100):
        raise InvalidGasProfileError("surface_pressure_hpa must be in [300, 1100]")
    return _geopotential_of_pressure(surface_pressure_hpa)


def profile_columns(
    name: str, *, surface_pressure_hpa: float = _USSA_P0_HPA
) -> tuple[float, float]:
    """Water vapour (cm) and ozone (Dobson units) above the surface that the profile ``name``
    brings when none are asked for.

    At 1013.25 hPa these are :data:`PROFILE_COLUMNS`. Over higher or lower ground, for the five
    AFGL atmospheres, each is multiplied by the share of the AFGL column that lies above the
    ground (the height the US Standard 1976 atmosphere gives the surface pressure). The US
    Standard profile keeps 1.42 cm and 344 DU at every height.

    Raises:
        InvalidGasProfileError: unknown name, or surface pressure outside [300, 1100] hPa.
    """
    ground = _ground_m(name, surface_pressure_hpa)
    water, ozone = PROFILE_COLUMNS[name]
    if name not in AFGL_PROFILES:
        return water, ozone
    here, sea = _afgl_above(name, ground), _afgl_above(name, 0.0)
    return (
        water * here.column_per_cm2("H2O") / sea.column_per_cm2("H2O"),
        ozone * here.column_per_cm2("O3") / sea.column_per_cm2("O3"),
    )


def profile_atmosphere(
    name: str,
    *,
    surface_pressure_hpa: float = _USSA_P0_HPA,
    water_vapour_cm: float | None = None,
    ozone_du: float | None = None,
) -> AtmosphereProfile:
    """The atmosphere a run's gas absorption uses for the profile ``name``.

    ``us_standard_1976`` is :func:`standard_profile`. The others are the AFGL atmosphere from
    the ground upwards (the ground at the height the US Standard 1976 atmosphere gives
    ``surface_pressure_hpa``), with all pressures multiplied by one factor so that the surface
    has exactly that pressure, and the other gases well mixed as in :func:`standard_profile`.
    Water vapour (cm of precipitable water) and ozone (Dobson units) are then scaled to the
    columns given, else to those of :func:`profile_columns`.

    Raises:
        InvalidGasProfileError: unknown name, surface pressure outside [300, 1100] hPa, or a
            bad column.

    Reference: Anderson et al. (1986), AFGL-TR-86-0110.
    """
    ground = _ground_m(name, surface_pressure_hpa)
    if name not in AFGL_PROFILES:
        given = {"water_vapour_cm": water_vapour_cm, "ozone_du": ozone_du}
        return standard_profile(
            surface_pressure_hpa=surface_pressure_hpa,
            **{key: value for key, value in given.items() if value is not None},
        )
    water, ozone = profile_columns(name, surface_pressure_hpa=surface_pressure_hpa)
    profile = _afgl_above(name, ground)
    scaled = AtmosphereProfile(
        profile.altitude_m,
        profile.pressure_hpa * (surface_pressure_hpa / profile.pressure_hpa[0]),
        profile.temperature_k,
        profile.mole_fraction,
        ground,
    )
    return scaled.scaled(
        water_vapour_cm=water if water_vapour_cm is None else water_vapour_cm,
        ozone_du=ozone if ozone_du is None else ozone_du,
    )
