"""The atmospheres and paths the table is fitted on, and the held-out ones it is judged on."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from orss.atmosphere.gas import AtmosphereProfile, standard_profile

__all__ = [
    "LEVELS_M",
    "PATHS",
    "Atmosphere",
    "Path_",
    "held_out_atmospheres",
    "make_profile",
    "training_atmospheres",
]

#: Heights (m) that bound the path pieces: surface, low aircraft, above the weather.
LEVELS_M = (0.0, 1500.0, 8000.0, 80000.0)


@dataclass(frozen=True)
class Atmosphere:
    """The knobs of one atmosphere, varied independently of one another."""

    surface_pressure_hpa: float
    water_vapour_cm: float
    temperature_offset_k: float
    co2_scale: float
    ch4_scale: float
    n2o_scale: float
    co_scale: float
    o3_scale: float = 1.0


def _fitted_on(atmosphere: Atmosphere) -> AtmosphereProfile:
    """The atmosphere the shipped table was fitted on: the standard's pressure and temperature
    with simple parametric gases (water vapour exponential with a 2 km scale height over the
    surface; ozone the Green form in number density, peaking at 22 km). Kept so that the table
    can be rebuilt as it is; a run's standard atmosphere takes table 1f of Anderson et al.
    (1986) (:func:`orss.atmosphere.gas.standard_profile`)."""
    base = standard_profile(surface_pressure_hpa=atmosphere.surface_pressure_hpa)
    height = base.altitude_m
    u = (base.surface_elevation_m + height - 22_000.0) / 4_500.0
    shape = np.exp(-np.abs(u)) / (1 + np.exp(-np.abs(u))) ** 2
    ozone = shape / (base.pressure_hpa / base.temperature_k)
    fractions = dict(base.mole_fraction)
    fractions["H2O"] = 8e-3 * np.exp(-height / 2000.0) + 4e-6
    fractions["O3"] = 8e-6 * ozone / ozone.max() + 3e-8
    return AtmosphereProfile(
        height, base.pressure_hpa, base.temperature_k, fractions, base.surface_elevation_m
    ).scaled(water_vapour_cm=atmosphere.water_vapour_cm, ozone_du=344.0)


def make_profile(atmosphere: Atmosphere) -> AtmosphereProfile:
    """The standard profile with these changes (temperatures shifted at every level)."""
    base = _fitted_on(atmosphere)
    fractions = dict(base.mole_fraction)
    for gas, factor in (
        ("CO2", atmosphere.co2_scale),
        ("CH4", atmosphere.ch4_scale),
        ("N2O", atmosphere.n2o_scale),
        ("CO", atmosphere.co_scale),
        ("O3", atmosphere.o3_scale),
    ):
        fractions[gas] = np.asarray(fractions[gas] * factor)
    return AtmosphereProfile(
        base.altitude_m,
        base.pressure_hpa,
        base.temperature_k + atmosphere.temperature_offset_k,
        fractions,
        base.surface_elevation_m,
    )


def _random(rng: np.random.Generator) -> Atmosphere:
    return Atmosphere(
        surface_pressure_hpa=float(rng.uniform(720.0, 1035.0)),
        water_vapour_cm=float(np.exp(rng.uniform(np.log(0.25), np.log(5.0)))),
        temperature_offset_k=float(rng.uniform(-22.0, 20.0)),
        co2_scale=float(rng.uniform(0.85, 1.4)),
        ch4_scale=float(rng.uniform(0.8, 1.5)),
        n2o_scale=float(rng.uniform(0.8, 1.3)),
        co_scale=float(rng.uniform(0.5, 3.0)),
        o3_scale=float(rng.uniform(0.6, 1.6)),  # drawn last: the other values do not move
    )


def training_atmospheres(seed: int = 19) -> tuple[Atmosphere, ...]:
    """Fixed corners (standard, moist and hot, dry and cold, high ground) plus random ones."""
    corners = (
        Atmosphere(1013.25, 1.42, 0.0, 1.0, 1.0, 1.0, 1.0),
        Atmosphere(1013.0, 5.0, 14.0, 1.0, 1.0, 1.0, 1.0),
        Atmosphere(1020.0, 0.2, -20.0, 1.0, 1.0, 1.0, 1.0),
        Atmosphere(700.0, 0.5, 0.0, 1.0, 1.0, 1.0, 1.0),
    )
    children = np.random.SeedSequence(seed).spawn(8)
    return corners + tuple(_random(np.random.default_rng(c)) for c in children)


def held_out_atmospheres(seed: int = 1900) -> tuple[Atmosphere, ...]:
    """Never used for fitting: mid-latitude summer-like and two random ones."""
    children = np.random.SeedSequence(seed).spawn(2)
    summer = Atmosphere(1013.0, 2.9, 6.0, 1.0, 1.0, 1.0, 1.0)
    return (summer, *(_random(np.random.default_rng(c)) for c in children))


@dataclass(frozen=True)
class Path_:
    """Air masses over the columns: ``total``, below 1.5 km and below 8 km."""

    total: float = 0.0
    below_1500m: float = 0.0
    below_8000m: float = 0.0
    above_8000m: float = 0.0


def _training_paths() -> Sequence[Path_]:
    paths = [
        Path_(**{piece: m})
        for piece in ("total", "below_1500m", "below_8000m", "above_8000m")
        for m in (1.0, 1.5, 2.5, 4.0, 6.0)
    ]
    # Sun down plus view up: to space, to 8 km and to 1.5 km.
    paths += [
        Path_(total=2.0 + 1.0),
        Path_(total=1.2, below_8000m=1.0),
        Path_(total=3.0, below_8000m=1.3),
        Path_(total=1.2, below_1500m=1.0),
        Path_(total=3.0, below_1500m=1.3),
    ]
    return tuple(paths)


#: ``(training paths, held-out paths)``; the held-out air masses differ from the training ones.
PATHS: tuple[tuple[Path_, ...], tuple[Path_, ...]] = (
    tuple(_training_paths()),
    (
        Path_(total=1.15),
        Path_(total=1.15 + 1.0),
        Path_(total=3.3 + 1.8),
        Path_(below_1500m=2.0),
        Path_(total=1.7, below_8000m=1.1),
        Path_(total=2.2, below_1500m=1.05),
    ),
)
