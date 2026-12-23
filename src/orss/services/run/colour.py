"""The true-colour rule of a run's pictures: which bands, which stretch, which gamma.

``quicklook.png`` and the live preview both use it, so that their colours match.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.instrument import band_radiance
from orss.services.colour import TRUE_COLOUR_NM, nearest_bands
from orss.services.run.plan import RunPlan

__all__ = [
    "GAMMA",
    "LOWEST_WHITE",
    "TRUE_COLOUR_NM",
    "irradiance_factor",
    "quicklook_bands",
    "to_pixels",
    "white_level",
]

GAMMA = 2.2
#: Least apparent reflectance shown as white: a dark scene stays dark, and a few bright things
#: among dark ground keep their colour.
LOWEST_WHITE = 0.4
#: what a missing value is shown as
MISSING = (255, 0, 255)


def quicklook_bands(plan: RunPlan) -> list[int]:
    """The bands shown as red, green and blue."""
    table = plan.bundle.sensor.band_table()
    return nearest_bands([b.center_nm for b in table], TRUE_COLOUR_NM, [b.fwhm_nm for b in table])


def irradiance_factor(plan: RunPlan, tables: AtmosphereTables) -> NDArray[np.float64]:
    """``pi / (E_toa cos(solar zenith))`` per band: radiance to apparent reflectance."""
    irradiance = band_radiance(
        tables.solar_irradiance_toa_w_m2_nm, plan.grid, plan.band_set
    ).mean_radiance_w_m2_sr_nm
    return math.pi / (irradiance * tables.geometry.cos_solar_zenith)


def white_level(reflectance: NDArray[np.float64]) -> float:
    """The apparent reflectance shown as white: the 99th percentile of the three bands
    together, at least :data:`LOWEST_WHITE`."""
    finite = reflectance[np.isfinite(reflectance)]
    return max(float(np.percentile(finite, 99.0)), LOWEST_WHITE) if finite.size else 1.0


def to_pixels(reflectance: NDArray[np.float64], white: float) -> NDArray[np.uint8]:
    """``(rows, cols, 3)`` apparent reflectance as 8-bit colours; a missing value is magenta."""
    scaled = np.clip(np.nan_to_num(reflectance / white), 0.0, 1.0) ** (1.0 / GAMMA)
    pixels = np.floor(255.0 * scaled + 0.5).astype(np.uint8)
    pixels[~np.isfinite(reflectance).all(axis=-1)] = MISSING
    return pixels
