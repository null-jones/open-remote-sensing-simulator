"""The water of a scene in the 3D view: one flat surface per zone, at the water's level, in the
colour of its bottom seen through it (WP-8.3b).

This is a picture for looking at, not the simulation. For a level surface seen from above over a
matt bottom of reflectance ``rho`` under a depth ``d`` of water with absorption ``a``:

    R = F + (1 - F)^2 / n^2 * rho E / (1 - r_i rho E),   E = exp(-2 a(lambda) d)

with ``F`` the Fresnel reflectance at normal incidence, ``n`` = 1.34 and ``r_i`` = 0.48 the
share of the light the surface turns back from below (diffuse light). The absorption is the one
a run uses (:func:`~orss.render.water_column.pure_water`, illustrative below 700 nm). Each path
is taken as straight down and up; no sky, shadow or neighbouring bottom is in it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from orss.render.water_column import REFRACTION_INDEX, pure_water

__all__ = ["INTERNAL_REFLECTANCE", "WATER_NM", "seen_through_water"]

FloatArray = NDArray[np.float64]

WATER_NM = np.arange(400.0, 701.0, 5.0)
"""Where the colour is computed, nm."""
INTERNAL_REFLECTANCE = 0.48
"""Share of diffuse light from below that a level water surface turns back, n = 1.34."""


def seen_through_water(
    bottom: FloatArray, depth_m: float, wavelength_nm: FloatArray = WATER_NM
) -> FloatArray:
    """The reflectance of water ``depth_m`` deep over a bottom of reflectance ``bottom``, as
    seen from above (module docstring). ``bottom`` and the result are fractions on
    ``wavelength_nm``; ``depth_m`` in metres, >= 0; wavelengths within 350 to 4000 nm.
    """
    absorption, _, _ = pure_water().evaluate(wavelength_nm)
    fresnel = ((REFRACTION_INDEX - 1.0) / (REFRACTION_INDEX + 1.0)) ** 2
    through = (1.0 - fresnel) ** 2 / REFRACTION_INDEX**2
    reaching = np.clip(bottom, 0.0, 1.0) * np.exp(-2.0 * absorption * depth_m)
    out: FloatArray = fresnel + through * reaching / (1.0 - INTERNAL_REFLECTANCE * reaching)
    return out
