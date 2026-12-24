"""The water of a scene in the 3D view: one flat surface per zone, at the water's level, in the
colour of its bottom seen through it (WP-8.3b).

This is a picture for looking at, not the simulation. The colour is the reflectance of level
water seen from straight above under an even white sky, over a matt bottom of reflectance
``rho`` at depth ``d``, from the same column as a run
(:func:`~orss.render.water_solver.water_column`, coarser):

    R = F + T (P + B rho / (1 - s rho))

with ``F`` the Fresnel reflectance at normal incidence, ``T`` = ``(1 - F) / n^2``, ``P`` the
light the water itself scatters back and ``B``, ``s`` the column's bottom terms. No sun, shadow,
neighbouring bottom or view from the side is in it. Water's absorption below 700 nm is
illustrative.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from orss.render.fresnel import fresnel_reflectance
from orss.render.water_column import WaterOptics, pure_water
from orss.render.water_solver import SolverSettings, water_column

__all__ = ["WATER_NM", "seen_through_water"]

FloatArray = NDArray[np.float64]

WATER_NM = np.arange(400.0, 701.0, 5.0)
"""Where the colour is computed, nm."""
#: coarse enough to take a fraction of a second, and within 0.1 % of the run's settings
_SETTINGS = SolverSettings(nodes=8, modes=1, thin_tau=1e-6)
_SKY = 1


def seen_through_water(
    bottom: FloatArray,
    depth_m: float,
    wavelength_nm: FloatArray = WATER_NM,
    optics: WaterOptics | None = None,
) -> FloatArray:
    """The reflectance of water ``depth_m`` deep over a bottom of reflectance ``bottom``, as
    seen from above (module docstring). ``bottom`` and the result are fractions on
    ``wavelength_nm``; ``depth_m`` in metres, >= 0; wavelengths within 350 to 4000 nm. A bottom
    deeper than 325 m is not there. ``optics``: what the water is; default pure fresh water.
    """
    optics = optics or pure_water()
    wavelength = np.asarray(wavelength_nm, np.float64)
    _, n, k = optics.evaluate(wavelength)
    column = water_column(optics, wavelength, 0.0, _SETTINGS)
    rho = np.clip(bottom, 0.0, 1.0)
    below = column.below(_SKY, depth_m, 0.0, 0.0, rho)[0]
    out: FloatArray = fresnel_reflectance(1.0, n, k) + column.transmission_nadir * below
    return out
