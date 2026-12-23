"""The sun as a disc, for glint on glass and bare metal (ADR-0004, section 2).

The disc is uniformly bright: **limb darkening is left out**, so a mirror image of the sun is
up to a few tens of per cent too dim at its centre and too bright at its edge in the visible;
the flux of a glint is not affected. With irradiance ``E`` on a surface facing the sun and
angular radius ``R``, the disc's radiance is ``E / (pi sin^2 R)``.

Only glass and bare metal see the disc. Other surfaces keep the point sun: for them the
difference is of order ``R^2`` and their images keep the same bytes.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError

__all__ = [
    "SUN_RADIUS_M",
    "disc_directions",
    "disc_radiance_factor",
    "sun_angular_radius_deg",
]

#: nominal solar radius (IAU 2015 Resolution B3), m
SUN_RADIUS_M = 6.957e8
#: astronomical unit (IAU 2012 Resolution B2), m
ASTRONOMICAL_UNIT_M = 149_597_870_700.0


def sun_angular_radius_deg(earth_sun_distance_au: float = 1.0) -> float:
    """``asin(R_sun / d)`` in degrees: 0.266 at 1 AU.

    Args:
        earth_sun_distance_au: distance ``d``, astronomical units, > 0.
    """
    if not earth_sun_distance_au > 0:
        raise RenderError(f"earth_sun_distance_au must be positive: {earth_sun_distance_au}")
    return math.degrees(math.asin(SUN_RADIUS_M / (earth_sun_distance_au * ASTRONOMICAL_UNIT_M)))


def disc_radiance_factor(radius_deg: float) -> float:
    """``1 / (pi sin^2 R)`` in sr^-1: the disc's radiance per unit irradiance on a surface
    facing the sun. ``radius_deg`` is ``R`` in degrees, > 0."""
    return 1.0 / (math.pi * math.sin(math.radians(radius_deg)) ** 2)


def disc_directions(sun: np.ndarray, radius_deg: float, u: np.ndarray) -> NDArray[np.float32]:
    """Unit vectors ``(n, 3)`` uniform in solid angle over the disc around ``sun``.

    ``cos a = 1 - u0 (1 - cos R)``, azimuth ``2 pi u1``; ``u`` is ``(n, 2)`` in [0, 1).
    """
    axis = np.asarray(sun, np.float64)
    axis = axis / np.linalg.norm(axis)
    other = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(other, axis)
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    numbers = np.asarray(u, np.float64)
    # 1 - cos R written so that a small R keeps its digits
    cap = 2.0 * math.sin(math.radians(radius_deg) / 2) ** 2
    drop = numbers[:, 0] * cap
    sin = np.sqrt(drop * (2.0 - drop))
    phi = 2.0 * math.pi * numbers[:, 1]
    out = (
        (1.0 - drop)[:, None] * axis
        + (sin * np.cos(phi))[:, None] * x
        + (sin * np.sin(phi))[:, None] * y
    )
    return np.asarray(out, np.float32)
