"""Phase functions of light scattered in water (ADR-0009, section 3).

A phase function ``p`` is dimensionless and normalised so that its mean over all directions is 1:
``1/2 int_-1^1 p(x) dx = 1``, with ``x`` the cosine of the scattering angle. The volume
scattering function is ``b p / (4 pi)``, m^-1 sr^-1, for a scattering coefficient ``b``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError

__all__ = ["FournierForandPhase", "MolecularPhase", "PhaseFunction", "legendre_moments"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MolecularPhase:
    """Scattering by the water's molecules (and dissolved salt), and Rayleigh's.

    ``p(x) = (1 + f x^2) / (1 + f / 3)``. ``anisotropy`` ``f`` is 0.835 with the scattering
    coefficient of Morel (1974), which comes from a depolarisation of 0.09 (ADR-0009 section 3:
    the two are never mixed), and 1 for Rayleigh's function of the canonical problems.
    Valid for f in [0, 1].
    """

    anisotropy: float = 0.835

    def __post_init__(self) -> None:
        if not 0 <= self.anisotropy <= 1:
            raise RenderError("water phase function: anisotropy must be in [0, 1]")

    def at_angle(self, angle_rad: ArrayLike) -> FloatArray:
        return self(np.cos(np.asarray(angle_rad, np.float64)))

    def __call__(self, cos_angle: ArrayLike) -> FloatArray:
        x = np.asarray(cos_angle, np.float64)
        out: FloatArray = (1.0 + self.anisotropy * x * x) / (1.0 + self.anisotropy / 3.0)
        return out


@dataclass(frozen=True)
class FournierForandPhase:
    """The phase function of particles of Fournier and Forand, in the form of 1999.

    With ``d(psi) = 4 sin^2(psi/2) / (3 (n - 1)^2)`` and ``v = (3 - mu) / 2``::

        beta(psi) = {v (1 - d) - (1 - d^v) + [d (1 - d^v) - v (1 - d)] / sin^2(psi/2)}
                    / (4 pi (1 - d)^2 d^v)
                    + (1 - d180^v) / (16 pi (d180 - 1) d180^v) (3 cos^2 psi - 1)

    ``p = 4 pi beta``. ``n`` is the particles' index relative to water and ``mu`` the slope of
    their size distribution. The defaults, 1.10 and 3.5835, give a backscattering fraction of
    0.0183 and are the best fit to Petzold's average particle (Ocean Optics Web Book, "The
    Fournier-Forand phase function", which gives the formula; G. R. Fournier and J. L. Forand,
    Proc. SPIE 2258, 1994). Valid for n in (1, 1.4] and mu in (3, 5); the function diverges,
    integrably, at psi = 0.
    """

    n: float = 1.10
    mu: float = 3.5835

    def __post_init__(self) -> None:
        if not 1 < self.n <= 1.4 or not 3 < self.mu < 5:
            raise RenderError("water phase function: n must be in (1, 1.4] and mu in (3, 5)")

    def _delta(self, sin_half_sq: ArrayLike) -> FloatArray:
        out: FloatArray = 4.0 * np.asarray(sin_half_sq) / (3.0 * (self.n - 1.0) ** 2)
        return out

    def backscatter_fraction(self) -> float:
        """The share of the scattering beyond 90 degrees, dimensionless."""
        v = (3.0 - self.mu) / 2.0
        d = float(self._delta(0.5))
        return float(1.0 - (1.0 - d ** (v + 1) - 0.5 * (1.0 - d**v)) / ((1.0 - d) * d**v))

    def at_angle(self, angle_rad: ArrayLike) -> FloatArray:
        """``p`` at the scattering angle, rad: exact close to 0, where the cosine is not."""
        angle = np.asarray(angle_rad, np.float64)
        return self._evaluate(np.cos(angle), np.sin(angle / 2) ** 2)

    def __call__(self, cos_angle: ArrayLike) -> FloatArray:
        x = np.clip(np.asarray(cos_angle, np.float64), -1.0, 1.0)
        return self._evaluate(x, (1.0 - x) / 2.0)

    def _evaluate(self, x: FloatArray, sin_half_sq: FloatArray) -> FloatArray:
        v = (3.0 - self.mu) / 2.0
        half = np.maximum(sin_half_sq, 1e-30)
        d = self._delta(half)
        d = np.where(np.abs(d - 1.0) < 1e-5, 1.0 + 1e-5, d)  # removable singularity
        d180 = float(self._delta(1.0))
        dv = d**v
        main = (v * (1 - d) - (1 - dv) + (d * (1 - dv) - v * (1 - d)) / half) / ((1 - d) ** 2 * dv)
        tail = (1 - d180**v) / (4 * (d180 - 1) * d180**v) * (3 * x * x - 1)
        out: FloatArray = main + tail
        return out


PhaseFunction = MolecularPhase | FournierForandPhase


@lru_cache(maxsize=8)
def legendre_moments(phase: PhaseFunction, count: int) -> FloatArray:
    """``chi_l = 1/2 int p(x) P_l(x) dx`` for ``l`` in ``0 .. count - 1``; ``chi_0`` is 1.

    Gauss quadrature of 50 points on each of 30 panels of ``s`` with ``psi = pi s^4``, which
    resolves the forward peak of Fournier and Forand's function; the moments are divided by
    ``chi_0`` so that no light is made or lost by the quadrature.
    """
    x0, w0 = np.polynomial.legendre.leggauss(50)
    edges = np.linspace(0.0, 1.0, 31)
    half = np.diff(edges)[:, None] / 2
    s = (edges[:-1, None] + half * (x0 + 1)).ravel()
    w = (half * w0).ravel()
    psi = math.pi * s**4
    weight = 0.5 * w * 4 * math.pi * s**3 * np.sin(psi)
    x = np.cos(psi)
    values = phase.at_angle(psi) * weight
    out = np.empty(count)
    before, now = np.zeros_like(x), np.ones_like(x)
    for degree in range(count):
        out[degree] = float(values @ now)
        before, now = now, ((2 * degree + 1) * x * now - degree * before) / (degree + 1)
    out /= out[0]
    out.flags.writeable = False
    return out
