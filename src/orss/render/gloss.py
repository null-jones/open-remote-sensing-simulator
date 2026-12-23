"""The glossy material: a diffuse substrate under a Schlick GGX lobe, coupled to conserve energy.

For unit vectors towards the viewer ``o`` and the light ``i`` about the normal::

    f(o, i) = D(h) G(o, i) F(o.h) / (4 cos_o cos_i)  +  rho/pi * g(cos_o) g(cos_i) / n

``D`` is the GGX distribution with roughness ``alpha`` and ``G = G1(o) G1(i)`` the separable
Smith term (Walter et al., EGSR 2007, eqs. 33, 34); ``F = f0 + (1 - f0)(1 - o.h)^5`` (Schlick,
CGF 13(3), 1994). The substrate is weighted as in the coupled model of Kelemen and
Szirmay-Kalos (Eurographics short presentations, 2001): ``g(mu) = 1 - E(mu)``, where ``E`` is
the directional albedo of the lobe for the largest ``f0`` of the material at any wavelength,
and ``n = 2 int g(mu) mu dmu``. So ``g`` and ``n`` do not depend on wavelength, ``f`` stays
linear in the spectra and is reciprocal, and the albedo towards ``o`` is at most
``E(cos_o) + rho (1 - E(cos_o)) <= 1``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

__all__ = ["diffuse_table", "lobe_albedo"]

#: Table points, uniform in ``sqrt(mu)`` (the albedo varies fastest near grazing).
TABLE_SIZE = 128
#: Added to the tabulated albedo, above the error of quadrature and interpolation.
MARGIN = 1.0e-3


def lobe_albedo(alpha: float, mu: np.ndarray) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(E_white, E_schlick)`` of the lobe at view cosines ``mu``: its directional albedo with
    ``F = 1`` and with ``F = (1 - o.h)^5``, so ``E(f0) = f0 E_white + (1 - f0) E_schlick``.

    Quadrature over the distribution of visible normals, where the integrand is ``F G1(i)``
    and bounded (Heitz, JCGT 7(4), 2018; sampled as spherical caps, Dupuy and Benyoub, CGF
    42(8), 2023): 256 Gauss-Legendre points, clustered at both ends, by 128 in azimuth. At
    small ``alpha`` what is lost below the horizon lies in the last few thousandths of the
    first number, which equally spaced points miss. Error below 5e-5 for ``alpha`` in
    [0.01, 1] at any angle.
    """
    a2 = alpha**2
    x, w = np.polynomial.legendre.leggauss(256)
    t = (x + 1) / 2
    u = (t * t * (3 - 2 * t))[:, None]
    weight_u = w / 2 * 6 * t * (1 - t)
    phi = (np.arange(128) + 0.5) * np.pi / 128  # the other half circle is its mirror image
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    white = np.empty(len(mu))
    schlick = np.empty(len(mu))
    for k, m in enumerate(np.maximum(np.asarray(mu, np.float64), 1e-4)):
        s = math.sqrt(1 - m**2)
        # the view direction stretched to the hemisphere configuration
        vx, vz = np.array([alpha * s, m]) / math.hypot(alpha * s, m)
        z = (1 - u) * (1 + vz) - vz
        ring = np.sqrt(np.maximum(0.0, 1 - z**2))
        hx = alpha * (ring * cos_phi + vx)
        hy = alpha * ring * sin_phi
        hz = np.broadcast_to(np.maximum(z + vz, 0.0), hx.shape)
        length = np.maximum(np.sqrt(hx**2 + hy**2 + hz**2), 1e-12)
        oh = (s * hx + m * hz) / length
        cos_i = 2 * oh * hz / length - m
        g1 = 2.0 / (1.0 + np.sqrt(1.0 + a2 * (1.0 / np.maximum(cos_i, 1e-6) ** 2 - 1.0)))
        weight = np.where(cos_i > 0, g1, 0.0)
        white[k] = weight.mean(1) @ weight_u
        schlick[k] = (weight * np.clip(1 - oh, 0, 1) ** 5).mean(1) @ weight_u
    return white, schlick


@lru_cache(maxsize=256)
def _albedo_table(alpha: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return lobe_albedo(alpha, np.linspace(0.0, 1.0, TABLE_SIZE) ** 2)


def diffuse_table(alpha: float, f0_max: float) -> tuple[NDArray[np.float64], float]:
    """``(g, n)`` of a material: ``g`` at ``mu = t^2`` for ``t`` uniform in [0, 1], linear in
    ``t`` between, and ``n = 2 int g mu dmu`` of that interpolant."""
    white, schlick = _albedo_table(alpha)
    g = 1.0 - np.clip(f0_max * white + (1 - f0_max) * schlick + MARGIN, 0.0, 1.0)
    t = (np.arange(20_000) + 0.5) / 20_000
    values = np.interp(t, np.linspace(0.0, 1.0, TABLE_SIZE), g)
    # mu = t^2, dmu = 2 t dt
    return g, float(np.mean(4.0 * values * t**3))
