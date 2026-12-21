"""Closed forms and direct quadrature for Lambertian surfaces lit by the sun and the sky.

For a Lambertian surface of reflectance ``rho`` with unit normal ``n`` (ADR-0001, Amendment 1)::

    K_dir   = rho * max(0, n . s_sun) * V_sun / pi                          [sr^-1]
    K_sky,j = rho / pi * integral over visible sky of b_j(s) (n . s) d(omega)  [1]

plus reflections between surfaces. ``b_j`` is a dimensionless sky shape; ``b_0 = 1``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike

from validation.l1.geometry import Z_UP, FloatArray, clip_halfspace, direction


@dataclass(frozen=True)
class SkyShape:
    """A sky basis given as a function of unit direction vectors ``(..., 3)``.

    ``evaluate`` has the signature of the atmosphere package's ``SkyBasis.evaluate``.
    """

    name: str
    along: Callable[[FloatArray], FloatArray]

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """Values at directions given by zenith and azimuth (clockwise from north), degrees."""
        zenith, azimuth = np.broadcast_arrays(np.radians(zenith_deg), np.radians(azimuth_deg))
        s = np.stack(
            [np.sin(zenith) * np.sin(azimuth), np.sin(zenith) * np.cos(azimuth), np.cos(zenith)],
            axis=-1,
        )
        return self.along(s)


ISOTROPIC = SkyShape("isotropic", lambda s: np.ones(s.shape[:-1]))


def gradient_sky(azimuth_deg: float) -> SkyShape:
    """``1 + sin(zenith) cos(azimuth - azimuth_deg)``: 0 at one horizon, 2 at the other."""
    towards = direction(90.0, azimuth_deg)
    return SkyShape(f"gradient_{azimuth_deg:g}", lambda s: 1.0 + s @ towards)


def lobe_sky(zenith_deg: float, azimuth_deg: float, power: int = 8) -> SkyShape:
    """``((1 + cos(angle to the centre)) / 2) ** power``: a broad circumsolar lobe, peak 1."""
    centre = direction(zenith_deg, azimuth_deg)
    return SkyShape(
        f"lobe_{zenith_deg:g}_{azimuth_deg:g}_{power}",
        lambda s: ((1.0 + s @ centre) / 2.0) ** power,
    )


@cache
def _unit_rule(n: int) -> tuple[FloatArray, FloatArray]:
    return np.polynomial.legendre.leggauss(n)


def gauss_legendre(n: int, low: float, high: float) -> tuple[FloatArray, FloatArray]:
    """Nodes and weights on ``[low, high]``."""
    x, w = _unit_rule(n)
    return low + (high - low) * (x + 1) / 2, w * (high - low) / 2


def open_sky(normal: ArrayLike, shape: SkyShape, n: int = 48) -> float:
    """``(1/pi) integral of b(s) (n . s)`` over directions above both surface and horizon.

    That region is a lune whose edge is the horizontal line in the surface. With ``psi`` the
    angle from that line and ``phi`` the angle around it, ``n . s = sin(psi) sin(phi + tilt)``
    and ``d(omega) = sin(psi) d(psi) d(phi)`` for ``0 < phi < pi - tilt``. The integrand is
    analytic on this rectangle, so Gauss-Legendre quadrature converges geometrically.
    """
    normal = np.asarray(normal, dtype=np.float64)
    tilt = math.acos(min(1.0, max(-1.0, float(normal[2]))))
    horizontal = np.array([normal[0], normal[1], 0.0])
    length = float(np.linalg.norm(horizontal))
    h = horizontal / length if length > 1e-12 else np.array([1.0, 0.0, 0.0])
    axis = np.cross(h, Z_UP)
    psi, w_psi = gauss_legendre(n, 0.0, math.pi)
    phi, w_phi = gauss_legendre(n, 0.0, math.pi - tilt)
    around = np.cos(phi)[:, None] * h + np.sin(phi)[:, None] * Z_UP
    s = np.cos(psi)[:, None, None] * axis + np.sin(psi)[:, None, None] * around
    weight = (np.sin(psi) * w_psi)[:, None] * w_phi
    return float(np.sum(weight * shape.along(s) * (s @ normal)) / math.pi)


def gradient_on_slope(tilt_deg: float, tilt_azimuth_deg: float, sky_azimuth_deg: float) -> float:
    """Closed form of :func:`open_sky` for :func:`gradient_sky`.

    ``(1 + cos b)/2 + 2/(3 pi) (pi - b) sin b cos(slope azimuth - sky azimuth)``, ``b`` the tilt:
    the isotropic part is the usual slope factor, and in the lune coordinates the rest is
    ``(1/pi) integral sin^3(psi) d(psi) integral sin(phi + b) cos(phi) d(phi)``.
    """
    b = math.radians(tilt_deg)
    turn = math.radians(tilt_azimuth_deg - sky_azimuth_deg)
    return (1 + math.cos(b)) / 2 + 2 / (3 * math.pi) * (math.pi - b) * math.sin(b) * math.cos(turn)


def form_factor(points_m: FloatArray, normal: ArrayLike, polygon_m: FloatArray) -> FloatArray:
    """Fraction of the diffuse irradiance at each point that a polygon subtends.

    Lambert's polygon formula, ``F = |sum_i gamma_i (r_i x r_i+1)/|r_i x r_i+1| . n| / (2 pi)``
    with ``gamma_i`` the angle between successive vertices seen from the point (for example
    Howell, *A Catalog of Radiation Heat Transfer Configuration Factors*, or Baum et al., 1989,
    SIGGRAPH). Valid when the whole polygon is on the front side of the surface.
    """
    points = np.atleast_2d(points_m)
    r = polygon_m[None, :, :] - points[:, None, :]
    r = r / np.linalg.norm(r, axis=-1, keepdims=True)
    following = np.roll(r, -1, axis=1)
    cross = np.cross(r, following)
    sine = np.linalg.norm(cross, axis=-1)
    gamma = np.arctan2(sine, np.sum(r * following, axis=-1))
    unit = np.divide(cross, sine[..., None], out=np.zeros_like(cross), where=sine[..., None] > 0)
    total = np.sum(gamma * (unit @ np.asarray(normal, dtype=np.float64)), axis=1)
    return np.asarray(np.abs(total) / (2 * math.pi), dtype=np.float64)


def polygon_quadrature(polygon: FloatArray, n: int) -> tuple[FloatArray, FloatArray]:
    """Points and area weights on a convex polygon (2-D or 3-D), exact to degree ``2n - 2``.

    The polygon is fanned into triangles; each is a collapsed square with Gauss-Legendre
    nodes. Weights sum to the area.
    """
    t, w = gauss_legendre(n, 0.0, 1.0)
    a = polygon[0]
    points, weights = [], []
    for b, c in pairwise(polygon[1:]):
        ab, ac = b - a, c - a
        gram = (ab @ ab) * (ac @ ac) - (ab @ ac) ** 2
        area2 = math.sqrt(max(0.0, float(gram)))
        s, q = np.meshgrid(t, t, indexing="ij")
        points.append(a + s[..., None] * ((1 - q)[..., None] * ab + q[..., None] * ac))
        weights.append(area2 * s * np.outer(w, w))
    dims = polygon.shape[1]
    return (
        np.concatenate([p.reshape(-1, dims) for p in points]),
        np.concatenate([x.ravel() for x in weights]),
    )


def sky_behind_polygon(
    point_m: FloatArray, normal: ArrayLike, polygon_m: FloatArray, shape: SkyShape, n: int = 24
) -> float:
    """``(1/pi) integral of b(s) (n . s)`` over the directions a polygon covers.

    Direct quadrature over the polygon's area, ``d(omega) = cos(theta_p) dA / r^2``, after
    cutting away what lies below the point's horizon or behind its surface. The integrand is
    smooth, so the rule converges geometrically when the point is not close to the polygon.
    """
    normal = np.asarray(normal, dtype=np.float64)
    visible = clip_halfspace(polygon_m, normal, float(normal @ point_m))
    visible = clip_halfspace(visible, Z_UP, float(point_m[2]))
    if len(visible) == 0:
        return 0.0
    q, w = polygon_quadrature(visible, n)
    r = q - point_m
    distance = np.linalg.norm(r, axis=1)
    s = r / distance[:, None]
    face = np.cross(polygon_m[1] - polygon_m[0], polygon_m[2] - polygon_m[0])
    face = face / np.linalg.norm(face)
    solid = np.abs(s @ face) * w / distance**2
    return float(np.sum(shape.along(s) * (s @ normal) * solid) / math.pi)


def cos_incidence(normal: ArrayLike, sun: FloatArray) -> float:
    """``max(0, n . s_sun)``."""
    return max(0.0, float(np.asarray(normal, dtype=np.float64) @ sun))
