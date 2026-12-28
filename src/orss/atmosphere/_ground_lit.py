"""The angular shape of the light the ground throws up and the air scatters back down.

Over a uniform Lambertian ground of reflectance ``rho`` the downward radiance at the ground is
that over black ground plus ``s rho E_g / (pi (1 - rho s))`` times ``b(zenith)``, where ``s b``
is the sky of the atmosphere lit from below by a unit isotropic radiance (the atmosphere physics
note, "The sky lit by the ground"). ``b`` depends on the wavelength through the depth of the
air and has ``integral over the upper hemisphere of b cos(zenith) = pi``. It is written as a sum
of the level sky and four fixed shapes ``g_a = N_a / (cos(zenith) + a)`` with weights that add
up to 1 (some are negative; the sum of the shapes so weighted was not, over the real atmospheres
tried).
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray

from orss.atmosphere.sky import (
    MIRROR_AZIMUTH_DEG,
    MIRROR_ZENITH_DEG,
    SKY_AZIMUTH_BINS,
    SKY_ZENITH_EDGES_DEG,
    TabulatedSky,
)

FloatArray = NDArray[np.float64]

#: The ``a`` of the four shapes, chosen once for the closest fit of ``b`` over 400 to 2450 nm,
#: aerosol depths 0.02 to 0.8 and gas depths 0 to 2.5 (worst 3.0 % to 85 degrees from the
#: zenith, and 0.2 % of the light on an upright wall).
GROUND_SHAPE_OFFSETS: tuple[float, ...] = (0.003, 0.03, 0.15, 0.6)
#: Zenith angles at which ``b`` is taken from the solver and fitted, degrees.
FIT_ZENITH_DEG: tuple[float, ...] = tuple(2.5 * i for i in range(35))
#: The weight in the fit of the light on an upright wall, against one direction's radiance.
_WALL_WEIGHT = 3.0
#: ``b`` is not taken below this: a solver's rounding must not make a weight of the fit.
_PROFILE_FLOOR = 1e-3


def _gauss_01(n: int) -> tuple[FloatArray, FloatArray]:
    x, w = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


#: cosines of the zenith angle and weights giving the light on an upright wall,
#: ``2 integral_0^1 L(mu) sqrt(1 - mu^2) dmu`` for a sky the same at every azimuth
_WALL_MU, _WALL_W = _gauss_01(32)
#: Every cosine the solver is asked for ``b`` at.
PROFILE_COSINES: FloatArray = np.concatenate([np.cos(np.radians(FIT_ZENITH_DEG)), _WALL_MU])


def _norm(a: float) -> float:
    """``N_a``: the factor giving ``N_a / (mu + a)`` a horizontal irradiance of pi per unit
    radiance, ``2 pi integral_0^1 N_a mu / (mu + a) dmu = pi``."""
    return 0.5 / (1.0 - a * math.log1p(1.0 / a))


def shape_radiance(a: float, cos_zenith: FloatArray) -> FloatArray:
    """``g_a = N_a / (cos_zenith + a)``, dimensionless, for ``cos_zenith`` in [0, 1]."""
    return np.asarray(_norm(a) / (cos_zenith + a), dtype=np.float64)


def _bins() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per zenith bin of the sky table: its edges as cosines (14,), its horizontal irradiance
    per unit radiance and its share of the light on an upright wall per unit radiance."""
    mu = np.cos(np.radians(SKY_ZENITH_EDGES_DEG))
    mu[-1] = 0.0
    level = math.pi * (mu[:-1] ** 2 - mu[1:] ** 2)

    def primitive(x: FloatArray) -> FloatArray:
        return np.asarray(x * np.sqrt(1.0 - x * x) + np.arcsin(x))  # 2 int sqrt(1 - x^2)

    return mu, level, primitive(mu[:-1]) - primitive(mu[1:])


@functools.cache
def shape_bins(a: float) -> FloatArray:
    """``g_a`` in each zenith bin of the sky table: its mean over the bin weighted by
    ``sin(zenith)``, as an upright wall weighs it, then all bins scaled so that the horizontal
    irradiance is exactly pi.

    A bin holds one value. Weighted by ``cos(zenith)``, as level ground sees it, the sharp rise
    of a thin atmosphere's sky at the horizon would leave walls up to a quarter short.
    """
    mu, level, wall = _bins()
    nodes, weights = _gauss_01(64)
    low, width = mu[1:, None], (mu[:-1] - mu[1:])[:, None]
    at = low + width * nodes
    seen = (weights * np.sqrt(1.0 - at * at) * shape_radiance(a, at)).sum(axis=1)
    rows = seen * width[:, 0] / (0.5 * wall)
    return np.asarray(rows * (math.pi / float(rows @ level)), dtype=np.float64)


#: Mirrors see the shapes level beyond this zenith angle.
_MIRROR_LIMIT_DEG = 89.0


@functools.lru_cache(maxsize=8)
def ground_lit_skies(solar_azimuth_deg: float) -> tuple[TabulatedSky, ...]:
    """The four shapes as sky bases (``ground_lit``): the same at every azimuth."""
    # held level beyond the limit: past it, between the last profile angle and the horizon,
    # nothing constrains the sum of the shapes, which can turn negative there
    cos = np.cos(np.radians(np.minimum(MIRROR_ZENITH_DEG, _MIRROR_LIMIT_DEG)))
    skies = []
    for a in GROUND_SHAPE_OFFSETS:
        rows = shape_bins(a)
        samples = np.repeat(shape_radiance(a, cos)[:, None], len(MIRROR_AZIMUTH_DEG), axis=1)
        skies.append(
            TabulatedSky(
                solar_azimuth_deg,
                tuple((float(v),) * SKY_AZIMUTH_BINS for v in rows),
                samples,
                ground_lit=True,
            )
        )
    return tuple(skies)


def normalised_profile(radiance: FloatArray, irradiance: float) -> FloatArray:
    """What :func:`fit_weights` takes: ``b`` at :data:`FIT_ZENITH_DEG` and then the light it
    puts on an upright wall, from the solver's downward radiance at :data:`PROFILE_COSINES` and
    its irradiance under a unit isotropic radiance from below; the level sky where no light
    comes back."""
    if irradiance > 1e-12:
        b = np.maximum(radiance * (math.pi / irradiance), _PROFILE_FLOOR)
    else:
        b = np.ones(PROFILE_COSINES.size)
    split = len(FIT_ZENITH_DEG)
    wall = 2.0 * np.sum(_WALL_W * np.sqrt(1.0 - _WALL_MU**2) * b[split:])
    return np.append(b[:split], wall)


def fit_weights(profiles: FloatArray) -> FloatArray:
    """Weights ``(5, n)`` of the level sky and the four shapes for ``n``
    :func:`normalised_profile` ``(n, len(FIT_ZENITH_DEG) + 1)``: the least relative misfit of
    the radiance and of the light on a wall, with the weights summing to 1, so that the
    irradiance on level ground is exact. Each profile is fitted by itself."""
    cos = np.cos(np.radians(FIT_ZENITH_DEG))
    wall_of = _bins()[2]
    level_wall = float(wall_of.sum())  # pi
    # b - 1 = sum_a w_a (g_a - 1), the level sky's weight being 1 - sum w_a
    radiance = np.stack([shape_radiance(a, cos) - 1.0 for a in GROUND_SHAPE_OFFSETS], axis=1)
    walls = np.array([float(shape_bins(a) @ wall_of) - level_wall for a in GROUND_SHAPE_OFFSETS])
    target = np.atleast_2d(np.asarray(profiles, dtype=np.float64))
    b, wall = target[:, :-1], target[:, -1]
    on_wall = (_WALL_WEIGHT * walls)[None, None, :] / wall[:, None, None]
    design = np.concatenate([radiance[None] / b[:, :, None], on_wall], axis=1)
    right = np.concatenate(
        [(b - 1.0) / b, (_WALL_WEIGHT * (wall - level_wall) / wall)[:, None]], axis=1
    )
    q, r = np.linalg.qr(design)
    shaped = np.linalg.solve(r, np.einsum("nij,ni->nj", q, right)[..., None])[..., 0].T
    result: FloatArray = np.vstack([1.0 - shaped.sum(axis=0), shaped])
    return result


def bounce_table(weights: FloatArray, n_sky_shapes: int) -> FloatArray:
    """``(n_bases, n)`` for tables whose bases are the level sky, ``n_sky_shapes`` sun shapes
    and then the four ground-lit ones, from :func:`fit_weights` ``(5, n)``."""
    table = np.zeros((1 + n_sky_shapes + len(GROUND_SHAPE_OFFSETS), weights.shape[1]))
    table[0] = weights[0]
    table[1 + n_sky_shapes :] = weights[1:]
    return table
