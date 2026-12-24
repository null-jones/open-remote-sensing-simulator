"""A plain forward Monte Carlo of level water over a Lambertian bottom: the oracle of the
solver tests. It shares no code with ``orss``: its own Fresnel law, phase functions (in the
scattering angle), geometry and sampling.

Photons start just below the surface along the refracted sun and are followed until they leave
or lose their weight. ``z`` is the depth, positive downwards; the sunlight travels towards +x.
Everything is per unit irradiance on a plane normal to the beam in air.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def rayleigh(anisotropy: float):
    """``(1 + f cos^2) / (1 + f / 3)`` of the scattering angle, rad."""

    def phase(psi: np.ndarray) -> np.ndarray:
        return (1 + anisotropy * np.cos(psi) ** 2) / (1 + anisotropy / 3)

    return phase


def fournier_forand(n: float = 1.10, mu: float = 3.5835):
    """Fournier and Forand's function of the scattering angle, rad, ``4 pi beta``."""

    def phase(psi: np.ndarray) -> np.ndarray:
        v = (3 - mu) / 2
        half = np.sin(psi / 2) ** 2
        d, d180 = 4 * half / (3 * (n - 1) ** 2), 4 / (3 * (n - 1) ** 2)
        dv = d**v
        main = (v * (1 - d) - (1 - dv) + (d * (1 - dv) - v * (1 - d)) / half) / ((1 - d) ** 2 * dv)
        tail = (1 - d180**v) / (4 * (d180 - 1) * d180**v) * (3 * np.cos(psi) ** 2 - 1)
        return main + tail

    return phase


def _sampler(phase):
    psi = math.pi * np.linspace(0, 1, 100_001) ** 4
    mid = (psi[1:] + psi[:-1]) / 2
    cdf = np.concatenate([[0], np.cumsum(phase(mid) * np.sin(mid) * np.diff(psi))])
    cdf /= cdf[-1]
    return lambda u: np.interp(u, cdf, psi)


def _from_below(mu: np.ndarray, n: float) -> np.ndarray:
    """Unpolarised Fresnel reflectance of the surface seen from the water."""
    sin_air = n * np.sqrt(1 - mu**2)
    cos_air = np.sqrt(np.clip(1 - sin_air**2, 0, 1))
    s = (n * mu - cos_air) / (n * mu + cos_air)
    p = (mu - n * cos_air) / (mu + n * cos_air)
    return np.where(sin_air >= 1, 1.0, 0.5 * (s * s + p * p))


@dataclass
class Result:
    """Per depth level: downward irradiance, upward scalar irradiance and radiance straight up;
    on the bottom: the irradiance that first arrives, on a level plane and per unit tilt towards
    the sun, and what arrives a second time (after the first bounce)."""

    ed: np.ndarray
    eou: np.ndarray
    lu: np.ndarray
    bottom_first: float
    bottom_tilt: float
    bottom_second: float
    #: ``(levels, views)``: radiance going up along each of ``views`` of :func:`run`, of light
    #: scattered in the water (nothing of what the bottom sends up)
    lu_view: np.ndarray


def run(
    a: float,
    b: float,
    phase,
    sun_deg: float,
    n: float,
    bottom_m: float,
    rho: float,
    levels: list[float],
    photons: int,
    seed: np.random.SeedSequence,
    views: tuple[tuple[float, float], ...] = (),
) -> Result:
    """``views``: ``(towards, across)``, the sine of the view's zenith angle in air, split into
    the part towards the sun's side and the part across the sun's plane."""
    rng = np.random.default_rng(seed)
    c, albedo = a + b, b / (a + b)
    scatter = _sampler(phase)
    cos0 = math.cos(math.radians(sun_deg))
    mu0 = math.sqrt(1 - (1 - cos0**2) / n**2)
    s = (cos0 - n * mu0) / (cos0 + n * mu0)
    p = (n * cos0 - mu0) / (n * cos0 + mu0)
    w = np.full(photons, (1 - 0.5 * (s * s + p * p)) * cos0 / photons)
    z = np.zeros(photons)
    d = np.zeros((photons, 3))
    d[:, 0], d[:, 2] = math.sqrt(1 - mu0**2), mu0
    bounces = np.zeros(photons, int)
    out = Result(
        *(np.zeros(len(levels)) for _ in range(3)),
        0.0,
        0.0,
        0.0,
        np.zeros((len(levels), len(views))),
    )
    # up (z negative) and, for the sun's side, against the sunlight, which travels towards +x
    ways = [
        np.array([-along / n, across / n, -math.sqrt(1 - (along**2 + across**2) / n**2)])
        for along, across in views
    ]
    least = 0.05 / photons
    while len(z):
        mu = d[:, 2].copy()
        step = rng.exponential(1.0, len(z)) / c
        with np.errstate(divide="ignore"):
            to = np.where(mu > 0, (bottom_m - z) / mu, z / np.maximum(-mu, 1e-300))
        hit = step >= to
        after = z + mu * np.minimum(step, to)
        after[hit] = np.where(mu[hit] > 0, bottom_m, 0.0)
        for i, level in enumerate(levels):
            down = (mu > 0) & (z <= level) & (after >= level)
            up = (mu < 0) & (z >= level) & (after < level)
            if level == 0:
                down, up = (mu > 0) & (z == 0), (mu < 0) & hit
            out.ed[i] += w[down].sum()
            out.eou[i] += (w[up] / -mu[up]).sum()
        z = after
        at = np.flatnonzero(hit & (mu < 0))
        w[at] *= _from_below(-mu[at], n)
        d[at, 2] = -d[at, 2]
        at = np.flatnonzero(hit & (mu > 0))
        if at.size:
            first = at[bounces[at] == 0]
            out.bottom_first += w[first].sum()
            out.bottom_tilt += (w[first] * d[first, 0] / d[first, 2]).sum()
            out.bottom_second += w[at[bounces[at] == 1]].sum()
            bounces[at] += 1
            w[at] *= rho
            for i, level in enumerate(levels):
                out.lu[i] += w[at].sum() / math.pi * math.exp(-c * (bottom_m - level))
            u, azimuth = rng.random(at.size), 2 * math.pi * rng.random(at.size)
            sin = np.sqrt(1 - u)
            d[at] = np.stack([sin * np.cos(azimuth), sin * np.sin(azimuth), -np.sqrt(u)], 1)
        at = np.flatnonzero(~hit)
        if at.size:
            w[at] *= albedo
            # straight up from here: the scattering angle is that between d and (0, 0, -1)
            towards = np.arccos(np.clip(-d[at, 2], -1, 1 - 1e-12))
            value = w[at] * phase(towards) / (4 * math.pi)
            for i, level in enumerate(levels):
                deeper = z[at] >= level
                out.lu[i] += (value[deeper] * np.exp(-c * (z[at][deeper] - level))).sum()
            for j, way in enumerate(ways):
                angle = np.arccos(np.clip(d[at] @ way, -1, 1 - 1e-12))
                along_way = w[at] * phase(angle) / (4 * math.pi * -way[2])
                for i, level in enumerate(levels):
                    deeper = z[at] >= level
                    out.lu_view[i, j] += (
                        along_way[deeper] * np.exp(-c * (z[at][deeper] - level) / -way[2])
                    ).sum()
            psi = scatter(rng.random(at.size))
            turn = 2 * math.pi * rng.random(at.size)
            old = d[at]
            other = np.where(np.abs(old[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
            e1 = np.cross(old, other)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(old, e1)
            new = (
                old * np.cos(psi)[:, None]
                + (e1 * np.cos(turn)[:, None] + e2 * np.sin(turn)[:, None]) * np.sin(psi)[:, None]
            )
            d[at] = new / np.linalg.norm(new, axis=1, keepdims=True)
        keep = np.ones(len(z), bool)
        low = np.flatnonzero(w < least)
        lives = rng.random(low.size) < 0.2
        keep[low[~lives]] = False
        w[low[lives]] /= 0.2
        keep &= w > 0
        z, w, d, bounces = z[keep], w[keep], d[keep], bounces[keep]
    return out


def outside_share(
    a: float,
    b: float,
    phase,
    n: float,
    bottom_m: float,
    radii_m: list[float],
    photons: int,
    seed: np.random.SeedSequence,
) -> np.ndarray:
    """Followed backwards from a sensor straight above: of the light that comes from the bottom,
    the share that left it farther than each radius from the point under the sensor. The bottom
    is lit evenly (no patch shades the water), so it is the sideways spread alone."""
    rng = np.random.default_rng(seed)
    c, albedo = a + b, b / (a + b)
    scatter = _sampler(phase)
    w = np.ones(photons)
    r = np.zeros((photons, 3))
    d = np.tile([0.0, 0.0, 1.0], (photons, 1))
    total, outside = 0.0, np.zeros(len(radii_m))
    while len(w):
        mu = d[:, 2].copy()
        step = rng.exponential(1.0, len(w)) / c
        with np.errstate(divide="ignore"):
            to = np.where(mu > 0, (bottom_m - r[:, 2]) / mu, r[:, 2] / np.maximum(-mu, 1e-300))
        hit = step >= to
        r = r + d * np.minimum(step, to)[:, None]
        r[hit, 2] = np.where(mu[hit] > 0, bottom_m, 0.0)
        arrived = hit & (mu > 0)
        total += w[arrived].sum()
        far = np.hypot(r[arrived, 0], r[arrived, 1])
        outside += [w[arrived][far > radius].sum() for radius in radii_m]
        w[arrived] = 0.0
        at = np.flatnonzero(hit & (mu < 0))
        w[at] *= _from_below(-mu[at], n)
        d[at, 2] = -d[at, 2]
        at = np.flatnonzero(~hit)
        if at.size:
            w[at] *= albedo
            psi, turn = scatter(rng.random(at.size)), 2 * math.pi * rng.random(at.size)
            old = d[at]
            other = np.where(np.abs(old[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
            e1 = np.cross(old, other)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(old, e1)
            new = (
                old * np.cos(psi)[:, None]
                + (e1 * np.cos(turn)[:, None] + e2 * np.sin(turn)[:, None]) * np.sin(psi)[:, None]
            )
            d[at] = new / np.linalg.norm(new, axis=1, keepdims=True)
        keep = np.ones(len(w), bool)
        low = np.flatnonzero((w < 0.05) & (w > 0))
        lives = rng.random(low.size) < 0.2
        keep[low[~lives]] = False
        w[low[lives]] /= 0.2
        keep &= w > 0
        r, w, d = r[keep], w[keep], d[keep]
    return outside / total
