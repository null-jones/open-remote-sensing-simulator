"""A small backward Monte Carlo of the light seen straight down over a tilted bed: the oracle
of the tilted bottom (WP-8.9a). It shares no code with ``orss``; its Fresnel law and phase
functions are those of :mod:`tests.render.water_mc`.

``z`` is the depth, positive downwards, ``x`` horizontal towards the sun. The bed is the plane
``z = depth + rise x`` without end: ``rise`` above 0 gets deeper towards the sun, so it faces the
sun. Walks start at the surface above ``x = 0`` going straight down; each scattering and each
touch of the bed is lit directly by the sun's beam. Per unit irradiance on a plane normal to the
sun's beam in air.

For the light scattered into a walk from the sun, the phase function within ``CAP_RAD`` of the
forward direction is its mean there (the same light, spread evenly): the peak of particles would
give rare, huge contributions. The walk itself samples the uncut function. At 10 degrees the
radiance differed from that at 3 degrees by 0.4 %, within the noise of 0.7 %.
"""

from __future__ import annotations

import math

import numpy as np
from tests.render.water_mc import _from_below, _sampler

CAP_RAD = math.radians(10.0)


def _capped(phase):
    psi = CAP_RAD * np.linspace(0, 1, 20_001) ** 4
    mid = (psi[1:] + psi[:-1]) / 2
    inside = float(np.sum(phase(mid) * np.sin(mid) * np.diff(psi))) / (1 - math.cos(CAP_RAD))
    return lambda angle: np.where(angle < CAP_RAD, inside, phase(np.maximum(angle, CAP_RAD)))


def _fresnel_in(cos_air: float, n: float) -> float:
    """Unpolarised reflectance of the surface seen from the air."""
    cos_water = math.sqrt(1 - (1 - cos_air**2) / n**2)
    s = (cos_air - n * cos_water) / (cos_air + n * cos_water)
    p = (n * cos_air - cos_water) / (n * cos_air + cos_water)
    return 0.5 * (s * s + p * p)


def radiance(
    a: float,
    b: float,
    phase,
    sun_deg: float,
    n: float,
    depth_m: float,
    rise: float,
    rho: float,
    walks: int,
    batches: int,
    seed: np.random.SeedSequence,
) -> tuple[float, float]:
    """``(mean, standard error)`` of the radiance leaving straight up, from ``batches``
    independent batches of ``walks`` walks."""
    results = [
        _batch(a, b, phase, sun_deg, n, depth_m, rise, rho, walks, child)
        for child in seed.spawn(batches)
    ]
    return float(np.mean(results)), float(np.std(results, ddof=1) / math.sqrt(batches))


def _batch(a, b, phase, sun_deg, n, depth_m, rise, rho, walks, seed) -> float:
    rng = np.random.default_rng(seed)
    c, albedo = a + b, b / (a + b)
    cos_air = math.cos(math.radians(sun_deg))
    cos_sun = math.sqrt(1 - (1 - cos_air**2) / n**2)
    #: towards the sun, in the water
    up = np.array([math.sqrt(1 - cos_sun**2), 0.0, -cos_sun])
    beam = (1 - _fresnel_in(cos_air, n)) * cos_air / cos_sun  # irradiance across it
    normal = np.array([rise, 0.0, -1.0]) / math.hypot(1.0, rise)  # out of the bed
    side = np.array([1.0, 0.0, rise]) / math.hypot(1.0, rise)  # along it
    across = np.array([0.0, 1.0, 0.0])
    on_bed = beam * max(float(normal @ up), 0.0)
    scatter = _sampler(phase) if b > 0 else None
    seen = _capped(phase)
    out = (1 - _fresnel_in(1.0, n)) / n**2
    w = np.ones(walks) / walks
    at = np.zeros((walks, 3))
    d = np.tile([0.0, 0.0, 1.0], (walks, 1))
    total = 0.0
    while len(w):
        step = rng.exponential(1.0, len(w)) / c
        closing = d[:, 2] - rise * d[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            bed = np.where(closing > 0, (depth_m + rise * at[:, 0] - at[:, 2]) / closing, np.inf)
            top = np.where(d[:, 2] < 0, at[:, 2] / -d[:, 2], np.inf)
        reach = np.minimum(step, np.minimum(bed, top))
        at = at + d * reach[:, None]
        hits = np.flatnonzero((bed <= step) & (bed <= top))
        if hits.size:
            total += float(np.sum(w[hits] * np.exp(-c * at[hits, 2] / cos_sun))) * (
                rho / math.pi * on_bed
            )
            w[hits] *= rho
            u, turn = rng.random(hits.size), 2 * math.pi * rng.random(hits.size)
            sin = np.sqrt(1 - u)
            d[hits] = (
                np.sqrt(u)[:, None] * normal
                + (sin * np.cos(turn))[:, None] * side
                + (sin * np.sin(turn))[:, None] * across
            )
        tops = np.flatnonzero((top <= step) & (top < bed))
        if tops.size:
            w[tops] *= _from_below(-d[tops, 2], n)
            d[tops, 2] = -d[tops, 2]
        inside = np.flatnonzero((step < bed) & (step < top))
        if inside.size:
            w[inside] *= albedo
            old = d[inside]
            angle = np.arccos(np.clip(old @ up, -1, 1 - 1e-12))
            value = w[inside] * seen(angle) / (4 * math.pi)
            total += float(np.sum(value * np.exp(-c * at[inside, 2] / cos_sun))) * beam
            psi = scatter(rng.random(inside.size))
            turn = 2 * math.pi * rng.random(inside.size)
            other = np.where(np.abs(old[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
            e1 = np.cross(old, other)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(old, e1)
            new = (
                old * np.cos(psi)[:, None]
                + (e1 * np.cos(turn)[:, None] + e2 * np.sin(turn)[:, None]) * np.sin(psi)[:, None]
            )
            d[inside] = new / np.linalg.norm(new, axis=1, keepdims=True)
        keep = np.ones(len(w), bool)
        low = np.flatnonzero(w < 0.05 / walks)
        lives = rng.random(low.size) < 0.2
        keep[low[~lives]] = False
        w[low[lives]] /= 0.2
        keep &= w > 0
        w, at, d = w[keep], at[keep], d[keep]
    return total * out
