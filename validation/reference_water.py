"""A small backward photon Monte Carlo of flat water, used only to check ORSS (WP-8.4a).

It imports nothing of ``orss``: its value is that it shares no code with the water column, its
solver or its tables. Equations, units and what is left out:
``docs/science/physics/water-reference.md``.

Scene: a level surface (exact unpolarised Fresnel law, refraction both ways, total internal
reflection), homogeneous water, a level Lambertian bottom whose reflectance may vary in x and y,
the sun, and a uniform sky.

Frame: ``x`` towards the sun's azimuth, ``y`` across it, ``z`` the depth, positive downwards
(m). A *path* runs backwards, from the viewer into the water; its direction ``D`` is the way it
travels, so the light it carries travels along ``-D``. Radiances are per unit irradiance of the
sun on a plane normal to its beam in air (sr^-1), and per unit radiance of the sky
(dimensionless).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "SUN_RADIUS_DEG",
    "Bottom",
    "FournierForand",
    "Molecular",
    "Water",
    "beam_in_water",
    "estimate",
    "fresnel",
    "fresnel_from_below",
    "light_on_bottom",
    "trace",
    "uniform_bottom",
    "view_directions",
    "water_leaving",
]

FloatArray = NDArray[np.float64]
#: ``(x, y, path)``, each ``(n,)``: where paths meet the bottom, m, and which paths they are
#: (their index in ``origin_m``); gives the reflectances ``(n, K)`` of ``K`` bottoms at once
Bottom = Callable[[FloatArray, FloatArray, NDArray[np.int64]], FloatArray]

_PHOTONS_AT_ONCE = 100_000
#: a path whose weight falls below this is ended at random (Russian roulette)
_ROULETTE = 0.05
#: photons that :func:`trace` sends forwards from each sun for the light on the bottom
_FORWARD = 20_000
#: radius of the sun's disc for light scattered from it into a path, degrees (:func:`trace`)
SUN_RADIUS_DEG = 5.0


# -- the surface ------------------------------------------------------------------------------


def fresnel(cos_air: ArrayLike, n: float) -> FloatArray:
    """Reflectance of unpolarised light at a level surface seen from the air:

        r_s = (c - n c_t) / (c + n c_t),  r_p = (n c - c_t) / (n c + c_t),  F = (r_s^2 + r_p^2) / 2

    with ``c`` the cosine of the angle of incidence, ``c_t = sqrt(1 - (1 - c^2) / n^2)`` (Snell)
    and ``n`` the real refractive index of water relative to air (Born and Wolf, Principles of
    Optics, section 1.5). Valid for ``c`` in [0, 1] and ``n`` >= 1. Dimensionless.
    """
    c = np.asarray(cos_air, np.float64)
    ct = np.sqrt(1.0 - (1.0 - c * c) / n**2)
    r_s = (c - n * ct) / (c + n * ct)
    r_p = (n * c - ct) / (n * c + ct)
    out: FloatArray = 0.5 * (r_s * r_s + r_p * r_p)
    return out


def fresnel_from_below(cos_water: ArrayLike, n: float) -> FloatArray:
    """Reflectance of the surface seen from the water at the cosine ``cos_water`` of the angle
    of incidence: 1 beyond the critical angle (``n sin >= 1``), else that of the matching angle
    in air (Stokes' relations). Dimensionless."""
    m = np.asarray(cos_water, np.float64)
    square = 1.0 - n**2 * (1.0 - m * m)  # cos^2 of the angle in air
    cos_air = np.sqrt(np.maximum(square, 0.0))
    return np.where(square > 0, fresnel(cos_air, n), 1.0)


def beam_in_water(sun_zenith_deg: float, n: float) -> tuple[float, float, FloatArray]:
    """``(E, mu, S)`` of the sun just below the surface, per unit irradiance on a plane normal
    to the beam in air: the irradiance ``E`` on a plane normal to the refracted beam
    (dimensionless), the cosine ``mu`` of its zenith angle and the direction ``S`` in which it
    travels. Flux through a level surface is kept: ``E mu = (1 - F) cos(theta_s)``.
    ``sun_zenith_deg`` in [0, 90)."""
    theta = math.radians(sun_zenith_deg)
    cos_air, sin_water = math.cos(theta), math.sin(theta) / n
    mu = math.sqrt(1.0 - sin_water**2)
    irradiance = (1.0 - float(fresnel(cos_air, n))) * cos_air / mu
    return irradiance, mu, np.array([-sin_water, 0.0, mu])


# -- the phase functions -----------------------------------------------------------------------


@dataclass(frozen=True)
class Molecular:
    """``p(x) = (1 + f x^2) / (1 + f / 3)``, ``x`` the cosine of the scattering angle, mean 1
    over the sphere. ``f`` = 1 is Rayleigh's function; 0.835 goes with the scattering of water's
    molecules by Morel (1974), as ORSS uses it (ADR-0009, section 3)."""

    f: float = 0.835

    def value(self, cos_angle: FloatArray) -> FloatArray:
        out: FloatArray = (1.0 + self.f * cos_angle**2) / (1.0 + self.f / 3.0)
        return out

    def from_disc(self, cos_angle: FloatArray, radius_deg: float) -> FloatArray:
        """:meth:`value`: this function is too smooth for a disc of a few degrees to matter."""
        return self.value(cos_angle)

    def cumulative(self, cos_angle: ArrayLike) -> FloatArray:
        """The share of the scattering with cosine below ``cos_angle``."""
        x = np.asarray(cos_angle, np.float64)
        out: FloatArray = (x + 1.0 + self.f * (x**3 + 1.0) / 3.0) / (2.0 * (1.0 + self.f / 3.0))
        return out

    @cached_property
    def _table(self) -> tuple[FloatArray, FloatArray]:
        x = np.linspace(-1.0, 1.0, 20_001)
        return self.cumulative(x), x

    def sample(self, rng: np.random.Generator, size: int) -> FloatArray:
        """Cosines of ``size`` scattering angles."""
        out: FloatArray = np.interp(rng.random(size), *self._table)
        return out


@dataclass(frozen=True)
class FournierForand:
    """The phase function of particles of Fournier and Forand, ``p = 4 pi beta``:

        beta = [v (1 - d) - (1 - d^v) + (d (1 - d^v) - v (1 - d)) / sin^2(psi/2)]
               / (4 pi (1 - d)^2 d^v)
             + (1 - d180^v) (3 cos^2 psi - 1) / (16 pi (d180 - 1) d180^v)

    with ``v = (3 - mu) / 2``, ``d = 4 sin^2(psi/2) / (3 (n - 1)^2)`` and ``d180`` its value at
    180 degrees (Ocean Optics Web Book, "The Fournier-Forand phase function"; G. R. Fournier and
    J. L. Forand, Proc. SPIE 2258, 1994). ``n`` is the particles' index relative to water, in
    (1, 1.4], and ``mu`` the slope of their size distribution, in (3, 5). It diverges,
    integrably, at psi = 0.
    """

    n: float = 1.10
    mu: float = 3.5835

    def _delta(self, sin_half_sq: ArrayLike) -> FloatArray:
        out: FloatArray = 4.0 * np.asarray(sin_half_sq) / (3.0 * (self.n - 1.0) ** 2)
        return out

    def value(self, cos_angle: FloatArray) -> FloatArray:
        v = (3.0 - self.mu) / 2.0
        half = np.maximum((1.0 - cos_angle) / 2.0, 1e-24)
        d = self._delta(half)
        d = np.where(np.abs(d - 1.0) < 1e-5, 1.0 + 1e-5, d)  # a removable singularity
        d180 = float(self._delta(1.0))
        dv = d**v
        main = (v * (1 - d) - (1 - dv) + (d * (1 - dv) - v * (1 - d)) / half) / ((1 - d) ** 2 * dv)
        tail = (1 - d180**v) / (4 * (d180 - 1) * d180**v) * (3 * cos_angle**2 - 1)
        out: FloatArray = main + tail
        return out

    def cumulative_at_angle(self, angle_rad: ArrayLike) -> FloatArray:
        """The share of the scattering within ``angle_rad`` of forward: the integral of the
        formula above, ``[(1 - d^(v+1)) - (1 - d^v) sin^2(psi/2)] / ((1 - d) d^v)
        + (1 - d180^v) cos psi sin^2 psi / (8 (d180 - 1) d180^v)`` (checked against quadrature
        of the density in the tests)."""
        psi = np.asarray(angle_rad, np.float64)
        v = (3.0 - self.mu) / 2.0
        half = np.maximum(np.sin(psi / 2.0) ** 2, 1e-30)
        d = self._delta(half)
        d = np.where(np.abs(d - 1.0) < 1e-7, 1.0 + 1e-7, d)
        d180 = float(self._delta(1.0))
        main = ((1 - d ** (v + 1)) - (1 - d**v) * half) / ((1 - d) * d**v)
        tail = (1 - d180**v) / (8 * (d180 - 1) * d180**v) * np.cos(psi) * np.sin(psi) ** 2
        out: FloatArray = np.where(psi > 0, main + tail, 0.0)
        return out

    def from_disc(self, cos_angle: FloatArray, radius_deg: float) -> FloatArray:
        """The mean of :meth:`value` over a disc of angular radius ``radius_deg`` whose centre
        is at the scattering angle of cosine ``cos_angle``: what a source of that size sees.
        Radius 0 is the function itself."""
        if radius_deg == 0:
            return self.value(cos_angle)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        out: FloatArray = np.interp(angle, *self._disc(radius_deg))
        return out

    def _disc(self, radius_deg: float) -> tuple[FloatArray, FloatArray]:
        """The table of :meth:`from_disc`. A circle of angle ``t`` about forward lies within the
        disc for ``phi(t)`` radians on either side, so with ``C`` the cumulative share the
        integral of ``p`` over the disc is ``4 int phi dC``."""
        if radius_deg not in self._discs:
            radius = math.radians(radius_deg)
            centre = math.pi * np.linspace(0.0, 1.0, 3_001) ** 2
            means = np.empty_like(centre)
            for i, psi in enumerate(centre):
                # the circles wholly inside, then those that cross the rim
                inside = max(radius - psi, 0.0)
                low, high = abs(psi - radius), min(psi + radius, 2 * math.pi - psi - radius)
                edges = low + (max(high, low) - low) * np.linspace(0.0, 1.0, 801)
                middle = (edges[1:] + edges[:-1]) / 2
                across = np.sin(middle) * math.sin(psi)
                reach = (math.cos(radius) - np.cos(middle) * math.cos(psi)) / np.maximum(
                    across, 1e-300
                )
                half = np.arccos(np.clip(reach, -1.0, 1.0))
                total = math.pi * float(self.cumulative_at_angle(inside))
                total += float(half @ np.diff(self.cumulative_at_angle(edges)))
                # past the antipode the circles are wholly inside again
                if psi + radius > math.pi:
                    total += math.pi * (1.0 - float(self.cumulative_at_angle(high)))
                means[i] = 4.0 * total / (2.0 * math.pi * (1.0 - math.cos(radius)))
            self._discs[radius_deg] = (centre, means)
        return self._discs[radius_deg]

    @cached_property
    def _discs(self) -> dict[float, tuple[FloatArray, FloatArray]]:
        return {}

    @cached_property
    def _table(self) -> tuple[FloatArray, FloatArray]:
        psi = math.pi * np.linspace(0.0, 1.0, 200_001) ** 4
        return self.cumulative_at_angle(psi), psi

    def sample(self, rng: np.random.Generator, size: int) -> FloatArray:
        """Cosines of ``size`` scattering angles."""
        out: FloatArray = np.cos(np.interp(rng.random(size), *self._table))
        return out


Phase = Molecular | FournierForand


@dataclass(frozen=True)
class Water:
    """Homogeneous water under a level surface.

    Attributes:
        a_per_m: absorption coefficient, m^-1, >= 0.
        scatterers: ``(b in m^-1, phase function)`` of each thing that scatters.
        depth_m: depth of the bottom, m; ``inf`` for none.
        n: real refractive index of water relative to air.
    """

    a_per_m: float
    scatterers: tuple[tuple[float, Phase], ...] = ()
    depth_m: float = math.inf
    n: float = 1.34

    @property
    def b_per_m(self) -> float:
        return sum(b for b, _ in self.scatterers)


def uniform_bottom(*reflectances: float) -> Bottom:
    """Bottoms of one reflectance each, everywhere."""
    values = np.array(reflectances, np.float64)

    def bottom(x: FloatArray, y: FloatArray, path: NDArray[np.int64]) -> FloatArray:
        return np.broadcast_to(values, (len(x), len(values)))

    return bottom


# -- the paths ---------------------------------------------------------------------------------


def _scatter(water: Water, heading: FloatArray, rng: np.random.Generator) -> FloatArray:
    """The directions after one scattering each: which thing scatters by its share of ``b``."""
    count = len(heading)
    shares = np.cumsum([s for s, _ in water.scatterers]) / water.b_per_m
    which = np.minimum(
        np.searchsorted(shares, rng.random(count), side="right"), len(water.scatterers) - 1
    )
    cos = np.empty(count)
    for index, (_, phase) in enumerate(water.scatterers):
        chosen = which == index
        cos[chosen] = phase.sample(rng, int(chosen.sum()))
    return _turn(heading, cos, 2.0 * math.pi * rng.random(count))


def _turn(direction: FloatArray, cos: FloatArray, azimuth: FloatArray) -> FloatArray:
    """``direction`` (n, 3) turned by the scattering angle of cosine ``cos`` about itself."""
    sin = np.sqrt(np.maximum(1.0 - cos * cos, 0.0))
    # two unit vectors at right angles to the direction
    helper = np.zeros_like(direction)
    steep = np.abs(direction[:, 2]) > 0.9
    helper[steep, 0] = 1.0
    helper[~steep, 2] = 1.0
    first = np.cross(helper, direction)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(direction, first)
    out: FloatArray = cos[:, None] * direction + sin[:, None] * (
        np.cos(azimuth)[:, None] * first + np.sin(azimuth)[:, None] * second
    )
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def trace(
    water: Water,
    sun_zenith_deg: Sequence[float],
    origin_m: ArrayLike,
    direction: ArrayLike,
    rng: np.random.Generator,
    bottom: Bottom | None = None,
    sun_radius_deg: float = SUN_RADIUS_DEG,
) -> FloatArray:
    """One sample for each path of the radiance that arrives at ``origin_m`` ``(n, 3)`` (in
    the water, z downwards, m) against ``direction`` ``(n, 3)`` (unit, the way the path goes).

    Returns ``(n, S + 1, K)``: for each of the ``S`` suns, per unit irradiance on a plane
    normal to the beam in air (sr^-1), and last for a uniform sky of radiance 1; for each of the
    ``K`` bottoms of ``bottom`` (one black bottom when None). The sun's direct beam itself is
    not part of it: only light that the water, the bottom or the surface has turned.

    The sun's light is split by whether it has touched the bottom. **Until a path first meets
    the bottom**, every straight piece of it gives, for each sun, the light scattered once into
    it: a point is drawn on it from ``c exp(-c t)``, ``c = a + b``, and weighted by
    ``(1 - exp(-c l)) b / c``. **At every meeting with the bottom** the path takes the sunlight
    that arrives there for the first time, ``E_b`` of :func:`light_on_bottom`, which is traced
    forwards from the sun: backwards, the light scattered far forward on its way down would be
    found by chance only. The path itself scatters after a length drawn from ``b exp(-b s)``
    and is weighted by ``exp(-a s)``. The bottom turns it into a cosine-weighted direction; the
    surface lets the sky in and reflects it with the weight ``R``.

    **The sun's size.** The function of Fournier and Forand rises without bound towards
    forward, so the light of a sun of no size scattered into a path has no finite variance.
    For that light (only there) the sun is therefore a disc of radius
    ``sun_radius_deg`` in the water: the phase function is replaced by its mean over that disc.
    That changes the radiance by about its second derivative with the sun's angle times
    ``radius^2 / 8``; the tests show radii of 2.5 and 10 degrees to agree with 5.
    """
    n_water, depth, a, b = water.n, water.depth_m, water.a_per_m, water.b_per_m
    c = a + b
    position = np.array(origin_m, np.float64).reshape(-1, 3).copy()
    heading = np.array(direction, np.float64).reshape(-1, 3).copy()
    count = len(position)
    suns = [beam_in_water(theta, n_water) for theta in sun_zenith_deg]
    first = np.zeros(1, np.int64)
    patterns = 1 if bottom is None else bottom(position[:1, 0], position[:1, 1], first).shape[1]
    out = np.zeros((count, len(suns) + 1, patterns))
    alive = np.arange(count)
    weight = np.ones(count)
    tint = np.ones((count, patterns))  # what each bottom has left of the path so far
    on_bottom = [
        light_on_bottom(water, theta, rng, min(count, _FORWARD)) if bottom is not None else 0.0
        for theta in sun_zenith_deg
    ]
    touched = np.zeros(count, bool)  # whether the path has met the bottom

    for _ in range(100_000):
        if not alive.size:
            return out
        size = alive.size
        z, down = position[:, 2], heading[:, 2].copy()  # a turn must not count twice
        with np.errstate(divide="ignore", invalid="ignore"):
            length = np.where(down > 0, (depth - z) / down, np.where(down < 0, -z / down, np.inf))
        length = np.maximum(length, 0.0)

        if b > 0:
            # the sun's light scattered once into this piece of the path
            within = -np.expm1(-c * length)
            at = -np.log1p(-rng.random(size) * within) / c
            depth_at = z + down * at
            for i, (irradiance, mu, sun) in enumerate(suns):
                cos = -(heading @ sun)
                turned = (
                    sum(s * phase.from_disc(cos, sun_radius_deg) for s, phase in water.scatterers)
                    / b
                )
                light = weight * within * (b / c) * turned / (4.0 * math.pi) * irradiance
                light = np.where(touched, 0.0, light)
                out[alive, i] += (light * np.exp(-c * depth_at / mu))[:, None] * tint
            free = rng.exponential(1.0 / b, size)
        else:
            free = np.full(size, np.inf)

        collides = free < length
        step = np.where(collides, free, length)
        # a path that goes on for ever is lost
        lost = ~np.isfinite(step)
        step = np.where(lost, 0.0, step)
        position = position + heading * step[:, None]
        weight = np.where(lost, 0.0, weight * np.exp(-a * step))

        floor = ~collides & ~lost & (down > 0)
        if floor.any():
            position[floor, 2] = depth
            if bottom is None:
                weight[floor] = 0.0
            else:
                rho = bottom(position[floor, 0], position[floor, 1], alive[floor])
                tint[floor] *= rho
                k = int(floor.sum())
                touched[floor] = True
                for i, arriving in enumerate(on_bottom):
                    lit = weight[floor] * arriving / math.pi
                    out[alive[floor], i] += lit[:, None] * tint[floor]
                radial = np.sqrt(rng.random(k))
                azimuth = 2.0 * math.pi * rng.random(k)
                heading[floor, 0] = radial * np.cos(azimuth)
                heading[floor, 1] = radial * np.sin(azimuth)
                heading[floor, 2] = -np.sqrt(1.0 - radial**2)

        roof = ~collides & ~lost & (down < 0)
        if roof.any():
            position[roof, 2] = 0.0
            reflected = fresnel_from_below(-down[roof], n_water)
            sky = weight[roof] * (1.0 - reflected) * n_water**2
            out[alive[roof], len(suns)] += sky[:, None] * tint[roof]
            weight[roof] *= reflected
            heading[roof, 2] = -heading[roof, 2]

        if collides.any():
            heading[collides] = _scatter(water, heading[collides], rng)

        strength = weight * tint.max(axis=1)
        low = strength < _ROULETTE
        survives = ~low | (rng.random(size) * _ROULETTE < strength)
        boost = np.where(low & survives, _ROULETTE / np.maximum(strength, 1e-300), 1.0)
        weight = weight * boost
        keep = survives & (strength > 0)
        alive, position, heading = alive[keep], position[keep], heading[keep]
        weight, tint, touched = weight[keep], tint[keep], touched[keep]
    raise RuntimeError("paths did not end: the water traps light for ever")


# -- the sun's light on the bottom ---------------------------------------------------------------


def light_on_bottom(
    water: Water, sun_zenith_deg: float, rng: np.random.Generator, photons: int
) -> float:
    """The irradiance on the level bottom of sunlight that has not touched the bottom before,
    per unit irradiance on a plane normal to the beam in air (dimensionless).

    The unscattered beam is exact, ``(1 - F) cos(theta_s) exp(-c d / mu)``. The rest is followed
    **forwards** from the sun by ``photons`` photons, each made to scatter once on the way down
    (weight ``(1 - exp(-c d / mu)) b / c``), then free: absorbed by the weight ``exp(-a s)``,
    reflected by the underside with the weight ``R``, and counted where it meets the bottom.
    The water is level and endless, so this is the same everywhere on the bottom. ``d`` must be
    finite."""
    n_water, depth, a, b = water.n, water.depth_m, water.a_per_m, water.b_per_m
    c = a + b
    irradiance, mu, sun = beam_in_water(sun_zenith_deg, n_water)
    level = irradiance * mu
    out = level * math.exp(-c * depth / mu)
    if b == 0 or photons == 0:
        return out
    within = -math.expm1(-c * depth / mu)
    z = mu * -np.log1p(-rng.random(photons) * within) / c
    weight = np.full(photons, level * within * b / c)
    heading = np.broadcast_to(sun, (photons, 3)).copy()
    heading = _scatter(water, heading, rng)
    total = 0.0
    for _ in range(100_000):
        if not weight.size:
            return out + total / photons
        down = heading[:, 2].copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            length = np.where(down > 0, (depth - z) / down, np.where(down < 0, -z / down, np.inf))
        length = np.maximum(length, 0.0)
        free = rng.exponential(1.0 / b, weight.size)
        collides = free < length
        step = np.where(collides, free, length)
        step = np.where(np.isfinite(step), step, 0.0)
        z = z + down * step
        weight = weight * np.exp(-a * step)
        floor = ~collides & (down > 0)
        total += float(weight[floor].sum())
        weight[floor] = 0.0
        roof = ~collides & (down < 0)
        z[roof] = 0.0
        weight[roof] *= fresnel_from_below(-down[roof], n_water)
        heading[roof, 2] = -heading[roof, 2]
        if collides.any():
            heading[collides] = _scatter(water, heading[collides], rng)
        scale = level * _ROULETTE
        low = weight < scale
        survives = ~low | (rng.random(weight.size) * scale < weight)
        weight = np.where(low & survives & (weight > 0), scale, weight)
        keep = survives & (weight > 0)
        z, heading, weight = z[keep], heading[keep], weight[keep]
    raise RuntimeError("photons did not end: the water traps light for ever")


# -- above the surface -------------------------------------------------------------------------


def view_directions(
    view_zenith_deg: float, view_azimuth_deg: float, n: float
) -> tuple[FloatArray, float]:
    """``(D, T)`` of a view from above: the direction in the water of the path from the viewer
    (z downwards), and ``T = (1 - F) / n^2``, what a radiance below the surface keeps on its way
    out. ``view_azimuth_deg`` is that of the viewer from the sun's azimuth: 0 is the sun's side.
    Zenith angle in [0, 90) degrees."""
    theta, phi = math.radians(view_zenith_deg), math.radians(view_azimuth_deg)
    sin = math.sin(theta) / n
    heading = np.array([-sin * math.cos(phi), -sin * math.sin(phi), math.sqrt(1.0 - sin**2)])
    transmission = (1.0 - float(fresnel(math.cos(theta), n))) / n**2
    return heading, transmission


def estimate(
    batch: Callable[[np.random.Generator], FloatArray],
    seed: np.random.SeedSequence,
    batches: int = 16,
) -> tuple[FloatArray, FloatArray]:
    """``(mean, standard error)`` of ``batch`` over independent batches, seeded by the
    children of ``seed``."""
    values = np.array([batch(np.random.default_rng(child)) for child in seed.spawn(batches)])
    return values.mean(axis=0), values.std(axis=0, ddof=1) / math.sqrt(batches)


def water_leaving(
    water: Water,
    sun_zenith_deg: Sequence[float],
    view_zenith_deg: float,
    view_azimuth_deg: float,
    photons: int,
    seed: np.random.SeedSequence,
    bottom: Bottom | None = None,
    entry_m: ArrayLike = (0.0, 0.0),
    batches: int = 16,
    sun_radius_deg: float = SUN_RADIUS_DEG,
) -> tuple[FloatArray, FloatArray]:
    """``(factor, standard error)``, each ``(S + 1, K)``: the water-leaving radiance factor
    ``pi L_w / E_d`` of the view that enters the surface at ``entry_m`` ``(x, y)``.

    ``E_d`` is the irradiance on the level surface from the source in question: each of the
    ``S`` suns (``cos(theta_s)`` of a unit beam), and last the uniform sky (``pi``). The light
    that the surface itself reflects is not in it. ``photons`` paths in all, in ``batches``
    independent batches. The ``path`` that ``bottom`` is told counts from 0 in every call of
    :func:`trace`, at most 100 000 of them."""
    heading, transmission = view_directions(view_zenith_deg, view_azimuth_deg, water.n)
    per_batch = max(1, photons // batches)
    irradiance = [math.cos(math.radians(t)) for t in sun_zenith_deg] + [math.pi]
    scale = math.pi * transmission / np.array(irradiance)

    def batch(rng: np.random.Generator) -> FloatArray:
        total: FloatArray | float = 0.0
        for start in range(0, per_batch, _PHOTONS_AT_ONCE):
            size = min(_PHOTONS_AT_ONCE, per_batch - start)
            origin = np.zeros((size, 3))
            origin[:, :2] = entry_m
            values = trace(
                water,
                sun_zenith_deg,
                origin,
                np.broadcast_to(heading, (size, 3)),
                rng,
                bottom,
                sun_radius_deg,
            )
            total = total + values.sum(axis=0)
        return np.asarray(total / per_batch * scale[:, None], np.float64)

    return estimate(batch, seed, batches)
