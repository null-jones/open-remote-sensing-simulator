"""A small backward photon Monte Carlo of flat water beside an upright wall (WP-8.9a).

Used only to check ORSS. It imports nothing of ``orss``: the surface, the phase functions and
the turning of a path come from :mod:`validation.reference_water`, which shares no code with
the product either.

**What its agreement with another walk is worth.** The scientific review of WP-8.9a wrote its
own Monte Carlo of the same scene and the two agree, but they are built the same way (a
backward walk with the same phase functions, the same next-event estimate of the sun), so their
agreement is weak evidence: a shared mistake of method would show in neither. Independent of
both are the furnace (a white box of water that takes nothing, under a uniform sky, gives 1) and
the closed form without scattering (``tests/render/test_water_closed_form.py``).

Scene: a level surface (exact unpolarised Fresnel law, refraction both ways, total internal
reflection), homogeneous water on the side ``x > 0`` of an upright Lambertian wall at
``x = 0``, a level Lambertian bed at depth ``D``, the sun, and a uniform sky. The wall and the
bed go on for ever. There is nothing else, unless ``far_wall_m`` puts a second wall like the
first opposite it: no object, no bank above the water.

Frame: ``x`` out of the wall into the water, ``y`` along it, ``z`` the depth, positive
downwards (m). A path runs backwards, from the viewer into the water. The viewer looks in the
plane normal to the wall, towards it. Radiances are those leaving the surface towards the
viewer, per unit irradiance of the sun on a plane normal to its beam in air (sr^-1), and per
unit radiance of the sky (dimensionless); the mirrored sky is not part of them.

At every meeting with the wall or the bed the path takes the sun that reaches the point (the
beam, refracted, not past the wall) and goes on in a direction drawn from the cosine law; at
every scattering it takes the sun scattered once into it, with the phase function averaged over
a disc of 5 degrees; at the surface it takes the sky through it and goes on by total or partial
reflection. Paths of little weight end by Russian roulette.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from validation.reference_water import (
    FournierForand,
    Molecular,
    _turn,
    fresnel,
    fresnel_from_below,
)

__all__ = ["WallScene", "estimate", "trace"]

FloatArray = NDArray[np.float64]
Phase = FournierForand | Molecular

_ROULETTE = 0.05
#: how far off the wall the sun's ray from a point on it starts, m
_OFF_WALL_M = 1e-9


@dataclass(frozen=True)
class WallScene:
    """Water beside a wall.

    Attributes:
        a_per_m: absorption coefficients, m^-1, >= 0: one radiance for each, from one set of
            paths.
        depth_m: of the level bed, m.
        wall_reflectance: of the wall, 0 to 1.
        bed_reflectance: of the bed, 0 to 1.
        b_per_m: scattering coefficient, m^-1, >= 0.
        phase: its phase function.
        n: real refractive index of water relative to air.
        far_wall_m: ``x`` of a second wall of the same reflectance, facing the first, m;
            None: there is none.
    """

    a_per_m: tuple[float, ...]
    depth_m: float
    wall_reflectance: float
    bed_reflectance: float
    b_per_m: float = 0.0
    phase: Phase = field(default_factory=FournierForand)
    n: float = 1.34
    far_wall_m: float | None = None


def trace(
    scene: WallScene,
    sun_zenith_deg: float,
    sun_azimuth_deg: float,
    wall_point_m: float,
    view_deg: float,
    walks: int,
    rng: np.random.Generator,
    *,
    far_x_m: float | None = None,
) -> FloatArray:
    """``(walks, 2, K)``: one sample of each walk of the radiance under the sun and under the
    sky, seen at ``view_deg`` (zenith angle in air, towards the wall).

    ``sun_azimuth_deg`` is the angle between the wall's normal (into the water) and the
    horizontal direction towards the sun: 0 the wall faces the sun, 180 it is turned away. The
    line of sight meets the wall ``wall_point_m`` below the surface, unless scattering or the
    bed takes the path elsewhere first. With ``far_x_m`` the line of sight enters the water
    that far from the wall instead, to check against water without one.
    """
    n = scene.n
    a = np.asarray(scene.a_per_m, np.float64)
    b, depth = scene.b_per_m, scene.depth_m
    theta = math.radians(sun_zenith_deg)
    sine = math.sin(theta) / n
    mu = math.sqrt(1.0 - sine * sine)
    beam = (1.0 - float(fresnel(math.cos(theta), n))) * math.cos(theta) / mu
    azimuth = math.radians(sun_azimuth_deg)
    sun = np.array([sine * math.cos(azimuth), sine * math.sin(azimuth), -mu])  # towards it
    lean = sun[0] / mu  # how far the way to the sun goes out from the wall per metre risen

    view = math.radians(view_deg)
    down_sine = math.sin(view) / n
    down_cos = math.sqrt(1.0 - down_sine**2)
    out_of_water = (1.0 - float(fresnel(math.cos(view), n))) / n**2

    position = np.zeros((walks, 3))
    position[:, 0] = wall_point_m * down_sine / down_cos if far_x_m is None else far_x_m
    heading = np.tile([-down_sine, 0.0, down_cos], (walks, 1))
    weight = np.ones((walks, len(a)))
    alive = np.arange(walks)
    out = np.zeros((walks, 2, len(a)))

    far = math.inf if scene.far_wall_m is None else scene.far_wall_m

    def direct(at: FloatArray) -> FloatArray:
        top = at[:, 0] + lean * at[:, 2]  # x where the way up meets the surface
        lit = (top >= 0) & (top <= far)  # not past a wall on the way up
        return np.asarray(beam * lit[:, None] * np.exp(-np.outer(at[:, 2], (a + b) / mu)))

    surfaces = (  # which, its normal into the water, its axis, its place, its reflectance
        (1, (0.0, 0.0, -1.0), 2, depth, scene.bed_reflectance),
        (3, (1.0, 0.0, 0.0), 0, 0.0, scene.wall_reflectance),
        (4, (-1.0, 0.0, 0.0), 0, far, scene.wall_reflectance),
    )
    while alive.size:
        count = alive.size
        with np.errstate(divide="ignore", invalid="ignore"):
            to_bed = np.where(heading[:, 2] > 0, (depth - position[:, 2]) / heading[:, 2], np.inf)
            to_top = np.where(heading[:, 2] < 0, -position[:, 2] / heading[:, 2], np.inf)
            to_wall = np.where(heading[:, 0] < 0, -position[:, 0] / heading[:, 0], np.inf)
            to_far = np.where(heading[:, 0] > 0, (far - position[:, 0]) / heading[:, 0], np.inf)
        free = rng.exponential(1.0 / b, count) if b > 0 else np.full(count, np.inf)
        lengths = np.stack([free, to_bed, to_top, to_wall, to_far])
        event = lengths.argmin(axis=0)
        length = np.maximum(lengths.min(axis=0), 0.0)
        lost = ~np.isfinite(length)
        length[lost] = 0.0
        position += heading * length[:, None]
        weight *= np.exp(-np.outer(length, a))
        weight[lost] = 0.0

        for which, normal, axis, place, reflectance in surfaces:
            at = np.flatnonzero((event == which) & ~lost)
            if not at.size:
                continue
            position[at, axis] = place
            weight[at] *= reflectance
            cosine = float(np.dot(normal, sun))
            if cosine > 0:
                point = position[at].copy()
                if axis == 0:
                    point[:, 0] += normal[0] * _OFF_WALL_M
                out[alive[at], 0] += weight[at] * direct(point) * cosine / math.pi
            radius = np.sqrt(rng.random(at.size))
            turn = 2.0 * math.pi * rng.random(at.size)
            others = [k for k in range(3) if k != axis]
            heading[at[:, None], others] = np.stack(
                [radius * np.cos(turn), radius * np.sin(turn)], axis=1
            )
            heading[at, axis] = normal[axis] * np.sqrt(1.0 - radius * radius)

        at = np.flatnonzero((event == 2) & ~lost)
        if at.size:
            position[at, 2] = 0.0
            back = np.atleast_1d(fresnel_from_below(-heading[at, 2], n))
            out[alive[at], 1] += weight[at] * ((1.0 - back) * n**2)[:, None]
            weight[at] *= back[:, None]
            heading[at, 2] *= -1.0

        at = np.flatnonzero((event == 0) & ~lost)
        if at.size:
            cosine = heading[at] @ sun
            phase = scene.phase.from_disc(cosine, 5.0) / (4.0 * math.pi)
            out[alive[at], 0] += weight[at] * direct(position[at]) * phase[:, None]
            heading[at] = _turn(
                heading[at],
                scene.phase.sample(rng, at.size),
                2.0 * math.pi * rng.random(at.size),
            )

        largest = weight.max(axis=1)
        low = largest < _ROULETTE
        survives = ~low | (rng.random(count) * _ROULETTE < largest)
        boost = _ROULETTE / np.maximum(largest, 1e-300)
        weight = np.where((low & survives)[:, None], weight * boost[:, None], weight)
        keep = survives & (largest > 0)
        position, heading = position[keep], heading[keep]
        weight, alive = weight[keep], alive[keep]
    return out * out_of_water


def estimate(
    scene: WallScene,
    sun_zenith_deg: float,
    sun_azimuth_deg: float,
    wall_point_m: float,
    view_deg: float,
    *,
    seed: int,
    walks: int = 20_000,
    batches: int = 8,
    far_x_m: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """``(mean, standard error)``, each ``(2, K)`` (sun, sky), of :func:`trace` over
    ``batches`` independent runs of ``walks`` walks each, seeded by ``SeedSequence(seed)``."""
    runs = np.array(
        [
            trace(
                scene,
                sun_zenith_deg,
                sun_azimuth_deg,
                wall_point_m,
                view_deg,
                walks,
                np.random.default_rng(child),
                far_x_m=far_x_m,
            ).mean(axis=0)
            for child in np.random.SeedSequence(seed).spawn(batches)
        ]
    )
    return runs.mean(axis=0), runs.std(axis=0, ddof=1) / math.sqrt(batches)
