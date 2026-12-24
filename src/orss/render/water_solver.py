"""The water column of water that scatters: adding and doubling (ADR-0009, section 1.3; WP-8.1b).

A homogeneous slab of thickness ``d`` over a black bottom, under a flat surface, solved for the
radiance in discrete directions and Fourier modes of azimuth; a slab of twice the thickness is
two of it (van de Hulst's doubling), so one chain gives every depth ``d0 2^k``. The forward
peak of the phase function is cut off by delta-M scaling (Wiscombe 1977) and the single
scattering of the cut solution is replaced by the exact one (the TMS correction of Nakajima and
Tanaka 1988, restated). Equations: ``docs/science/physics/water.md``.

Everything is per unit irradiance on a plane normal to the sun's beam in air, or per unit
radiance of a uniform sky. Azimuths are measured from the direction in which the sunlight
travels, so a radiance is ``L = sum_m (2 - delta_m0) L_m cos(m phi)``.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError
from orss.render.fresnel import fresnel_reflectance
from orss.render.water_column import (
    DEPTH_NODES_M,
    RADIAL_NODES,
    REFRACTION_INDEX,
    SKY,
    SUN,
    Column,
    WaterOptics,
    absorbing_column,
    mirrored_weights,
    refracted_cos,
)
from orss.render.water_phase import PhaseFunction, legendre_moments

__all__ = [
    "ALONG_NODES",
    "SolverSettings",
    "scattering_column",
    "underwater_fields",
    "water_column",
]

FloatArray = NDArray[np.float64]

#: direction nodes of the path light under the sun: along the sun's plane (positive towards the
#: sun), by :data:`~orss.render.water_column.RADIAL_NODES` across it
ALONG_NODES: FloatArray = np.linspace(-1.4, 1.4, 29)
#: scattering albedo below which a wavelength is left to the absorbing closed form
_LEAST_ALBEDO = 1e-4
_SKY_POINTS = 32
_PHASE_GRID = 201
_AZIMUTHS = 360
#: wavelengths solved at a time, so that the solver's memory does not grow with their number
_WAVELENGTHS = 64
#: Wavelengths are solved in classes of extinction ``a + b``, each a factor of
#: ``2**_CLASS`` wide, and doubled as often as the class's upper end needs: a block that held
#: clear and opaque water would start the clear ones from a layer so thin that digits are lost
_CLASS = 4
#: most threads that solve blocks at a time
_THREADS = 4


@dataclass(frozen=True)
class SolverSettings:
    """How finely the slab is resolved; the defaults are justified in ``water.md``.

    Attributes:
        nodes: quadrature directions in each hemisphere, even: half of them within the critical
            angle. Also the number of Legendre moments of the phase function that are kept.
        modes: Fourier modes of azimuth.
        thin_tau: the largest optical thickness at which doubling starts.
    """

    nodes: int = 16
    modes: int = 8
    thin_tau: float = 1e-8

    def __post_init__(self) -> None:
        if self.nodes < 4 or self.nodes % 2 or not 1 <= self.modes <= self.nodes:
            raise RenderError("solver: nodes must be even and >= 4, modes from 1 to nodes")
        if not 0 < self.thin_tau <= 1e-2:
            raise RenderError("solver: thin_tau must be in (0, 0.01]")


@dataclass
class _Slab:
    """Operators and sources of a homogeneous slab over nothing.

    Rows are all directions ``(M = quadrature N + views)``, columns the quadrature; ``r`` and
    ``t`` (without the unscattered light ``e``) are ``(modes, W, M, N)``, the sun's sources up
    at the top ``qu`` and down at the bottom ``qd`` ``(modes, W, M)``. The same from below.
    """

    r: FloatArray
    t: FloatArray
    qu: FloatArray
    qd: FloatArray
    e: FloatArray  # (W, M)
    e0: FloatArray  # (W,), of the sun's beam

    def double(self) -> _Slab:
        """Two of this slab, one above the other."""
        n = self.r.shape[-1]
        r_q, r_v = self.r[..., :n, :], self.r[..., n:, :]
        t_q, t_v = self.t[..., :n, :], self.t[..., n:, :]
        e_q, e_v = self.e[:, :n], self.e[:, n:]
        e0 = self.e0[None, :, None]
        full = t_q + e_q[:, :, None] * np.eye(n)
        source = (self.qd[..., :n] + e0 * _times(r_q, self.qu[..., :n]))[..., None]
        solved = np.linalg.solve(np.eye(n) - r_q @ r_q, np.concatenate([full, source], axis=-1))
        down, down_q = solved[..., :n], solved[..., n]  # at the interface
        up = r_q @ down
        up_q = _times(r_q, down_q) + e0[..., :] * self.qu[..., :n]
        down_v = t_v + r_v @ up
        r = np.concatenate(
            [r_q + full @ up, r_v + t_v @ up + e_v[:, :, None] * (r_v @ down)], axis=-2
        )
        t = np.concatenate(
            [
                e_q[:, :, None] * t_q + t_q @ full + full @ (r_q @ up),
                t_v @ down + e_v[:, :, None] * down_v,
            ],
            axis=-2,
        )
        up_view = _times(r_v, down_q) + e0 * self.qu[..., n:]
        down_view = self.qd[..., n:] + _times(r_v, up_q)
        qu = np.concatenate(
            [
                self.qu[..., :n] + _times(full, up_q),
                self.qu[..., n:] + _times(t_v, up_q) + e_v * up_view,
            ],
            axis=-1,
        )
        qd = np.concatenate(
            [
                e0 * self.qd[..., :n] + _times(full, down_q),
                e0 * self.qd[..., n:] + _times(t_v, down_q) + e_v * down_view,
            ],
            axis=-1,
        )
        return _Slab(r, t, qu, qd, self.e**2, self.e0**2)


def _times(matrix: FloatArray, vector: FloatArray) -> FloatArray:
    out: FloatArray = (matrix @ vector[..., None])[..., 0]
    return out


def _legendre(mu: FloatArray, order: int, count: int) -> FloatArray:
    """``(..., count)``: ``sqrt((l-m)!/(l+m)!) P_l^m(mu)`` for ``l < count``; 0 below ``m``."""
    out = np.zeros((*mu.shape, count))
    if order >= count:
        return out
    value = np.ones_like(mu)
    sin = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    for k in range(1, order + 1):
        value = value * sin * math.sqrt((2 * k - 1) / (2 * k))
    out[..., order] = value
    for degree in range(order + 1, count):
        before = out[..., degree - 2] if degree - 2 >= order else 0.0
        out[..., degree] = (
            (2 * degree - 1) * mu * out[..., degree - 1]
            - math.sqrt((degree - 1) ** 2 - order**2) * before
        ) / math.sqrt(degree**2 - order**2)
    return out


def _underside(mu: FloatArray, n: FloatArray, k: FloatArray) -> FloatArray:
    """Reflectance of the surface seen from below at cosine ``mu`` in the water."""
    sin_air_sq = n**2 * (1.0 - mu**2)
    cos_air = np.sqrt(np.clip(1.0 - sin_air_sq, 0.0, 1.0))
    return np.where(sin_air_sq >= 1.0, 1.0, fresnel_reflectance(cos_air, n, k))


def _quadrature(n: FloatArray, count: int) -> tuple[FloatArray, FloatArray]:
    """Cosines and weights ``(W, count)`` over (0, 1), half each side of the critical cosine;
    above it they are spaced in the cosine in air, in which the surface is smooth."""
    x, w = np.polynomial.legendre.leggauss(count // 2)
    x, w = (x + 1) / 2, w / 2
    refracts = n > 1.05  # else there is no critical angle to speak of
    split = np.where(refracts, np.sqrt(np.maximum(1.0 - 1.0 / n**2, 0.0)), 0.5)
    low, low_w = split[:, None] * x, split[:, None] * w
    air = np.sqrt(np.maximum(1.0 - (1.0 - x**2) / np.maximum(n, 1.05)[:, None] ** 2, 0.0))
    high = np.where(refracts[:, None], air, split[:, None] + (1 - split[:, None]) * x)
    high_w = np.where(
        refracts[:, None],
        w * x / (np.maximum(n, 1.05)[:, None] ** 2 * air),
        (1 - split[:, None]) * w,
    )
    return np.concatenate([low, high], axis=1), np.concatenate([low_w, high_w], axis=1)


@lru_cache(maxsize=8)
def _azimuth_average(phase: PhaseFunction, views: tuple[float, ...]) -> FloatArray:
    """``(views, grid)``: the mean over azimuth of the phase function between light going down
    at cosine ``mu'`` of an even grid on [0, 1] and light going up at each view cosine."""
    up = np.array(views)[:, None, None]
    down = np.linspace(0.0, 1.0, _PHASE_GRID)[None, :, None]
    azimuth = (np.arange(_AZIMUTHS) + 0.5) * math.pi / _AZIMUTHS
    cos = -up * down + np.sqrt((1 - up**2) * (1 - down**2)) * np.cos(azimuth)[None, None, :]
    out: FloatArray = phase(cos).mean(axis=-1)
    return out


class _Water:
    """The optics of the wavelengths being solved, after delta-M scaling."""

    def __init__(
        self,
        optics: WaterOptics,
        wavelength: FloatArray,
        sun_zenith_deg: float,
        settings: SolverSettings,
    ) -> None:
        a, n, k = optics.evaluate(wavelength)
        each = optics.scattering(wavelength)  # (scatterers, W)
        b = each.sum(axis=0)
        self.phases = [s.phase for s in optics.scatterers]
        self.share = each / b
        self.n, self.k = n, k
        order = settings.nodes
        moments = np.array([legendre_moments(p, order + 1) for p in self.phases])
        chi = self.share.T @ moments  # (W, order + 1)
        f = chi[:, order]
        self.chi = (chi[:, :order] - f[:, None]) / (1.0 - f[:, None])
        albedo = b / (a + b)
        self.f = f
        self.albedo = albedo * (1.0 - f) / (1.0 - albedo * f)
        self.extinction = (a + b) * (1.0 - albedo * f)
        cos_sun = math.cos(math.radians(sun_zenith_deg))
        self.mu_sun = float(refracted_cos(cos_sun))
        self.sin_sun = math.sqrt(1.0 - self.mu_sun**2)
        #: irradiance across the beam in the water, for one across the beam in air
        self.beam = (1.0 - fresnel_reflectance(cos_sun, n, k)) * cos_sun / self.mu_sun


class _Solver:
    """The directions, phase matrices and doubling for one set of wavelengths.

    ``views`` are the values of ``|u|`` at which radiances come out.
    """

    def __init__(self, water: _Water, views: FloatArray, settings: SolverSettings) -> None:
        self.water, self.settings, self.views = water, settings, views
        order, modes = settings.nodes, settings.modes
        size = water.n.size
        self.mu, self.weight = _quadrature(water.n, order)
        self.mu_view = np.sqrt(
            np.maximum(1.0 - (np.minimum(views, 1.4) / REFRACTION_INDEX) ** 2, 1e-6)
        )
        self.nodes = np.concatenate(
            [self.mu, np.broadcast_to(self.mu_view, (size, views.size))], axis=1
        )  # (W, M)
        self.underside = _underside(self.mu, water.n[:, None], water.k[:, None])
        self.flux = 2.0 * math.pi * self.weight * self.mu
        same, opposite = [], []
        sun_same, sun_opposite = [], []
        degrees = np.arange(order)
        for m in range(modes):
            rows = _legendre(self.nodes, m, order)
            columns = rows[:, :order]
            sun = _legendre(np.full(size, water.mu_sun), m, order)
            series = (2 * degrees + 1) * water.chi
            sign = (-1.0) ** (degrees + m)
            left = rows * series[:, None, :]
            same.append(left @ columns.transpose(0, 2, 1))
            opposite.append((left * sign) @ columns.transpose(0, 2, 1))
            sun_same.append(_times(left, sun))
            sun_opposite.append(_times(left * sign, sun))
        self.same, self.opposite = np.array(same), np.array(opposite)  # (modes, W, M, N)
        self.sun_same, self.sun_opposite = np.array(sun_same), np.array(sun_opposite)
        self._normalise()

    def _normalise(self) -> None:
        """Scale the phase matrix, keeping it reciprocal, until no light is made or lost on the
        quadrature: ``sum_i w_i (p+ij + p-ij) / 2 = 1`` for every direction j."""
        n = self.settings.nodes
        mean = 0.5 * (self.same[0] + self.opposite[0])  # (W, M, N)
        g = np.ones_like(self.weight)
        for _ in range(30):
            g = np.sqrt(g / _times(mean[:, :n], self.weight * g))
        view = 1.0 / _times(mean[:, n:], self.weight * g)
        rows = np.concatenate([g, view], axis=1)
        sun = 0.5 * (self.sun_same[0] + self.sun_opposite[0])
        beam = 1.0 / np.sum(self.weight * g * sun[:, :n], axis=1)
        scale = rows[None, :, :, None] * g[None, :, None, :]
        self.same = self.same * scale
        self.opposite = self.opposite * scale
        self.sun_same = self.sun_same * (rows * beam[:, None])[None]
        self.sun_opposite = self.sun_opposite * (rows * beam[:, None])[None]

    def thin(self, thickness_m: float) -> _Slab:
        """A slab so thin that light is scattered in it at most once."""
        water, n = self.water, self.settings.nodes
        tau = water.extinction * thickness_m
        y = tau[:, None] / self.nodes  # (W, M)
        x = y[:, None, :n]
        x0 = tau / water.mu_sun
        half = 0.5 * water.albedo[None, :, None, None]
        weight = self.weight[None, :, None, :]
        r = half * self.opposite * weight * (y[:, :, None] * _mean_decay(x + y[:, :, None]))
        t = (
            half
            * self.same
            * weight
            * ((y * np.exp(-y))[:, :, None] * _mean_decay(x - y[:, :, None]))
        )
        lit = water.albedo[None, :, None] / (4 * math.pi)
        qu = lit * self.sun_opposite * y * _mean_decay(x0[:, None] + y)
        qd = lit * self.sun_same * y * np.exp(-y) * _mean_decay(x0[:, None] - y)
        return _Slab(r, t, qu, qd, np.exp(-y), np.exp(-x0))

    def slab(self, thickness_m: float, doublings: int | None = None) -> tuple[_Slab, int]:
        """A slab of ``thickness_m``, and how often it was doubled."""
        if doublings is None:
            most = float(np.max(self.water.extinction)) * thickness_m
            doublings = max(0, math.ceil(math.log2(max(most, 1e-300) / self.settings.thin_tau)))
        out = self.thin(thickness_m / 2.0**doublings)
        for _ in range(doublings):
            out = out.double()
        return out, doublings

    def single_sun(self, thickness_m: float, at_view: int) -> tuple[FloatArray, FloatArray]:
        """``(factor (W, views), ...)`` of the sun's single scattering up to the views from a
        slab: ``omega / (4 pi) mu0 / (mu + mu0) (1 - exp(-tau (1/mu + 1/mu0)))``."""
        water = self.water
        mu = self.mu_view[at_view:]
        tau = water.extinction * thickness_m
        out = (
            water.albedo[:, None]
            / (4 * math.pi)
            * water.mu_sun
            / (mu + water.mu_sun)
            * -np.expm1(-tau[:, None] * (1 / mu + 1 / water.mu_sun))
        )
        return out, mu

    def sky_down(self) -> FloatArray:
        """``(W, N)``: a uniform sky of radiance 1 just below the surface, ``n^2 (1 - F)``."""
        n = self.water.n[:, None]
        return np.where(
            n**2 * (1 - self.mu**2) < 1,
            n**2 * (1.0 - _underside(self.mu, n, self.water.k[:, None])),
            0.0,
        )

    def sky_correction(self, thickness_m: float) -> FloatArray:
        """``(W, views)``: the exact single scattering of the sky less the solver's."""
        water, n = self.water, self.settings.nodes
        tau = water.extinction[:, None, None] * thickness_m
        mu_view = self.mu_view[None, :, None]

        def single(mu: FloatArray) -> FloatArray:
            return mu / (mu_view + mu) * -np.expm1(-tau * (1 / mu_view + 1 / mu))

        solver = np.sum(
            self.opposite[0][:, n:, :]
            * (self.weight * self.sky_down())[:, None, :]
            * single(self.mu[:, None, :]),
            axis=2,
        )
        # the sky's cone, spaced in the cosine in air
        x, w = np.polynomial.legendre.leggauss(_SKY_POINTS)
        x, w = (x + 1) / 2, w / 2
        index, k = water.n[:, None], water.k[:, None]
        mu = np.sqrt(np.maximum(1.0 - (1.0 - x**2) / index**2, 1e-12))
        weight = w * x / mu * (1.0 - fresnel_reflectance(x, index, k))  # n^2 (1 - F) dmu
        place = mu * (_PHASE_GRID - 1)
        low = np.minimum(place.astype(np.int64), _PHASE_GRID - 2)
        t = place - low
        mean = np.zeros((water.n.size, self.mu_view.size, _SKY_POINTS))
        for share, phase in zip(water.share, water.phases, strict=True):
            table = _azimuth_average(phase, tuple(self.mu_view))
            values = table[:, low] * (1 - t) + table[:, low + 1] * t  # (views, W, points)
            mean = mean + share[:, None, None] * values.transpose(1, 0, 2)
        mean = mean / (1.0 - water.f)[:, None, None]
        exact = np.sum(mean * weight[:, None, :] * single(mu[:, None, :]), axis=2)
        out: FloatArray = 0.5 * water.albedo[:, None] * (exact - solver)
        return out


def _mean_decay(x: FloatArray) -> FloatArray:
    """``(1 - exp(-x)) / x``, 1 at 0."""
    safe = np.where(x == 0, 1.0, x)
    out: FloatArray = np.where(x == 0, 1.0, -np.expm1(-safe) / safe)
    return out


@dataclass
class _Node:
    """What a slab under the surface gives, per unit beam in the water or unit sky."""

    path: FloatArray  # (modes, W, views): the sun's path light by mode, multiple only
    sky_path: FloatArray  # (W, views)
    irradiance: FloatArray  # (3, W): on the bottom: sun, sun towards the sun's side, sky
    upwards: FloatArray  # (W, views): from an isotropic bottom of radiance 1
    returned: FloatArray  # (W,): share of the bottom's light that comes back to it


def _under_surface(solver: _Solver, slab: _Slab, thickness_m: float) -> _Node:
    water, n = solver.water, solver.settings.nodes
    r_q, r_v = slab.r[..., :n, :], slab.r[..., n:, :]
    t_q, t_v = slab.t[..., :n, :], slab.t[..., n:, :]
    e_q, e_v = slab.e[:, :n], slab.e[:, n:]
    mirror = solver.underside[None, :, :]
    matrix = np.eye(n) - r_q * mirror[:, :, None, :]
    sky = solver.sky_down()
    full = t_q[0] + e_q[:, :, None] * np.eye(n)
    ones = np.ones(n)
    rhs = np.stack([slab.qu[0, :, :n], _times(r_q[0], sky), _times(full, ones[None])], axis=-1)
    solved = np.linalg.solve(matrix[0], rhs)
    down_sun = solver.underside * solved[..., 0]
    down_sky = sky + solver.underside * solved[..., 1]
    down_bottom = solver.underside * solved[..., 2]
    flux = solver.flux
    on_sun = np.sum(flux * (_times(full, down_sun) + slab.qd[0, :, :n]), axis=1)
    on_sun += water.mu_sun * slab.e0
    on_sky = np.sum(flux * _times(full, down_sky), axis=1)
    returned = np.sum(flux * (_times(full, down_bottom) + r_q[0].sum(axis=-1)), axis=1) / math.pi
    upwards = _times(r_v[0], down_bottom) + e_v + t_v[0].sum(axis=-1)

    path = slab.qu[..., n:].copy()
    path[0] += _times(r_v[0], down_sun)
    towards = water.sin_sun * slab.e0.copy()
    if solver.settings.modes > 1:
        solved_m = np.linalg.solve(matrix[1:], slab.qu[1:, :, :n, None])[..., 0]
        down_m = mirror * solved_m
        path[1:] += _times(r_v[1:], down_m)
        sin = np.sqrt(1.0 - solver.mu**2)
        bottom = _times(t_q[1], down_m[0]) + e_q * down_m[0] + slab.qd[1, :, :n]
        towards += np.sum(2 * math.pi * solver.weight * sin * bottom, axis=1)
    # take away the single scattering that the cut phase function gave: the exact one is added
    # node by node
    factor, _ = solver.single_sun(thickness_m, 0)
    path -= solver.sun_opposite[:, :, n:] * factor[None]
    sky_path = _times(r_v[0], down_sky) + solver.sky_correction(thickness_m)
    return _Node(path, sky_path, np.stack([on_sun, towards, on_sky]), upwards, returned)


def _exact_single(
    water: _Water, along: FloatArray, across: FloatArray, mu: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``(p (W, nodes) over 1 - f, azimuth)`` of the sun's light scattered once to the
    directions ``(along, across)`` of ``u``."""
    size = np.hypot(along, across)
    azimuth = np.arctan2(across, -along)  # from the way the sunlight goes
    sin = np.sqrt(np.maximum(1.0 - mu**2, 0.0))
    cos = water.sin_sun * sin * np.cos(azimuth) - water.mu_sun * mu
    cos = np.where(size == 0, -water.mu_sun, cos)
    each = np.array([phase(cos) for phase in water.phases])  # (scatterers, nodes)
    out: FloatArray = (water.share.T @ each) / (1.0 - water.f)[:, None]
    return out, azimuth


def _solve(
    optics: WaterOptics,
    wavelength: FloatArray,
    sun_zenith_deg: float,
    settings: SolverSettings,
    opaque_per_m: float,
) -> tuple[NDArray[np.float32], FloatArray, FloatArray, FloatArray, FloatArray]:
    """``(p_sun (D, along x across, W) float32, p_sky, b_z, b_x, s)`` at wavelengths that
    scatter, whose extinction is at most ``opaque_per_m`` (m^-1)."""
    water = _Water(optics, wavelength, sun_zenith_deg, settings)
    solver = _Solver(water, RADIAL_NODES, settings)
    depths, radial, size = len(DEPTH_NODES_M), len(RADIAL_NODES), wavelength.size

    along = np.repeat(ALONG_NODES, radial)
    across = np.tile(RADIAL_NODES, len(ALONG_NODES))
    u = np.minimum(np.hypot(along, across), 1.4)
    mu_node = np.sqrt(np.maximum(1.0 - (u / REFRACTION_INDEX) ** 2, 1e-6))
    phase, azimuth = _exact_single(water, along, across, mu_node)
    node, weight = mirrored_weights(RADIAL_NODES, u)

    p_sun = np.zeros((depths, len(u), size), np.float32)
    p_sky = np.zeros((depths, radial, size))
    b_z = np.zeros((2, depths, radial, size))
    b_x = np.zeros_like(b_z)
    s = np.zeros((depths, size))
    beam = water.beam

    def record(i: int, slab: _Slab, depth: float) -> None:
        got = _under_surface(solver, slab, depth)
        upwards = got.upwards / math.pi
        b_z[SUN, i] = (got.irradiance[0, :, None] * upwards * beam[:, None]).T
        b_x[SUN, i] = (got.irradiance[1, :, None] * upwards * beam[:, None]).T
        b_z[SKY, i] = (got.irradiance[2, :, None] * upwards).T
        p_sky[i] = got.sky_path.T
        s[i] = got.returned
        multiple = np.zeros((size, len(u)))
        for m in range(settings.modes):
            values = np.einsum("wij,ij->wi", got.path[m][:, node], weight)
            multiple += (1 if m == 0 else 2) * values * np.cos(m * azimuth)
        tau = water.extinction * depth
        once = (
            phase
            * (water.albedo / (4 * math.pi))[:, None]
            * water.mu_sun
            / (mu_node + water.mu_sun)
            * -np.expm1(-tau[:, None] * (1 / mu_node + 1 / water.mu_sun))
        )
        p_sun[i] = ((multiple + once) * beam[:, None]).T

    # the dry bottom: nothing but the surface
    record(0, solver.thin(0.0), 0.0)
    for chain in range(3):
        nodes = range(1 + chain, depths, 3)
        first = float(DEPTH_NODES_M[nodes[0]])
        most = opaque_per_m * first / settings.thin_tau
        slab, _ = solver.slab(first, max(0, math.ceil(math.log2(most))))
        for i in nodes:
            if i != nodes[0]:
                slab = slab.double()
            record(i, slab, float(DEPTH_NODES_M[i]))
    return p_sun, p_sky, b_z, b_x, s


def scattering_column(
    optics: WaterOptics,
    wavelength_nm: ArrayLike,
    sun_zenith_deg: float,
    settings: SolverSettings | None = None,
    threads: int = 1,
) -> Column:
    """The column of water that scatters, solved anew (:func:`water_column` caches it).

    The quantities of :class:`~orss.render.water_column.Column` for a level, endless, homogeneous
    slab: see the module docstring. Wavelengths with a scattering albedo below 1e-4 are those of
    :func:`~orss.render.water_column.absorbing_column`, with no path light. Valid for
    ``sun_zenith_deg`` in [0, 90); NaN where the optics are unknown.

    Args:
        optics: with at least one scatterer.
        wavelength_nm: ``(W,)``, nm.
        sun_zenith_deg: of the sun in air.
        settings: resolution of the solver.
        threads: blocks of wavelengths solved at a time, at most 4; the result is the same
            bytes for any number.
    """
    wavelength = np.atleast_1d(np.asarray(wavelength_nm, np.float64))
    base = absorbing_column(optics, wavelength, sun_zenith_deg)
    if not optics.scatterers:
        return base
    a, n, k = optics.evaluate(wavelength)
    b = optics.scattering(wavelength).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        scatters = np.isfinite(n + k + a + b) & (b / (a + b) > _LEAST_ALBEDO)
    depths, size = len(DEPTH_NODES_M), wavelength.size
    p_sun = np.zeros((depths, len(ALONG_NODES) * len(RADIAL_NODES), size), np.float32)
    p_sky = np.zeros((depths, len(RADIAL_NODES), size))
    b_z, b_x, s = base.b_z.copy(), base.b_x.copy(), base.s.copy()
    at = np.flatnonzero(scatters)
    kinds = np.floor(np.log2((a + b)[at]) / _CLASS).astype(int)
    blocks = []
    for kind in np.unique(kinds):
        alike = at[kinds == kind]
        opaque = 2.0 ** (_CLASS * (int(kind) + 1))
        for start in range(0, alike.size, _WAVELENGTHS):
            blocks.append((alike[start : start + _WAVELENGTHS], opaque))

    def solve(block: tuple[NDArray[np.intp], float]) -> None:
        part, opaque = block
        solved = _solve(
            optics, wavelength[part], sun_zenith_deg, settings or SolverSettings(), opaque
        )
        p_sun[:, :, part], p_sky[:, :, part], b_z[..., part], b_x[..., part], s[:, part] = solved

    workers = min(threads, _THREADS, len(blocks))
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(solve, blocks))
    else:
        for block in blocks:
            solve(block)
    unknown = np.flatnonzero(np.isnan(base.transmission_nadir))
    p_sun[:, :, unknown], p_sky[:, :, unknown] = np.nan, np.nan
    return replace(
        base,
        along_nodes=ALONG_NODES,
        across_nodes=RADIAL_NODES,
        p_sun=p_sun,
        p_sky=p_sky,
        b_z=b_z,
        b_x=b_x,
        s=s,
    )


_CACHED: OrderedDict[str, Column] = OrderedDict()
_CACHE_SIZE = 4
_LOCK = threading.Lock()


def water_column(
    optics: WaterOptics,
    wavelength_nm: ArrayLike,
    sun_zenith_deg: float,
    settings: SolverSettings | None = None,
    threads: int = 1,
) -> Column:
    """The column of ``optics``: the closed form where nothing scatters, else the solver's,
    solved once for the same optics, wavelengths, sun and settings (held in memory, the last
    four)."""
    wavelength = np.atleast_1d(np.asarray(wavelength_nm, np.float64))
    if not optics.scatters:
        return absorbing_column(optics, wavelength, sun_zenith_deg)
    settings = settings or SolverSettings()
    digest = hashlib.sha256(
        optics.digest().encode()
        + wavelength.tobytes()
        + repr((float(sun_zenith_deg), settings)).encode()
    ).hexdigest()
    with _LOCK:  # tiles are shaded in threads: solve once
        column = _CACHED.get(digest)
        if column is None:
            column = scattering_column(optics, wavelength, sun_zenith_deg, settings, threads)
            _CACHED[digest] = column
            while len(_CACHED) > _CACHE_SIZE:
                _CACHED.popitem(last=False)
        _CACHED.move_to_end(digest)
    return column


def underwater_fields(
    optics: WaterOptics,
    wavelength_nm: ArrayLike,
    sun_zenith_deg: float,
    depth_m: float,
    bottom_depth_m: float,
    bottom_reflectance: float = 0.0,
    settings: SolverSettings | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(Ed, Eou, Lu)``, each ``(W,)``, at ``depth_m`` in water of depth ``bottom_depth_m`` over
    a Lambertian bottom, under the sun only, per unit irradiance on a plane normal to the beam in
    air: downward irradiance on a level plane and upward scalar irradiance (dimensionless), and
    the radiance straight up, sr^-1.

    For comparisons with published fields; every wavelength must scatter. ``0 <= depth_m <=
    bottom_depth_m``.
    """
    if not 0 <= depth_m <= bottom_depth_m:
        raise RenderError("underwater_fields: 0 <= depth_m <= bottom_depth_m")
    wavelength = np.atleast_1d(np.asarray(wavelength_nm, np.float64))
    settings = settings or SolverSettings()
    water = _Water(optics, wavelength, sun_zenith_deg, settings)
    solver = _Solver(water, np.zeros(1), settings)
    n = settings.nodes
    eye = np.eye(n)
    above = solver.slab(depth_m)[0] if depth_m else solver.thin(0.0)
    under_m = bottom_depth_m - depth_m
    below = solver.slab(under_m)[0] if under_m else solver.thin(0.0)

    def parts(slab: _Slab) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        e = slab.e[:, :n, None] * eye
        return slab.r[0, :, :n], slab.t[0, :, :n] + e, slab.qu[0], slab.qd[0]

    r_a, t_a, qu_a, qd_a = parts(above)
    r_b, t_b, qu_b, qd_b = parts(below)
    mirror = solver.underside
    # the slab above with the surface: what it returns from below, and what it sends down
    inner = np.linalg.solve(
        eye - r_a * mirror[:, None, :],
        np.concatenate([t_a, qu_a[:, :n, None]], axis=2),
    )
    through = t_a * mirror[:, None, :]
    reflect = r_a + through @ inner[..., :n]
    source = qd_a[:, :n] + _times(through, inner[..., n])
    beam_a = above.e0[:, None]
    from_bottom = t_b.sum(axis=2)
    size = wavelength.size
    matrix = np.zeros((size, n + 1, n + 1))
    rhs = np.zeros((size, n + 1))
    matrix[:, :n, :n] = eye - reflect @ r_b
    matrix[:, :n, n] = -_times(reflect, from_bottom)
    rhs[:, :n] = source + _times(reflect, beam_a * qu_b[:, :n])
    albedo = bottom_reflectance / math.pi
    matrix[:, n, :n] = -albedo * _times(t_b.transpose(0, 2, 1), solver.flux)
    matrix[:, n, n] = 1.0 - albedo * np.sum(solver.flux * r_b.sum(axis=2), axis=1)
    rhs[:, n] = albedo * (
        np.sum(solver.flux * beam_a * qd_b[:, :n], axis=1) + water.mu_sun * above.e0 * below.e0
    )
    solved = np.linalg.solve(matrix, rhs[..., None])[..., 0]
    down, bottom = solved[:, :n], solved[:, n]
    up = _times(r_b, down) + beam_a * qu_b[:, :n] + bottom[:, None] * from_bottom
    ed = np.sum(solver.flux * down, axis=1) + water.mu_sun * above.e0
    eou = 2.0 * math.pi * np.sum(solver.weight * up, axis=1)

    view = n  # the only view: straight up
    lu = np.sum(below.r[0, :, view] * down, axis=1) + above.e0 * qu_b[:, view]
    lu += bottom * (below.e[:, view] + below.t[0, :, view].sum(axis=1))
    once, mu = solver.single_sun(under_m, 0)
    phase, _ = _exact_single(water, np.zeros(1), np.zeros(1), mu)
    lu += above.e0 * once[:, 0] * (phase[:, 0] - solver.sun_opposite[0, :, view])
    return ed * water.beam, eou * water.beam, lu * water.beam
