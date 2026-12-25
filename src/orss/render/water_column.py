"""The water column: what the water below a level surface does, at depth and direction nodes.

ADR-0009, section 1.3; equations in ``docs/science/physics/water.md``. A column holds, just
**below** the surface, the upward radiance over a bottom of depth ``d`` as

    L = P + (B_z m_z + B_x m_x) rho / (1 - s rho)

with ``P`` light that never touched the bottom, ``B`` light down to the bottom and back up for a
bottom of normal ``m`` (``x`` towards the sun), and ``s`` what the water and the underside of
the surface return to the bottom. Above the surface ``L_w = (1 - F) L / n^2``. Channel
:data:`SUN` is per unit irradiance on a plane normal to the beam (sr^-1), channel :data:`SKY`
per unit radiance of a uniform sky (dimensionless).

Directions are those of the light seen, stored as ``u = n sin(theta)`` in the water, split along
and across the sun's plane; above a level surface ``|u|`` is the sine of the view zenith angle.
The path lengths follow one refractive index, :data:`REFRACTION_INDEX`, for every wavelength;
radiances use the true ``n(lambda)``.

This module builds the column of water that only absorbs, in closed form
(:func:`absorbing_column`, WP-8.1a). The solver of :mod:`orss.render.water_solver` (WP-8.1b)
fills the same :class:`Column` for water that scatters. Only the path light under the sun
depends on the azimuth of the view and has nodes along and across the sun's plane; the rest
has nodes of ``|u|`` alone.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError
from orss.render.fresnel import fresnel_reflectance
from orss.render.optical_constants import named_constants
from orss.render.water_phase import MolecularPhase, PhaseFunction

__all__ = [
    "DEEPEST_NODE_M",
    "DEPTH_NODES_M",
    "RADIAL_NODES",
    "REFRACTION_INDEX",
    "SKY",
    "SUN",
    "Column",
    "Scatterer",
    "WaterOptics",
    "absorbing_column",
    "depth_weights",
    "direction_weights",
    "facet_factor",
    "mirrored_weights",
    "molecular_scattering",
    "pure_water",
    "refracted_cos",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

SUN, SKY = 0, 1
REFRACTION_INDEX = 1.34
"""The one index every refracted direction follows (ADR-0009, section 2)."""

#: the depth nodes, metres: the dry bottom, then 59 a factor 2^(1/3) apart, from 0.49 mm
#: (0.05 m / 2^(20/3)) to 325 m (0.05 m * 2^(38/3))
DEPTH_NODES_M: FloatArray = np.asarray(
    np.concatenate([[0.0], 0.05 * np.exp(np.arange(-20, 39) / 3.0 * np.log(2.0))]), np.float64
)
_LOG_NODES = np.log(DEPTH_NODES_M[1:])
#: the deepest bottom there is; a deeper one is not seen at all
DEEPEST_NODE_M = float(DEPTH_NODES_M[-1])
#: direction nodes of a column that does not depend on azimuth: |u| 0 to 1.4 (n at most 1.35)
RADIAL_NODES: FloatArray = np.linspace(0.0, 1.4, 15)
_GAUSS = 64


@dataclass(frozen=True, eq=False)
class Scatterer:
    """One thing in the water that scatters.

    Attributes:
        b_per_m: scattering coefficient on the grid of the optics, m^-1, >= 0.
        phase: its phase function (:mod:`orss.render.water_phase`).
    """

    b_per_m: FloatArray
    phase: PhaseFunction


@dataclass(frozen=True, eq=False)
class WaterOptics:
    """What the water does at each wavelength, on one grid; read linearly, NaN outside it.

    Attributes:
        wavelength_nm: nm, strictly increasing.
        absorption_per_m: absorption coefficient ``a``, m^-1, >= 0.
        n: real refractive index relative to air, dimensionless, at least 1.
        k: absorption index of the surface's Fresnel law, dimensionless, >= 0.
        scatterers: what scatters; none: the water only absorbs.
        illustrative_below_nm: below this wavelength, nm, the absorption is illustrative and
            no measurement; 0 if it is all the user's own.
    """

    wavelength_nm: FloatArray
    absorption_per_m: FloatArray
    n: FloatArray
    k: FloatArray
    scatterers: tuple[Scatterer, ...] = ()
    illustrative_below_nm: float = 0.0

    def __post_init__(self) -> None:
        grid = np.array(self.wavelength_nm, np.float64)
        if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
            raise RenderError("water optics: wavelength_nm must be strictly increasing")
        object.__setattr__(self, "wavelength_nm", grid)
        for name, low in (("absorption_per_m", 0.0), ("n", 1.0), ("k", 0.0)):
            values = np.array(getattr(self, name), np.float64)
            if values.shape != grid.shape or not np.all(np.isfinite(values) & (values >= low)):
                raise RenderError(
                    f"water optics: {name} needs one finite value >= {low:g} for each wavelength"
                )
            object.__setattr__(self, name, values)
        checked = []
        for scatterer in self.scatterers:
            b = np.array(scatterer.b_per_m, np.float64)
            if b.shape != grid.shape or not np.all(np.isfinite(b) & (b >= 0)):
                raise RenderError(
                    "water optics: b_per_m needs one finite value >= 0 for each wavelength"
                )
            checked.append(Scatterer(b, scatterer.phase))
        object.__setattr__(self, "scatterers", tuple(checked))

    @property
    def scatters(self) -> bool:
        """Whether anything in the water scatters at any wavelength."""
        return any(bool(np.any(s.b_per_m > 0)) for s in self.scatterers)

    def with_scatterer(self, b_per_m: ArrayLike, phase: PhaseFunction) -> WaterOptics:
        """These optics and one more scatterer; ``b_per_m`` (m^-1) is a number or one value for
        each wavelength of the grid."""
        b = np.broadcast_to(np.asarray(b_per_m, np.float64), self.wavelength_nm.shape).copy()
        return replace(self, scatterers=(*self.scatterers, Scatterer(b, phase)))

    def scattering(self, wavelength_nm: ArrayLike) -> FloatArray:
        """``(scatterers, W)``: each scattering coefficient, m^-1; NaN outside the grid."""
        wanted = np.atleast_1d(np.asarray(wavelength_nm, np.float64))
        out = [
            np.interp(wanted, self.wavelength_nm, s.b_per_m, left=np.nan, right=np.nan)
            for s in self.scatterers
        ]
        return np.array(out).reshape(len(out), wanted.size)

    def digest(self) -> str:
        """SHA-256 of everything that the column depends on."""
        out = hashlib.sha256()
        for values in (self.wavelength_nm, self.absorption_per_m, self.n, self.k):
            out.update(values.tobytes())
        for scatterer in self.scatterers:
            out.update(scatterer.b_per_m.tobytes() + repr(scatterer.phase).encode())
        return out.hexdigest()

    def evaluate(self, wavelength_nm: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(a, n, k)`` at ``wavelength_nm``; NaN outside the grid."""
        wanted = np.asarray(wavelength_nm, np.float64)
        out = [
            np.interp(wanted, self.wavelength_nm, values, left=np.nan, right=np.nan)
            for values in (self.absorption_per_m, self.n, self.k)
        ]
        return out[0], out[1], out[2]


#: ILLUSTRATIVE absorption of clear water below 700 nm, rounded orders of magnitude from no
#: source that was read: (wavelength nm, a m^-1). WP-8.5 replaces them (ADR-0009, section 8).
_ILLUSTRATIVE_ABSORPTION = (
    (350.0, 0.02),
    (400.0, 0.007),
    (450.0, 0.01),
    (500.0, 0.025),
    (550.0, 0.06),
    # the shoulder after 575 nm: without these two nodes a straight line reads far too high
    (575.0, 0.08),
    (590.0, 0.14),
    (600.0, 0.22),
    (650.0, 0.34),
)
#: from here on the absorption is that of Segelstein's ``k``
_MEASURED_FROM_NM = 700.0


def molecular_scattering(
    wavelength_nm: ArrayLike, salinity: Literal["fresh", "sea"] = "fresh"
) -> FloatArray:
    """Scattering coefficient of water itself, m^-1 (Morel, 1974, in Jerlov and Steemann
    Nielsen, Optical Aspects of Oceanography; the paper was not read, the values are those of
    ADR-0009 section 3)::

        b(sea) = 0.00193 (550 / wavelength_nm)^4.32,    b(fresh) = b(sea) / 1.30

    Sea water (salinity 35 to 39) already holds the salt's share. Stated for 350 to 600 nm;
    beyond, the law is carried on, where absorption is far larger. Its phase function is
    :class:`~orss.render.water_phase.MolecularPhase` with anisotropy 0.835.
    """
    wavelength = np.asarray(wavelength_nm, np.float64)
    out: FloatArray = 0.00193 * (550.0 / wavelength) ** 4.32
    if salinity == "fresh":
        out = out / 1.30
    elif salinity != "sea":
        raise RenderError(f"salinity must be 'fresh' or 'sea', got {salinity!r}")
    return out


def pure_water(salinity: Literal["fresh", "sea"] | None = "fresh") -> WaterOptics:
    """Water with nothing in it, at 25 degC, 350 to 4000 nm; ``salinity`` sets the scattering of
    its molecules (:func:`molecular_scattering`; None: no scattering). The same object for the
    same salinity.

    ``n`` is Segelstein's (1981) throughout, and from 700 nm so is ``k``, with
    ``a = 4 pi k / wavelength``. Below 700 nm his ``k`` is far too high and the absorption is
    **illustrative** (:data:`_ILLUSTRATIVE_ABSORPTION`): for tests and first pictures, not for
    science.
    """
    return _pure_water(salinity)


@lru_cache(maxsize=3)
def _pure_water(salinity: Literal["fresh", "sea"] | None) -> WaterOptics:
    constants = named_constants("water")
    low = np.array([w for w, _ in _ILLUSTRATIVE_ABSORPTION])
    a_low = np.array([v for _, v in _ILLUSTRATIVE_ABSORPTION])
    high = np.arange(_MEASURED_FROM_NM, 4000.0 + 1.0, 5.0)
    grid = np.concatenate([low, high])
    n, k = constants.evaluate(grid)
    measured = grid >= _MEASURED_FROM_NM
    a = np.concatenate([a_low, 4.0 * np.pi * k[measured] / (grid[measured] * 1e-9)])
    k_surface = a * grid * 1e-9 / (4.0 * np.pi)
    out = WaterOptics(grid, a, n, k_surface, illustrative_below_nm=_MEASURED_FROM_NM)
    if salinity is None:
        return out
    return out.with_scatterer(molecular_scattering(grid, salinity), MolecularPhase())


def refracted_cos(cos_air: ArrayLike, n: ArrayLike = REFRACTION_INDEX) -> FloatArray:
    """Cosine of the zenith angle in the water of a ray with ``cos_air`` in air, over a level
    surface (Snell's law): ``sqrt(1 - (1 - c^2) / n^2)``."""
    c, n_ = np.asarray(cos_air, np.float64), np.asarray(n, np.float64)
    out: FloatArray = np.sqrt(1.0 - (1.0 - c * c) / (n_ * n_))
    return out


def facet_factor(cos_view: ArrayLike) -> FloatArray:
    """The wavelength-independent part of the transmission upwards, ``(1 - F(c)) / (1 - F(1))``
    at ``n`` = 1.34 (ADR-0009, 1.3); ``cos_view`` is the cosine of the view's zenith angle in
    air. Error for ``n`` from 1.324 to 1.350 (400 to 900 nm): 0.15 % at 60 degrees, 0.5 % at
    75. Water's ``n`` falls further beyond 900 nm, where the errors are larger
    (``docs/science/physics/water.md``)."""
    c = np.asarray(cos_view, np.float64)
    out: FloatArray = (1.0 - fresnel_reflectance(c, REFRACTION_INDEX)) / (
        1.0 - fresnel_reflectance(1.0, REFRACTION_INDEX)
    )
    return out


def _cubic(nodes: FloatArray, x: FloatArray) -> tuple[IntArray, FloatArray]:
    """``(first, weights (n, 4))``: Lagrange interpolation over the 4 nodes around ``x``,
    clipped to the ends of ``nodes``. The weights add up to 1; some are negative."""
    first = np.clip(np.searchsorted(nodes, x, side="right") - 2, 0, len(nodes) - 4)
    at = nodes[first[:, None] + np.arange(4)]
    weights = np.ones((len(x), 4))
    for i in range(4):
        for j in range(4):
            if i != j:
                weights[:, i] *= (x - at[:, j]) / (at[:, i] - at[:, j])
    return first.astype(np.int64), weights


def depth_weights(depth_m: ArrayLike) -> tuple[IntArray, FloatArray]:
    """``(node, weight)``, each ``(n, 4)``: a value at ``depth_m`` is the weighted sum over
    :data:`DEPTH_NODES_M`. Cubic in the logarithm of depth; below the first node (0.49 mm)
    linear to the dry bottom; deeper than the last node (325 m) is taken as the last node, and
    the caller leaves the bottom out there (:data:`DEEPEST_NODE_M`)."""
    depth = np.atleast_1d(np.asarray(depth_m, np.float64))
    if not np.all(depth >= 0):
        raise RenderError("a water depth must not be negative")
    depth = np.minimum(depth, DEEPEST_NODE_M)
    deep = depth >= DEPTH_NODES_M[1]
    node = np.zeros((len(depth), 4), np.int64)
    weight = np.zeros((len(depth), 4))
    if deep.any():
        first, cubic = _cubic(_LOG_NODES, np.log(depth[deep]))
        node[deep] = first[:, None] + 1 + np.arange(4)
        weight[deep] = cubic
    shallow = ~deep
    if shallow.any():
        t = depth[shallow] / DEPTH_NODES_M[1]
        node[shallow, 1] = 1
        weight[shallow, 0], weight[shallow, 1] = 1.0 - t, t
    return node, weight


@lru_cache(maxsize=1)
def wall_sky_share() -> float:
    """The share ``w``, dimensionless, of the sky's light on an upright wall below level water,
    taken on a level bed as 1, that reaches it from above:

        w = E_wall / E_level
          = int_0^tc (1 - F) sin^2 t dt / (pi int_0^tc (1 - F) sin t cos t dt),

    ``t`` the zenith angle in the water, ``tc = asin(1 / n)`` and ``F`` the reflectance of the
    surface at the angle in air ``asin(n sin t)``; ``n`` is :data:`REFRACTION_INDEX`. The sky is
    uniform and the surface level and still: its light below the surface fills a cone of half
    angle 48 degrees only, so a wall gets about 0.19 of what a level bed gets, and not the half
    it would get in air (``n = 1``). Without absorption and scattering. Integrated by
    Gauss-Legendre quadrature over the angle in air. Born and Wolf, Principles of Optics,
    section 1.5.
    """
    x, weight = np.polynomial.legendre.leggauss(_GAUSS)
    air = (x + 1.0) * np.pi / 4.0
    sine = np.sin(air) / REFRACTION_INDEX
    cosine = np.sqrt(1.0 - sine**2)
    through = 1.0 - fresnel_reflectance(np.cos(air), REFRACTION_INDEX, 0.0)
    step = weight * np.cos(air) / (REFRACTION_INDEX * cosine) * through  # (1 - F) dt
    return float(np.sum(step * sine**2) / (np.pi * np.sum(step * sine * cosine)))


@dataclass(frozen=True, eq=False)
class Column:
    """The column at the depth nodes and at direction nodes (module docstring).

    Attributes:
        wavelength_nm: ``(W,)``.
        transmission_nadir: ``(W,)``, ``(1 - F(1)) / n^2`` of the true ``n``: what a leaving
            radiance at nadir is of the radiance below. No other code applies ``n^2``.
        b_z, b_x: ``(2 channels, depths, len(RADIAL_NODES), W)``.
        s: ``(depths, W)``, the share of light leaving the bottom that returns to it.
        p_sky: ``(depths, len(RADIAL_NODES), W)``, path light under a uniform sky.
        p_sun: ``(depths, len(along_nodes) * len(across_nodes), W)``, path light under the sun,
            numbered ``along * len(across_nodes) + across``; None: the water does not scatter.
        along_nodes: nodes of ``u`` along the sun's plane (positive towards the sun).
        across_nodes: nodes of ``u`` across the plane, >= 0 (the column is symmetric).
    """

    wavelength_nm: FloatArray
    transmission_nadir: FloatArray
    b_z: FloatArray
    b_x: FloatArray
    s: FloatArray
    p_sky: FloatArray
    p_sun: NDArray[np.floating] | None = None
    along_nodes: FloatArray | None = None
    across_nodes: FloatArray | None = None

    def path(
        self, channel: int, depth_m: ArrayLike, u_along: ArrayLike, u_across: ArrayLike
    ) -> FloatArray:
        """``P``, ``(n, W)``: the upward radiance just below the surface of light that never
        met the bottom, over a bottom of depth ``depth_m``; 0 in water that only absorbs."""
        depth, depth_weight = depth_weights(depth_m)
        out = np.zeros((len(depth), self.wavelength_nm.size))
        if channel == SUN:
            if self.p_sun is None:
                return out
            assert self.along_nodes is not None  # noqa: S101 - they come together
            table = self.p_sun
            direction, weight = direction_weights(
                self.along_nodes, self.across_nodes, u_along, u_across
            )
        else:
            table = self.p_sky
            direction, weight = direction_weights(RADIAL_NODES, None, u_along, u_across)
        for i in range(depth.shape[1]):
            for j in range(direction.shape[1]):
                both = depth_weight[:, i] * weight[:, j]
                out += both[:, None] * table[depth[:, i], direction[:, j]]
        return out

    def below(
        self,
        channel: int,
        depth_m: ArrayLike,
        u_along: ArrayLike,
        u_across: ArrayLike,
        rho: ArrayLike,
        normal: tuple[float, float] = (0.0, 1.0),
    ) -> FloatArray:
        """Upward radiance just below the surface over a bottom of reflectance ``rho``
        (scalar or ``(W,)``), ``(n, W)``: the equation of the module docstring, each part
        interpolated at the nodes. ``normal`` is ``(m_x, m_z)`` of the bottom. A bottom deeper
        than :data:`DEEPEST_NODE_M` is not there: only ``P`` of the last node is left."""
        depth, depth_weight = depth_weights(depth_m)
        deeper = np.atleast_1d(np.asarray(depth_m, np.float64)) > DEEPEST_NODE_M
        direction, direction_weight = direction_weights(RADIAL_NODES, None, u_along, u_across)
        rho_ = np.asarray(rho, np.float64)
        out = self.path(channel, depth_m, u_along, u_across)
        for i in range(depth.shape[1]):
            d = depth[:, i]
            bounce = rho_ / (1.0 - self.s[d] * rho_)
            for j in range(direction.shape[1]):
                k = direction[:, j]
                lit = normal[1] * self.b_z[channel, d, k] + normal[0] * self.b_x[channel, d, k]
                weight = depth_weight[:, i] * direction_weight[:, j]
                out += weight[:, None] * (lit * bounce * ~deeper[:, None])
        # cubic weights can leave a signal that is all but gone a little below 0
        return np.maximum(out, 0.0)


def direction_weights(
    along_nodes: FloatArray,
    across_nodes: FloatArray | None,
    u_along: ArrayLike,
    u_across: ArrayLike,
) -> tuple[IntArray, FloatArray]:
    """``(direction, weight)``, each ``(n, 4)`` for a radial column and ``(n, 16)`` for a
    two-dimensional one: cubic in each component. Weights add up to 1."""
    along = np.atleast_1d(np.asarray(u_along, np.float64))
    across = np.atleast_1d(np.asarray(u_across, np.float64))
    if across_nodes is None:
        return mirrored_weights(along_nodes, np.hypot(along, across))
    first, weight = _cubic(along_nodes, along)
    node_a = first[:, None] + np.arange(4)
    node_c, weight_c = mirrored_weights(across_nodes, np.abs(across))
    node = node_a[:, :, None] * len(across_nodes) + node_c[:, None, :]
    both = weight[:, :, None] * weight_c[:, None, :]
    return node.reshape(len(along), 16), both.reshape(len(along), 16)


def mirrored_weights(nodes: FloatArray, x: FloatArray) -> tuple[IntArray, FloatArray]:
    """Cubic weights for a function even in ``x``, on evenly spaced ``nodes`` from 0."""
    step = nodes[1] - nodes[0]
    extended = np.concatenate([[-step], nodes])
    first, weight = _cubic(extended, x)
    node = np.abs(first[:, None] + np.arange(4) - 1)
    return node, weight


def absorbing_column(
    optics: WaterOptics, wavelength_nm: ArrayLike, sun_zenith_deg: float
) -> Column:
    """The column of water that only absorbs (Beer-Lambert), in closed form (WP-8.1a).

    With ``a`` the absorption (m^-1), ``d`` the depth (m), ``mu0`` and ``mu`` the cosines in
    the water of the sun and of the view (:func:`refracted_cos`, n = 1.34), ``F`` the Fresnel
    reflectance from air (Born and Wolf, sec. 14.2) and ``theta0`` the sun's zenith angle:

        P = 0
        B_z(sun) = (1 - F(cos theta0)) cos theta0 exp(-a d (1/mu0 + 1/mu)) / pi    [sr^-1]
        B_x(sun) = B_z(sun) tan(theta0 in water)
        B_z(sky) = 2 int_0^1 (1 - F(c)) exp(-a d / mu(c)) c dc exp(-a d / mu)
        s        = 2 int_0^1 R(m) exp(-2 a d / m) m dm

    ``R`` is the reflectance of the underside at the water cosine ``m``: 1 beyond the critical
    angle, else ``F`` at the matching angle in air (reciprocity). The sky's light reaches the
    bottom from every side equally, so its ``B_x`` is 0. Exact for a level, endless column;
    valid for ``sun_zenith_deg`` in [0, 90) and any depth.

    Args:
        optics: absorption and refractive index of the water.
        wavelength_nm: ``(W,)``, nm; NaN results outside the range of ``optics``.
        sun_zenith_deg: of the sun in air.
    """
    wavelength = np.atleast_1d(np.asarray(wavelength_nm, np.float64))
    if not 0 <= sun_zenith_deg < 90:
        raise RenderError(f"sun_zenith_deg must be in [0, 90), got {sun_zenith_deg}")
    a, n, k = optics.evaluate(wavelength)
    known = np.isfinite(n) & np.isfinite(k)
    n_, k_ = np.where(known, n, REFRACTION_INDEX), np.where(known, k, 0.0)

    mu_view = np.sqrt(np.maximum(1.0 - (RADIAL_NODES / REFRACTION_INDEX) ** 2, 1e-6))
    # up the view path: (depths, directions, W)
    up = np.exp(-DEPTH_NODES_M[:, None, None] * a / mu_view[None, :, None])

    cos_sun = np.cos(np.radians(sun_zenith_deg))
    mu_sun = refracted_cos(cos_sun)
    sun_in = (1.0 - fresnel_reflectance(cos_sun, n_, k_)) * cos_sun

    x, w = np.polynomial.legendre.leggauss(_GAUSS)
    c, wc = (x + 1) / 2, w / 2
    reflected = fresnel_reflectance(c[:, None], n_, k_)  # (angles, W)
    mu_of_c = refracted_cos(c[:, None], n_)
    weight_c = (wc * c)[:, None]
    critical = np.sqrt(1.0 - 1.0 / n_**2)

    b_z = np.zeros((2, len(DEPTH_NODES_M), len(RADIAL_NODES), wavelength.size))
    s = np.zeros((len(DEPTH_NODES_M), wavelength.size))
    for i, depth in enumerate(DEPTH_NODES_M):
        down_sun = sun_in * np.exp(-a * depth / mu_sun)
        sky = 2.0 * np.sum(weight_c * (1.0 - reflected) * np.exp(-a * depth / mu_of_c), axis=0)
        b_z[SUN, i] = down_sun / np.pi * up[i]
        b_z[SKY, i] = sky * up[i]
        # total reflection below the critical cosine, then by the angle in air
        below = np.exp(-2 * a * depth / (c[:, None] * critical))
        total = np.sum(weight_c * critical**2 * below, axis=0)
        partial = np.sum(weight_c * reflected * np.exp(-2 * a * depth / mu_of_c), axis=0)
        s[i] = 2.0 * total + 2.0 * partial / n_**2
    tan_sun = np.sqrt(1.0 - mu_sun**2) / mu_sun
    b_x = np.zeros_like(b_z)
    b_x[SUN] = b_z[SUN] * tan_sun
    transmission = (1.0 - fresnel_reflectance(1.0, n_, k_)) / n_**2
    missing = ~(known & np.isfinite(a))
    for array in (b_z, b_x, s):
        array[..., missing] = np.nan
    transmission = np.where(missing, np.nan, transmission)
    p_sky = np.zeros_like(b_z[0])
    return Column(wavelength, transmission, b_z, b_x, s, p_sky)
