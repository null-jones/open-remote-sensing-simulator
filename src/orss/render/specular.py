"""Fresnel surfaces in the path tracer (ADR-0004): glass panes and bare metal.

The BSDF of a :class:`~orss.render.materials.Specular` material is, about the normal::

    f = D(h) G(o, i) F(o.h) / (4 cos_o cos_i)                       the lobe
      + g(cos_o) g(cos_i) / (pi n) F_ms                             what single scattering lost
      + T(cos_o) T(cos_i) rho / (pi (1 - rho Fbar))                 a pane's interior

``D`` is GGX and ``G`` the separable Smith term (Walter et al., EGSR 2007, eqs. 33, 34), ``h``
the half vector. ``g = 1 - E`` with ``E`` the lobe's directional albedo for ``F = 1``, and
``n = 2 int g mu dmu`` (Kulla and Conty, SIGGRAPH 2017 course; the form of
:mod:`orss.render.gloss`, with ``E`` from a finer quadrature, :func:`lost_albedo_table`).
``F_ms = Fbar^2 (1 - n) / (1 - Fbar n)`` with ``Fbar`` the cosine-weighted mean of ``F``.
``F`` and ``T`` are read between angle nodes (:mod:`orss.render.fresnel`), so every term is a
weight that does not depend on wavelength times
at most three spectra, and ``f`` is reciprocal.

Albedo is at most 1: the lobe gives at most ``E max(F)`` and the second term at most
``1 - E``. For a pane ``R + T <= 1`` covers a smooth surface; a rough one is checked by
quadrature (``tests/render/test_specular.py``).

**Sampling.** One direction from a mixture of three densities: visible-normal sampling of the
lobe (Heitz, JCGT 7(4), 2018, as spherical caps: Dupuy and Benyoub, CGF 42(8), 2023),
``g(cos_i) cos_i`` for the second term and ``cos_i`` for the interior; then one term, and
between two nodes one node, in proportion to its weight. Each term has its own density in the
mixture, so ``factor`` stays bounded: without the second one, a nearly smooth surface seen near
grazing would meet the term, which peaks near grazing, with weights of several hundred.
**Smooth surfaces** (``alpha`` 0) have a mirror instead of the lobe: it is followed by
sampling and, for the sun's disc, by testing whether the mirror direction falls inside
(:mod:`orss.render.glint`).

All functions take and return unit vectors in world axes; angles are only cosines.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orss.render.fresnel import node_cosines, node_weights
from orss.render.gloss import MARGIN, TABLE_SIZE

if TYPE_CHECKING:
    from orss.render.materials import MaterialTable

__all__ = [
    "CAUSTIC_ALPHA",
    "density",
    "lookup_g",
    "lost_albedo_table",
    "mean_reflectance",
    "mirror",
    "multiple_cdf",
    "reflected_about",
    "sample",
    "terms",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Fresnel surfaces sharper than this are traced with it after a diffuse bounce, and their lobes
#: are what counts as sharp (ADR-0004)
CAUSTIC_ALPHA = 0.1
#: symbols a term has at most (a pane's interior: through twice, and the interior)
TERM_SYMBOLS = 3
#: the terms of :func:`terms` that are the lobe itself: the first two, one for each angle node
LOBE_TERMS = 2
_NONE = -1
#: share of samples that a pane sends to its interior
_PANE_DIFFUSE = 0.5
#: bins, uniform in ``t = sqrt(cos)``, of the density of the second term: those of the table of g
_BINS = TABLE_SIZE - 1


def mean_reflectance(nodes: np.ndarray) -> FloatArray:
    """``2 int F mu dmu`` of ``F`` linear between the angle nodes; ``nodes`` is ``(24, W)``."""
    mu = node_cosines()
    low, high = mu[:-1], mu[1:]
    width = high - low
    # int over a segment of mu ((1-t) F0 + t F1) with t = (mu - low) / width
    weights = np.zeros(mu.size)
    weights[:-1] += width * (2 * low + high) / 6
    weights[1:] += width * (low + 2 * high) / 6
    out: FloatArray = 2.0 * weights @ np.asarray(nodes, np.float64)
    return out


@lru_cache(maxsize=256)
def _lobe_albedo_table(alpha: float) -> FloatArray:
    """``E`` of the lobe with ``F = 1`` at ``mu = t^2``, ``t`` uniform in [0, 1] (128 points).

    Quadrature over visible normals as :func:`orss.render.gloss.lobe_albedo`, but with
    Gauss-Legendre points clustered at both ends: at small ``alpha`` what is lost below the
    horizon lies in the last few thousandths of the first number, which 128 midpoints miss
    (by 0.0024 at ``alpha`` 0.05). Error here below 5e-5.
    """
    x, w = np.polynomial.legendre.leggauss(256)
    s = (x + 1) / 2
    u = (s * s * (3 - 2 * s))[:, None]
    weight_u = w / 2 * 6 * s * (1 - s)
    phi = (np.arange(128) + 0.5) * np.pi / 128  # the other half circle is its mirror image
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    a2 = alpha**2
    mus = np.maximum(np.linspace(0.0, 1.0, TABLE_SIZE) ** 2, 1e-4)
    out = np.empty(TABLE_SIZE)
    for i, mu in enumerate(mus):
        sin = math.sqrt(1 - mu**2)
        vx, vz = np.array([alpha * sin, mu]) / math.hypot(alpha * sin, mu)
        z = (1 - u) * (1 + vz) - vz
        ring = np.sqrt(np.maximum(0.0, 1 - z**2))
        hx = alpha * (ring * cos_phi + vx)
        hy = alpha * ring * sin_phi
        hz = np.broadcast_to(np.maximum(z + vz, 0.0), hx.shape)
        length = np.maximum(np.sqrt(hx**2 + hy**2 + hz**2), 1e-12)
        cos_i = 2 * (sin * hx + mu * hz) / length * hz / length - mu
        g1 = 2.0 / (1.0 + np.sqrt(1.0 + a2 * (1.0 / np.maximum(cos_i, 1e-6) ** 2 - 1.0)))
        out[i] = np.where(cos_i > 0, g1, 0.0).mean(1) @ weight_u
    return out


def lost_albedo_table(alpha: float) -> tuple[FloatArray, float]:
    """``(g, n)``: ``g = 1 - E`` (less a margin of 0.001, above the error of interpolation) at
    ``mu = t^2``, and ``n = 2 int g mu dmu`` of its interpolant. A smooth surface loses
    nothing."""
    if alpha == 0:
        return np.zeros(TABLE_SIZE), 0.0
    g = 1.0 - np.clip(_lobe_albedo_table(alpha) + MARGIN, 0.0, 1.0)
    t = (np.arange(20_000) + 0.5) / 20_000
    values = np.interp(t, np.linspace(0.0, 1.0, TABLE_SIZE), g)
    return g, float(np.mean(4.0 * values * t**3))


def lookup_g(table: MaterialTable, row: np.ndarray, mu: np.ndarray) -> FloatArray:
    """``g(mu)`` from the table rows ``row``, linear in ``sqrt(mu)``."""
    x = np.sqrt(np.clip(mu, 0.0, 1.0)) * (TABLE_SIZE - 1)
    low = np.minimum(x.astype(np.int64), TABLE_SIZE - 2)
    part = x - low
    out: FloatArray = table.gloss_g[row, low] * (1 - part) + table.gloss_g[row, low + 1] * part
    return out


def multiple_cdf(g: np.ndarray) -> FloatArray:
    """The cumulative probability, ``(128,)`` from 0 to 1, of ``t = sqrt(cos)`` for directions
    drawn in proportion to ``g(cos) cos``; all 0 where ``g`` is."""
    # cos dcos = 2 t^3 dt; midpoints inside each bin of the table
    part = (np.arange(16) + 0.5) / 16
    t = (np.arange(_BINS)[:, None] + part) / _BINS
    values = g[:-1, None] * (1 - part) + g[1:, None] * part
    mass = (values * t**3).sum(1)
    total = mass.sum()
    out = np.zeros(TABLE_SIZE)
    if total > 0:
        out[1:] = np.cumsum(mass) / total
        out[-1] = 1.0
    return out


def _multiple_density(table: MaterialTable, spec: np.ndarray, cos_i: np.ndarray) -> FloatArray:
    """Density per steradian of :func:`_multiple_direction`."""
    t = np.sqrt(np.clip(cos_i, 1e-12, 1.0))
    at = np.minimum((t * _BINS).astype(np.int64), _BINS - 1)
    cdf = table.multiple_cdf
    # per unit t, then per steradian: dcos = 2 t dt
    density_t = (cdf[spec, at + 1] - cdf[spec, at]) * _BINS
    out: FloatArray = np.where(cos_i > 0, density_t / (4.0 * math.pi * t), 0.0)
    return out


def _multiple_direction(
    table: MaterialTable, spec: np.ndarray, normal: np.ndarray, u: np.ndarray
) -> FloatArray:
    cdf = table.multiple_cdf[spec]
    at = np.clip((u[:, :1] >= cdf[:, 1:]).sum(1), 0, _BINS - 1)
    rows = np.arange(len(spec))
    low, high = cdf[rows, at], cdf[rows, at + 1]
    within = np.clip((u[:, 0] - low) / np.maximum(high - low, 1e-300), 0.0, 1.0)
    cos = ((at + within) / _BINS) ** 2
    phi = 2.0 * math.pi * u[:, 1]
    sin = np.sqrt(np.maximum(0.0, 1.0 - cos**2))
    return _world(normal, sin * np.cos(phi), sin * np.sin(phi), cos)


def _frame(n: np.ndarray) -> tuple[FloatArray, FloatArray]:
    """Two tangents of unit normals (Duff et al., JCGT 6(1), 2017)."""
    sign = np.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1.0 / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    tangent = np.stack([1 + sign * n[:, 0] ** 2 * a, sign * b, -sign * n[:, 0]], axis=1)
    bitangent = np.stack([b, sign + n[:, 1] ** 2 * a, -n[:, 1]], axis=1)
    return tangent, bitangent


def _world(normal: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> FloatArray:
    n = _unit(normal)
    tangent, bitangent = _frame(n)
    return _unit(tangent * x[:, None] + bitangent * y[:, None] + n * z[:, None])


def _unit(v: np.ndarray) -> FloatArray:
    v = np.asarray(v, np.float64)
    out: FloatArray = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return out


def _dot(a: np.ndarray, b: np.ndarray) -> FloatArray:
    out: FloatArray = np.einsum("ij,ij->i", a, b)
    return out


def _g1(cos: np.ndarray, a2: np.ndarray) -> FloatArray:
    c = np.maximum(cos, 1e-6)
    out: FloatArray = 2.0 / (1.0 + np.sqrt(1.0 + a2 * (1.0 / c**2 - 1.0)))
    return out


def _seen(normal: np.ndarray, wo: np.ndarray) -> FloatArray:
    """``wo``, lifted to just above the shading normal's horizon where a smooth normal faces
    away from the viewer, so that sampling and density see the same direction."""
    n, o = _unit(normal), _unit(wo)
    low = np.maximum(1e-4 - _dot(n, o), 0.0)[:, None]
    return np.where(low > 0, _unit(o + low * n), o)


class _Hit:
    """The flat factors of the three terms for one pair of directions per vertex."""

    def __init__(
        self,
        table: MaterialTable,
        material: np.ndarray,
        normal: np.ndarray,
        wo: np.ndarray,
        wi: np.ndarray,
        cos_o: np.ndarray,
    ) -> None:
        self.row = table.gloss_row[material]
        self.spec = table.spec_row[material]
        n, i = _unit(normal), _unit(wi)
        o = _seen(n, wo)
        h = _unit(o + i)
        self.cos_o = np.maximum(np.asarray(cos_o, np.float64), 1e-4)
        self.cos_i = _dot(n, i)
        self.cos_d = np.clip(_dot(o, h), 0.0, 1.0)
        a2 = table.alpha[material].astype(np.float64) ** 2
        #: perfectly smooth: the lobe is a mirror, which no chosen pair of directions meets
        self.smooth = a2 == 0
        a2 = np.where(self.smooth, 1.0, a2)
        cos_h = np.clip(_dot(n, h), 0.0, 1.0)
        d = a2 / (math.pi * (cos_h**2 * (a2 - 1) + 1) ** 2)
        up = self.cos_i > 0
        # the density of the lobe
        visible = np.where(self.smooth, 0.0, d * _g1(self.cos_o, a2) / (4.0 * self.cos_o))
        self.lobe = np.where(up, visible * _g1(self.cos_i, a2), 0.0)
        g_o = lookup_g(table, self.row, self.cos_o)
        norm = table.gloss_norm[self.row]
        both = g_o * lookup_g(table, self.row, self.cos_i) / np.maximum(norm, 1e-6)
        cosine = np.where(up, self.cos_i, 0.0) / math.pi
        self.multiple = np.where(norm > 1e-6, both, 0.0) * cosine
        self.pane = table.node_through[self.spec, 0] >= 0
        scale = table.interior_scale[self.spec]
        self.interior = np.where(self.pane, cosine * scale, 0.0)
        share_multiple, share_interior = _shares(table, self.spec, g_o)
        self.pdf = (
            np.where(up, (1 - share_multiple - share_interior) * visible, 0.0)
            + share_multiple * _multiple_density(table, self.spec, self.cos_i)
            + share_interior * cosine
        )


def _shares(
    table: MaterialTable, spec: np.ndarray, g_o: np.ndarray
) -> tuple[FloatArray, FloatArray]:
    """The shares of samples of the second term and of the interior, from flat numbers."""
    interior = np.where(table.node_through[spec, 0] >= 0, _PANE_DIFFUSE, 0.0)
    present = table.multiple_cdf[spec, -1] > 0
    return np.where(present, (1 - interior) * np.clip(g_o, 0.0, 1.0), 0.0), interior


def density(
    table: MaterialTable,
    material: np.ndarray,
    normal: np.ndarray,
    wo: np.ndarray,
    wi: np.ndarray,
    cos_o: np.ndarray,
) -> FloatArray:
    """Density per steradian with which :func:`sample` draws ``wi``."""
    return _Hit(table, material, normal, wo, wi, cos_o).pdf


def _symbols(
    first: np.ndarray, second: np.ndarray | int = _NONE, third: np.ndarray | int = _NONE
) -> IntArray:
    out = np.full((len(first), TERM_SYMBOLS), _NONE, np.int64)
    out[:, 0], out[:, 1], out[:, 2] = first, second, third
    return out


def terms(
    table: MaterialTable,
    material: np.ndarray,
    normal: np.ndarray,
    wo: np.ndarray,
    wi: np.ndarray,
    cos_o: np.ndarray,
) -> list[tuple[IntArray, FloatArray]]:
    """``f cos_i`` [sr^-1] as a sum of ``weight * prod spectrum[symbol]``.

    Each entry is ``(symbols (m, 3), weight (m,))``, ``-1`` for no symbol; one row for each of
    the ``m`` vertices. Light from below the surface has weight 0.
    """
    hit = _Hit(table, material, normal, wo, wi, cos_o)
    spec = hit.spec
    low, t = node_weights(hit.cos_d)
    out = [
        (_symbols(table.node_reflect[spec, low + step]), hit.lobe * part)
        for step, part in ((0, 1 - t), (1, t))
    ]
    out.append((_symbols(table.multiple_symbol[spec]), hit.multiple))
    if hit.pane.any():
        low_o, t_o = node_weights(np.clip(hit.cos_o, 0.0, 1.0))
        low_i, t_i = node_weights(np.clip(hit.cos_i, 0.0, 1.0))
        for step_o, part_o in ((0, 1 - t_o), (1, t_o)):
            for step_i, part_i in ((0, 1 - t_i), (1, t_i)):
                symbols = _symbols(
                    table.node_through[spec, low_o + step_o],
                    table.node_through[spec, low_i + step_i],
                    table.interior_symbol[spec],
                )
                out.append((symbols, hit.interior * part_o * part_i))
    return out


def _visible_normal(
    normal: np.ndarray, wo: np.ndarray, alpha: np.ndarray, u: np.ndarray
) -> FloatArray:
    """A microfacet normal seen from ``wo`` (Dupuy and Benyoub 2023)."""
    n, o = _unit(normal), _unit(wo)
    tangent, bitangent = _frame(n)
    local = np.stack([_dot(o, tangent) * alpha, _dot(o, bitangent) * alpha, _dot(o, n)], axis=1)
    v = _unit(local)
    z = (1.0 - u[:, 0]) * (1.0 + v[:, 2]) - v[:, 2]
    ring = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = 2.0 * math.pi * u[:, 1]
    x = (ring * np.cos(phi) + v[:, 0]) * alpha
    y = (ring * np.sin(phi) + v[:, 1]) * alpha
    height = np.maximum(z + v[:, 2], 0.0)
    return _world(n, x, y, height)


def sample(
    table: MaterialTable,
    material: np.ndarray,
    normal: np.ndarray,
    wo: np.ndarray,
    cos_o: np.ndarray,
    u: np.ndarray,
    cosine_direction: np.ndarray,
    v: np.ndarray,
) -> tuple[NDArray[np.float32], IntArray, FloatArray, NDArray[np.bool_]]:
    """The next direction of a path: ``(direction, symbols (m, 3), factor, sharp)``.

    ``sharp`` marks the samples that do not count as a diffuse bounce: those of the lobe
    itself on a surface whose own ``alpha`` is below :data:`~orss.render.materials.CAUSTIC_ALPHA`
    (a rougher lobe spreads light as a matt surface does). On a smooth surface that is the
    mirror direction (:func:`mirror`).

    ``u`` ``(m, 3)`` picks the direction (two numbers) and between the three densities (one);
    ``cosine_direction`` is the direction if the interior's is drawn. ``v`` ``(m, 3)`` picks
    the term and the nodes. ``factor`` is ``f cos / pdf`` without the chosen spectra; 0 ends
    the path.
    """
    alpha = table.alpha[material].astype(np.float64)
    o = _seen(normal, wo)
    h = _visible_normal(normal, o, alpha, np.asarray(u[:, :2], np.float64))
    reflected = 2.0 * _dot(o, h)[:, None] * h - o
    g_o = lookup_g(table, table.gloss_row[material], np.maximum(cos_o, 1e-4).astype(np.float64))
    rows_spec = table.spec_row[material]
    share_multiple, share_interior = _shares(table, rows_spec, g_o)
    wi = reflected
    from_interior = u[:, 2] < share_interior
    wi[from_interior] = cosine_direction[from_interior]
    lost = ~from_interior & (u[:, 2] < share_interior + share_multiple)
    if lost.any():
        wi[lost] = _multiple_direction(table, rows_spec[lost], normal[lost], u[lost, :2])
    smooth = alpha == 0
    mirrored = smooth & ~from_interior
    wi[mirrored] = reflected_about(normal, o)[mirrored]
    towards = wi.astype(np.float32)

    hit = _Hit(table, material, normal, o, towards, cos_o)
    total = hit.lobe + hit.multiple + hit.interior
    pick = v[:, 0] * total
    spec = hit.spec
    low, t = node_weights(hit.cos_d)
    symbols = _symbols(table.node_reflect[spec, low + (v[:, 1] < t)])
    multiple = (pick >= hit.lobe) & (pick < hit.lobe + hit.multiple)
    symbols[multiple, 0] = table.multiple_symbol[spec[multiple]]
    inside = hit.pane & (pick >= hit.lobe + hit.multiple) & (total > 0)
    if inside.any():
        rows = spec[inside]
        for column, cos, random in ((0, hit.cos_o, v[:, 1]), (1, hit.cos_i, v[:, 2])):
            lower, part = node_weights(np.clip(cos[inside], 0.0, 1.0))
            symbols[inside, column] = table.node_through[rows, lower + (random[inside] < part)]
        symbols[inside, 2] = table.interior_symbol[rows]
    factor = np.where(hit.cos_i > 0, total / np.maximum(hit.pdf, 1e-12), 0.0)
    sharp = ~from_interior & ~lost & (pick < hit.lobe) & (alpha < CAUSTIC_ALPHA)
    if mirrored.any():
        # F at the angle of incidence; drawn with the probability left over by the interior
        low, t = node_weights(np.clip(hit.cos_o[mirrored], 0.0, 1.0))
        node = low + (v[mirrored, 1] < t)
        symbols[mirrored] = _symbols(table.node_reflect[spec[mirrored], node])
        left = 1.0 - share_interior[mirrored]
        factor[mirrored] = np.where(hit.cos_i[mirrored] > 0, 1.0 / left, 0.0)
        sharp |= mirrored
    return towards, symbols, factor, sharp


def reflected_about(normal: np.ndarray, wo: np.ndarray) -> FloatArray:
    """The mirror direction of ``wo`` about ``normal``."""
    n, o = _unit(normal), _unit(wo)
    out: FloatArray = 2.0 * _dot(n, o)[:, None] * n - o
    return out


def mirror(
    table: MaterialTable, material: np.ndarray, cos_o: np.ndarray
) -> list[tuple[IntArray, FloatArray]]:
    """A smooth surface's mirror term, ``F`` at the angle of incidence, as :func:`terms`:
    the radiance seen is this times the radiance from the mirror direction."""
    spec = table.spec_row[material]
    low, t = node_weights(np.clip(cos_o, 0.0, 1.0))
    return [
        (_symbols(table.node_reflect[spec, low + step]), np.asarray(part, np.float64))
        for step, part in ((0, 1 - t), (1, t))
    ]
