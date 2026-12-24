"""A ramp: materials in an order, and one noise value per point saying where the point lies
between the first and the last (docs/development/design/open-ground.md).

With ``u`` uniform on [0, 1] and ``c`` the summed share up to a stop, the weight of all stops up
to it is the conditional distribution of the Plackett copula with odds ratio ``t = 1 / mix**2``
(Plackett, J. Am. Stat. Assoc. 60, 516-522, 1965; checked numerically in the design note). Its
mean over ``u`` is ``c`` for every ``mix``, and its mean over ``a <= u <= b`` is
``(C(b, c) - C(a, c)) / (b - a)`` with ``C`` the copula itself.

Both are written without differences of large numbers: with ``a = t - 1`` the numerator
``s - 2 c t`` of the conditional distribution is ``1 - 2 c + a (u - c)`` and its discriminant
``s**2 - 4 u c t a`` is ``1 + 2 a (u + c - 2 u c) + a**2 (u - c)**2``, a sum of terms of 0 or
more.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from orss.scene.surface._common import (
    CHUNK_POINTS,
    FloatArray,
    as_points,
    require,
    require_positive,
    require_seed,
)
from orss.scene.surface.areas import Area, InsideAreas
from orss.scene.surface.follow import Follow
from orss.scene.surface.noise import Warp, turned_points, uniform_noise, warp_points


def _odds(mix: float) -> float:
    require(bool(0.0 < mix <= 1.0), "mix", f"must be above 0 and at most 1, got {mix!r}")
    return 1.0 / (mix * mix)


def _discriminant(u: FloatArray, c: float, a: float) -> FloatArray:
    return np.asarray(1.0 + 2.0 * a * (u + c - 2.0 * u * c) + (a * (u - c)) ** 2, dtype=np.float64)


def _summed(shares: Sequence[float]) -> FloatArray:
    """``0, s_1, s_1 + s_2, ..., 1``."""
    values = np.array(shares, dtype=np.float64)
    require(
        len(values) >= 2 and bool(np.all(values > 0)) and abs(float(values.sum()) - 1.0) < 1e-6,
        "shares",
        "must be two or more values above 0 that sum to 1",
    )
    out = np.concatenate([[0.0], np.cumsum(values) / values.sum()])
    out[-1] = 1.0
    return out


def ramp_weights(u: npt.ArrayLike, shares: Sequence[float], mix: float) -> FloatArray:
    """The weight of each stop at places ``u`` on the ramp.

    ``w_k = W(u, c_k) - W(u, c_{k-1})`` with ``c_k`` the summed shares and
    ``W(u, c) = (1 - (s - 2 c t) / sqrt(s**2 - 4 u c t (t - 1))) / 2``,
    ``s = 1 + (t - 1)(u + c)``, ``t = 1 / mix**2`` (``W = c`` at ``t = 1``).

    Args:
        u: places, shape ``(n,)``, from 0 (the first stop's end) to 1 (the last's).
        shares: mean share of each stop, above 0, summing to 1.
        mix: above 0 and at most 1; small values give patches of one stop with sharp edges, 1
            the shares everywhere.

    Returns:
        Shape ``(n, len(shares))``: weights of 0 or more, each row summing to 1.
    """
    at = np.asarray(u, dtype=np.float64)
    require(at.ndim == 1 and bool(np.all((at >= 0) & (at <= 1))), "u", "must be from 0 to 1")
    summed = _summed(shares)
    a = _odds(mix) - 1.0
    total = np.zeros((len(at), len(summed)))
    total[:, -1] = 1.0
    for k in range(1, len(summed) - 1):
        c = float(summed[k])
        below = 0.5 * (1.0 - (1.0 - 2.0 * c + a * (at - c)) / np.sqrt(_discriminant(at, c, a)))
        # rounding must not make a weight negative
        total[:, k] = np.clip(below, total[:, k - 1], 1.0)
    return np.diff(total, axis=1)


def ramp_mean_weights(shares: Sequence[float], mix: float, start: float, stop: float) -> FloatArray:
    """The mean of :func:`ramp_weights` over ``start <= u <= stop``, shape ``(len(shares),)``.

    From ``C(u, c) = 2 u c t / (s + sqrt(s**2 - 4 u c t (t - 1)))``, whose derivative in ``u``
    is ``W``. At ``start == stop`` it is the weights there.
    """
    require(0.0 <= start <= stop <= 1.0, "start", "needs 0 <= start <= stop <= 1")
    if stop - start < 1e-9:
        return np.asarray(ramp_weights([start], shares, mix)[0], dtype=np.float64)
    summed = _summed(shares)
    t = _odds(mix)
    a = t - 1.0

    def copula(u: float, c: float) -> float:
        root = math.sqrt(float(_discriminant(np.array([u]), c, a)[0]))
        return 2.0 * u * c * t / (1.0 + a * (u + c) + root)

    below = np.array(
        [(copula(stop, float(c)) - copula(start, float(c))) / (stop - start) for c in summed]
    )
    return np.diff(below)


@dataclass(frozen=True)
class Ramp:
    """The weights of the stops of a ramp at world positions.

    The place ``u`` is :func:`~orss.scene.surface.noise.uniform_noise` of the point's distance
    along ``direction_deg`` divided by ``stretch`` and its distance across it. Inside an area
    ``u`` is moved into that area's part of the ramp, ``start + (stop - start) u``. With
    ``follow``, ``u`` is first mixed with the rank of the terrain (:class:`Follow`).

    Attributes:
        seed: 64-bit seed of the pattern.
        shares: mean share of each stop, summing to 1.
        scales_m: feature sizes of the noise, metres.
        mix: see :func:`ramp_weights`.
        stretch: 1 or more.
        direction_deg: degrees counter-clockwise from east.
        areas: ``((outer, holes), start, stop)``; where they overlap the last counts.
        warps: domain warping applied first, so that the direction of the patches drifts.
    """

    seed: int
    shares: tuple[float, ...]
    scales_m: tuple[float, ...] = (48.0, 16.0, 5.0, 1.6, 0.5)
    mix: float = 0.35
    stretch: float = 1.0
    direction_deg: float = 0.0
    areas: tuple[tuple[Area, float, float], ...] = ()
    follow: Follow | None = None
    """Draws the places towards the terrain, before the areas take their parts."""
    warps: tuple[Warp, ...] = ()

    def __post_init__(self) -> None:
        require_seed(self.seed)
        require_positive(self.stretch, "stretch")
        _summed(self.shares)
        _odds(self.mix)

    @cached_property
    def _outlines(self) -> InsideAreas:
        return InsideAreas(tuple(area for area, _, _ in self.areas))

    def positions(self, points_m: npt.ArrayLike) -> FloatArray:
        """Where the noise is read for these points: bent, turned and shortened along the
        direction, so that features are long there."""
        points = as_points(points_m)
        return turned_points(
            warp_points(points, self.seed, self.warps), self.direction_deg, self.stretch
        )

    def places(self, points_m: npt.ArrayLike) -> FloatArray:
        """Where on the ramp each point lies, shape ``(n,)``, from 0 to 1."""
        points = as_points(points_m)
        turned = self.positions(points)
        u = np.clip(uniform_noise(turned, self.seed, self.scales_m), 0.0, 1.0)
        if self.follow is not None:
            u = self.follow.places(points, u)
        if self.areas:
            found = self._outlines.last_area(points)
            ranges = np.array([(start, stop) for _, start, stop in self.areas] + [(0.0, 1.0)])
            low, high = ranges[found, 0], ranges[found, 1]  # -1: the whole ramp
            u = low + (high - low) * u
        return np.asarray(u, dtype=np.float64)

    def weights(self, points_m: npt.ArrayLike) -> FloatArray:
        """The weight of each stop at each point, shape ``(n, stops)``."""
        points = as_points(points_m)
        out = np.empty((len(points), len(self.shares)))
        for start in range(0, len(points), CHUNK_POINTS):
            sel = slice(start, start + CHUNK_POINTS)
            out[sel] = ramp_weights(self.places(points[sel]), self.shares, self.mix)
        return out
