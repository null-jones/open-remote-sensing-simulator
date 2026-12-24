"""Coverage fields: each gives the fraction ``c`` in [0, 1] of a material at world positions.

All fields are frozen dataclasses with ``evaluate(points_m)``; ``points_m`` has shape
``(n, 2)`` in metres in a right-handed map frame, angles are degrees counter-clockwise from
the +x axis. The value at a point depends only on that point, the parameters and the seed.

Default sizes and amounts here are the author's choice, for looking plausible from above;
cited values belong to the recipes (ADR-0002, rule 2).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import Literal

import numpy as np
import numpy.typing as npt

from orss.scene.surface._common import (
    CoverageField,
    FloatArray,
    IntArray,
    as_points,
    ramp_below,
    require,
    require_fraction,
    require_non_negative,
    require_positive,
    require_range,
    require_seed,
    smoothstep,
)
from orss.scene.surface._index import GridIndex, segment_boxes, segment_distance, split_segments
from orss.scene.surface._scatter import Scattered, TileCache, Unkept, log_uniform, touching
from orss.scene.surface.noise import (
    Warp,
    cellular_noise,
    derive_seed,
    lattice_hash,
    turned_points,
    uniform_from_hash,
    uniform_noise,
    warp_points,
)

Points = tuple[tuple[float, float], ...]
_Value = Callable[[FloatArray, IntArray], FloatArray]
_Shapes = tuple[GridIndex, _Value]
_Discs = tuple[GridIndex, tuple[_Shapes, ...]]


_CLUSTER_POWER = 3
_CLUSTER_STREAM = 600


@dataclass(frozen=True)
class Cluster:
    """A slow field that gathers things into some places and thins them out elsewhere.

    The local density is ``m(x)`` times the mean, ``m = 1 - k + k (p + 1) u**p`` with ``p = 3``,
    ``u`` uniform noise of feature size ``scale_m`` and ``k = contrast``. ``m`` is at least
    ``1 - k``, at most ``1 + 3 k``, and has mean 1, so the mean density is unchanged.
    """

    scale_m: float
    contrast: float = 0.7

    def __post_init__(self) -> None:
        require_positive(self.scale_m, "scale_m")
        require_fraction(self.contrast, "contrast")

    @property
    def peak(self) -> float:
        """The largest density factor."""
        return 1.0 + _CLUSTER_POWER * self.contrast

    def factor(self, points_m: FloatArray, seed: int) -> FloatArray:
        """``m`` at the points."""
        u = uniform_noise(
            points_m, derive_seed(seed, _CLUSTER_STREAM), (self.scale_m, self.scale_m / 3.0)
        )
        return np.asarray(
            1.0 - self.contrast + self.contrast * (_CLUSTER_POWER + 1) * u**_CLUSTER_POWER,
            dtype=np.float64,
        )

    def thin(self, items: Scattered, seed: int) -> Scattered:
        """The items of a process of ``peak`` times the density that the field keeps."""
        kept = items.uniform(99) * self.peak < self.factor(items.centres_m, seed)
        return Scattered(items.centres_m[kept], items.hashes[kept])


def _band(p: FloatArray, u: FloatArray, soft: float = 0.2) -> FloatArray:
    """Cover with probability ``p``, decided by the grain ``u`` (uniform and independent of
    ``p``): the mean over ``u`` is ``p``, and the edge between grains is a little soft."""
    width = np.minimum(soft, 2.0 * np.minimum(p, 1.0 - p))
    hard = (u > 1.0 - p).astype(np.float64)
    ramp = smoothstep((u - (1.0 - p)) / np.maximum(width, 1e-12) + 0.5)
    out = np.where(width > 1e-9, ramp, hard)
    return np.asarray(np.where(p >= 1.0, 1.0, np.where(p <= 0.0, 0.0, out)), dtype=np.float64)


@lru_cache(maxsize=64)
def _threshold_table(width: float) -> tuple[FloatArray, FloatArray]:
    """``(mean, threshold)`` of ``smoothstep((u - t) / width)`` over uniform ``u``, mean rising."""
    threshold = np.linspace(1.0, -width, 8193)

    def integral(x: FloatArray) -> FloatArray:
        inner = np.clip(x, 0.0, 1.0)
        return np.asarray(inner**3 - inner**4 / 2.0 + np.maximum(x - 1.0, 0.0), np.float64)

    mean = width * (integral((1.0 - threshold) / width) - integral(-threshold / width))
    return mean, threshold


def _graded(u: FloatArray, local: FloatArray, width: float) -> FloatArray:
    """Cover rising smoothly over ``width`` of the noise value, with mean ``local`` over ``u``."""
    mean, threshold = _threshold_table(width)
    out = smoothstep((u - np.interp(local, mean, threshold)) / width)
    return np.asarray(out, dtype=np.float64)


def _own_grain(grain: FloatArray, offset: FloatArray) -> FloatArray:
    """The grain as one item sees it, still uniform. Items with offsets of their own cover
    independently, so that where soft edges overlap the covers add up as the shapes do."""
    return np.asarray(np.mod(grain + offset, 1.0), dtype=np.float64)


def _grain(points_m: FloatArray, seed: int, size_m: float) -> FloatArray:
    return uniform_noise(points_m, derive_seed(seed, 610), (size_m, size_m / 4.0), (1.0, 0.8))


@lru_cache(maxsize=64)
def _footprint_factor(
    cluster: Cluster, size_m: tuple[float, float], shape: str, aspect_min: float
) -> FloatArray:
    """Values of the cluster's density factor averaged over where the patches that cover a
    point can be centred (mean 1), sampled with a fixed seed.

    A point is covered by no patch with probability ``exp(-lambda E[A] M)``, ``M`` the factor
    averaged over one patch's footprint about the point, patches weighted by their area.
    """
    places, offsets = 8000, 128
    rng = np.random.default_rng(np.random.SeedSequence(0x0FF5E7))
    at = rng.uniform(0.0, 997.0 * cluster.scale_m, (places, 1, 2))
    u = rng.random((4, places, offsets))
    low, high = size_m
    size = np.sqrt(low**2 + u[0] * (high**2 - low**2))  # log-uniform, weighted by area
    if shape == "rectangle":
        aspect = np.sqrt(aspect_min**2 + u[1] * (1.0 - aspect_min**2))
        offset = np.stack([(u[2] - 0.5) * size, (u[3] - 0.5) * size * aspect], axis=-1)
    else:
        radius = size / 2.0 * np.sqrt(u[2])
        angle = 2.0 * np.pi * u[3]
        offset = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
    values = cluster.factor((at + offset).reshape(-1, 2), 0).reshape(places, offsets)
    mean = values.mean(axis=1)
    return np.asarray(mean / mean.mean(), dtype=np.float64)


def spread_peak(coverage: float, spread: float) -> float:
    """The most that a :class:`NoiseCover` of this mean ``coverage`` and ``spread`` above 0
    covers anywhere (at strength 1, without cluster, modulation or a raising ``amount``)."""
    return float(_graded(np.ones(1), np.full(1, coverage), spread)[0])


@dataclass(frozen=True)
class Uniform:
    """The same coverage everywhere."""

    coverage: float

    def __post_init__(self) -> None:
        require_fraction(self.coverage, "coverage")

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """``coverage`` at every point."""
        return np.full(len(as_points(points_m)), self.coverage)


@dataclass(frozen=True)
class NoiseCover:
    """Irregular blotches that cover a requested fraction of the ground.

    ``c = smoothstep((u - (1 - a)) / s + 1/2)`` with ``u`` uniform noise
    (:func:`~orss.scene.surface.noise.uniform_noise`), ``a`` the local coverage and
    ``s = min(softness, 2a, 2 - 2a)``. The symmetric ramp makes the mean of ``c`` equal ``a``
    for every softness, to the accuracy of the noise distribution (about 0.002).

    Attributes:
        coverage: requested mean coverage, 0 to 1.
        seed: 64-bit seed.
        scales_m: feature sizes of the noise octaves, metres; large and small together give
            blotches of many sizes.
        weights: relative amplitude of each octave (default ``sqrt(scale)``).
        softness: width of the edge in units of ``u``: 0 hard-edged, 1 a gradual haze.
        warps: domain warping, which turns round blobs into ragged, stretched ones.
        amount: optional field multiplying the coverage locally (more dirt near an edge).
    """

    coverage: float
    seed: int
    scales_m: tuple[float, ...] = (6.0, 2.0, 0.6, 0.2)
    weights: tuple[float, ...] | None = None
    softness: float = 0.2
    warps: tuple[Warp, ...] = ()
    amount: CoverageField | None = None
    cluster: Cluster | None = None
    strength: float = 1.0
    grain_m: float = 0.0
    spread: float = 0.0
    modulation: Cluster | None = None
    stretch: float = 1.0
    direction_deg: float = 0.0
    offset_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        require_positive(self.stretch, "stretch")
        require(0.0 <= self.spread <= 10.0, "spread", "must be from 0 to 10")
        require_fraction(self.strength, "strength")
        require_non_negative(self.grain_m, "grain_m")
        require_fraction(self.coverage, "coverage")
        require_fraction(self.softness, "softness")
        require_seed(self.seed)
        uniform_noise(np.empty((0, 2)), self.seed, self.scales_m, self.weights)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """Coverage at the points."""
        points = as_points(points_m)
        if self.amount is not None:  # elsewhere there is nothing to work out
            amount = self.amount.evaluate(points)
            out = np.zeros(len(points))
            some = np.flatnonzero(amount > 0.0)
            out[some] = self._cover(points[some], amount[some])
            return out
        return self._cover(points, None)

    def _cover(self, points: FloatArray, amount: FloatArray | None) -> FloatArray:
        local = np.full(len(points), float(self.coverage))
        if self.cluster is not None and 0.0 < self.coverage < 1.0:
            # so that the local coverage cannot pass 1, which would lower the mean
            most = (1.0 / self.coverage - 1.0) / _CLUSTER_POWER
            gathered = Cluster(self.cluster.scale_m, min(self.cluster.contrast, most))
            local *= gathered.factor(points, self.seed)
        if self.modulation is not None and 0.0 < self.coverage < 1.0:
            # A broad, even rise and fall of the local coverage about its mean.
            scale = self.modulation.scale_m
            broad = uniform_noise(points, derive_seed(self.seed, 620), (scale, scale / 2.5))
            # As much down as up, and never past 0 or 1: nothing is cut off, so the mean
            # stays, also on top of a cluster.
            swing = self.modulation.contrast * np.minimum(local, 1.0 - local)
            local = local + swing * (2.0 * broad - 1.0)
        if amount is not None:
            local *= amount
        wanted = local > 0.0
        u = np.zeros(len(points))
        u[wanted] = uniform_noise(
            turned_points(
                warp_points(points[wanted], self.seed, self.warps),
                self.direction_deg,
                self.stretch,
                self.offset_m,
            ),
            self.seed,
            self.scales_m,
            self.weights,
        )
        if self.spread > 0.0:
            out = _graded(u, local, self.spread)
        else:
            width = np.minimum(self.softness, 2.0 * np.minimum(local, 1.0 - local))
            hard = (u > 1.0 - local).astype(np.float64)
            soft = smoothstep((u - (1.0 - local)) / np.maximum(width, 1e-12) + 0.5)
            out = np.where(width > 1e-9, soft, hard)
        out[local <= 0.0] = 0.0
        out[local >= 1.0] = 1.0
        if self.grain_m > 0.0:
            part = (out > 0.0) & (out < 1.0)
            out[part] = _band(out[part], _grain(points[part], self.seed, self.grain_m))
        return np.asarray(self.strength * out, dtype=np.float64)


@dataclass(frozen=True)
class Patches(Unkept):
    """Randomly placed patches: repairs, resurfaced areas, replaced slabs.

    Patches are a Poisson process and may overlap (a Boolean model), so the mean coverage is
    ``c = 1 - exp(-lambda E[A])`` with ``lambda`` patches per square metre of mean area
    ``E[A]``. Give either ``coverage`` or ``density_per_m2``. The long side (or diameter) is
    log-uniform in ``size_m``. For rectangles ``E[A] = E[L**2] (1 + aspect_min) / 2`` with
    ``E[L**2] = (b**2 - a**2) / (2 ln(b/a))``. Irregular shapes have radius
    ``R (1 + sum_k a_k cos(k t + p_k))``, of area ``pi R**2 (1 + sum_k a_k**2 / 2)``.

    With soft edges or a cluster the density rests on approximations, and a high requested
    coverage can come out short: by up to about 0.006 at 0.6 (nothing measurable at 0.3).

    Attributes:
        angle_deg, angle_jitter_deg: orientation of rectangles and its spread.
        ragged_m: how far edges wander from the ideal shape, metres.
        seam_m: above 0, cover only a band this wide inside each patch's edge (the sealed seam
            of a repair); the same seed and parameters with 0 give the patches themselves.
    """

    seed: int
    coverage: float | None = None
    density_per_m2: float | None = None
    size_m: tuple[float, float] = (0.6, 4.0)
    shape: Literal["rectangle", "irregular"] = "rectangle"
    aspect_min: float = 0.3
    angle_deg: float = 0.0
    angle_jitter_deg: float = 2.0
    ragged_m: float = 0.03
    seam_m: float = 0.0
    cluster: Cluster | None = None
    strength: tuple[float, float] = (1.0, 1.0)
    edge_m: float = 0.0

    _HARMONICS = ((2, 0.22), (3, 0.16), (5, 0.1))

    def __post_init__(self) -> None:
        require_seed(self.seed)
        require(
            (self.coverage is None) != (self.density_per_m2 is None),
            "coverage",
            "give exactly one of coverage and density_per_m2",
        )
        if self.coverage is not None:
            require(0.0 <= self.coverage < 1.0, "coverage", "must be from 0 to below 1")
        if self.density_per_m2 is not None:
            require_non_negative(self.density_per_m2, "density_per_m2")
        require_range(self.size_m, "size_m")
        require(self.shape in ("rectangle", "irregular"), "shape", "rectangle or irregular")
        require(0.0 < self.aspect_min <= 1.0, "aspect_min", "must be above 0 and at most 1")
        require_non_negative(self.angle_jitter_deg, "angle_jitter_deg")
        require(bool(np.isfinite(self.angle_deg)), "angle_deg", "must be finite")
        require_non_negative(self.ragged_m, "ragged_m")
        require_non_negative(self.seam_m, "seam_m")
        require_range(self.strength, "strength")
        require(self.strength[1] <= 1.0, "strength", "must be at most 1")
        require(
            0.0 <= self.edge_m <= self.size_m[0],
            "edge_m",
            f"must be from 0 to the smallest size, {self.size_m[0]!r}",
        )

    @property
    def mean_area_m2(self) -> float:
        """Expected area of one patch."""
        low, high = self.size_m
        second = low**2 if low == high else (high**2 - low**2) / (2.0 * np.log(high / low))
        if self.shape == "rectangle":
            return float(second * (1.0 + self.aspect_min) / 2.0)
        bumps = sum(amp**2 / 3.0 for _, amp in self._HARMONICS) / 2.0
        return float(np.pi / 4.0 * second * (1.0 + bumps))

    @cached_property
    def density(self) -> float:
        """Patches per square metre."""
        if self.density_per_m2 is not None:
            return self.density_per_m2
        assert self.coverage is not None  # noqa: S101 - checked in __post_init__
        plain = float(-np.log1p(-self.coverage) / self.mean_area_m2)
        if self.cluster is None or plain == 0.0:
            return plain
        # Gathered patches overlap more: find the density whose mean coverage over the values
        # of the slow field, as a patch's footprint averages it, is the requested one.
        factor = _footprint_factor(self.cluster, self.size_m, self.shape, self.aspect_min)
        low, high = plain, 100.0 * plain
        for _ in range(60):
            middle = (low + high) / 2.0
            covered = 1.0 - np.mean(np.exp(-middle * self.mean_area_m2 * factor))
            low, high = (middle, high) if covered < self.coverage else (low, middle)
        return float(low)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """1 inside a patch, else 0."""
        points = as_points(points_m)
        out = np.zeros(len(points))
        if self.density == 0.0:
            return out
        warps = self._warps
        for at, (index, value) in self._tiles.groups(points):
            chunk = points[at]
            near = index.occupied(chunk)
            found = np.zeros(len(chunk))
            moved = warp_points(chunk[near], self.seed, warps)
            if self.edge_m > 0.0:
                grain = _grain(chunk[near], self.seed, self.edge_m / 2.0)
                moved = np.column_stack([moved, grain])
            found[near] = index.reduce(moved, value)
            out[at] = found
        return out

    @property
    def _warps(self) -> tuple[Warp, ...]:
        if not self.ragged_m:
            return ()
        return (Warp(self.ragged_m, 0.5), Warp(self.ragged_m * 0.4, 0.09))

    @property
    def _margin_m(self) -> float:
        return float(sum(warp.reach_m for warp in self._warps)) + self.edge_m / 2.0

    @cached_property
    def _tiles(self) -> "TileCache[_Shapes]":
        high = self.size_m[1]
        bulge = 1.0 + sum(amp for _, amp in self._HARMONICS)
        reach = high * (0.5 * bulge if self.shape == "irregular" else 0.75)
        peak = 1.0 if self.cluster is None else self.cluster.peak

        def extent(items: Scattered) -> FloatArray:
            size = log_uniform(items.uniform(1), *self.size_m)
            return np.asarray(size * (reach / high) + self._margin_m, dtype=np.float64)

        density = self.density * peak
        return TileCache(self._shapes, self.seed, density, reach + self._margin_m, extent)

    def _shapes(
        self, items: Scattered, low_m: FloatArray | None, high_m: FloatArray | None
    ) -> "_Shapes":
        bulge = 1.0 + sum(amp for _, amp in self._HARMONICS)
        if self.cluster is not None:
            items = self.cluster.thin(items, self.seed)
        size = log_uniform(items.uniform(1), *self.size_m)
        centres = items.centres_m
        if self.shape == "rectangle":
            aspect = self.aspect_min + (1.0 - self.aspect_min) * items.uniform(2)
            half = np.stack([size, size * aspect], axis=1) / 2.0
            radius = np.hypot(half[:, 0], half[:, 1])
        else:
            radius = size / 2.0 * bulge
        grown = radius[:, None] + self._margin_m
        boxes = np.concatenate([centres - grown, centres + grown], axis=1)
        keep = touching(boxes, low_m, high_m)
        items = Scattered(centres[keep], items.hashes[keep])
        centres, size, boxes = items.centres_m, size[keep], boxes[keep]
        if self.shape == "rectangle":
            half = half[keep]
        low, high = self.strength
        strength = low + (high - low) * items.uniform(4)
        # A soft edge as wide as the patch, or its short side, at most. It adds as much area
        # outside as it takes away inside, plus the corners (e**2 / 3 for a rectangle,
        # pi e**2 / 12 for a disc): the patch is made that much smaller.
        if self.shape == "rectangle":
            edge = np.minimum(self.edge_m, 2.0 * half.min(axis=1))
            area = 4.0 * half[:, 0] * half[:, 1]
            half = half * np.sqrt(1.0 - edge**2 / (3.0 * area))[:, None]
        else:
            edge = np.minimum(self.edge_m, size)
            size = np.sqrt(size**2 - edge**2 / 3.0)

        offset = items.uniform(50)

        def cover(p: FloatArray, i: IntArray, depth: FloatArray) -> FloatArray:
            """What item ``i`` covers at depth ``depth`` metres inside its edge."""
            if self.edge_m > 0.0:
                part = np.clip(depth / edge[i] + 0.5, 0.0, 1.0)
                inside = _band(part, _own_grain(p[:, 2], offset[i]))
                if self.seam_m > 0.0:
                    inside = inside * (depth <= self.seam_m)
            else:
                hard = depth >= 0.0
                if self.seam_m > 0.0:
                    hard &= depth <= self.seam_m
                inside = hard.astype(np.float64)
            return np.asarray(strength[i] * inside, dtype=np.float64)

        if self.shape == "rectangle":
            turn = np.radians(
                self.angle_deg + self.angle_jitter_deg * (2.0 * items.uniform(3) - 1.0)
            )
            cos, sin = np.cos(turn), np.sin(turn)

            def value(p: FloatArray, i: IntArray) -> FloatArray:
                rel = p[:, :2] - centres[i]
                along = rel[:, 0] * cos[i] + rel[:, 1] * sin[i]
                across = rel[:, 1] * cos[i] - rel[:, 0] * sin[i]
                depth = np.minimum(half[i, 0] - np.abs(along), half[i, 1] - np.abs(across))
                return cover(p, i, depth)

        else:
            shape = _Harmonics.draw(items, self._HARMONICS, 10)
            base = size / 2.0

            def value(p: FloatArray, i: IntArray) -> FloatArray:
                rel = p[:, :2] - centres[i]
                limit = base[i] * shape.factor(np.arctan2(rel[:, 1], rel[:, 0]), i)
                return cover(p, i, limit - np.hypot(rel[:, 0], rel[:, 1]))

        return GridIndex(boxes), value


@dataclass(frozen=True)
class _Harmonics:
    """``1 + sum_k a_k cos(k t + p_k)`` per item."""

    orders: tuple[int, ...]
    amplitudes: FloatArray
    phases: FloatArray

    @classmethod
    def draw(
        cls, items: Scattered, harmonics: tuple[tuple[int, float], ...], stream: int
    ) -> "_Harmonics":
        amps = np.stack(
            [amp * items.uniform(stream + 2 * n) for n, (_, amp) in enumerate(harmonics)], axis=1
        )
        phases = np.stack(
            [2.0 * np.pi * items.uniform(stream + 2 * n + 1) for n in range(len(harmonics))],
            axis=1,
        )
        return cls(tuple(k for k, _ in harmonics), amps, phases)

    def factor(self, angle_rad: FloatArray, item: IntArray) -> FloatArray:
        out = np.ones(len(item))
        for n, order in enumerate(self.orders):
            out += self.amplitudes[item, n] * np.cos(order * angle_rad + self.phases[item, n])
        return out


@dataclass(frozen=True)
class Spots(Unkept):
    """Stains, drips and tufts: soft, irregular spots, placed by hand or at random.

    Each spot has radius ``R (1 + sum_k a_k cos(k t + p_k))`` and a ramp of relative width
    ``softness`` at its edge; its centre is darker (stronger) than its rim by ``core``. With
    ``droplets`` above zero each spot has that many small satellites within three radii, as
    dripping and splashing leave. Where spots overlap the strongest wins.

    Attributes:
        centres: positions for placed spots, metres; or ``None`` for random ones.
        density_per_m2: random spots per square metre (with ``centres=None``).
        diameter_m: range of diameters, log-uniform.
        strength: range of peak coverage.
        scatter_m: placed spots are moved randomly by up to this much.
        presence: the chance that each spot is there at all (the share of bays with a stain).
    """

    seed: int
    centres: Points | None = None
    density_per_m2: float | None = None
    diameter_m: tuple[float, float] = (0.15, 0.8)
    strength: tuple[float, float] = (0.4, 0.95)
    softness: float = 0.5
    irregularity: float = 1.0
    core: float = 0.3
    droplets: int = 0
    scatter_m: float = 0.0
    presence: float = 1.0
    cluster: Cluster | None = None
    edge_m: float = 0.0

    _HARMONICS = ((2, 0.2), (3, 0.16), (5, 0.1), (9, 0.06))

    def __post_init__(self) -> None:
        require_seed(self.seed)
        require(
            (self.centres is None) != (self.density_per_m2 is None),
            "centres",
            "give exactly one of centres and density_per_m2",
        )
        if self.density_per_m2 is not None:
            require_non_negative(self.density_per_m2, "density_per_m2")
        require_range(self.diameter_m, "diameter_m")
        require_range(self.strength, "strength")
        require(self.strength[1] <= 1.0, "strength", "must be at most 1")
        require_fraction(self.softness, "softness")
        require(0.0 <= self.irregularity <= 1.5, "irregularity", "must be from 0 to 1.5")
        require_fraction(self.core, "core")
        require(0 <= self.droplets <= 40, "droplets", "must be from 0 to 40")
        require_non_negative(self.scatter_m, "scatter_m")
        require_fraction(self.presence, "presence")
        require(
            self.cluster is None or self.centres is None,
            "cluster",
            "only random spots (density_per_m2) can be clustered",
        )
        require_non_negative(self.edge_m, "edge_m")

    def _placed(self, centres: Points) -> Scattered:
        xy = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
        # Hash the coordinates, not the position in the list, to the millimetre, so that -0.0
        # and 0.0 (or 0.1 + 0.2 and 0.3) are one place.
        written = np.round(xy, 3) + 0.0
        bits = written.view(np.int64) if xy.size else written.astype(np.int64)
        hashes = lattice_hash(bits[:, 0], bits[:, 1], derive_seed(self.seed, 9))
        move = np.stack([uniform_from_hash(hashes, 101), uniform_from_hash(hashes, 102)], axis=1)
        return Scattered(xy + self.scatter_m * (2.0 * move - 1.0), hashes)

    @property
    def _reach_factor(self) -> float:
        bumps = self.irregularity * sum(a for _, a in self._HARMONICS)
        return (1.0 + bumps) * (1.0 + self.softness / 2.0)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """Coverage at the points."""
        points = as_points(points_m)
        out = np.zeros(len(points))
        if self.density_per_m2 == 0.0 or (self.centres is not None and len(self.centres) == 0):
            return out
        groups = (
            ((slice(None), self._drawn),)
            if self.centres is not None
            else self._tiles.groups(points)
        )
        warps = self._warps
        for at, (index, layers) in groups:
            chunk = points[at]
            near = index.occupied(chunk)
            moved = warp_points(chunk[near], self.seed, warps) if warps else chunk[near]
            if self.edge_m > 0.0:
                grain = _grain(chunk[near], self.seed, self.edge_m / 2.0)
                moved = np.column_stack([moved, grain])
            found = np.zeros(len(chunk))
            covered = np.zeros(len(moved))
            for discs, value in layers:
                covered = np.maximum(covered, discs.reduce(moved, value))
            found[near] = covered
            out[at] = found
        return out

    @property
    def _warps(self) -> tuple[Warp, ...]:
        radius = self.diameter_m[1] / 2.0
        ragged = self.irregularity * radius * 0.25
        if not ragged:
            return ()
        return (Warp(ragged, max(radius, 0.05)), Warp(ragged * 0.35, max(radius / 5.0, 0.02)))

    @property
    def _margin_m(self) -> float:
        return float(sum(warp.reach_m for warp in self._warps)) + self.edge_m / 2.0

    @property
    def _reach_m(self) -> float:
        radius = self.diameter_m[1] / 2.0
        return radius * self._reach_factor * (4.0 if self.droplets else 1.0)

    @cached_property
    def _drawn(self) -> "_Discs":
        assert self.centres is not None  # noqa: S101 - placed spots
        return self._shapes(self._placed(self.centres), None, None)

    @cached_property
    def _tiles(self) -> "TileCache[_Discs]":
        assert self.density_per_m2 is not None  # noqa: S101 - checked in __post_init__
        peak = 1.0 if self.cluster is None else self.cluster.peak

        def extent(items: Scattered) -> FloatArray:
            diameter = log_uniform(items.uniform(1), *self.diameter_m)
            return np.asarray(
                self._reach_m * (diameter / self.diameter_m[1]) + self._margin_m, dtype=np.float64
            )

        density = self.density_per_m2 * peak
        reach = self._reach_m + self._margin_m
        return TileCache(self._shapes, self.seed, density, reach, extent)

    def _shapes(
        self, items: Scattered, low_m: FloatArray | None, high_m: FloatArray | None
    ) -> "_Discs":
        if self.cluster is not None:
            items = self.cluster.thin(items, self.seed)
        grown = self._reach_m + self._margin_m
        boxes = np.concatenate([items.centres_m - grown, items.centres_m + grown], axis=1)
        keep = touching(boxes, low_m, high_m)
        items = Scattered(items.centres_m[keep], items.hashes[keep])
        low, high = self.diameter_m
        radius = log_uniform(items.uniform(1), low, high) / 2.0
        strength = self.strength[0] + (self.strength[1] - self.strength[0]) * items.uniform(2)
        shape = _Harmonics.draw(
            items, tuple((k, a * self.irregularity) for k, a in self._HARMONICS), 10
        )
        strength = np.where(items.uniform(5) < self.presence, strength, 0.0)
        layers = [self._discs(items.centres_m, radius, strength, shape, items.uniform(50))]
        if self.droplets:
            count = len(radius)
            owner = np.repeat(np.arange(count), self.droplets)
            number = np.tile(np.arange(self.droplets), count)
            h = lattice_hash(
                items.hashes[owner].astype(np.int64), number, derive_seed(self.seed, 11)
            )
            angle = 2.0 * np.pi * uniform_from_hash(h, 1)
            away = radius[owner] * (0.7 + 2.3 * uniform_from_hash(h, 2) ** 1.5)
            centres = items.centres_m[owner] + away[:, None] * np.stack(
                [np.cos(angle), np.sin(angle)], axis=1
            )
            small = radius[owner] * (0.04 + 0.22 * uniform_from_hash(h, 3) ** 3)
            drop_strength = strength[owner] * (0.5 + 0.5 * uniform_from_hash(h, 4))
            offsets = uniform_from_hash(h, 5)
            layers.append(self._discs(centres, small, drop_strength, None, offsets))
        return GridIndex(boxes[keep]), tuple(layers)

    def _discs(
        self,
        centres: FloatArray,
        radius: FloatArray,
        strength: FloatArray,
        shape: _Harmonics | None,
        offset: FloatArray,
    ) -> _Shapes:
        reach = radius * self._reach_factor + self.edge_m / 2.0

        def value(p: FloatArray, i: IntArray) -> FloatArray:
            rel = p[:, :2] - centres[i]
            distance = np.hypot(rel[:, 0], rel[:, 1])
            limit = radius[i]
            if shape is not None:
                limit = limit * shape.factor(np.arctan2(rel[:, 1], rel[:, 0]), i)
            r = distance / np.maximum(limit, 1e-9)
            if self.edge_m > 0.0:
                part = np.clip((limit - distance) / self.edge_m + 0.5, 0.0, 1.0)
                edge = _band(part, _own_grain(p[:, 2], offset[i]))
            else:
                edge = ramp_below(r, 1.0, self.softness)
            return np.asarray(strength[i] * edge * (1.0 - self.core * np.minimum(r, 1.0) ** 2))

        boxes = np.concatenate([centres - reach[:, None], centres + reach[:, None]], axis=1)
        return GridIndex(boxes), value


@dataclass(frozen=True)
class Cracks(Unkept):
    """Linear cracks: wandering lines, mostly along and across one direction, with branches.

    Crack centres are a Poisson process. Each crack is a random walk whose heading wanders
    about its own direction: ``angle_deg`` or ``angle_deg + 90`` (with ``angle_jitter_deg``),
    or any direction for a fraction ``random_fraction``. Lengths are log-uniform from
    ``0.6 spacing_m`` to ``4 spacing_m``.

    **Length.** The density gives a *centre-line* length, gaps included and before the small
    wandering of ``jagged_m``, of ``(2 / spacing_m) (1 + 0.325 b) / (1 + 0.35 b)`` metres per
    square metre (``b = branching``): within 1 % of a square grid of that spacing.

    **Painted area** is less than that length times ``width_m``: a crack's width is
    ``width_m (0.5 + 1.1 v**2)`` with ``v`` uniform (mean ``0.867 width_m``) and tapers to
    0.35 of it at the ends (mean factor 0.868), so the mean painted width is
    ``0.753 width_m``; ``broken`` then removes that share of it. Expected coverage, for narrow
    cracks: ``length x 0.753 width_m x (1 - broken)``. A line across the ground meets jagged
    cracks more often than smooth ones of the same length (up to about 1.5 times).

    Attributes:
        width_m: typical width; each crack has 0.5 to 1.6 times it and tapers to its ends.
        broken: fraction of the length that is missing (closed or filled), in irregular gaps.
        jagged_m: how far the line wanders at the centimetre to decimetre scale.
        branching: probability that a crack has a side branch.
    """

    seed: int
    spacing_m: float = 4.0
    width_m: float = 0.012
    broken: float = 0.25
    angle_deg: float = 0.0
    angle_jitter_deg: float = 12.0
    random_fraction: float = 0.2
    jagged_m: float = 0.035
    branching: float = 0.5
    cluster: Cluster | None = None

    def __post_init__(self) -> None:
        require_seed(self.seed)
        require_positive(self.spacing_m, "spacing_m")
        require_positive(self.width_m, "width_m")
        require(self.width_m < self.spacing_m / 4, "width_m", "must be below spacing_m / 4")
        require(0.0 <= self.broken < 1.0, "broken", "must be from 0 to below 1")
        require(bool(np.isfinite(self.angle_deg)), "angle_deg", "must be finite")
        require_non_negative(self.angle_jitter_deg, "angle_jitter_deg")
        require_fraction(self.random_fraction, "random_fraction")
        require_non_negative(self.jagged_m, "jagged_m")
        require_fraction(self.branching, "branching")

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """1 on a crack, else 0."""
        points = as_points(points_m)
        warps = self._jagged_warps
        margin = sum(warp.reach_m for warp in warps)
        covered = self._on_crack(points, warps, margin)
        if self.broken > 0.0:
            hit = covered > 0.0
            gaps = uniform_noise(
                points[hit], derive_seed(self.seed, 21), (1.3, 0.4, 0.12), (1.0, 0.8, 0.4)
            )
            covered[hit] = (gaps >= self.broken).astype(np.float64)
        return covered

    def _on_crack(self, points: FloatArray, warps: tuple[Warp, ...], margin: float) -> FloatArray:
        out = np.zeros(len(points))
        for at, (index, value) in self._tiles.groups(points):
            chunk = points[at]
            near = index.occupied(chunk)
            moved = warp_points(chunk[near], self.seed, warps) if self.jagged_m else chunk[near]
            found = np.zeros(len(chunk))
            found[near] = index.reduce(moved, value)
            out[at] = found
        return out

    @property
    def _jagged_warps(self) -> tuple[Warp, ...]:
        return (
            Warp(self.jagged_m * 3.0, self.spacing_m / 4.0),
            Warp(self.jagged_m, 0.18),
            Warp(self.jagged_m * 0.3, 0.045),
        )

    @cached_property
    def _tiles(self) -> "TileCache[_Shapes]":
        low, high = 0.6 * self.spacing_m, 4.0 * self.spacing_m
        mean_length = (high - low) / np.log(high / low)
        density = 2.0 / self.spacing_m / (mean_length * (1.0 + 0.35 * self.branching))
        margin = sum(warp.reach_m for warp in self._jagged_warps)
        # A crack reaches length / 2 from its item and a branch as much again: at most ``high``.
        peak = 1.0 if self.cluster is None else self.cluster.peak

        def extent(items: Scattered) -> FloatArray:
            # length / 2 of the crack and as much again of a branch, plus the widest half width
            length = log_uniform(items.uniform(1), low, high)
            return np.asarray(length + self.width_m + margin, dtype=np.float64)

        reach = float(high + self.width_m + margin)
        return TileCache(self._shapes, self.seed, float(density) * peak, reach, extent)

    def _shapes(
        self, items: Scattered, low_m: FloatArray | None, high_m: FloatArray | None
    ) -> "_Shapes":
        low, high = 0.6 * self.spacing_m, 4.0 * self.spacing_m
        margin = sum(warp.reach_m for warp in self._jagged_warps)
        step = min(self.spacing_m / 10.0, 0.4)
        most = int(np.ceil(high / step))
        if self.cluster is not None:
            items = self.cluster.thin(items, self.seed)
        length = log_uniform(items.uniform(1), low, high)
        turn = np.radians(self.angle_jitter_deg * (2.0 * items.uniform(3) - 1.0))
        heading = np.radians(self.angle_deg) + np.where(items.uniform(2) < 0.5, 0.0, np.pi / 2)
        heading = np.where(
            items.uniform(4) < self.random_fraction, 2.0 * np.pi * items.uniform(5), heading + turn
        )
        a, b, half = self._walk(items.hashes, items.centres_m, heading, length, step, most, 1)

        branch = np.flatnonzero(items.uniform(6) < self.branching)
        if len(branch):
            # The branch starts on the parent: at one of its vertices.
            owner_count = np.ceil(length[branch] / step).astype(np.int64)
            offsets = np.cumsum(np.ceil(length / step).astype(np.int64))
            first = offsets[branch] - owner_count
            pick = first + (items.uniform(7)[branch] * owner_count).astype(np.int64)
            side = np.where(items.uniform(8)[branch] < 0.5, -1.0, 1.0)
            along = b[pick] - a[pick]
            angle = np.arctan2(along[:, 1], along[:, 0]) + side * np.radians(
                45.0 + 50.0 * items.uniform(9)[branch]
            )
            sub = length[branch] * (0.15 + 0.35 * items.uniform(10)[branch])
            start = b[pick] + 0.5 * sub[:, None] * np.stack([np.cos(angle), np.sin(angle)], 1)
            a2, b2, half2 = self._walk(
                items.hashes[branch], start, angle, sub, step, most, 2, scale=0.7
            )
            a = np.concatenate([a, a2])
            b = np.concatenate([b, b2])
            half = np.concatenate([half, half2])

        boxes = segment_boxes(a, b, half + margin)
        keep = touching(boxes, low_m, high_m)
        a, b, half = a[keep], b[keep], half[keep]

        def value(p: FloatArray, i: IntArray) -> FloatArray:
            distance, _ = segment_distance(p, a[i], b[i])
            return (distance <= half[i]).astype(np.float64)

        return GridIndex(boxes[keep]), value

    def _walk(
        self,
        hashes: npt.NDArray[np.uint64],
        middle: FloatArray,
        heading: FloatArray,
        length: FloatArray,
        step: float,
        most: int,
        stream: int,
        scale: float = 1.0,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Segments ``a``, ``b`` and half widths of random walks centred on ``middle``."""
        count = len(length)
        steps = np.maximum(np.ceil(length / step).astype(np.int64), 1)
        owner = np.repeat(np.arange(count), steps)
        rank = np.arange(len(owner)) - (np.cumsum(steps) - steps)[owner]
        h = lattice_hash(hashes[owner].astype(np.int64), rank, derive_seed(self.seed, 30 + stream))
        # An autoregressive wander of the heading, computed on a padded table.
        noise = np.zeros((count, most))
        noise[owner, rank] = 2.0 * uniform_from_hash(h) - 1.0
        wander = np.zeros_like(noise)
        state = np.zeros(count)
        for k in range(most):
            state = 0.7 * state + 0.45 * noise[:, k]
            wander[:, k] = state
        angle = heading[owner] + wander[owner, rank]
        size = (length / steps)[owner]
        move = size[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        table = np.zeros((count, most, 2))
        table[owner, rank] = move
        ends = np.cumsum(table, axis=1)
        total = ends[np.arange(count), steps - 1]
        b = middle[owner] - total[owner] / 2.0 + ends[owner, rank]
        a = b - move
        along = (rank + 0.5) / steps[owner]
        width = self.width_m * scale * (0.5 + 1.1 * uniform_from_hash(hashes, 20 + stream) ** 2)
        half = width[owner] / 2.0 * (0.35 + 0.65 * np.sin(np.pi * along) ** 0.4)
        return a, b, half


@dataclass(frozen=True)
class BlockCracks:
    """Fatigue ("alligator") or drying cracks: small polygons, only in some places.

    Edges of warped cellular noise of cell size ``cell_m`` with width ``width_m``, kept where a
    :class:`NoiseCover` of coverage ``area`` is set. ``area`` is the cracked fraction of the
    ground, not the fraction covered by crack lines.
    """

    seed: int
    cell_m: float = 0.3
    width_m: float = 0.012
    area: float = 0.08
    patch_scales_m: tuple[float, ...] = (5.0, 1.5)

    def __post_init__(self) -> None:
        require_seed(self.seed)
        require_positive(self.cell_m, "cell_m")
        require_positive(self.width_m, "width_m")
        require_fraction(self.area, "area")

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """1 on a crack, else 0."""
        points = as_points(points_m)
        where = NoiseCover(
            self.area, derive_seed(self.seed, 1), self.patch_scales_m, softness=0.0
        ).evaluate(points)
        out = np.zeros(len(points))
        inside = np.flatnonzero(where > 0)
        if len(inside):
            warps = (Warp(self.cell_m * 0.35, self.cell_m * 1.7), Warp(self.cell_m * 0.08, 0.05))
            moved = warp_points(points[inside], self.seed, warps)
            cells = cellular_noise(moved, derive_seed(self.seed, 2), self.cell_m)
            keep = uniform_noise(points[inside], derive_seed(self.seed, 3), (self.cell_m * 1.3,))
            edge = (cells.f2_m - cells.f1_m) / 2.0 <= self.width_m / 2.0
            out[inside] = (edge & (keep > 0.2)).astype(np.float64)
        return out


def _polyline_segments(polylines: tuple[Points, ...]) -> tuple[FloatArray, FloatArray]:
    starts, ends = [], []
    for line in polylines:
        xy = np.asarray(line, dtype=np.float64)
        require(
            xy.ndim == 2 and xy.shape[1] == 2 and len(xy) >= 2 and bool(np.all(np.isfinite(xy))),
            "polylines",
            "each must be at least two finite (x, y) points",
        )
        starts.append(xy[:-1])
        ends.append(xy[1:])
    require(bool(starts), "polylines", "must list at least one polyline")
    return np.concatenate(starts), np.concatenate(ends)


@dataclass(frozen=True)
class PolylineDistance:
    """Distance to the nearest of several polylines, exact up to ``max_m`` and ``inf`` beyond."""

    polylines: tuple[Points, ...]
    max_m: float

    def __post_init__(self) -> None:
        require_positive(self.max_m, "max_m")
        _polyline_segments(self.polylines)

    @cached_property
    def _index(self) -> tuple[FloatArray, FloatArray, GridIndex]:
        a, b = split_segments(*_polyline_segments(self.polylines), max(2.0, self.max_m))
        return a, b, GridIndex(segment_boxes(a, b, self.max_m))

    def __call__(self, points_m: npt.ArrayLike) -> FloatArray:
        a, b, index = self._index

        def value(p: FloatArray, i: IntArray) -> FloatArray:
            return segment_distance(p, a[i], b[i])[0]

        out = index.reduce(as_points(points_m), value, fill=np.inf, smallest=True)
        out[out > self.max_m] = np.inf
        return out


@dataclass(frozen=True)
class Paths:
    """Worn tracks along polylines: desire paths, tyre tracks.

    ``c = strength * (1 - smoothstep((d - w/2) / s + 1/2)) * (1 - patchiness * u)`` with ``d``
    the distance to the track centre, ``w`` the width, ``s`` the softness and ``u`` uniform
    noise. With ``gauge_m`` above zero there are two tracks, ``gauge_m`` apart, one each side
    of the polyline (a vehicle's wheels).

    Attributes:
        ragged_m: irregularity of the edges, metres.
        patchiness: 0 is even wear; 1 lets the track vanish in places.
    """

    seed: int
    polylines: tuple[Points, ...]
    width_m: float = 0.8
    softness_m: float = 0.3
    strength: float = 0.9
    gauge_m: float = 0.0
    ragged_m: float = 0.15
    patchiness: float = 0.3
    fade_m: float = 0.0
    vary: float = 0.0
    wander_m: float = 0.0

    def __post_init__(self) -> None:
        require_seed(self.seed)
        require_positive(self.width_m, "width_m")
        require_non_negative(self.softness_m, "softness_m")
        require_fraction(self.strength, "strength")
        require_non_negative(self.gauge_m, "gauge_m")
        require_non_negative(self.ragged_m, "ragged_m")
        require_fraction(self.patchiness, "patchiness")
        require_non_negative(self.fade_m, "fade_m")
        require_fraction(self.vary, "vary")
        require_non_negative(self.wander_m, "wander_m")
        _polyline_segments(self.polylines)

    @property
    def _warps(self) -> tuple[Warp, ...]:
        wander = (Warp(self.wander_m, 8.0),) if self.wander_m else ()
        if not self.ragged_m:
            return wander
        ragged = (
            Warp(self.ragged_m, max(self.width_m, 0.3) * 1.5),
            Warp(self.ragged_m * 0.4, 0.15),
        )
        return wander + ragged

    @cached_property
    def _distance(self) -> PolylineDistance:
        widest = self.width_m * (1.0 + 0.6 * self.vary)
        reach = (self.gauge_m + widest + self.softness_m) / 2.0 + 0.01
        reach += sum(warp.reach_m for warp in self._warps)
        return PolylineDistance(self.polylines, reach)

    @cached_property
    def _ends(self) -> PolylineDistance:
        """Distance to the nearest end of a polyline."""
        ends = tuple((end, end) for line in self.polylines for end in (line[0], line[-1]))
        return PolylineDistance(ends, self.fade_m)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """Coverage at the points."""
        points = as_points(points_m)

        d = self._distance(points)
        near = np.isfinite(d)
        d[near] = self._distance(warp_points(points[near], self.seed, self._warps))
        if self.gauge_m > 0.0:
            d = np.abs(d - self.gauge_m / 2.0)
        finite = np.isfinite(d)
        out = np.zeros(len(points))
        width = np.full(int(finite.sum()), self.width_m)
        strength = np.full(len(width), self.strength)
        if self.vary > 0.0:
            here = points[finite]
            u = uniform_noise(here, derive_seed(self.seed, 32), (7.0, 2.0))
            width *= 1.0 + self.vary * 0.6 * (2.0 * u - 1.0)
            u = uniform_noise(here, derive_seed(self.seed, 33), (5.0, 1.5))
            strength *= 1.0 - self.vary * 0.6 * u
        out[finite] = strength * ramp_below(d[finite], width / 2.0, self.softness_m)
        if self.fade_m > 0.0:
            hit = out > 0.0
            to_end = self._ends(points[hit])
            out[hit] *= smoothstep(np.minimum(to_end / self.fade_m, 1.0))
        if self.patchiness > 0.0:
            hit = out > 0.0
            u = uniform_noise(points[hit], derive_seed(self.seed, 31), (4.0, 1.2, 0.3))
            out[hit] *= 1.0 - self.patchiness * u
        return out


@dataclass(frozen=True)
class Stripes:
    """Alternating bands, as mowing leaves in a lawn: 0 and ``strength`` in turn.

    The bands are ``width_m`` wide, run along ``angle_deg`` and wander a little.
    """

    seed: int
    width_m: float = 1.1
    angle_deg: float = 0.0
    strength: float = 0.5
    wander_m: float = 0.08
    softness_m: float = 0.15
    _warp: Warp = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        require_seed(self.seed)
        require_positive(self.width_m, "width_m")
        require_fraction(self.strength, "strength")
        require_non_negative(self.wander_m, "wander_m")
        require_non_negative(self.softness_m, "softness_m")
        object.__setattr__(self, "_warp", Warp(self.wander_m, 4.0))

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """Coverage at the points."""
        points = self._warp.apply(points_m, self.seed)
        turn = np.radians(self.angle_deg)
        across = points[:, 1] * np.cos(turn) - points[:, 0] * np.sin(turn)
        phase = np.mod(across / self.width_m, 2.0)
        # Distance in metres into the odd band, negative outside it.
        inside = (0.5 - np.abs(phase - 1.5)) * self.width_m
        inside = np.where(phase < 0.5, -phase * self.width_m, inside)
        return np.asarray(self.strength * ramp_below(-inside, 0.0, self.softness_m))
