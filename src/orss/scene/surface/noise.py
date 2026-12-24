"""Hash-based noise in world coordinates.

Every value is a pure function of the position, the seed and the parameters: lattice values
come from a 64-bit integer hash of the lattice indices and the seed, so there is no table of
the scene, no period within the range of 64-bit integers, and no dependence on the other
points evaluated.

The base noise is two-dimensional gradient noise on the triangular (simplex) lattice
(Perlin, "Noise hardware", SIGGRAPH 2001 course notes; Gustavson, "Simplex noise
demystified", 2005) with unit gradients of 256 directions. Each octave of the fractal sum
uses its own seed, rotation and offset, so that lattices do not line up. Cellular noise is
after Worley, "A cellular texture basis function", SIGGRAPH 1996.

"Scale" always means the lattice spacing in metres, about the size of a feature.

:func:`fractal_noise`, :func:`uniform_noise` and :class:`Warp` use the Rust core where it is
installed (:mod:`orss.rust_core`). Python works out every constant that needs a cosine, a sine
or a power and passes it in, so the core only adds, multiplies, takes floors and hashes.
"""

from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType

import numpy as np
import numpy.typing as npt

from orss import rust_core
from orss.scene.spec.surfaces import MAX_SCALE_RATIO
from orss.scene.surface._common import (
    CHUNK_POINTS,
    FloatArray,
    IntArray,
    as_points,
    require,
    require_non_negative,
    require_positive,
    require_seed,
)
from orss.scene.surface._tables import stored_table

U64 = npt.NDArray[np.uint64]

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_KX = np.uint64(0x9E3779B97F4A7C15)
_KY = np.uint64(0xC2B2AE3D27D4EB4F)
_KXY = np.uint64((0x9E3779B97F4A7C15 + 0xC2B2AE3D27D4EB4F) & 0xFFFFFFFFFFFFFFFF)
_SEED_STEP = 0x9E3779B97F4A7C15
_MASK64 = 0xFFFFFFFFFFFFFFFF

_SKEW = (np.sqrt(3.0) - 1.0) / 2.0
_UNSKEW = (3.0 - np.sqrt(3.0)) / 6.0
_ANGLES_RAD = (np.arange(256) + 0.5) * (2.0 * np.pi / 256)
_GRAD_X = np.cos(_ANGLES_RAD)
_GRAD_Y = np.sin(_ANGLES_RAD)
_GOLDEN_ANGLE_RAD = 2.399963229728653
_NOISE_GAIN = 70.0

_CALIBRATION_SEED = 0x0C0FFEE5EED
_CALIBRATION_POINTS = 1 << 18
_QUANTILES = 2049
_LEVELS = 1 << 14
#: Below this scale a coordinate of 1e8 m lies beyond 2**52 lattice spacings, where the lattice
#: indices are no longer exact integers; only Python answers there.
_MIN_CORE_SCALE_M = 1.0e-6


def _mix(h: U64) -> U64:
    """The finalising function of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014)."""
    h = (h ^ (h >> np.uint64(30))) * _M1
    h = (h ^ (h >> np.uint64(27))) * _M2
    return h ^ (h >> np.uint64(31))


def derive_seed(seed: int, stream: int) -> int:
    """An independent 64-bit seed for stream number ``stream`` of ``seed``."""
    value = (seed + (stream + 1) * _SEED_STEP) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def seed_from(rng: np.random.Generator) -> int:
    """A 64-bit field seed drawn from an explicit generator."""
    return int(rng.integers(0, 2**64, dtype=np.uint64))


def lattice_hash(ix: IntArray, iy: IntArray, seed: int) -> U64:
    """A 64-bit hash of integer lattice indices (negative ones included) and ``seed``."""
    key = np.uint64(derive_seed(seed, 0))
    first = _mix((np.asarray(ix).astype(np.uint64) * _KX) ^ key)
    return _mix(first + np.asarray(iy).astype(np.uint64) * _KY)


def uniform_from_hash(h: U64, stream: int = 0) -> FloatArray:
    """A number in [0, 1) from a hash; different ``stream`` numbers are independent."""
    if stream:
        h = _mix(h + np.uint64((stream * _SEED_STEP) & _MASK64))
    return np.asarray((h >> np.uint64(11)).astype(np.float64) * 2.0**-53, dtype=np.float64)


def _gradient_hash(h: U64, key: np.uint64) -> U64:
    """A shorter hash than :func:`lattice_hash`, enough to choose gradients; works in place."""
    h += key
    h ^= h >> np.uint64(32)
    h *= _M1
    h ^= h >> np.uint64(29)
    h *= _M2
    return h


def _simplex(x: FloatArray, y: FloatArray, key: int, components: int) -> list[FloatArray]:
    """``components`` (1 or 2) independent gradient noises at lattice coordinates, roughly in
    [-1, 1] with mean 0, for the price of one hash."""
    skew = (x + y) * _SKEW
    i = np.floor(x + skew)
    j = np.floor(y + skew)
    unskew = (i + j) * _UNSKEW
    x0 = x - (i - unskew)
    y0 = y - (j - unskew)
    step_x = x0 > y0
    hash_key = np.uint64(key)
    base = i.astype(np.int64).view(np.uint64) * _KX
    base += j.astype(np.int64).view(np.uint64) * _KY
    totals = [np.zeros_like(x) for _ in range(components)]
    for corner in range(3):
        if corner == 0:
            h, dx, dy = base.copy(), x0, y0
        elif corner == 1:
            h = base + np.where(step_x, _KX, _KY)
            dx = x0 - step_x + _UNSKEW
            dy = y0 - ~step_x + _UNSKEW
        else:
            h = base + _KXY
            dx = x0 - 1.0 + 2.0 * _UNSKEW
            dy = y0 - 1.0 + 2.0 * _UNSKEW
        falloff = dx * dx
        falloff += dy * dy
        np.subtract(0.5, falloff, out=falloff)
        np.maximum(falloff, 0.0, out=falloff)
        falloff *= falloff
        falloff *= falloff
        h = _gradient_hash(h, hash_key)
        for component, total in enumerate(totals):
            index = ((h >> np.uint64(56 - 8 * component)) & np.uint64(255)).view(np.int64)
            slope = _GRAD_X.take(index) * dx
            slope += _GRAD_Y.take(index) * dy
            slope *= falloff
            total += slope
    for total in totals:
        total *= _NOISE_GAIN
    return totals


def _check_scales(scales_m: tuple[float, ...], weights: tuple[float, ...] | None) -> None:
    require(len(scales_m) > 0, "scales_m", "must list at least one scale in metres")
    for scale in scales_m:
        require_positive(scale, "scales_m")
    if weights is not None:
        require(len(weights) == len(scales_m), "weights", "must have one value per scale")
        require(
            all(w >= 0 and np.isfinite(w) for w in weights) and sum(weights) > 0,
            "weights",
            "must be 0 or more and not all 0",
        )


def _amplitudes(scales_m: tuple[float, ...], weights: tuple[float, ...] | None) -> FloatArray:
    """Octave amplitudes of unit root sum of squares; default ``sqrt(scale)``."""
    raw = np.sqrt(np.array(scales_m)) if weights is None else np.array(weights, dtype=np.float64)
    return np.asarray(raw / np.sqrt(np.sum(raw**2)), dtype=np.float64)


#: One octave: hash key, cos(angle) / scale, sin(angle) / scale, two offsets, amplitude.
_Octave = tuple[int, float, float, float, float, float]


def _octaves(seed: int, scales_m: tuple[float, ...], amplitudes: FloatArray) -> list[_Octave]:
    """What depends only on the parameters of a fractal sum, for NumPy and the core alike."""
    octaves = []
    for octave, (scale, amplitude) in enumerate(zip(scales_m, amplitudes, strict=True)):
        octave_seed = derive_seed(seed, 100 + octave)
        angle = _GOLDEN_ANGLE_RAD * octave + (derive_seed(octave_seed, 1) / 2**64) * 2.0 * np.pi
        cos, sin = np.cos(angle), np.sin(angle)
        octaves.append(
            (
                derive_seed(octave_seed, 0),
                float(cos / scale),
                float(sin / scale),
                derive_seed(octave_seed, 2) / 2**64 * 289.0,
                derive_seed(octave_seed, 3) / 2**64 * 289.0,
                float(amplitude),
            )
        )
    return octaves


def _fractal_xy(
    x: FloatArray,
    y: FloatArray,
    seed: int,
    scales_m: tuple[float, ...],
    amplitudes: FloatArray,
    components: int = 1,
) -> list[FloatArray]:
    totals = [np.zeros_like(x) for _ in range(components)]
    for key, cos_per_m, sin_per_m, shift_u, shift_v, amplitude in _octaves(
        seed, scales_m, amplitudes
    ):
        u = x * cos_per_m
        u -= y * sin_per_m
        u += shift_u
        v = x * sin_per_m
        v += y * cos_per_m
        v += shift_v
        for total, value in zip(totals, _simplex(u, v, key, components), strict=True):
            total += amplitude * value
    return totals


def _core_for(scales_m: tuple[float, ...]) -> ModuleType | None:
    """The Rust core, if it is in use and its lattice indices are exact at these scales."""
    core = rust_core.module()
    return core if core is not None and min(scales_m) >= _MIN_CORE_SCALE_M else None


def fractal_noise(
    points_m: npt.ArrayLike,
    seed: int,
    scales_m: tuple[float, ...],
    weights: tuple[float, ...] | None = None,
) -> FloatArray:
    """Fractal sum ``sum_i a_i n(x / s_i) `` of gradient noise, mean 0.

    Args:
        points_m: positions, shape ``(n, 2)``, metres.
        seed: 64-bit seed.
        scales_m: lattice spacings ``s_i`` of the octaves, metres.
        weights: relative amplitudes ``a_i``; by default proportional to ``sqrt(s_i)``.
            They are normalised to ``sum a_i**2 = 1``.

    Returns:
        Values of shape ``(n,)``, dimensionless, standard deviation about 0.45.
    """
    points = as_points(points_m)
    require_seed(seed)
    _check_scales(scales_m, weights)
    amplitudes = _amplitudes(scales_m, weights)
    out = np.empty(len(points))
    core = _core_for(scales_m)
    if core is not None:
        octaves = _octaves(seed, scales_m, amplitudes)
        with rust_core.translated_errors(core):
            core.fractal(np.ascontiguousarray(points), _GRAD_X, _GRAD_Y, octaves, out)
        return out
    for start in range(0, len(points), CHUNK_POINTS):
        chunk = points[start : start + CHUNK_POINTS]
        out[start : start + CHUNK_POINTS] = _fractal_xy(
            chunk[:, 0], chunk[:, 1], seed, scales_m, amplitudes
        )[0]
    return out


@lru_cache(maxsize=128)
def _quantile_table(ratios: tuple[float, ...], amplitudes: tuple[float, ...]) -> FloatArray:
    """Quantiles of the fractal noise, measured once on a fixed set of pseudo-random points.

    The distribution depends only on the octave amplitudes (and very weakly on the ratios of
    the scales), not on the seed or the unit of length, so this is a pure memo of the
    parameters. Sampling error of a quantile level is below 0.001.
    """
    return stored_table(
        "quantiles", (ratios, amplitudes), lambda: _measure_quantiles(ratios, amplitudes)
    )


def _measure_quantiles(ratios: tuple[float, ...], amplitudes: tuple[float, ...]) -> FloatArray:
    index = np.arange(_CALIBRATION_POINTS, dtype=np.int64)
    h = lattice_hash(index, np.zeros_like(index), _CALIBRATION_SEED)
    span = 2000.0 * max(ratios)
    x = (uniform_from_hash(h, 1) - 0.5) * span
    y = (uniform_from_hash(h, 2) - 0.5) * span
    values = np.empty(_CALIBRATION_POINTS)
    amps = np.array(amplitudes)
    core = _core_for(ratios)
    if core is not None:  # the same values to the bit, several times faster
        octaves = _octaves(_CALIBRATION_SEED, ratios, amps)
        with rust_core.translated_errors(core):
            core.fractal(np.stack([x, y], axis=1), _GRAD_X, _GRAD_Y, octaves, values)
    else:
        for start in range(0, _CALIBRATION_POINTS, CHUNK_POINTS):
            sel = slice(start, start + CHUNK_POINTS)
            values[sel] = _fractal_xy(x[sel], y[sel], _CALIBRATION_SEED, ratios, amps)[0]
    return np.asarray(np.quantile(values, np.linspace(0.0, 1.0, _QUANTILES)), dtype=np.float64)


def uniform_noise(
    points_m: npt.ArrayLike,
    seed: int,
    scales_m: tuple[float, ...],
    weights: tuple[float, ...] | None = None,
) -> FloatArray:
    """Fractal noise mapped by its distribution function to a value uniform on [0, 1].

    ``u = F(fractal_noise(x))``, so that the fraction of the plane with ``u > 1 - c`` is ``c``
    (to about 0.002, the accuracy of the measured ``F``). Arguments as for
    :func:`fractal_noise`; the largest scale may be at most :data:`MAX_SCALE_RATIO` times the
    smallest.
    """
    points = as_points(points_m)
    require_seed(seed)
    _check_scales(scales_m, weights)
    require(
        max(scales_m) <= MAX_SCALE_RATIO * min(scales_m),
        "scales_m",
        f"the largest may be at most {MAX_SCALE_RATIO:g} times the smallest, got "
        f"{min(scales_m)!r} to {max(scales_m)!r} m",
    )
    core = _core_for(scales_m)
    values = None if core is not None else fractal_noise(points, seed, scales_m, weights)
    ratios = tuple(round(float(s / max(scales_m)), 6) for s in scales_m)
    amplitudes = tuple(round(float(a), 6) for a in _amplitudes(scales_m, weights))
    low, step, levels = _distribution_table(ratios, amplitudes)
    if core is not None:
        out = np.empty(len(points))
        octaves = _octaves(seed, scales_m, _amplitudes(scales_m, weights))
        with rust_core.translated_errors(core):
            core.uniform(
                np.ascontiguousarray(points), _GRAD_X, _GRAD_Y, octaves, low, step, levels, out
            )
        return out
    assert values is not None  # noqa: S101
    at = np.clip((values - low) / step, 0.0, len(levels) - 1.000001)
    below = at.astype(np.int64)
    lower = levels.take(below)
    at -= below
    at *= levels.take(below + 1) - lower
    at += lower
    return np.asarray(at, dtype=np.float64)


@lru_cache(maxsize=128)
def _distribution_table(
    ratios: tuple[float, ...], amplitudes: tuple[float, ...]
) -> tuple[float, float, FloatArray]:
    """The distribution function at evenly spaced values, ``(first value, step, levels)``, so
    that looking it up needs no search."""
    table = _quantile_table(ratios, amplitudes)
    grid = np.linspace(table[0], table[-1], _LEVELS)
    levels = np.interp(grid, table, np.linspace(0.0, 1.0, _QUANTILES))
    levels.setflags(write=False)
    return float(grid[0]), float(grid[1] - grid[0]), levels


def turned_points(
    points_m: npt.ArrayLike,
    direction_deg: float,
    stretch: float,
    offset_m: tuple[float, float] = (0.0, 0.0),
) -> FloatArray:
    """The positions at which noise is read so that its features are ``stretch`` times longer
    along ``direction_deg`` (degrees from east) than across, moved by ``offset_m``.

    ``p = R(-direction) (x - offset)`` with the first axis of ``p`` divided by ``stretch``.
    """
    points = as_points(points_m)
    moved = points - np.asarray(offset_m, dtype=np.float64)
    if direction_deg == 0.0 and stretch == 1.0:
        return np.asarray(moved if any(offset_m) else points, dtype=np.float64)
    turn = np.radians(direction_deg)
    cos, sin = np.cos(turn), np.sin(turn)
    out = np.empty_like(moved)
    out[:, 0] = (moved[:, 0] * cos + moved[:, 1] * sin) / stretch
    out[:, 1] = moved[:, 1] * cos - moved[:, 0] * sin
    return out


@dataclass(frozen=True)
class Warp:
    """Domain warping: moves a query point by two noise fields.

    ``x' = x + amplitude_m * (n1(x / scale_m), n2(x / scale_m))`` with two octaves (``scale_m``
    and a third of it). The expected coverage of a stationary random field is unchanged by it.
    """

    amplitude_m: float
    scale_m: float

    def __post_init__(self) -> None:
        require_non_negative(self.amplitude_m, "amplitude_m")
        require_positive(self.scale_m, "scale_m")

    def apply(self, points_m: npt.ArrayLike, seed: int) -> FloatArray:
        """The warped positions, shape ``(n, 2)``, metres."""
        points = as_points(points_m)
        if self.amplitude_m == 0.0:
            return points
        scales = (self.scale_m, self.scale_m / 3.1)
        amplitudes = _amplitudes(scales, None)
        out = points.copy()
        stream = derive_seed(seed, 200)
        core = _core_for(scales)
        if core is not None:
            octaves = _octaves(stream, scales, amplitudes)
            with rust_core.translated_errors(core):
                core.warp(
                    np.ascontiguousarray(points),
                    _GRAD_X,
                    _GRAD_Y,
                    octaves,
                    self.amplitude_m,
                    out,
                )
            return out
        for start in range(0, len(points), CHUNK_POINTS):
            sel = slice(start, start + CHUNK_POINTS)
            x, y = points[sel, 0], points[sel, 1]
            moved_x, moved_y = _fractal_xy(x, y, stream, scales, amplitudes, components=2)
            out[sel, 0] += self.amplitude_m * moved_x
            out[sel, 1] += self.amplitude_m * moved_y
        return out

    @property
    def reach_m(self) -> float:
        """A bound on the distance a point is moved."""
        return 2.5 * self.amplitude_m


def warp_points(points_m: npt.ArrayLike, seed: int, warps: tuple[Warp, ...]) -> FloatArray:
    """Apply several warps in turn, each with its own noise."""
    points = as_points(points_m)
    for number, warp in enumerate(warps):
        points = warp.apply(points, derive_seed(seed, 300 + number))
    return points


@dataclass(frozen=True)
class Cells:
    """Cellular noise at ``n`` points: distances to the nearest and second nearest feature
    point in metres, and a uniform value per nearest feature point."""

    f1_m: FloatArray
    f2_m: FloatArray
    value: FloatArray


def cellular_noise(
    points_m: npt.ArrayLike, seed: int, scale_m: float, jitter: float = 0.9
) -> Cells:
    """Worley noise: one feature point per square of side ``scale_m``, displaced by ``jitter``.

    ``f1`` is exact; ``f2`` is taken over the 3 by 3 neighbouring squares, which misses a
    second neighbour only rarely. ``(f2 - f1) / 2`` approximates the distance to a cell edge.
    """
    points = as_points(points_m)
    require_seed(seed)
    require_positive(scale_m, "scale_m")
    require(0.0 <= jitter <= 1.0, "jitter", "must be from 0 to 1")
    # Turn and shift the lattice by the seed, so that fields of different seeds do not share it.
    turn = derive_seed(seed, 401) / 2**64 * 2.0 * np.pi
    cos, sin = np.cos(turn), np.sin(turn)
    offset = (derive_seed(seed, 402) / 2**64 * 289.0, derive_seed(seed, 403) / 2**64 * 289.0)
    f1 = np.full(len(points), np.inf)
    f2 = np.full(len(points), np.inf)
    value = np.zeros(len(points))
    for start in range(0, len(points), CHUNK_POINTS):
        sel = slice(start, start + CHUNK_POINTS)
        x = (points[sel, 0] * cos - points[sel, 1] * sin) / scale_m + offset[0]
        y = (points[sel, 0] * sin + points[sel, 1] * cos) / scale_m + offset[1]
        ix = np.floor(x).astype(np.int64)
        iy = np.floor(y).astype(np.int64)
        near = np.full(len(x), np.inf)
        second = np.full(len(x), np.inf)
        nearest_value = np.zeros(len(x))
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                h = lattice_hash(ix + di, iy + dj, seed)
                px = ix + di + 0.5 + jitter * (uniform_from_hash(h, 1) - 0.5)
                py = iy + dj + 0.5 + jitter * (uniform_from_hash(h, 2) - 0.5)
                d = np.hypot(x - px, y - py)
                closer = d < near
                second = np.where(closer, near, np.minimum(second, d))
                nearest_value = np.where(closer, uniform_from_hash(h, 3), nearest_value)
                near = np.where(closer, d, near)
        f1[sel] = near * scale_m
        f2[sel] = second * scale_m
        value[sel] = nearest_value
    return Cells(f1, f2, value)
