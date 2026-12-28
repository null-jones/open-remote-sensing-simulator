"""Many monochromatic points of an absorbing atmosphere (discrete ordinates).

A gas table gives thousands of points, each with its own absorption optical depth per layer.
Every point is solved with :data:`POINT_STREAMS` streams and multiplied by the ratio of the
full-stream solution to that one, computed at a few *anchors*: the wavelengths
:data:`ANCHOR_WAVELENGTHS_NM`, the column absorption depths :data:`ANCHOR_DEPTHS`, and two
vertical distributions of the absorber from well mixed to low-lying. The ratio is
interpolated linearly in ``ln(wavelength)``, ``log10(depth)`` and the point's own share of
absorption below :data:`PROFILE_SPLIT_M`, and each point's sky between the anchors' skies in the
same way. The sky shapes are the skies of a fixed list of anchors (:data:`SKY_SHAPE_ANCHORS`),
so no result at a point depends on the other points asked for.
"""

from __future__ import annotations

import multiprocessing
import os
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere._ground_lit import bounce_table, fit_weights, ground_lit_skies
from orss.atmosphere._sky_fit import SkyFit
from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import TabulatedSky

FloatArray = NDArray[np.float64]

#: Streams of the solve made at every point.
POINT_STREAMS = 8
#: Column gas absorption optical depths of the anchors; deeper points take the last.
ANCHOR_DEPTHS: tuple[float, ...] = (0.0, 0.03, 0.2, 0.8, 2.5, 8.0, 30.0)
#: Ratio of neighbouring anchor wavelengths.
ANCHOR_SPACING = 1.2
#: The anchor wavelengths, nm: fixed, so that no result depends on the request.
ANCHOR_WAVELENGTHS_NM: tuple[float, ...] = (
    *(250.0 * ANCHOR_SPACING**i for i in range(13)),
    2600.0,
)
#: The height that separates the two vertical profiles of the anchors, m.
PROFILE_SPLIT_M = 2000.0
#: Scale heights of the anchors' absorbers, m, with increasing share of the depth below 2 km:
#: a well-mixed gas with Doppler lines (0.22), with pressure-broadened lines (0.38) and water
#: vapour (0.76). A point's own share is interpolated between them.
ANCHOR_SCALE_HEIGHTS_M: tuple[float, ...] = (8000.0, 4200.0, 1400.0)
#: The anchors whose skies are the tabulated shapes, as ``(wavelength, depth, profile)`` indices
#: into :data:`ANCHOR_WAVELENGTHS_NM`, :data:`ANCHOR_DEPTHS` and :data:`ANCHOR_SCALE_HEIGHTS_M`; a
#: backend takes the first ``sky_shapes`` of them. The first eight (1858, 518, 746, 432, 2229
#: and 1075 nm, then weak absorption) were chosen by how well they fit independent solves
#: (the atmosphere physics note), so that what is asked for has no say. The ninth and tenth
#: are deep absorption, without which matt walls inside gas bands were lit up to half wrong.
SKY_SHAPE_ANCHORS: tuple[tuple[int, int, int], ...] = (
    (11, 0, 0),
    (4, 0, 0),
    (6, 0, 0),
    (3, 0, 0),
    (12, 0, 0),
    (7, 3, 2),
    (8, 0, 0),
    (12, 3, 0),
    (7, 5, 2),
    (12, 5, 0),
    (5, 0, 0),
    (12, 3, 1),
)
#: The number of shapes without gases: the ones beyond are for absorption, which a sky
#: without gases has none of.
SKY_SHAPES_WITHOUT_GASES = 8
_DEPTH_FLOOR = 0.01
#: Below this a quantity (per unit extraterrestrial irradiance) is not worth correcting.
_TINY = 1e-9
_CHUNK = 64
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class Node(Protocol):
    """What a solve at one point returns."""

    @property
    def path(self) -> float | FloatArray: ...
    @property
    def diffuse_irradiance(self) -> float: ...
    @property
    def upward_diffuse(self) -> float | FloatArray: ...
    @property
    def spherical_albedo(self) -> float: ...
    @property
    def sky_bins(self) -> FloatArray: ...
    @property
    def sky_mirror(self) -> FloatArray: ...
    @property
    def lit_profile(self) -> FloatArray: ...


class Solver(Protocol):
    """Solves one point; ``sky=False`` leaves the sky radiance out."""

    def solve(
        self, wavelength_nm: float, absorption: FloatArray | None = None, *, sky: bool = True
    ) -> Node: ...


@dataclass(frozen=True)
class PointSolution:
    """Results at each point, per unit extraterrestrial irradiance normal to the sun.

    Multiply irradiances and radiances by the solar irradiance at the point.

    Attributes:
        wavelength_nm: ``(n,)``.
        transmittance_down: direct transmittance of the sun's path to the surface, ``(n,)``.
        transmittance_up: direct transmittance from the surface to the sensor, ``(n,)``.
        diffuse_irradiance: diffuse horizontal irradiance at the surface, ``(n,)``.
        transmittance_up_diffuse: diffuse upward transmittance into the view, ``(n,)``.
        path_radiance: radiance of the atmosphere alone at the sensor, sr^-1, ``(n,)``.
        spherical_albedo: ``(n,)``.
        sky_bases: the angular shapes of the sky, isotropic first.
        sky_coeff: ``(n_bases, n)``, sr^-1, so that the sky radiance is
            ``sum_j sky_coeff[j] * sky_bases[j]`` and its horizontal irradiance
            ``diffuse_irradiance``.
        sky_bounce_weights: ``(n_bases, n)``, how the light thrown back by the ground falls
            from the sky (:attr:`~orss.atmosphere.model.AtmosphereTables.sky_bounce_weights`).
    """

    wavelength_nm: FloatArray
    transmittance_down: FloatArray
    transmittance_up: FloatArray
    diffuse_irradiance: FloatArray
    transmittance_up_diffuse: FloatArray
    path_radiance: FloatArray
    spherical_albedo: FloatArray
    sky_bases: tuple[SkyBasis, ...]
    sky_coeff: FloatArray
    sky_bounce_weights: FloatArray


def _quantities(node: Node) -> FloatArray:
    """``(4, views)``: path, diffuse irradiance, diffuse transmittance and albedo. The
    irradiance and the albedo do not depend on the view and are repeated."""
    return np.stack(
        np.broadcast_arrays(
            np.atleast_1d(node.path),
            node.diffuse_irradiance,
            node.upward_diffuse,
            node.spherical_albedo,
        )
    )


def _solve_chunk(args: tuple[Solver, FloatArray, FloatArray]) -> tuple[FloatArray, FloatArray]:
    """``(n, 4, views)``, :func:`_quantities` of each point, and ``(n, m)``, its
    ``lit_profile``."""
    solver, wavelength_nm, absorption = args
    nodes = [
        solver.solve(float(wavelength), absorption[i], sky=False)
        for i, wavelength in enumerate(wavelength_nm)
    ]
    return np.stack([_quantities(n) for n in nodes]), np.stack([n.lit_profile for n in nodes])


@contextmanager
def _single_threaded_children() -> Iterator[None]:
    """One linear-algebra thread per worker: the matrices are small and threads only contend."""
    before = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def _anchor(args: tuple[Solver, float, FloatArray, bool]) -> Node:
    solver, wavelength_nm, absorption, sky = args
    return solver.solve(wavelength_nm, absorption, sky=sky)


@contextmanager
def _pool(workers: int) -> Iterator[Executor | None]:
    """Worker processes for the anchors and the points, or ``None`` to solve here."""
    if workers == 1:
        yield None
        return
    context = multiprocessing.get_context("spawn")
    with (
        _single_threaded_children(),
        ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool,
    ):
        yield pool


def _map[T, R](function: Callable[[T], R], tasks: list[T], pool: Executor | None) -> list[R]:
    if pool is None or len(tasks) == 1:
        return [function(task) for task in tasks]
    try:
        return list(pool.map(function, tasks))
    except BrokenProcessPool:
        # For example a script without an ``if __name__ == "__main__"`` guard.
        warnings.warn(
            "worker processes could not start; solving in this process",
            RuntimeWarning,
            stacklevel=2,
        )
        return [function(task) for task in tasks]


def _solve_all(
    solver: Solver, wavelength_nm: FloatArray, absorption: FloatArray, pool: Executor | None
) -> tuple[FloatArray, FloatArray]:
    chunks = [
        (solver, wavelength_nm[i : i + _CHUNK], absorption[i : i + _CHUNK])
        for i in range(0, wavelength_nm.size, _CHUNK)
    ]
    done = _map(_solve_chunk, chunks, pool)
    return np.concatenate([q for q, _ in done]), np.concatenate([p for _, p in done])


def _bracket(nodes: FloatArray, values: FloatArray) -> tuple[NDArray[np.int64], FloatArray]:
    """Lower node index and weight of the upper node, clamped at both ends."""
    if nodes.size == 1:
        return np.zeros(values.size, dtype=np.int64), np.zeros(values.size)
    lower = np.clip(np.searchsorted(nodes, values, side="right") - 1, 0, nodes.size - 2)
    weight = np.clip((values - nodes[lower]) / (nodes[lower + 1] - nodes[lower]), 0.0, 1.0)
    return lower.astype(np.int64), weight


def anchor_shapes(levels_m: Sequence[float]) -> tuple[FloatArray, ...]:
    """The share of each layer (top first, between ``levels_m``) of each anchor profile."""
    levels = np.asarray(levels_m, dtype=np.float64)
    shapes = (np.diff(np.exp(-levels / h)) for h in ANCHOR_SCALE_HEIGHTS_M)
    return tuple(shape / shape.sum() for shape in shapes)


def _share_below(
    absorption: FloatArray, column: FloatArray, below: NDArray[np.bool_]
) -> FloatArray:
    return np.asarray(
        np.where(column > 0, absorption[:, below].sum(axis=1) / np.maximum(column, _TINY), 0.0)
    )


def solve_points(
    fine: Solver,
    coarse: Solver,
    wavelength_nm: FloatArray,
    absorption: FloatArray,
    shapes: tuple[FloatArray, ...],
    below: NDArray[np.bool_],
    sky_shapes: int,
    solar_azimuth_deg: float,
    transmittance_down: FloatArray,
    transmittance_up: FloatArray,
    workers: int,
) -> PointSolution:
    """The work behind ``DiscreteOrdinatesBackend.solve_points`` (arguments already checked).

    ``shapes`` are the shares of each layer in the column absorption of each anchor profile,
    in the order of :data:`ANCHOR_SCALE_HEIGHTS_M`, and ``below`` marks the layers under
    :data:`PROFILE_SPLIT_M`.
    Nothing about an anchor depends on which points are asked for.
    """
    n = wavelength_nm.size
    column = absorption.sum(axis=1)
    log_wl = np.log(wavelength_nm)
    wl_nodes = np.log(np.asarray(ANCHOR_WAVELENGTHS_NM))
    depth = np.log10(np.asarray(ANCHOR_DEPTHS) + _DEPTH_FLOOR)
    profile_shares = np.array([float(shape[below].sum()) for shape in shapes])
    share = _share_below(absorption, column, below)

    i_wl, f_wl = _bracket(wl_nodes, log_wl)
    i_d, f_d = _bracket(depth, np.log10(column + _DEPTH_FLOOR))
    i_r, f_r = _bracket(profile_shares, share)
    corners = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                weight = (f_wl if a else 1.0 - f_wl) * (f_d if b else 1.0 - f_d)
                weight = weight * (f_r if c else 1.0 - f_r)
                d = i_d + b
                # Without absorption the profiles are the same anchor.
                profile = np.where(d == 0, 0, i_r + c)
                corners.append((i_wl + a, d, profile, weight))
    keys = sorted(
        {
            (int(p), int(q), int(r))
            for i, j, k, w in corners
            for p, q, r, v in zip(i, j, k, w, strict=True)
            if v > 0.0
        }
    )
    # The shapes of the sky are fixed anchors, whatever is asked for; one that no point needs
    # is solved for its sky alone.
    wanted = SKY_SHAPE_ANCHORS[:sky_shapes]
    extra = [key for key in wanted if key not in keys]

    def task(
        solver: Solver, key: tuple[int, int, int], sky: bool
    ) -> tuple[Solver, float, FloatArray, bool]:
        p, q, r = key
        return (solver, ANCHOR_WAVELENGTHS_NM[p], ANCHOR_DEPTHS[q] * shapes[r], sky)

    tasks = [
        task(solver, key, sky) for key in keys for solver, sky in ((fine, True), (coarse, False))
    ]
    tasks += [task(fine, key, True) for key in extra]
    with _pool(workers) as pool:
        nodes = _map(_anchor, tasks, pool)
        solved, lit = _solve_all(coarse, wavelength_nm, absorption, pool)
    paired = nodes[: 2 * len(keys)]
    anchors = np.stack([_quantities(n) for n in paired])
    anchors = anchors.reshape(len(keys), 2, *anchors.shape[1:])  # (keys, fine/coarse, 4, views)
    ratio = np.where(anchors[:, 1] > _TINY, anchors[:, 0] / np.maximum(anchors[:, 1], _TINY), 1.0)
    skies = [*paired[::2], *nodes[2 * len(keys) :]]
    every = [*keys, *extra]
    fit = SkyFit(
        np.stack([n.sky_bins for n in skies]),
        np.array([n.diffuse_irradiance for n in skies]),
        [every.index(key) for key in wanted],
        np.stack([n.sky_mirror for n in skies]),
    )

    where = {key: a for a, key in enumerate(keys)}
    correction = np.zeros((n, *ratio.shape[1:]))
    targets = np.zeros((n, fit.targets.shape[1]))
    # the sky lit from below, corrected like the other quantities (it is never near zero)
    lit_ratio = np.stack(
        [
            many.lit_profile / few.lit_profile
            for many, few in zip(paired[::2], paired[1::2], strict=True)
        ]
    )
    lit_correction = np.zeros_like(lit)
    for i, j, profiles, w in corners:
        index = np.array(
            [
                where.get((int(p), int(q), int(r)), 0)
                for p, q, r in zip(i, j, profiles, strict=True)
            ],
            dtype=np.int64,
        )
        correction += w[:, np.newaxis, np.newaxis] * ratio[index]
        targets += w[:, np.newaxis] * fit.targets[index]
        lit_correction += w[:, np.newaxis] * lit_ratio[index]

    values = solved * correction
    diffuse = np.maximum(values[:, 1, 0], 0.0)
    # (views, n), as transmittance_up is when it holds several views
    path = np.maximum(values[:, 0].T, 0.0)
    up_diffuse = np.clip(values[:, 2].T, 0.0, 1.0 - np.atleast_2d(transmittance_up))
    if transmittance_up.ndim == 1:
        path, up_diffuse = path[0], up_diffuse[0]
    sky_coeff = fit.coefficients(targets, diffuse)
    ground = ground_lit_skies(solar_azimuth_deg)
    return PointSolution(
        wavelength_nm=wavelength_nm.copy(),
        transmittance_down=transmittance_down,
        transmittance_up=transmittance_up,
        diffuse_irradiance=diffuse,
        transmittance_up_diffuse=up_diffuse,
        path_radiance=path,
        spherical_albedo=np.clip(values[:, 3, 0], 0.0, 1.0),
        sky_bases=(
            IsotropicSky(),
            *(
                TabulatedSky(solar_azimuth_deg, shape.tolist(), mirror)
                for shape, mirror in zip(fit.shapes, fit.mirror_shapes, strict=True)
            ),
            *ground,
        ),
        sky_coeff=np.vstack([sky_coeff, np.zeros((len(ground), n))]),
        sky_bounce_weights=bounce_table(fit_weights(lit * lit_correction), len(fit.shapes)),
    )
