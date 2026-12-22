"""Many monochromatic points of an absorbing atmosphere (discrete ordinates).

A gas table gives thousands of points, each with its own absorption optical depth per layer.
Every point is solved with :data:`POINT_STREAMS` streams and multiplied by the ratio of the
full-stream solution to that one, computed at a few *anchors*: wavelengths spaced by at most
:data:`ANCHOR_SPACING` and column absorption depths :data:`ANCHOR_DEPTHS`. An anchor takes the
vertical distribution of the requested point nearest to it, scaled to its depth, and the ratio
is interpolated linearly in ``ln(wavelength)`` and ``log10(depth)``. The sky shapes are chosen
from the anchors' skies and each point's sky is interpolated between them in the same way.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import warnings
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere._sky_fit import SkyFit
from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import TabulatedSky

FloatArray = NDArray[np.float64]

#: Streams of the solve made at every point.
POINT_STREAMS = 8
#: Column gas absorption optical depths of the anchors; deeper points take the last.
ANCHOR_DEPTHS: tuple[float, ...] = (0.0, 0.03, 0.2, 0.8, 2.5, 8.0, 30.0)
#: Largest ratio of neighbouring anchor wavelengths.
ANCHOR_SPACING = 1.2
_DEPTH_FLOOR = 0.01
#: Below this a quantity (per unit extraterrestrial irradiance) is not worth correcting.
_TINY = 1e-9
_CHUNK = 64
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class Node(Protocol):
    """What a solve at one point returns."""

    @property
    def path(self) -> float: ...
    @property
    def diffuse_irradiance(self) -> float: ...
    @property
    def upward_diffuse(self) -> float: ...
    @property
    def spherical_albedo(self) -> float: ...
    @property
    def sky_bins(self) -> FloatArray: ...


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


def _solve_chunk(args: tuple[Solver, FloatArray, FloatArray]) -> FloatArray:
    """``(n, 4)``: path, diffuse irradiance, diffuse transmittance and albedo of each point."""
    solver, wavelength_nm, absorption = args
    out = np.empty((wavelength_nm.size, 4))
    for i, wavelength in enumerate(wavelength_nm):
        node = solver.solve(float(wavelength), absorption[i], sky=False)
        out[i] = (
            node.path,
            node.diffuse_irradiance,
            node.upward_diffuse,
            node.spherical_albedo,
        )
    return out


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


def _solve_all(
    solver: Solver, wavelength_nm: FloatArray, absorption: FloatArray, workers: int
) -> FloatArray:
    chunks = [
        (solver, wavelength_nm[i : i + _CHUNK], absorption[i : i + _CHUNK])
        for i in range(0, wavelength_nm.size, _CHUNK)
    ]
    if workers == 1 or len(chunks) == 1:
        return np.concatenate([_solve_chunk(chunk) for chunk in chunks])
    context = multiprocessing.get_context("spawn")
    try:
        with (
            _single_threaded_children(),
            ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool,
        ):
            return np.concatenate(list(pool.map(_solve_chunk, chunks)))
    except BrokenProcessPool:
        # For example a script without an ``if __name__ == "__main__"`` guard.
        warnings.warn(
            "worker processes could not start; solving in this process",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.concatenate([_solve_chunk(chunk) for chunk in chunks])


def _bracket(nodes: FloatArray, values: FloatArray) -> tuple[NDArray[np.int64], FloatArray]:
    """Lower node index and weight of the upper node, clamped at both ends."""
    if nodes.size == 1:
        return np.zeros(values.size, dtype=np.int64), np.zeros(values.size)
    lower = np.clip(np.searchsorted(nodes, values, side="right") - 1, 0, nodes.size - 2)
    weight = np.clip((values - nodes[lower]) / (nodes[lower + 1] - nodes[lower]), 0.0, 1.0)
    return lower.astype(np.int64), weight


def solve_points(
    fine: Solver,
    coarse: Solver,
    wavelength_nm: FloatArray,
    absorption: FloatArray,
    default_shape: FloatArray,
    sky_shapes: int,
    solar_azimuth_deg: float,
    transmittance_down: FloatArray,
    transmittance_up: FloatArray,
    workers: int,
) -> PointSolution:
    """The work behind ``DiscreteOrdinatesBackend.solve_points`` (arguments already checked).

    ``default_shape`` is the share of each layer used for the anchor of a point without
    absorption.
    """
    n = wavelength_nm.size
    column = absorption.sum(axis=1)
    log_wl = np.log(wavelength_nm)
    low, high = float(log_wl.min()), float(log_wl.max())
    count = 1 + math.ceil((high - low) / math.log(ANCHOR_SPACING) - 1e-9)
    wl_nodes = np.linspace(low, high, max(count, 1))
    depth = np.log10(np.asarray(ANCHOR_DEPTHS) + _DEPTH_FLOOR)
    point_depth = np.log10(column + _DEPTH_FLOOR)

    i_wl, f_wl = _bracket(wl_nodes, log_wl)
    i_d, f_d = _bracket(depth, point_depth)
    corners = [
        (i_wl + a, i_d + b, (f_wl if a else 1.0 - f_wl) * (f_d if b else 1.0 - f_d))
        for a in ((0, 1) if wl_nodes.size > 1 else (0,))
        for b in (0, 1)
    ]
    keys = sorted(
        {
            (int(p), int(q))
            for i, j, w in corners
            for p, q, v in zip(i, j, w, strict=True)
            if v > 0.0
        }
    )

    anchors = np.empty((len(keys), 2, 4))
    skies = []
    for a, (p, q) in enumerate(keys):
        # The requested point nearest to the anchor gives its vertical distribution.
        distance = np.abs(log_wl - wl_nodes[p]) / math.log(ANCHOR_SPACING) + np.abs(
            point_depth - depth[q]
        )
        nearest = int(np.argmin(distance))
        shape = absorption[nearest] / column[nearest] if column[nearest] > 0 else default_shape
        layers = ANCHOR_DEPTHS[q] * shape
        wavelength = float(np.exp(wl_nodes[p]))
        for k, solver in enumerate((fine, coarse)):
            node = solver.solve(wavelength, layers, sky=k == 0)
            anchors[a, k] = (
                node.path,
                node.diffuse_irradiance,
                node.upward_diffuse,
                node.spherical_albedo,
            )
            if k == 0:
                skies.append(node.sky_bins)
    ratio = np.where(anchors[:, 1] > _TINY, anchors[:, 0] / np.maximum(anchors[:, 1], _TINY), 1.0)
    fit = SkyFit(np.stack(skies), anchors[:, 0, 1], sky_shapes)

    where = {key: a for a, key in enumerate(keys)}
    correction = np.zeros((n, 4))
    targets = np.zeros((n, fit.targets.shape[1]))
    for i, j, w in corners:
        index = np.array(
            [where.get((int(p), int(q)), 0) for p, q in zip(i, j, strict=True)], dtype=np.int64
        )
        correction += w[:, np.newaxis] * ratio[index]
        targets += w[:, np.newaxis] * fit.targets[index]

    values = _solve_all(coarse, wavelength_nm, absorption, workers) * correction
    diffuse = np.maximum(values[:, 1], 0.0)
    return PointSolution(
        wavelength_nm=wavelength_nm.copy(),
        transmittance_down=transmittance_down,
        transmittance_up=transmittance_up,
        diffuse_irradiance=diffuse,
        transmittance_up_diffuse=np.clip(values[:, 2], 0.0, 1.0 - transmittance_up),
        path_radiance=np.maximum(values[:, 0], 0.0),
        spherical_albedo=np.clip(values[:, 3], 0.0, 1.0),
        sky_bases=(
            IsotropicSky(),
            *(TabulatedSky(solar_azimuth_deg, shape.tolist()) for shape in fit.shapes),
        ),
        sky_coeff=fit.coefficients(targets, diffuse),
    )
