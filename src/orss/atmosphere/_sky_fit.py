"""Choosing tabulated sky shapes from the solver's own sky, and fitting every wavelength to them.

The solver's sky radiance is averaged into the bins of :mod:`orss.atmosphere.sky` (the sky is
symmetric about the sun's vertical plane, so only azimuth bins 0 to 18 are computed). The
shapes are the binned skies of up to ``count`` of the solved wavelengths, chosen greedily to
make the worst fit error over all solved wavelengths small. A fit minimises, with
non-negative coefficients, the radiance misfit (solid-angle weighted) together with the misfit
in the irradiance of a few generic partly obstructed surfaces, and then imposes the diffuse
horizontal irradiance exactly.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from orss.atmosphere.sky import (
    MIRROR_AZIMUTH_DEG,
    MIRROR_ZENITH_DEG,
    POINTS_PER_BIN,
    SKY_AZIMUTH_BINS,
    SKY_ZENITH_EDGES_DEG,
    _gauss,
    sky_bin_irradiance_factors,
)

FloatArray = NDArray[np.float64]

N_ZENITH = len(SKY_ZENITH_EDGES_DEG) - 1
#: Azimuth bins 0 to 18; bin ``36 - k`` mirrors bin ``k``.
N_HALF = SKY_AZIMUTH_BINS // 2 + 1
_POINTS = POINTS_PER_BIN
_CONSTRAINT_WEIGHT = 100.0
_RECEIVER_WEIGHT = 1.0


@functools.cache
def sample_points() -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Where to evaluate the solver's sky: ``mu`` (39,), azimuth from the sun in radians (57,)
    and the weights (13, 3) and (19, 3) that average the samples of a bin over solid angle."""
    cosines = np.cos(np.radians(SKY_ZENITH_EDGES_DEG))
    mu = [_gauss(cosines[i + 1], cosines[i], _POINTS) for i in range(N_ZENITH)]
    width = 2.0 * math.pi / SKY_AZIMUTH_BINS
    phi = [
        _gauss(max((k - 0.5) * width, 0.0), min((k + 0.5) * width, math.pi), _POINTS)
        for k in range(N_HALF)
    ]
    return (
        np.concatenate([x for x, _ in mu]),
        np.concatenate([x for x, _ in phi]),
        np.stack([w / w.sum() for _, w in mu]),
        np.stack([w / w.sum() for _, w in phi]),
    )


def bin_sky(samples: FloatArray) -> FloatArray:
    """Bin means, shape ``(13, 19)``, of the sky sampled at :func:`sample_points` (39, 57)."""
    _, _, weight_mu, weight_phi = sample_points()
    cube = samples.reshape(N_ZENITH, _POINTS, N_HALF, _POINTS)
    result: FloatArray = np.einsum("iz,izka,ka->ik", weight_mu, cube, weight_phi)
    return result


def mirror_table(samples: FloatArray, zenith: float) -> FloatArray:
    """The table of :attr:`orss.atmosphere.sky.TabulatedSky.mirror_samples`, from the sky
    sampled at :func:`sample_points` (39, 57) and its one value at the zenith."""
    mu = sample_points()[0]
    rows = samples.reshape(mu.size, -1)[np.argsort(-mu)]  # zenith angle increasing
    table = np.vstack([np.full((1, rows.shape[1]), zenith), rows])
    assert table.shape == (len(MIRROR_ZENITH_DEG), len(MIRROR_AZIMUTH_DEG))  # noqa: S101
    result: FloatArray = table
    return result


def mirrored(half: FloatArray) -> FloatArray:
    """The full ``(13, 36)`` table from azimuth bins 0 to 18."""
    return np.concatenate([half, half[:, -2:0:-1]], axis=1)


def _fold(full: FloatArray) -> FloatArray:
    """Sum a ``(13, 36)`` table of linear weights onto the 19 independent azimuth bins."""
    half = full[:, :N_HALF].copy()
    half[:, 1:-1] += full[:, : N_HALF - 1 : -1]
    return half


def _receivers() -> FloatArray:
    """Weights ``(n_receivers, 13 * 19)`` giving the irradiance of generic surfaces from the
    binned sky: walls at five azimuths, open and with the lowest 30 degrees hidden, and street
    floors between walls."""
    zenith = np.radians(SKY_ZENITH_EDGES_DEG)
    width = 2.0 * math.pi / SKY_AZIMUTH_BINS
    directions = []
    for i in range(N_ZENITH):
        mu, mu_w = _gauss(math.cos(zenith[i + 1]), math.cos(zenith[i]), 4)
        for k in range(SKY_AZIMUTH_BINS):
            phi, phi_w = _gauss((k - 0.5) * width, (k + 0.5) * width, 4)
            sine = np.sqrt(1.0 - mu * mu)
            x = np.outer(sine, np.cos(phi))
            y = np.outer(sine, np.sin(phi))
            z = np.broadcast_to(mu[:, np.newaxis], x.shape)
            directions.append((x, y, z, np.outer(mu_w, phi_w)))
    x, y, z, w = (np.stack([d[j] for d in directions]) for j in range(4))
    rows = []
    for azimuth in np.radians([0.0, 45.0, 90.0, 135.0, 180.0]):
        cosine = np.clip(x * math.cos(azimuth) + y * math.sin(azimuth), 0.0, None)
        rows.append(cosine)
        rows.append(cosine * (z > 0.5))
    for half_width in (0.25, 0.5, 1.0):
        rows.append(z * (np.abs(x) < half_width * z))
        rows.append(z * (np.abs(y) < half_width * z))
    return np.stack(
        [
            _fold((row * w).sum(axis=(1, 2)).reshape(N_ZENITH, SKY_AZIMUTH_BINS)).ravel()
            for row in rows
        ]
    )


@functools.cache
def _operator() -> tuple[FloatArray, FloatArray]:
    """``T``, mapping a binned sky to the fitted rows, and the horizontal irradiance weights."""
    factors = sky_bin_irradiance_factors()
    horizontal = _fold(factors).ravel()
    cosines = np.cos(np.radians(SKY_ZENITH_EDGES_DEG))
    ring = (cosines[:-1] - cosines[1:]) * (2.0 * math.pi / SKY_AZIMUTH_BINS)
    solid = _fold(np.repeat(ring[:, np.newaxis], SKY_AZIMUTH_BINS, axis=1)).ravel()
    matrix = np.vstack(
        [
            np.diag(np.sqrt(solid)),
            _RECEIVER_WEIGHT * _receivers(),
            _CONSTRAINT_WEIGHT * horizontal,
        ]
    )
    return matrix, horizontal


class SkyFit:
    """The shapes chosen for one set of solved skies, ready to fit any wavelength.

    Args:
        skies: the solver's binned skies, ``(n_nodes, 13, 19)``, W m^-2 sr^-1 nm^-1 per unit
            extraterrestrial irradiance.
        diffuse: the diffuse horizontal irradiance at each node, per unit extraterrestrial.
        count: the largest number of shapes to choose.
        candidates: the nodes the shapes may be chosen from and are judged on; default all.
        samples: ``None``, or each node's :func:`mirror_table`, ``(n_nodes, 40, 57)``.

    Attributes:
        chosen: the node index of each shape, ascending.
        shapes: ``(len(chosen), 13, 36)``, each with horizontal irradiance factor pi.
        mirror_shapes: the mirror samples of each shape, scaled by the same factor as the shape,
            or ``None`` for each without ``samples``.
        targets: ``(n_nodes, m)``: each node's sky in the reduced space of :meth:`coefficients`.
    """

    def __init__(
        self,
        skies: FloatArray,
        diffuse: FloatArray,
        count: int,
        candidates: list[int] | None = None,
        samples: FloatArray | None = None,
    ) -> None:
        matrix, horizontal = _operator()
        flat = skies.reshape(skies.shape[0], -1)
        integral = flat @ horizontal
        usable = (integral > 0.0) & (diffuse > 0.0)
        shapes = np.where(
            usable[:, np.newaxis],
            math.pi * flat / np.where(usable, integral, 1.0)[:, np.newaxis],
            0.0,
        )
        normalised = flat / np.where(usable, diffuse, 1.0)[:, np.newaxis]
        rows = matrix @ normalised.T
        rows[-1] = _CONSTRAINT_WEIGHT
        iso = np.ones((flat.shape[1], 1))
        columns = matrix @ np.hstack([iso, shapes.T])
        # One QR of everything: every later fit is a problem of at most 1 + 2 n_nodes rows.
        _, r = np.linalg.qr(np.hstack([columns, rows]))
        n_columns = columns.shape[1]
        self._columns: FloatArray = r[:, :n_columns]
        self.targets: FloatArray = r[:, n_columns:].T.copy()
        self.targets[~usable] = 0.0

        eligible = range(flat.shape[0]) if candidates is None else candidates
        nodes = [int(i) for i in eligible if usable[i]]
        chosen: list[int] = []
        while nodes and len(chosen) < count:

            def score(candidate: int, taken: tuple[int, ...] = tuple(chosen)) -> float:
                matrix_c = self._columns[:, [0] + [1 + j for j in (*taken, candidate)]]
                errors = [nnls(matrix_c, self.targets[i], maxiter=500)[1] for i in nodes]
                return max(errors) + float(np.mean(errors))

            best = min((i for i in nodes if i not in chosen), key=score, default=None)
            if best is None:
                break
            chosen.append(best)
        self.chosen: tuple[int, ...] = tuple(sorted(chosen))
        self.shapes: FloatArray = np.array(
            [mirrored(shapes[i].reshape(N_ZENITH, N_HALF)) for i in self.chosen]
        ).reshape(len(self.chosen), N_ZENITH, SKY_AZIMUTH_BINS)
        self.mirror_shapes: tuple[FloatArray | None, ...] = tuple(
            None if samples is None else samples[i] * (math.pi / integral[i]) for i in self.chosen
        )
        self._used: FloatArray = self._columns[:, [0] + [1 + i for i in self.chosen]]

    def coefficients(self, targets: FloatArray, diffuse: FloatArray) -> FloatArray:
        """Coefficients of the isotropic sky and the shapes, ``(1 + n_shapes, n)``, for ``n``
        reduced targets ``(n, m)`` and their diffuse irradiances ``(n,)``. Each column times
        pi sums to its diffuse irradiance."""
        result = np.zeros((self._used.shape[1], diffuse.size))
        for index, (target, total) in enumerate(zip(targets, diffuse, strict=True)):
            if total <= 0.0:
                continue
            coeff, _ = nnls(self._used, target, maxiter=500)
            if coeff.sum() <= 0.0:
                coeff = np.zeros_like(coeff)
                coeff[0] = 1.0
            result[:, index] = coeff * (total / (math.pi * coeff.sum()))
        return result
