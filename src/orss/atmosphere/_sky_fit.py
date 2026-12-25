"""Tabulated sky shapes from the solver's own sky, and fitting every wavelength to them.

The solver's sky radiance is averaged into the bins of :mod:`orss.atmosphere.sky` (the sky is
symmetric about the sun's vertical plane, so only azimuth bins 0 to 18 are computed) and kept
at the mirror nodes. The shapes are the skies of solves named by the caller, which do not
depend on what is asked for. A fit minimises, with non-negative coefficients, the relative
misfit (solid-angle weighted) in the radiance at a thinned set of mirror nodes, and then
imposes the diffuse horizontal irradiance exactly. The same fit also looks at the light on
walls and street floors (:func:`_receivers`), most of which the mirror nodes, ending at 75
degrees from the zenith, say nothing about.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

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
#: The mirror nodes the fit looks at: every third zenith angle to 75 degrees (below that the
#: sky is brighter and steeper than a few shapes can follow) and every fourth azimuth.
FIT_ZENITH = tuple(i for i in range(1, len(MIRROR_ZENITH_DEG), 3) if MIRROR_ZENITH_DEG[i] <= 75.0)
FIT_AZIMUTH = tuple(range(0, len(MIRROR_AZIMUTH_DEG), 4))
#: A target below this share of its largest value is weighted as if it had it.
_TARGET_FLOOR = 1e-6
#: The weight in the fit of each irradiance of :func:`_receivers`, relative misfit like a node's.
#: Taken as first tried; it has not been tuned.
_RECEIVER_WEIGHT = math.sqrt(5.0)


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


def _horizontal() -> FloatArray:
    """The weights giving the horizontal irradiance factor of a ``(13, 19)`` binned sky."""
    return _fold(sky_bin_irradiance_factors()).ravel()


def _fit_nodes(table: FloatArray) -> FloatArray:
    """The values of a mirror table ``(..., 40, 57)`` at the nodes of the fit, ``(..., m)``."""
    picked = table[..., FIT_ZENITH, :][..., FIT_AZIMUTH]
    return picked.reshape(*table.shape[:-2], -1)


@functools.cache
def _fit_weights() -> FloatArray:
    """The square root of the solid angle each node of the fit stands for, to a constant."""
    zenith = np.radians([MIRROR_ZENITH_DEG[i] for i in FIT_ZENITH])
    return np.repeat(np.sqrt(np.sin(zenith)), len(FIT_AZIMUTH))


class SkyFit:
    """The shapes taken from one set of solved skies, ready to fit any wavelength.

    Args:
        skies: the solver's binned skies, ``(n_nodes, 13, 19)``, W m^-2 sr^-1 nm^-1 per unit
            extraterrestrial irradiance.
        diffuse: the diffuse horizontal irradiance at each node, per unit extraterrestrial.
        shape_nodes: the nodes that are the shapes, in the order of the bases; one without
            light is left out.
        samples: each node's :func:`mirror_table`, ``(n_nodes, 40, 57)``.

    Attributes:
        chosen: the node index of each shape, in the order given.
        shapes: ``(len(chosen), 13, 36)``, each with horizontal irradiance factor pi.
        mirror_shapes: the mirror samples of each shape, scaled by the same factor as the shape.
        targets: ``(n_nodes, m)``: each node's sky at the nodes of the fit, then its
            :func:`_receivers` irradiances, per unit diffuse irradiance. Linear in the sky, so
            it can be interpolated.
    """

    def __init__(
        self,
        skies: FloatArray,
        diffuse: FloatArray,
        shape_nodes: Sequence[int],
        samples: FloatArray,
    ) -> None:
        flat = skies.reshape(skies.shape[0], -1)
        # row by row: a matrix product differs in the last bit with the number of rows
        weights = _horizontal()
        integral = np.array([row @ weights for row in flat])
        usable = (integral > 0.0) & (diffuse > 0.0)
        receivers = _receivers()
        lit = np.array([[r @ row for r in receivers] for row in flat])
        self.targets: FloatArray = (
            np.concatenate([_fit_nodes(samples), lit], axis=1)
            / np.where(usable, diffuse, 1.0)[:, None]
        )
        self.targets[~usable] = 0.0
        self.chosen: tuple[int, ...] = tuple(int(i) for i in shape_nodes if usable[i])
        scale = [math.pi / integral[i] for i in self.chosen]
        self.shapes: FloatArray = np.array(
            [
                mirrored((flat[i] * factor).reshape(N_ZENITH, N_HALF))
                for i, factor in zip(self.chosen, scale, strict=True)
            ]
        ).reshape(len(self.chosen), N_ZENITH, SKY_AZIMUTH_BINS)
        self.mirror_shapes: tuple[FloatArray, ...] = tuple(
            samples[i] * factor for i, factor in zip(self.chosen, scale, strict=True)
        )
        columns = [np.ones(_fit_weights().size), *(_fit_nodes(m) for m in self.mirror_shapes)]
        binned = [np.ones(receivers.shape[1])]
        binned += [flat[i] * factor for i, factor in zip(self.chosen, scale, strict=True)]
        walls = [np.array([r @ sky for r in receivers]) for sky in binned]
        self._columns: FloatArray = np.concatenate(
            [np.stack(columns, axis=1), np.stack(walls, axis=1)]
        )

    def coefficients(self, targets: FloatArray, diffuse: FloatArray) -> FloatArray:
        """Coefficients of the isotropic sky and the shapes, ``(1 + n_shapes, n)``, for ``n``
        targets ``(n, m)`` and their diffuse irradiances ``(n,)``. Each column times pi sums to
        its diffuse irradiance."""
        nodes = _fit_weights()
        weights = np.concatenate(
            [nodes, np.full(self._columns.shape[0] - nodes.size, _RECEIVER_WEIGHT)]
        )
        result = np.zeros((self._columns.shape[1], diffuse.size))
        for index, (target, total) in enumerate(zip(targets, diffuse, strict=True)):
            if total <= 0.0:
                continue
            coeff = np.zeros(self._columns.shape[1])
            largest = target[: nodes.size].max()
            if largest > 0.0:
                relative = weights / np.maximum(target, _TARGET_FLOOR * largest)
                coeff, _ = nnls(self._columns * relative[:, None], weights, maxiter=500)
            if coeff.sum() <= 0.0:
                coeff = np.zeros_like(coeff)
                coeff[0] = 1.0
            result[:, index] = coeff * (total / (math.pi * coeff.sum()))
        return result
