"""Choosing representative points and weights for one spectral cell.

The idea follows REPTRAN (Gasteiger et al. 2014, JQSRT 148, 99, doi:10.1016/j.jqsrt.2014.06.024;
citation from memory): a few wavenumbers whose weighted mean reproduces the mean over a cell of
any monochromatic quantity. The selection here is ORSS's own: greedy forward selection with
non-negative least squares, then exchanges that lower the worst error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import nnls

from orss.errors import GasFitError, InvalidGasArgumentError

__all__ = ["CellFit", "fit_cell"]

FloatArray = NDArray[np.float64]

_SUM_WEIGHT = 100.0  # weight of the "weights sum to 1" equation


@dataclass(frozen=True)
class CellFit:
    """The representative points of one cell.

    Attributes:
        index: indices into the high-resolution samples, increasing.
        weight: their weights, > 0, summing to 1.
        max_error: largest absolute error of the mean transmittance over the training set.
    """

    index: NDArray[np.int64]
    weight: FloatArray
    max_error: float


def _solve(columns: FloatArray, target: FloatArray) -> tuple[FloatArray, float]:
    """Non-negative weights summing to 1 and the resulting worst error."""
    k = columns.shape[1]
    scale = _SUM_WEIGHT * math.sqrt(target.size)
    matrix = np.vstack([columns, np.full((1, k), scale)])
    weights, _ = nnls(matrix, np.append(target, scale), maxiter=50 * k)
    total = weights.sum()
    if total <= 0:
        return weights, math.inf
    weights = weights / total
    return weights, float(np.abs(columns @ weights - target).max())


def fit_cell(
    transmittance: ArrayLike,
    sample_weight: ArrayLike,
    *,
    tolerance: float,
    max_points: int = 16,
    max_candidates: int = 400,
) -> CellFit:
    """Points and weights reproducing the mean transmittance of a cell.

    Args:
        transmittance: ``(n_scenarios, n_samples)`` monochromatic transmittances of the training
            set at high resolution. The scenarios must span the paths the table will serve:
            columns above different heights, air masses for sun, view and their sum, and gas
            amounts varied independently.
        sample_weight: ``(n_samples,)`` >= 0: the weight of each sample in the cell mean, its
            wavenumber interval times the solar irradiance.
        tolerance: required largest absolute error of the mean transmittance over the
            scenarios.
        max_points: give up above this many points.
        max_candidates: at most this many samples are considered, spread evenly over the
            ranking of the samples by mean transmittance.

    Raises:
        InvalidGasArgumentError: bad shapes or values.
        GasFitError: ``max_points`` points do not reach ``tolerance``; raise it or narrow the
            cell.
    """
    values = np.asarray(transmittance, dtype=np.float64)
    density = np.asarray(sample_weight, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or density.shape != (values.shape[1],):
        raise InvalidGasArgumentError(
            "transmittance must be (n_scenarios, n_samples) and sample_weight (n_samples,)"
        )
    if not (np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()):
        raise InvalidGasArgumentError("transmittance must be in [0, 1]")
    if not (np.isfinite(density).all() and (density >= 0).all() and density.sum() > 0):
        raise InvalidGasArgumentError("sample_weight must be >= 0 with a positive sum")
    if not (tolerance > 0 and max_points >= 1 and max_candidates >= 1):
        raise InvalidGasArgumentError("tolerance, max_points and max_candidates must be positive")

    target = values @ (density / density.sum())
    order = np.argsort(values.mean(axis=0), kind="stable")
    count = min(max_candidates, order.size)
    pool = order[np.unique(np.linspace(0, order.size - 1, count).round().astype(int))]

    chosen: list[int] = []
    error = math.inf
    weights = np.empty(0)
    while len(chosen) < min(max_points, pool.size):
        # Forward step: the candidate that gives the smallest residual.
        trials = [(_solve(values[:, [*chosen, c]], target)[1], int(c)) for c in pool
                  if c not in chosen]  # fmt: skip
        chosen.append(min(trials)[1])
        weights, error = _solve(values[:, chosen], target)
        # Exchange sweep: replace one point at a time while the worst error falls.
        if len(chosen) > 1 and error > tolerance:
            for slot in range(len(chosen)):
                for c in pool:
                    if c in chosen:
                        continue
                    trial = chosen.copy()
                    trial[slot] = int(c)
                    w, e = _solve(values[:, trial], target)
                    if e < error:
                        chosen, weights, error = trial, w, e
        if error <= tolerance:
            break
    if error > tolerance:
        raise GasFitError(
            f"{len(chosen)} points reach a worst error of {error:.3g}, not {tolerance:.3g}"
        )
    index = np.array(chosen, dtype=np.int64)
    keep = weights > 0
    index, weights = index[keep], weights[keep]
    sort = np.argsort(index)
    return CellFit(index[sort], weights[sort] / weights.sum(), error)
