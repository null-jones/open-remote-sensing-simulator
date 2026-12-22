"""Choosing representative points and weights for one spectral cell.

The idea follows REPTRAN (Gasteiger et al. 2014, JQSRT 148, 99, doi:10.1016/j.jqsrt.2014.06.024;
citation from memory): a few wavenumbers whose weighted mean reproduces the mean over a cell of
any monochromatic quantity. The selection here is ORSS's own:

1. over all the candidate samples, the non-negative weights summing to 1 that minimise the worst
   absolute error of the mean transmittance over the training set are found by linear
   programming (a minimax problem; SciPy's HiGHS). Its solution uses few of the candidates;
2. points are then removed, the smallest weights first (several at once while there are many),
   re-solving the programme on the rest, for as long as the worst error stays within the
   tolerance.

The solver sees the data rounded to 1e-7, so that differences in the last bit between machines
do not choose between equally good sets of points. Errors are reported on the data as given.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

from orss.errors import GasFitError, InvalidGasArgumentError

__all__ = ["CellFit", "fit_cell"]

FloatArray = NDArray[np.float64]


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


#: (decimals of the data, HiGHS method), tried in turn until the programme is solved.
_ATTEMPTS: tuple[tuple[int, Literal["highs", "highs-ipm"]], ...] = (
    (7, "highs"),
    (6, "highs"),
    (7, "highs-ipm"),
    (5, "highs"),
)
_SCALE = 1000.0
_ITERATIONS = 20_000
#: While pruning, this fraction (1/n) of the points is tried for removal at once.
_BATCH = 8
#: A weight below this is no weight.
_NEGLIGIBLE = 1e-9


def _solve(columns: FloatArray, target: FloatArray) -> FloatArray:
    """Non-negative weights summing to 1 that minimise the worst error (a linear programme in
    the weights and the bound ``e``: minimise ``e`` with ``|columns w - target| <= e``)."""
    n = columns.shape[0]
    offset = columns - target[:, np.newaxis]  # the weights sum to 1: the error is offset w
    # Thousands of nearly equal columns make hard programmes. Equal columns are merged, and if
    # the solver still gives up, the data are rounded more coarsely (at most 1e-5, far below
    # any tolerance worth asking). The error reported is computed from the data as given.
    for decimals, method in _ATTEMPTS:
        unique, first = np.unique(np.round(offset, decimals), axis=1, return_index=True)
        k = unique.shape[1]
        matrix = _SCALE * unique
        bound = np.full((n, 1), -1.0)
        result = linprog(
            np.append(np.zeros(k), 1.0),
            A_ub=np.block([[matrix, bound], [-matrix, bound]]),
            b_ub=np.zeros(2 * n),
            A_eq=np.append(np.ones(k), 0.0)[np.newaxis],
            b_eq=[1.0],
            method=method,
            options={"maxiter": _ITERATIONS},
        )
        if result.success and result.x is not None:
            weights = np.zeros(columns.shape[1])
            weights[first] = np.maximum(result.x[:-1], 0.0)
            return np.asarray(weights / weights.sum(), dtype=np.float64)
    raise GasFitError(f"the linear programme of the fit failed: {result.message}")


def _best(values: FloatArray, target: FloatArray, points: NDArray[np.int64]) -> CellFit:
    """The minimax weights of these points, those of no weight left out."""
    weights = _solve(values[:, points], target)
    keep = weights > _NEGLIGIBLE
    points, weights = points[keep], weights[keep]
    weights = weights / weights.sum()
    error = float(np.abs(values[:, points] @ weights - target).max())
    return CellFit(points, weights, error)


def _by_weight(fit: CellFit) -> NDArray[np.int64]:
    """Positions of the points, smallest weight first; equal weights in the order of index."""
    return np.lexsort((fit.index, np.round(fit.weight, 9)))


def fit_cell(
    transmittance: ArrayLike,
    sample_weight: ArrayLike,
    *,
    tolerance: float,
    max_points: int = 16,
    max_candidates: int = 150,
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
            ranking of the samples by mean transmittance. More candidates cost much more time
            and seldom give fewer points, because the pruning starts from a denser solution.

    Raises:
        InvalidGasArgumentError: bad shapes or values.
        GasFitError: no set of at most ``max_points`` points found reaches ``tolerance``;
            raise it or narrow the cell.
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
    order = np.argsort(np.round(values.mean(axis=0), _ATTEMPTS[0][0]), kind="stable")
    count = min(max_candidates, order.size)
    pool = order[np.unique(np.linspace(0, order.size - 1, count).round().astype(int))]

    fit = _best(values, target, np.sort(pool).astype(np.int64))
    if fit.max_error <= tolerance:
        # Remove points while the rest still meet the tolerance.
        removed = True
        while removed and fit.index.size > 1:
            removed = False
            order_by_weight = _by_weight(fit)
            # Many points at once while there are many (each try is a programme to solve),
            # then one at a time, the smallest weight that can be spared.
            several = order_by_weight[: fit.index.size // _BATCH]
            drops = [several] if several.size > 1 else []
            for drop in (*drops, *order_by_weight[:, np.newaxis]):
                trial = _best(values, target, np.delete(fit.index, drop))
                if trial.max_error <= tolerance:
                    fit, removed = trial, True
                    break
    # Still too many (or never good enough): report what max_points can do.
    if fit.index.size > max_points or fit.max_error > tolerance:
        while fit.index.size > max_points:
            fit = _best(values, target, np.delete(fit.index, _by_weight(fit)[0]))
        raise GasFitError(
            f"{max_points} points reach a worst error of {fit.max_error:.3g}, not {tolerance:.3g}"
        )
    return fit
