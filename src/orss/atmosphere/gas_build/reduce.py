"""One chunk of the spectrum: line by line, reduced to representative points, then judged."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.gas import (
    AtmosphereProfile,
    GasTable,
    cell_mean,
    fit_cell,
    layer_columns,
    layer_optical_depth,
)
from orss.atmosphere.gas_build.engine import Engine
from orss.atmosphere.gas_build.scenarios import (
    LEVELS_M,
    PATHS,
    Atmosphere,
    Path_,
    make_profile,
)
from orss.errors import GasFitError

__all__ = ["GASES_BUILT", "Grid", "chunk_cells", "reduce_chunk"]

FloatArray = NDArray[np.float64]

#: O3 is not here: no line list of it covers this range (its bands need other data).
GASES_BUILT = ("H2O", "CO2", "CH4", "N2O", "CO", "O2")
#: Fit tolerances tried in turn (absolute error of a cell's mean transmittance).
_TOLERANCES = (0.004, 0.008, 0.016, 0.04, 0.1, 1.0)
#: ``fit_cell`` searches greedily and can stall (adding points stops lowering the error). A
#: different number of candidates takes another route, so several are tried per tolerance.
_CANDIDATES = (150, 100, 250)
#: A cell whose transmittance never falls below 1 - this needs one point and no search.
_CLEAR = 1e-4


@dataclass(frozen=True)
class Grid:
    """What the build computes on. Cells are bins of wavelength (nm, vacuum); the line-by-line
    samples are wavenumbers ``k * step_cm1``."""

    cell_edges_nm: FloatArray
    step_cm1: float
    pressure_hpa: FloatArray
    temperature_k: FloatArray
    water_mole_fraction: FloatArray

    @staticmethod
    def default() -> Grid:
        """1 nm cells matching the bins of the 400 to 2500 nm run grid."""
        return Grid(
            cell_edges_nm=np.arange(399.5, 2501.0, 1.0),
            step_cm1=0.01,
            pressure_hpa=np.array(
                [0.3, 1.0, 3.0, 8.0, 20.0, 45.0, 100.0, 180.0, 300.0, 450.0, 650.0, 850.0, 1100.0]
            ),
            temperature_k=np.array([170.0, 200.0, 230.0, 260.0, 295.0, 340.0]),
            water_mole_fraction=np.array([0.0, 0.03, 0.08]),
        )

    def samples(self, first_cell: int, last_cell: int) -> tuple[FloatArray, NDArray[np.int64]]:
        """Increasing wavenumbers inside cells ``[first_cell, last_cell)`` and their cells."""
        low, high = self.cell_edges_nm[first_cell], self.cell_edges_nm[last_cell]
        k = np.arange(
            int(np.floor(1e7 / high / self.step_cm1)),
            int(np.ceil(1e7 / low / self.step_cm1)) + 1,
        )
        nu = np.asarray(k * self.step_cm1, dtype=np.float64)
        cell = np.searchsorted(self.cell_edges_nm, 1e7 / nu, side="right") - 1
        keep = (cell >= first_cell) & (cell < last_cell)
        return nu[keep], cell[keep].astype(np.int64)


def chunk_cells(grid: Grid, *, max_cm1: float = 400.0, max_cells: int = 48) -> list[range]:
    """Consecutive runs of cells, each spanning at most ``max_cm1`` (or one cell)."""
    wavenumber = 1e7 / grid.cell_edges_nm
    n = grid.cell_edges_nm.size - 1
    chunks, start = [], 0
    for end in range(1, n + 1):
        full = end - start >= max_cells
        if end == n or full or wavenumber[start] - wavenumber[end + 1] > max_cm1:
            chunks.append(range(start, end))
            start = end
    return chunks


def _tabulate(
    engine: Engine, grid: Grid, nu: FloatArray, gases: Sequence[str]
) -> dict[str, FloatArray]:
    """Cross-sections on the table's (p, T[, x]) nodes, last axis in increasing wavelength."""
    result: dict[str, FloatArray] = {}
    for gas in gases:
        water = grid.water_mole_fraction if gas == "H2O" else np.zeros(1)
        x, p, t = (
            a.ravel()
            for a in np.meshgrid(water, grid.pressure_hpa, grid.temperature_k, indexing="ij")
        )
        values = engine.cross_sections(gas, nu, p, t, x)[:, ::-1]
        shape = (grid.pressure_hpa.size, grid.temperature_k.size, nu.size)
        result[gas] = values.reshape((water.size, *shape) if gas == "H2O" else shape)
    return result


def _table(
    grid: Grid,
    cells: range,
    point_cell: NDArray[np.int64],
    wavelength_nm: FloatArray,
    weight: FloatArray,
    cross: dict[str, FloatArray],
) -> GasTable:
    return GasTable(
        cell_edges_nm=grid.cell_edges_nm[cells.start : cells.stop + 1],
        point_cell=point_cell - cells.start,
        wavelength_nm=wavelength_nm,
        weight=weight,
        pressure_hpa=grid.pressure_hpa,
        temperature_k=grid.temperature_k,
        water_mole_fraction=grid.water_mole_fraction,
        cross_section_cm2=cross,
        wavelength_medium="vacuum",
        provenance="part of a build",
        source_terms="part of a build",
    )


def _pieces(table: GasTable, profile: AtmosphereProfile) -> dict[str, FloatArray]:
    """Vertical optical depth of each path piece, ``(n_points,)`` each."""
    depth = layer_optical_depth(table, profile, LEVELS_M).optical_depth  # top layer first
    return {
        "total": depth.sum(axis=0),
        "below_1500m": depth[2],
        "below_8000m": depth[1] + depth[2],
        "above_8000m": depth[0],
    }


def _direct_pieces(
    engine: Engine, nu: FloatArray, profile: AtmosphereProfile, gases: Sequence[str]
) -> dict[str, FloatArray]:
    """The same pieces with every layer's cross-sections computed line by line at its own
    state: the reference. Wavelength-increasing."""
    fine = profile.with_levels(LEVELS_M)
    columns = layer_columns(fine)
    depth = np.zeros((fine.altitude_m.size - 1, nu.size))
    water = columns.mole_fraction["H2O"]
    for gas in gases:
        amount = columns.gas_per_cm2[gas]
        sigma = engine.cross_sections(
            gas,
            nu,
            columns.pressure_hpa[gas],
            columns.temperature_k[gas],
            water if gas == "H2O" else np.zeros_like(amount),
        )
        depth += amount[:, np.newaxis] * sigma[:, ::-1]
    middle = 0.5 * (fine.altitude_m[:-1] + fine.altitude_m[1:])
    return {
        "total": depth.sum(axis=0),
        "below_1500m": depth[middle < 1500.0].sum(axis=0),
        "below_8000m": depth[middle < 8000.0].sum(axis=0),
        "above_8000m": depth[middle >= 8000.0].sum(axis=0),
    }


def _transmittance(pieces: Sequence[dict[str, FloatArray]], paths: Sequence[Path_]) -> FloatArray:
    """``(n_atmospheres * n_paths, n_points)``."""
    rows = [
        np.exp(
            -(
                path.total * p["total"]
                + path.below_1500m * p["below_1500m"]
                + path.below_8000m * p["below_8000m"]
                + path.above_8000m * p["above_8000m"]
            )
        )
        for p in pieces
        for path in paths
    ]
    return np.asarray(rows)


def _fit(values: FloatArray, weight: FloatArray) -> tuple[NDArray[np.int64], FloatArray, float]:
    """Sample indices, their weights and the worst training error of one cell."""
    if values.min() >= 1 - _CLEAR:
        middle = values.shape[1] // 2
        return np.array([middle]), np.ones(1), float(1 - values.min())
    for tolerance in _TOLERANCES:
        for candidates in _CANDIDATES:
            try:
                fit = fit_cell(values, weight, tolerance=tolerance, max_candidates=candidates)
            except GasFitError:
                continue
            return fit.index, fit.weight, fit.max_error
    raise GasFitError("a cell could not be fitted at any tolerance")


def reduce_chunk(
    engine: Engine,
    grid: Grid,
    cells: range,
    training: Sequence[Atmosphere],
    held_out: Sequence[Atmosphere],
    gases: Sequence[str] = GASES_BUILT,
) -> dict[str, FloatArray]:
    """Points, weights and cross-sections of ``cells``, with the reference and table mean
    transmittances of the held-out scenarios, ``(n_scenarios, n_cells)``."""
    nu, _ = grid.samples(cells.start, cells.stop)
    cross = _tabulate(engine, grid, nu, gases)
    nu = nu[::-1]  # increasing wavelength from here on
    wavelength = 1e7 / nu
    cell = np.searchsorted(grid.cell_edges_nm, wavelength, side="right") - 1
    # Equal steps of wavenumber are d(lambda) ~ 1 / nu^2 of wavelength; the run grid's bins
    # are uniform in wavelength.
    density = 1.0 / nu**2
    starts = np.flatnonzero(np.diff(cell, prepend=-1))
    total = np.add.reduceat(density, starts)
    weight = density / np.repeat(total, np.diff(np.append(starts, nu.size)))

    high = _table(grid, cells, cell, wavelength, weight, cross)
    values = _transmittance([_pieces(high, make_profile(a)) for a in training], PATHS[0])
    del high

    points: list[NDArray[np.int64]] = []
    point_weights: list[FloatArray] = []
    errors = []
    for start, stop in zip(starts, [*starts[1:], nu.size], strict=True):
        index, w, error = _fit(values[:, start:stop], weight[start:stop])
        points.append(index + start)
        point_weights.append(w)
        errors.append(error)
    del values
    index = np.concatenate(points)
    point_weight = np.concatenate(point_weights)
    reduced = {gas: v[..., index] for gas, v in cross.items()}
    del cross

    low = _table(grid, cells, cell[index], wavelength[index], point_weight, reduced)
    approximate = _transmittance([_pieces(low, make_profile(a)) for a in held_out], PATHS[1])
    reference = _transmittance(
        [_direct_pieces(engine, nu[::-1], make_profile(a), gases) for a in held_out], PATHS[1]
    )
    return {
        "point_cell": cell[index],
        "wavelength_nm": wavelength[index],
        "weight": point_weight,
        "fit_error": np.array(errors),
        "reference": np.add.reduceat(reference * weight, starts, axis=1),
        "approximate": cell_mean(low, approximate),
        **{f"cross_{gas}": v for gas, v in reduced.items()},
    }
