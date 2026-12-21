"""Averages of monochromatic results to spectral cells and to a run grid.

The rule (ADR-0001): form every product at a representative point first, then average. The
mean over a cell of a product of transmittances is not the product of their means.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere.gas.lookup import GasOpticalDepth
from orss.atmosphere.gas.table import GasTable
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.core import SpectralGrid
from orss.errors import InvalidGasArgumentError

__all__ = [
    "BeamCellTables",
    "cell_mean",
    "cell_solar_irradiance",
    "cells_to_grid",
    "direct_beam",
]

FloatArray = NDArray[np.float64]


def cell_mean(optical: GasOpticalDepth | GasTable, values: ArrayLike) -> FloatArray:
    """Weighted mean over each cell of a per-point quantity.

    Args:
        optical: the table, or the optical depth that carries its weights and cells.
        values: ``(..., n_points)`` monochromatic values.

    Returns:
        ``(..., n_cells)``: ``sum_k weight[k] values[..., k]`` over the points of each cell.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] != optical.weight.size:
        raise InvalidGasArgumentError(
            f"values must end with an axis of {optical.weight.size} points, got {array.shape}"
        )
    first = np.flatnonzero(np.diff(optical.point_cell, prepend=-1))
    return np.asarray(np.add.reduceat(array * optical.weight, first, axis=-1))


def cell_solar_irradiance(table: GasTable, solar: SolarSpectrum) -> FloatArray:
    """Mean of ``solar`` (at 1 AU, W m-2 nm-1) over each cell of ``table``, shape ``(n_cells,)``.

    Raises:
        InvalidSolarSpectrumError: the spectrum does not cover the cells (and one cell width
            either side).
    """
    edges = table.cell_edges_nm
    values = np.empty(table.n_cells)
    for c, (low, high) in enumerate(itertools.pairwise(edges)):
        width, centre = high - low, 0.5 * (low + high)
        # The middle bin of this three-point grid is exactly the cell.
        grid = SpectralGrid([centre - width, centre, centre + width])
        values[c] = solar.on_grid(grid).values[1]
    return values


def cells_to_grid(table: GasTable, values: ArrayLike, grid: SpectralGrid) -> FloatArray:
    """Mean of cell values over each bin of ``grid``, overlap weighted.

    A cell value is taken as constant across its cell, so a ``grid`` much finer than the cells
    shows steps.

    Args:
        values: ``(..., n_cells)``.

    Returns:
        ``(..., grid.size)``.

    Raises:
        InvalidGasArgumentError: a bad shape, or the cells do not cover the grid.
    """
    array = np.asarray(values, dtype=np.float64)
    edges = table.cell_edges_nm
    if array.ndim == 0 or array.shape[-1] != table.n_cells:
        raise InvalidGasArgumentError(f"values must end with an axis of {table.n_cells} cells")
    bins = grid.bin_edges_nm
    if bins[0] < edges[0] - 1e-9 or bins[-1] > edges[-1] + 1e-9:
        raise InvalidGasArgumentError(
            f"the table covers {edges[0]:g} to {edges[-1]:g} nm, not the whole grid "
            f"{bins[0]:g} to {bins[-1]:g} nm"
        )
    out = np.empty((*array.shape[:-1], grid.size))
    for i, (low, high) in enumerate(itertools.pairwise(bins)):
        first = max(int(np.searchsorted(edges, low, side="right")) - 1, 0)
        last = min(int(np.searchsorted(edges, high, side="left")), table.n_cells)
        overlap = np.minimum(edges[first + 1 : last + 1], high) - np.maximum(edges[first:last], low)
        out[..., i] = array[..., first:last] @ overlap / overlap.sum()
    return out


@dataclass(frozen=True)
class BeamCellTables:
    """Direct-beam quantities per cell.

    Attributes:
        direct_irradiance_normal_w_m2_nm: ``E_dir`` at the surface.
        transmittance_up: ``T_dir`` from the surface to the sensor.
        two_way_direct_w_m2_nm: mean of the product ``T_dir * E_dir`` formed per point.
    """

    direct_irradiance_normal_w_m2_nm: FloatArray
    transmittance_up: FloatArray
    two_way_direct_w_m2_nm: FloatArray


def direct_beam(
    optical: GasOpticalDepth,
    solar_toa_cell_w_m2_nm: ArrayLike,
    *,
    cos_solar_zenith: float,
    cos_view_zenith: float,
    sensor_altitude_m: float = np.inf,
    other_optical_depth: ArrayLike = 0.0,
    other_optical_depth_below_sensor: ArrayLike | None = None,
) -> BeamCellTables:
    """Sun-to-ground, ground-to-sensor and two-way direct quantities with gas absorption.

    Args:
        optical: gas optical depth; ``sensor_altitude_m`` must be one of its levels or above
            the top.
        solar_toa_cell_w_m2_nm: ``(n_cells,)`` irradiance at the actual Earth-Sun distance.
        cos_solar_zenith: in (0, 1].
        cos_view_zenith: in (0, 1].
        sensor_altitude_m: m above the surface.
        other_optical_depth: vertical optical depth of everything else (scattering), scalar or
            ``(n_points,)``.
        other_optical_depth_below_sensor: the part of it below the sensor; defaults to all of
            it for a sensor above the top level, and is required otherwise.
    """
    for name, mu in (("cos_solar_zenith", cos_solar_zenith), ("cos_view_zenith", cos_view_zenith)):
        if not 0 < mu <= 1:
            raise InvalidGasArgumentError(f"{name} must be in (0, 1], got {mu!r}")
    other = np.asarray(other_optical_depth, dtype=np.float64)
    if other_optical_depth_below_sensor is None:
        if sensor_altitude_m < optical.level_altitude_m[0] and other.any():
            raise InvalidGasArgumentError(
                "give other_optical_depth_below_sensor for a sensor inside the atmosphere"
            )
        below_other = other
    else:
        below_other = np.asarray(other_optical_depth_below_sensor, dtype=np.float64)
    solar = np.asarray(solar_toa_cell_w_m2_nm, dtype=np.float64)
    down = np.exp(-(optical.optical_depth.sum(axis=0) + other) / cos_solar_zenith)
    up = np.exp(-(optical.below(sensor_altitude_m) + below_other) / cos_view_zenith)
    mean_down = cell_mean(optical, down)
    if solar.shape != mean_down.shape:
        raise InvalidGasArgumentError(f"solar must have shape {mean_down.shape}")
    return BeamCellTables(
        solar * mean_down, cell_mean(optical, up), solar * cell_mean(optical, down * up)
    )
