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
    "AssemblyCellTables",
    "BeamCellTables",
    "assembly_products",
    "cell_mean",
    "cell_solar_irradiance",
    "cells_to_grid",
    "direct_beam",
    "points_in_intervals",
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


def points_in_intervals(table: GasTable, intervals_nm: ArrayLike) -> NDArray[np.bool_]:
    """Which points lie in a cell that overlaps any of the intervals, shape ``(n_points,)``.

    Only these need solving for a sensor: give the wavelength support of each of its bands.
    :func:`cell_mean` of values at the chosen points of a ``GasOpticalDepth`` subset is the
    means of the chosen cells, in order.

    Args:
        intervals_nm: ``(n_intervals, 2)``, nm, ``low < high``.

    Raises:
        InvalidGasArgumentError: a bad shape or an empty interval.
    """
    intervals = np.asarray(intervals_nm, dtype=np.float64)
    if (
        intervals.ndim != 2
        or intervals.shape[1] != 2
        or not np.isfinite(intervals).all()
        or (intervals[:, 0] >= intervals[:, 1]).any()
    ):
        raise InvalidGasArgumentError("intervals_nm must be (n, 2) with low < high")
    edges = table.cell_edges_nm
    used = np.zeros(table.n_cells, dtype=bool)
    for low, high in intervals:
        used |= (edges[1:] > low) & (edges[:-1] < high)
    return np.asarray(used[table.point_cell])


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


@dataclass(frozen=True)
class AssemblyCellTables:
    """Every line-structured product the ADR-0001 assembly needs, as cell means.

    ``n_sources`` counts the direct sun and the sky bases. All arrays depend on the atmosphere
    alone. With ``A_k`` the scene-mean transfer of source ``k`` (``<K_dir>``, ``<K_sky,j>``)
    and ``r = <K_sky,iso>``, both smooth in wavelength, the coupled sky increment enters as::

        mean(X dL_sky) = sum_{n=1..N} (r - r0)^(n-1) sum_k coupling_X[n-1, k] A_k

    for ``X`` = ``T_dir`` (then multiply by the pixel's ``K_sky,iso``) or ``t_d`` (then
    multiply by ``r``), with ``dL_sky = s <L_surf> / (1 - s r)``.

    Attributes:
        direct: ``(n_sources, n_cells)`` mean of ``T_dir E_k``.
        diffuse: ``(n_sources, n_cells)`` mean of ``t_d E_k``.
        coupling_direct: ``(order, n_sources, n_cells)`` mean of
            ``T_dir E_k (s / (1 - s r0))^n``.
        coupling_diffuse: the same with ``t_d``.
        reference_reflectance: ``r0``.
    """

    direct: FloatArray
    diffuse: FloatArray
    coupling_direct: FloatArray
    coupling_diffuse: FloatArray
    reference_reflectance: float

    def coupling(
        self, scene_mean_transfer: ArrayLike, reflectance: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """``mean(T_dir dL_sky)`` and ``mean(t_d dL_sky)`` per cell.

        Args:
            scene_mean_transfer: ``A_k``, ``(n_sources,)`` or ``(n_sources, n_cells)``.
            reflectance: ``r``, scalar or ``(n_cells,)``.
        """
        transfer = np.asarray(scene_mean_transfer, dtype=np.float64)
        if transfer.ndim == 1:
            transfer = transfer[:, np.newaxis]
        step = np.asarray(reflectance, dtype=np.float64) - self.reference_reflectance
        powers = np.stack(
            [
                np.broadcast_to(step**n, self.direct.shape[-1:])
                for n in range(len(self.coupling_direct))
            ]
        )
        first = np.einsum("nkc,nc->kc", self.coupling_direct, powers)
        second = np.einsum("nkc,nc->kc", self.coupling_diffuse, powers)
        return (first * transfer).sum(axis=0), (second * transfer).sum(axis=0)


def assembly_products(
    optical: GasOpticalDepth | GasTable,
    *,
    transmittance_up: ArrayLike,
    transmittance_up_diffuse: ArrayLike,
    irradiance: ArrayLike,
    spherical_albedo: ArrayLike,
    order: int = 3,
    reference_reflectance: float = 0.5,
) -> AssemblyCellTables:
    """Form every assembly product at each representative point, then average to cells.

    The inputs are the solver's monochromatic results at the table's points, computed with the
    gas optical depth included, so gas absorption is already inside ``t_d`` and ``s``.

    The coupling factor ``s / (1 - s r)`` is expanded in ``r - r0``. After ``N = order`` terms
    the relative error of the coupling term is ``q^N`` with ``q = s |r - r0| / (1 - s r0)``:
    for ``s <= 0.3``, ``r`` in [0, 1] and ``r0 = 0.5``, at most 3 % for ``N = 2`` and 0.6 % for
    ``N = 3``; as a fraction of the surface signal these are below 1.5 % and 0.3 %.

    Args:
        transmittance_up: ``T_dir``, ``(n_points,)``.
        transmittance_up_diffuse: ``t_d``, ``(n_points,)``.
        irradiance: ``(n_sources, n_points)``: ``E_dir`` and then the ``E_sky,j``, each
            already multiplied by the solar irradiance of the point's cell.
        spherical_albedo: ``s``, ``(n_points,)``, in [0, 1).
        order: number of coupling terms, at least 1.
        reference_reflectance: ``r0`` in [0, 1].
    """
    t_dir, t_diffuse, albedo = (
        np.asarray(v, dtype=np.float64)
        for v in (transmittance_up, transmittance_up_diffuse, spherical_albedo)
    )
    sources = np.asarray(irradiance, dtype=np.float64)
    n = optical.weight.size
    if not (t_dir.shape == t_diffuse.shape == albedo.shape == (n,)) or sources.shape[1:] != (n,):
        raise InvalidGasArgumentError(
            f"transmittances and albedo must be ({n},) and irradiance (n_sources, {n})"
        )
    if order < 1 or not 0 <= reference_reflectance <= 1:
        raise InvalidGasArgumentError("order must be >= 1 and reference_reflectance in [0, 1]")
    if not ((albedo >= 0) & (albedo < 1)).all():
        raise InvalidGasArgumentError("spherical_albedo must be in [0, 1)")
    ratio = albedo / (1.0 - albedo * reference_reflectance)
    powers = np.stack([ratio**k for k in range(1, order + 1)])[:, np.newaxis, :]
    return AssemblyCellTables(
        direct=cell_mean(optical, t_dir * sources),
        diffuse=cell_mean(optical, t_diffuse * sources),
        coupling_direct=cell_mean(optical, powers * (t_dir * sources)),
        coupling_diffuse=cell_mean(optical, powers * (t_diffuse * sources)),
        reference_reflectance=float(reference_reflectance),
    )
