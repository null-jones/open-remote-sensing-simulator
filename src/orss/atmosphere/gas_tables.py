"""Atmosphere tables with gas absorption, for the discrete-ordinates backend.

Every representative point of the cells under the grid is solved
(:meth:`~orss.atmosphere.discrete_ordinates.DiscreteOrdinatesBackend.solve_points`), every
product the assembly needs is formed at the point, and only then averaged: over a cell with
the table's weights, over a grid bin with :func:`~orss.atmosphere.gas.cells_to_grid`. The
solar irradiance is constant over a cell (:func:`~orss.atmosphere.gas.cell_solar_irradiance`,
the mean, never the value at a point), and scattering is evaluated at the cell's centre: a
point's own wavelength only says where its cross-section was taken.
Temperature and pressure of the gases are those of the US Standard Atmosphere 1976 from the
surface pressure of the state.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.gas.bands import (
    assembly_products,
    cell_mean,
    cell_solar_irradiance,
    cells_to_grid,
    points_in_intervals,
)
from orss.atmosphere.gas.lookup import GasOpticalDepth, layer_optical_depth
from orss.atmosphere.gas.profiles import standard_profile
from orss.atmosphere.gas.table import GasTable
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    LineProducts,
    SunViewGeometry,
)
from orss.core import SpectralGrid
from orss.errors import OutsideGasTableError

if TYPE_CHECKING:
    from orss.atmosphere.discrete_ordinates import DiscreteOrdinatesBackend
    from orss.atmosphere.views import ViewNode

FloatArray = NDArray[np.float64]

#: How far a grid's bins may reach beyond the table, nm: the tails of the band responses at
#: the ends of a sensor's range. Cells added there hold the gas cross-sections of the end cell.
OVERHANG_NM = 25.0
#: Width of those cells, nm.
BEYOND_CELL_NM = 1.0
#: Terms of the series of the surface-atmosphere coupling factor.
COUPLING_ORDER = 3
_REFERENCE_REFLECTANCE = 0.5


def gas_optical_depth(
    backend: DiscreteOrdinatesBackend,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
) -> GasOpticalDepth:
    """The gas optical depth of the backend's layers at the points under ``grid``.

    Bins may reach up to :data:`OVERHANG_NM` beyond the table (:func:`covering`).

    Cheap compared with solving, so callers may use it to refuse a request early.

    Raises:
        OutsideGasTableError: the bins of ``grid`` reach further beyond the table, or a layer's
            state (for example the water vapour) is outside the table.
    """
    assert backend.gas_table is not None  # noqa: S101 - only called with a table
    table = covering(backend.gas_table, grid)
    bins = grid.bin_edges_nm
    profile = standard_profile(
        surface_pressure_hpa=state.surface_pressure_hpa,
        **{
            name: value
            for name, value in (
                ("water_vapour_cm", backend.water_vapour_cm),
                ("ozone_du", backend.ozone_du),
            )
            if value is not None
        },
    )
    optical = layer_optical_depth(table, profile, backend.layer_boundaries_m(state, geometry))
    mask = points_in_intervals(table, [(bins[0], bins[-1])])
    return GasOpticalDepth(
        level_altitude_m=optical.level_altitude_m,
        optical_depth=optical.optical_depth[:, mask],
        wavelength_nm=optical.wavelength_nm[mask],
        weight=optical.weight[mask],
        point_cell=optical.point_cell[mask],
    )


def covering(table: GasTable, grid: SpectralGrid) -> GasTable:
    """``table``, with cells added beyond its ends to hold the bins of ``grid``.

    Each added cell is :data:`BEYOND_CELL_NM` wide (the outermost may reach past the bins) and
    has the gas cross-sections and weights of the table's end cell at its own wavelength, so
    that only the gases are extrapolated: scattering and the solar irradiance are those of the
    added cell. The absorption there is an extrapolation and the run says which bands rely on
    it (:func:`orss.services.run.plan.plan_run`).

    Raises:
        OutsideGasTableError: a bin reaches more than :data:`OVERHANG_NM` beyond the table.
    """
    edges, bins = table.cell_edges_nm, grid.bin_edges_nm
    if bins[0] >= edges[0] and bins[-1] <= edges[-1]:
        return table
    if bins[0] < edges[0] - OVERHANG_NM or bins[-1] > edges[-1] + OVERHANG_NM:
        raise OutsideGasTableError(
            f"the gas table covers {edges[0]:g} to {edges[-1]:g} nm, the grid's bins run from "
            f"{bins[0]:g} to {bins[-1]:g} nm (at most {OVERHANG_NM:g} nm beyond is allowed)"
        )
    below = max(math.ceil((edges[0] - bins[0]) / BEYOND_CELL_NM - 1e-9), 0)
    above = max(math.ceil((bins[-1] - edges[-1]) / BEYOND_CELL_NM - 1e-9), 0)
    new_edges = np.concatenate(
        [
            edges[0] - BEYOND_CELL_NM * np.arange(below, 0, -1),
            edges,
            edges[-1] + BEYOND_CELL_NM * np.arange(1, above + 1),
        ]
    )
    first = np.flatnonzero(table.point_cell == 0)
    last = np.flatnonzero(table.point_cell == table.n_cells - 1)
    own = np.arange(table.n_points)
    index = np.concatenate([np.tile(first, below), own, np.tile(last, above)])
    cell = np.concatenate(
        [
            np.repeat(np.arange(below), first.size),
            table.point_cell + below,
            np.repeat(np.arange(above) + below + table.n_cells, last.size),
        ]
    )
    centre = 0.5 * (new_edges[:-1] + new_edges[1:])
    added = (cell < below) | (cell >= below + table.n_cells)
    return replace(
        table,
        cell_edges_nm=new_edges,
        point_cell=cell,
        wavelength_nm=np.where(added, centre[cell], table.wavelength_nm[index]),
        weight=table.weight[index],
        cross_section_cm2={k: v[..., index] for k, v in table.cross_section_cm2.items()},
    )


def describe(table: GasTable, backend: DiscreteOrdinatesBackend) -> str:
    """The provenance line for the gas data."""
    columns = ", ".join(
        f"{label} {'of the standard profile' if value is None else f'{value:g} {unit}'}"
        for label, value, unit in (
            ("water vapour", backend.water_vapour_cm, "cm"),
            ("ozone", backend.ozone_du, "DU"),
        )
    )
    absent = f"; absent from the table: {', '.join(table.absent)}" if table.absent else ""
    return (
        f"gas table sha256 {table.content_sha256}; US Standard 1976 temperatures; {columns}{absent}"
    )


def compute_with_gas(
    backend: DiscreteOrdinatesBackend,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
    approximation: str,
) -> AtmosphereTables:
    """Tables on ``grid`` with the gas absorption of ``backend.gas_table``.

    Raises:
        OutsideGasTableError: as :func:`gas_optical_depth`.
        InvalidSolarSpectrumError: the solar spectrum does not cover the cells.
    """
    return _gas_tables(backend, state, geometry, grid, approximation, None)[0]


def compute_views_with_gas(
    backend: DiscreteOrdinatesBackend,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
    approximation: str,
    nodes: tuple[ViewNode, ...],
) -> list[AtmosphereTables]:
    """:func:`compute_with_gas` for each of ``nodes`` of the view lattice, from one set of
    solves; ``geometry``'s view angles are not used."""
    return _gas_tables(backend, state, geometry, grid, approximation, nodes)


def _gas_tables(
    backend: DiscreteOrdinatesBackend,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    grid: SpectralGrid,
    approximation: str,
    nodes: tuple[ViewNode, ...] | None,
) -> list[AtmosphereTables]:
    given = backend.gas_table
    assert given is not None  # noqa: S101
    optical = gas_optical_depth(backend, state, geometry, grid)
    table = covering(given, grid)
    used = np.unique(optical.point_cell)
    centres = 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])
    result = backend._solve_points(
        state,
        geometry,
        centres[optical.point_cell],
        optical.optical_depth.T,
        backend.workers,
        nodes,
    )
    solar_cell = cell_solar_irradiance(table, backend.solar_1au) / geometry.earth_sun_distance_au**2
    solar = solar_cell[optical.point_cell]
    sky = solar * result.sky_coeff
    sources = np.vstack([solar * result.transmittance_down, sky])
    views = [geometry] if nodes is None else [node.geometry(geometry) for node in nodes]
    ups = np.atleast_2d(result.transmittance_up)
    up_diffuses = np.atleast_2d(result.transmittance_up_diffuse)
    paths = np.atleast_2d(result.path_radiance)

    def binned(cells: FloatArray) -> FloatArray:
        full = np.zeros((*cells.shape[:-1], table.n_cells))
        full[..., used] = cells
        return cells_to_grid(table, full, grid)

    def mean(points: FloatArray) -> FloatArray:
        return binned(cell_mean(optical, points))

    out = []
    for view, up, up_diffuse, path in zip(views, ups, up_diffuses, paths, strict=True):
        products = assembly_products(
            optical,
            transmittance_up=up,
            transmittance_up_diffuse=up_diffuse,
            irradiance=sources,
            spherical_albedo=result.spherical_albedo,
            order=COUPLING_ORDER,
            reference_reflectance=_REFERENCE_REFLECTANCE,
        )

        two_way, adjacent = binned(products.direct), binned(products.diffuse)
        t_up = mean(up)
        tables = AtmosphereTables(
            grid=grid,
            solar_irradiance_toa_w_m2_nm=binned(solar_cell[used]),
            direct_irradiance_normal_w_m2_nm=mean(sources[0]),
            sky_bases=result.sky_bases,
            sky_radiance_coeff_w_m2_sr_nm=mean(sky),
            transmittance_up=t_up,
            transmittance_up_diffuse=np.minimum(mean(up_diffuse), 1.0 - t_up),
            path_radiance_w_m2_sr_nm=mean(solar * path),
            spherical_albedo=mean(result.spherical_albedo),
            two_way_direct_w_m2_nm=two_way[0],
            two_way_sky_w_m2_sr_nm=two_way[1:],
            two_way_resolved=True,
            state=state,
            geometry=view,
            backend_name=backend.name,
            backend_version=backend.version,
            solar_label=backend.solar_1au.label,
            solar_is_synthetic=backend.solar_1au.is_synthetic,
            approximation=approximation,
            line_products=LineProducts(
                gas_absorption=describe(given, backend),
                reference_reflectance=_REFERENCE_REFLECTANCE,
                adjacent_direct_w_m2_nm=adjacent[0],
                adjacent_sky_w_m2_sr_nm=adjacent[1:],
                coupling_direct=binned(products.coupling_direct),
                coupling_diffuse=binned(products.coupling_diffuse),
            ),
        )
        out.append(tables)
    return out
