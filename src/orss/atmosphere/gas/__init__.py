"""Gas absorption at run time: profiles, representative-point tables, lookup and band averages.

See ``docs/science/physics/gas-absorption.md``. A radiative-transfer solver needs only
:func:`layer_optical_depth`, which returns a :class:`GasOpticalDepth`: vertical gas optical
depth per layer (top of the atmosphere first) at each representative wavelength of a table.
The solver runs once per point and averages its *results* (never transmittances of parts of
a path) with :func:`cell_mean`.
"""

from orss.atmosphere.gas.bands import (
    AssemblyCellTables,
    BeamCellTables,
    assembly_products,
    cell_mean,
    cell_solar_irradiance,
    cells_to_grid,
    direct_beam,
    points_in_intervals,
)
from orss.atmosphere.gas.fit import CellFit, fit_cell
from orss.atmosphere.gas.lookup import GasOpticalDepth, cross_sections, layer_optical_depth
from orss.atmosphere.gas.profiles import (
    GASES,
    PROFILE_COLUMNS,
    AtmosphereProfile,
    LayerColumns,
    layer_columns,
    profile_atmosphere,
    profile_columns,
    profile_pressure_hpa,
    profile_sea_level_pressure_hpa,
    saturation_vapour_pressure_hpa,
    standard_profile,
    wettest_level,
)
from orss.atmosphere.gas.table import GasTable, load_gas_table, save_gas_table

__all__ = [
    "GASES",
    "PROFILE_COLUMNS",
    "AssemblyCellTables",
    "AtmosphereProfile",
    "BeamCellTables",
    "CellFit",
    "GasOpticalDepth",
    "GasTable",
    "LayerColumns",
    "assembly_products",
    "cell_mean",
    "cell_solar_irradiance",
    "cells_to_grid",
    "cross_sections",
    "direct_beam",
    "fit_cell",
    "layer_columns",
    "layer_optical_depth",
    "load_gas_table",
    "points_in_intervals",
    "profile_atmosphere",
    "profile_columns",
    "profile_pressure_hpa",
    "profile_sea_level_pressure_hpa",
    "saturation_vapour_pressure_hpa",
    "save_gas_table",
    "standard_profile",
    "wettest_level",
]
