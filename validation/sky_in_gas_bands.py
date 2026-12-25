"""The tabulated sky inside the absorption bands of gases, against the solver (WP-1.4o).

The sky's angular pattern in a run is a sum of a fixed list of shapes. Inside an absorption
band the sky is unlike any of them, so this scans the bands: wavelengths where the gases pass
a few percent to two thirds of the light, five sun heights, a clear and a hazy aerosol, a dry
and a moist atmosphere, with eight shapes (before the two of deep absorption) and with ten.

The reference is the discrete-ordinates solver itself, asked at every representative point of
the gas table. It shares the solver and the gas table with what it checks: it measures the
shapes, the fit and the point method, not the physics underneath.

Run, with a built gas table (about half an hour on two cores)::

    python -m validation.sky_in_gas_bands --gas-table data/hitran/gas_table.npz \
        --out validation/sky_in_gas_bands.json
    python -m validation.sky_in_gas_bands --gas-table ... --convergence

Errors, each a fraction:

``sky``
    the largest error of the radiance a mirror shows, over 150 directions to 60 degrees from
    the zenith;
``level``
    the error of all the light on level ground (sky and sun), black surroundings;
``wall``
    the same on an upright wall, the worst of five azimuths from the sun; a wall turned from
    the sun is lit by the sky alone here, the ground being black;
``lit_wall``
    the same on the wall that faces the sun;
``level_weighted``, ``lit_wall_weighted``
    ``sky`` times the sky's share of all the light on level ground, on the wall facing the sun.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere import _sky_fit
from orss.atmosphere import discrete_ordinates as do
from orss.atmosphere.gas import (
    GasTable,
    cell_mean,
    cell_solar_irradiance,
    cells_to_grid,
    load_gas_table,
)
from orss.atmosphere.gas_tables import covering, gas_optical_depth
from orss.atmosphere.model import AtmosphereState, AtmosphereTables, SunViewGeometry
from orss.atmosphere.sky import TabulatedSky
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid

FloatArray = NDArray[np.float64]

#: 40 wavelengths, nm, by the band they stand for. Picked from the table's transmittance
#: straight down: the gases pass 3 to 70 % there with 0.5 or 3.5 cm of water (the 1270 nm band
#: never goes that deep on whole nanometres; 1269 stands for it).
BANDS: dict[str, tuple[int, ...]] = {
    "720": (719, 720),
    "760": (761, 763, 765),
    "820": (817, 823),
    "940": (928, 936, 944, 950, 958, 966),
    "1130": (1112, 1122, 1130, 1136, 1148, 1164),
    "1270": (1269,),
    "1400": (1334, 1344, 1416, 1454, 1462, 1480, 1494, 1350),
    "1900": (1776, 1794, 1966, 1978),
    "2000-2060": (2004, 2014, 2022, 2056),
    "above 2350": (2352, 2384, 2414, 2450),
}
WAVELENGTHS_NM = tuple(sorted(w for band in BANDS.values() for w in band))
#: the sun, degrees from the zenith; 70 is as low as the backend goes
SUN_ZENITH_DEG = (0.0, 30.0, 45.0, 60.0, 70.0)
AOD_550NM = {"clear": 0.05, "hazy": 0.4}
WATER_CM = {"dry": 0.5, "moist": 3.5}
SHAPES = (8, 10)
STREAMS = 16
#: the near infrared wavelength a sky's faintness is measured against, nm
REFERENCE_NM = 865
AZIMUTHS_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)


def directions() -> tuple[FloatArray, FloatArray]:
    """150 directions to 60 degrees from the zenith, zenith and azimuth from the sun."""
    rng = np.random.default_rng(np.random.SeedSequence(2026122403))
    zenith = np.concatenate([[0.0], rng.uniform(0.0, 60.0, 149)])
    return zenith, np.concatenate([[0.0], rng.uniform(0.0, 180.0, 149)])


def case(
    table: GasTable, sun_zenith_deg: float, aod: float, water_cm: float
) -> tuple[do.DiscreteOrdinatesBackend, AtmosphereState, SunViewGeometry]:
    backend = replace(
        do.default_backend(synthetic_solar_irradiance()),
        gas_table=table,
        water_vapour_cm=water_cm,
    )
    state = AtmosphereState(
        surface_pressure_hpa=1013.25,
        aod_550nm=aod,
        angstrom_exponent=1.4,
        aerosol_single_scattering_albedo=0.925,
        aerosol_asymmetry=0.70,
    )
    geometry = SunViewGeometry(
        solar_zenith_deg=sun_zenith_deg,
        solar_azimuth_deg=0.0,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=None,
    )
    return backend, state, geometry


def truth(
    backend: do.DiscreteOrdinatesBackend,
    state: AtmosphereState,
    geometry: SunViewGeometry,
    wavelength_nm: int,
    streams: int = STREAMS,
) -> tuple[FloatArray, FloatArray, float, float]:
    """The solver's own sky at one wavelength, every point of the table solved: the radiance
    towards :func:`directions`, the 13 by 19 binned sky, the diffuse irradiance, and the
    transmittance of the gases straight down."""
    assert backend.gas_table is not None  # noqa: S101 - narrows for mypy
    grid = SpectralGrid([wavelength_nm - 1.0, wavelength_nm, wavelength_nm + 1.0])
    zenith, azimuth = directions()
    plain = replace(backend, gas_table=None, streams=streams)
    profile, altitude = plain._case(state, geometry)
    solver = do._Solver(plain, state, geometry, profile, altitude, None)
    optical = gas_optical_depth(backend, state, geometry, grid)
    table = covering(backend.gas_table, grid)
    centres = 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])
    solar = cell_solar_irradiance(table, backend.solar_1au)[optical.point_cell]
    kept: list[tuple[Any, float]] = []
    original = do.pydisort

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = original(*args, **kwargs)
        if args[5] == 0.0 and args[4] == 1.0:  # the run under the sun
            kept.append((out[4], float(args[0][-1])))
        return out

    radiance, bins, diffuse = [], [], []
    for centre, depth in zip(centres[optical.point_cell], optical.optical_depth.T, strict=True):
        kept.clear()
        do.pydisort = spy
        try:
            node = solver.solve(float(centre), depth)
        finally:
            do.pydisort = original
        function, bottom = kept[0]
        values = function(-np.cos(np.radians(zenith)), bottom, np.radians(azimuth))
        values = np.reshape(np.asarray(values), (zenith.size, azimuth.size))
        radiance.append(values[np.arange(zenith.size), np.arange(zenith.size)])
        bins.append(node.sky_bins.ravel())
        diffuse.append(node.diffuse_irradiance)

    def to_grid(values: FloatArray) -> FloatArray:
        means = cell_mean(optical, values)
        full = np.zeros((means.shape[0], table.n_cells))
        full[:, np.unique(optical.point_cell)] = means
        return np.asarray(cells_to_grid(table, full, grid), dtype=np.float64)[:, 1]

    through = np.exp(-optical.optical_depth.sum(axis=0))[None, :]
    return (
        to_grid((solar[:, None] * np.array(radiance)).T),
        to_grid((solar[:, None] * np.array(bins)).T),
        float(to_grid((solar * np.array(diffuse))[None, :])[0]),
        float(to_grid(through)[0] / to_grid(np.ones_like(through))[0]),
    )


def errors(
    tables: AtmosphereTables,
    index: int,
    sun_zenith_deg: float,
    solved: tuple[FloatArray, FloatArray, float, float],
) -> dict[str, float]:
    """The errors of the module's docstring at ``tables``' wavelength ``index``."""
    radiance, bins, diffuse, _ = solved
    zenith, azimuth = directions()
    coeff = tables.sky_radiance_coeff_w_m2_sr_nm[:, index]
    mirrored = np.zeros(zenith.size)
    binned = np.zeros((13, 19))
    for weight, basis in zip(coeff, tables.sky_bases, strict=True):
        if isinstance(basis, TabulatedSky):
            mirrored += weight * basis.evaluate_mirror(zenith, azimuth)
            binned += weight * np.asarray(basis.table)[:, :19]
        else:  # the level sky
            mirrored += weight
            binned += weight
    receivers = _sky_fit._receivers()[0:10:2]  # five upright walls, facing 0 to 180 degrees
    mu = math.cos(math.radians(sun_zenith_deg))
    normal = float(tables.direct_irradiance_normal_w_m2_nm[index])
    towards = np.cos(np.radians(AZIMUTHS_DEG)) * math.sin(math.radians(sun_zenith_deg))
    walls = receivers @ bins
    total = walls + np.clip(towards, 0.0, None) * normal
    wall = np.abs(receivers @ binned.ravel() - walls) / total
    level_total = diffuse + mu * normal
    fitted = float(_sky_fit._horizontal() @ binned.ravel())
    sky = float(np.abs(mirrored / radiance - 1.0).max())
    return {
        "sky": sky,
        "level": abs(fitted - diffuse) / level_total,
        "wall": float(wall.max()),
        "lit_wall": float(wall[0]),
        "level_weighted": sky * diffuse / level_total,
        "lit_wall_weighted": sky * float(walls[0] / total[0]),
    }


def one_state(args: tuple[str, float, str, str]) -> list[dict[str, Any]]:
    gas_table, sun, aod, water = args
    table = load_gas_table(gas_table)
    backend, state, geometry = case(table, sun, AOD_550NM[aod], WATER_CM[water])
    every = sorted({w + step for w in (*WAVELENGTHS_NM, REFERENCE_NM) for step in (-1, 0, 1)})
    grid = SpectralGrid(np.array(every, dtype=float))
    tables = {n: replace(backend, sky_shapes=n).compute(state, geometry, grid) for n in SHAPES}
    bright = tables[10].diffuse_horizontal_irradiance_w_m2_nm()
    rows = []
    for wavelength in WAVELENGTHS_NM:
        solved = truth(backend, state, geometry, wavelength)
        index = every.index(wavelength)
        rows.append(
            {
                "sun": sun,
                "aod": aod,
                "water": water,
                "nm": wavelength,
                "transmittance": round(solved[3], 4),
                "brightness": round(float(bright[index] / bright[every.index(REFERENCE_NM)]), 5),
                **{
                    f"{key}_{n}": round(value, 4)
                    for n in SHAPES
                    for key, value in errors(tables[n], index, sun, solved).items()
                },
            }
        )
    return rows


def convergence(gas_table: str) -> None:
    """The reference with :data:`STREAMS` streams against 64, printed."""
    table = load_gas_table(gas_table)
    for sun, aod, water, wavelength in (
        (70.0, "clear", "moist", 1130),
        (70.0, "hazy", "dry", 1454),
        (0.0, "clear", "moist", 761),
        (45.0, "hazy", "moist", 2014),
        (70.0, "clear", "dry", 2450),
        (30.0, "clear", "moist", 944),
    ):
        backend, state, geometry = case(table, sun, AOD_550NM[aod], WATER_CM[water])
        fine = truth(backend, state, geometry, wavelength, streams=64)
        coarse = truth(backend, state, geometry, wavelength, streams=STREAMS)
        print(  # noqa: T201
            f"sun {sun:g} {aod} {water} {wavelength} nm: radiance "
            f"{100 * np.abs(coarse[0] / fine[0] - 1).max():.2f} %, diffuse "
            f"{100 * abs(coarse[2] / fine[2] - 1):.3f} %, binned "
            f"{100 * np.abs(coarse[1] / fine[1] - 1).max():.2f} %",
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gas-table", required=True)
    parser.add_argument("--out", type=Path, default=Path("validation/sky_in_gas_bands.json"))
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--convergence", action="store_true")
    args = parser.parse_args(argv)
    if args.convergence:
        convergence(args.gas_table)
        return
    states = [
        (args.gas_table, sun, aod, water)
        for sun in SUN_ZENITH_DEG
        for aod in AOD_550NM
        for water in WATER_CM
    ]
    rows: list[dict[str, Any]] = []
    with Pool(args.processes) as pool:
        for done in pool.imap(one_state, states):
            rows.extend(done)
            print(f"{len(rows) // len(WAVELENGTHS_NM)}/{len(states)} states", flush=True)  # noqa: T201
    text = ",\n".join(json.dumps(row) for row in rows)
    args.out.write_text(f"[\n{text}\n]\n", encoding="utf-8")


if __name__ == "__main__":
    main()
