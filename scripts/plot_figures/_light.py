"""What two figures share: a lawn under a clear summer sky over London on 21 June."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

SPECTRUM = "usgs_splib07:splib07a_Lawn_Grass_GDS91_green_BECKa_AREF"
"""A lawn measured from 205 to 2976 nm without a gap; public domain."""
LATITUDE_DEG, LONGITUDE_DEG = 51.5, -0.1
ALTITUDE_M = 533_500.0
"""Dragonette-004's orbit."""
ATMOSPHERE = "midlatitude_summer_clear"


def release(spectrum: str, wavelength_nm: Any) -> Any:
    """A spectrum of the OpenSpecLib release itself (the material pack holds only some)."""
    import os
    from pathlib import Path

    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from orss.services.find_data import use_data

    use_data()
    folder = os.environ.get("ORSS_OPENSPECLIB_DIR")
    if not folder:
        raise SystemExit("the OpenSpecLib release is needed (ORSS_OPENSPECLIB_DIR)")
    table = pq.read_table(Path(folder) / f"{spectrum.split(':')[0]}.parquet",
                          columns=["id", "wavelengths", "values", "wavelength_unit"])  # fmt: skip
    row = table.filter(pc.equal(table["id"], spectrum)).to_pylist()[0]
    scale = 1000.0 if row["wavelength_unit"] == "um" else 1.0
    nm = np.array(row["wavelengths"], np.float64) * scale
    values = np.array([np.nan if v is None else v for v in row["values"]], np.float64)
    good = np.isfinite(values) & (values >= 0)
    return np.interp(wavelength_nm, nm[good], values[good])


def grass(grid: Any) -> Any:
    """The lawn's reflectance on ``grid``."""
    return release(SPECTRUM, grid.wavelength_nm)


def tables(grid: Any, hour: int, minute: int) -> tuple[Any, Any]:
    """The atmosphere's tables at a time (UTC) and the sun's position."""
    from orss.atmosphere import solar_position
    from orss.services.atmosphere import resolve_atmosphere
    from orss.services.find_data import use_data
    from orss.services.solar import open_solar
    from orss.services.specs.acquisition import EffectiveAcquisition
    from orss.services.specs.presets import load_preset

    use_data()
    when = datetime(2024, 6, 21, hour, minute, tzinfo=UTC)
    sun = solar_position(when, LATITUDE_DEG, LONGITUDE_DEG)
    acquisition = EffectiveAcquisition(
        time_utc=None,
        solar_zenith_deg=float(sun.solar_zenith_deg),
        solar_azimuth_deg=float(sun.solar_azimuth_deg),
        earth_sun_distance_au=float(sun.earth_sun_distance_au),
        place=None,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        sensor_altitude_m=ALTITUDE_M,
        scene_centre_offset_m=(0.0, 0.0),
    )
    setup = resolve_atmosphere(
        load_preset("atmosphere", ATMOSPHERE),
        acquisition=acquisition,
        solar_1au=open_solar().spectrum,
        grid=grid,
    )
    if setup.gas_table is None:
        raise SystemExit("the gas table is needed (orss data get)")
    return setup.compute_tables(), sun


def over_flat_ground(t: Any, reflectance: Any) -> tuple[Any, Any, Any]:
    """Light over an endless flat matt surface: what reaches it (irradiance), what leaves it
    (radiance, the same in every direction) and what the sensor receives (radiance).

        E = E_sun cos(z) + E_sky,   L = r E / (pi (1 - s r)),   L_sensor = L_path + (T + t_d) L

    ``s`` is what the air sends back down. The products of ``T`` and ``E`` are the backend's
    two-way terms (docs/science/physics/assembly.md), so that gas lines are not averaged apart.
    """
    import numpy as np

    factors = np.array([basis.horizontal_irradiance_factor for basis in t.sky_bases])
    again = reflectance / np.pi / (1.0 - t.spherical_albedo * reflectance)
    ground = t.global_horizontal_irradiance_w_m2_nm()
    leaving = again * ground
    two_way = t.two_way_direct_w_m2_nm * t.geometry.cos_solar_zenith
    two_way = two_way + factors @ t.two_way_sky_w_m2_sr_nm
    at_sensor = t.path_radiance_w_m2_sr_nm + again * two_way + t.transmittance_up_diffuse * leaving
    return ground, leaving, at_sensor
