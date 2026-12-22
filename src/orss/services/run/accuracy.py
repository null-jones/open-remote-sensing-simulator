"""How far the products can be trusted, computed for the run at hand.

**One view angle.** The atmosphere is computed for the view angle at the image centre and used
for every pixel. :func:`view_angle_error` bounds what that costs a dark target: it computes the
atmosphere again for the view directions of the frame's corners and edge midpoints and compares
the at-sensor radiance of a flat ground of reflectance ``rho``::

    L = L_path + (T_up + t_d) rho E_g / (pi (1 - S rho))

with ``E_g = E_dir cos(sun zenith) + sum_j H_j E_sky_j`` the irradiance on the ground. It is a
bound over the points tried for a dark, flat, uniform ground; bright targets are affected less.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.core import SpectralGrid
from orss.render.camera import Camera as RenderCamera
from orss.services.atmosphere import resolve_atmosphere
from orss.services.specs.acquisition import EffectiveAcquisition
from orss.services.specs.crosscheck import RunBundle

__all__ = [
    "VIEW_ERROR_WARNING",
    "ViewAngleError",
    "dark_radiance",
    "view_angle_error",
    "view_angle_errors",
    "view_angle_text",
]

#: Relative error above which the run warns.
VIEW_ERROR_WARNING = 0.01
#: Reflectance of the dark target the bound is computed for.
DARK_REFLECTANCE = 0.05
_BLUE_NM = 450.0


@dataclass(frozen=True)
class ViewAngleError:
    """The largest relative error over the frame's edge for a dark target."""

    error: float  # signed: used radiance over true radiance, minus 1
    place: str
    wavelength_nm: float
    view_zenith_deg: float  # at the place
    centre_view_zenith_deg: float


def dark_radiance(tables: AtmosphereTables, reflectance: float) -> NDArray[np.float64]:
    """At-sensor radiance, W m^-2 sr^-1 nm^-1, over a flat uniform Lambertian ground of
    ``reflectance`` (fraction), on the tables' grid. See the module docstring."""
    cos_sun = math.cos(math.radians(tables.geometry.solar_zenith_deg))
    ground = tables.direct_irradiance_normal_w_m2_nm * cos_sun
    for basis, coefficient in zip(
        tables.sky_bases, tables.sky_radiance_coeff_w_m2_sr_nm, strict=True
    ):
        ground = ground + basis.horizontal_irradiance_factor * coefficient
    up = tables.transmittance_up + tables.transmittance_up_diffuse
    reflected = up * reflectance * ground / (math.pi * (1 - tables.spherical_albedo * reflectance))
    return np.asarray(tables.path_radiance_w_m2_sr_nm + reflected, dtype=np.float64)


def _edge_views(camera: RenderCamera) -> list[tuple[str, float, float]]:
    """(place, view zenith, view azimuth) in degrees where the frame's corners and edge
    midpoints meet the ground: the direction from the ground to the sensor."""
    found = []
    for row_name, v in (("top", 0.0), ("middle", camera.rows / 2), ("bottom", camera.rows)):
        for column_name, u in (("left", 0.0), ("centre", camera.cols / 2), ("right", camera.cols)):
            if (row_name, column_name) == ("middle", "centre"):
                continue
            _, direction = camera.rays(np.array(u), np.array(v))
            east, north, up = (float(x) for x in direction)
            zenith = math.degrees(math.acos(min(1.0, max(-1.0, -up))))
            azimuth = math.degrees(math.atan2(-east, -north)) % 360.0
            found.append((f"{row_name} {column_name}", zenith, azimuth))
    return found


def view_angle_errors(
    bundle: RunBundle,
    solar_1au: SolarSpectrum,
    camera: RenderCamera,
    wavelength_nm: float,
    check: Callable[[], None] | None = None,
) -> list[tuple[str, float, float]]:
    """(place, view zenith, relative error) at each corner and edge midpoint of the frame, for
    the dark target at ``wavelength_nm``. Needs an atmosphere."""
    grid = SpectralGrid(np.array([wavelength_nm, wavelength_nm + 1.0]))

    def radiance(acquisition: EffectiveAcquisition) -> float:
        if check:
            check()
        # In the blue the gases hardly matter to a ratio of two views, and a gas table would
        # add 2 s to each of the nine solutions.
        resolved = resolve_atmosphere(
            bundle.atmosphere,
            acquisition=acquisition,
            solar_1au=solar_1au,
            grid=grid,
            use_gas_table=not 400.0 <= wavelength_nm <= 500.0,
        )
        return float(dark_radiance(resolved.compute_tables(), DARK_REFLECTANCE)[0])

    used = radiance(bundle.acquisition)
    found = []
    for place, zenith, azimuth in _edge_views(camera):
        there = dataclasses.replace(
            bundle.acquisition, view_zenith_deg=zenith, view_azimuth_deg=azimuth
        )
        found.append((place, zenith, used / radiance(there) - 1.0))
    return found


def view_angle_error(
    bundle: RunBundle,
    solar_1au: SolarSpectrum,
    camera: RenderCamera,
    band_centres_nm: list[float],
    check: Callable[[], None] | None = None,
) -> ViewAngleError | None:
    """The bound for the run's own field of view, at the band nearest 450 nm; ``None`` without
    an atmosphere."""
    if bundle.atmosphere.model.type == "none":
        return None
    wavelength = min(band_centres_nm, key=lambda c: abs(c - _BLUE_NM))
    errors = view_angle_errors(bundle, solar_1au, camera, wavelength, check)
    place, zenith, error = max(errors, key=lambda item: abs(item[2]))
    return ViewAngleError(error, place, wavelength, zenith, bundle.acquisition.view_zenith_deg)


def view_angle_text(found: ViewAngleError) -> str:
    direction = "high" if found.error > 0 else "low"
    return (
        f"one view angle ({found.centre_view_zenith_deg:.1f} degrees from vertical) is used for "
        f"the whole frame; a dark target (reflectance {DARK_REFLECTANCE:g}) at the {found.place} "
        f"of the image, seen at {found.view_zenith_deg:.1f} degrees, comes out about "
        f"{100 * abs(found.error):.1f} % too {direction} at {found.wavelength_nm:.0f} nm (less "
        "for bright targets and longer wavelengths)"
    )
