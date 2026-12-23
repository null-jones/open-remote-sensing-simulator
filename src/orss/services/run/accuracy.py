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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.core import SpectralGrid
from orss.render.assembly import Environment, assemble_block
from orss.render.camera import Camera as RenderCamera
from orss.render.transfer import TransferBlock
from orss.services.atmosphere import resolve_atmosphere
from orss.services.specs.acquisition import EffectiveAcquisition
from orss.services.specs.crosscheck import RunBundle

__all__ = [
    "NOISE_MIN_SAMPLES",
    "NOISE_WARNING",
    "VIEW_ERROR_WARNING",
    "ViewAngleError",
    "assembly_factors",
    "dark_radiance",
    "noise_brief",
    "noise_layer_description",
    "noise_layer_name",
    "noise_summary",
    "noise_text",
    "noise_wavelengths",
    "view_angle_brief",
    "view_angle_error",
    "view_angle_errors",
    "view_angle_text",
]

#: Relative error above which the run warns.
VIEW_ERROR_WARNING = 0.01
#: Reflectance of the dark target the bound is computed for.
DARK_REFLECTANCE = 0.05
_BLUE_NM = 450.0
#: ``samples_per_pixel`` of a run document at most.
MAX_SAMPLES = 65_536
FloatArray = NDArray[np.float64]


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
            azimuth = azimuth if azimuth < 360.0 else 0.0  # the remainder of -1e-15 is 360.0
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


#: Wavelengths at which the sampling noise is estimated: green, and near infrared, where the
#: light in shadow comes mostly from surroundings and the noise is largest.
NOISE_TARGETS_NM = (560.0, 840.0)
#: A grid wavelength further than this from a target does not stand for it, nm.
_NOISE_REACH_NM = 50.0
#: Fewer samples per pixel than this leave no independent groups to compare.
NOISE_MIN_SAMPLES = 4
#: Typical relative noise in shadow above which the run says so.
NOISE_WARNING = 0.03
#: Fewer pixels than this say nothing: one pixel's estimate is uncertain by about 40 %.
NOISE_MIN_PIXELS = 100
#: Share of a pixel in direct shadow above which it counts as shadowed, below which as sunlit.
SHADOWED = 0.95
SUNLIT = 0.05


def noise_wavelengths(grid_nm: ArrayLike, samples_per_pixel: int) -> tuple[float, ...]:
    """The grid wavelengths the noise is estimated at, nm: the nearest to each of
    :data:`NOISE_TARGETS_NM` within 50 nm, else the grid's middle one. Empty below
    :data:`NOISE_MIN_SAMPLES` samples."""
    if samples_per_pixel < NOISE_MIN_SAMPLES:
        return ()
    grid = np.asarray(grid_nm, dtype=np.float64)
    chosen = []
    for target in NOISE_TARGETS_NM:
        nearest = float(grid[np.argmin(np.abs(grid - target))])
        if abs(nearest - target) <= _NOISE_REACH_NM and nearest not in chosen:
            chosen.append(nearest)
    return tuple(chosen) or (float(grid[grid.size // 2]),)


def noise_layer_name(wavelength_nm: float) -> str:
    return f"radiance_noise_{wavelength_nm:.0f}nm"


def noise_layer_description(wavelength_nm: float, *, measured: bool = False) -> str:
    if measured:
        return (
            f"Sampling noise: standard error of the radiance at {wavelength_nm:g} nm as a "
            "fraction of the pixel's radiance, from four independent sets of samples. One "
            "pixel's value is itself uncertain by about 40 %, and the median of many reads about "
            "0.89 of the true noise: use medians over many pixels and divide by 0.89."
        )
    return (
        f"Estimate of the sampling noise: standard error of the radiance at {wavelength_nm:g} nm "
        "as a fraction of the pixel's radiance. Over a region use the root mean square, which "
        "read 1.2 to 1.9 times the true noise in calibration; one pixel's value, or a median, "
        "can be far too low where few light paths carry the noise (as little as 0.3 of it)."
    )


def assembly_factors(
    tables: AtmosphereTables,
    environment: Environment,
    transfer_nm: FloatArray,
    wavelength_nm: Sequence[float],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(sun (K,), sky (bases, K), offset (K,))`` such that the assembled radiance at
    ``wavelength_nm`` (of the tables' grid) is ``sun k_dir + sum_j sky[j] k_sky[j] + offset``.

    Read off :func:`~orss.render.assembly.assemble_block` itself, which is linear in the
    transfer, so that the two cannot drift apart.
    """
    at = [int(np.argmin(np.abs(tables.grid.wavelength_nm - w))) for w in wavelength_nm]
    bases = len(tables.sky_bases)

    def probe(unit: int) -> FloatArray:
        # unit: -1 nothing, 0 the direct term, 1 + j sky basis j
        k = np.zeros((1 + bases, 1, 1, transfer_nm.size))
        if unit >= 0:
            k[unit] = 1.0
        block = TransferBlock(wavelength_nm=transfer_nm, k_dir=k[0], k_sky=k[1:])
        radiance = assemble_block(block, tables, environment).radiance_w_m2_sr_nm
        return np.asarray(radiance[0, 0, at], dtype=np.float64)

    offset = probe(-1)
    sun = probe(0) - offset
    sky = np.stack([probe(1 + j) - offset for j in range(bases)])
    return sun, sky, offset


def noise_summary(
    noise: Sequence[NDArray[np.float32]], shadow_fraction: NDArray[np.float32]
) -> dict[str, dict[str, Any]]:
    """Median and root mean square over the sunlit and over the shadowed pixels, one value per
    wavelength (None where there are no such pixels)."""
    summary: dict[str, dict[str, Any]] = {}
    for name, chosen in (
        ("sunlit", shadow_fraction <= SUNLIT),
        ("shadowed", shadow_fraction >= SHADOWED),
    ):
        median: list[float | None] = []
        rms: list[float | None] = []
        pixels = []
        for layer in noise:
            values = np.asarray(layer[chosen], dtype=np.float64)
            values = values[np.isfinite(values)]
            pixels.append(int(values.size))
            median.append(float(np.median(values)) if values.size else None)
            rms.append(float(np.sqrt(np.mean(values**2))) if values.size else None)
        summary[name] = {"pixels": min(pixels, default=0), "median": median, "rms": rms}
    return summary


def _worst_noise(
    summary: Mapping[str, Mapping[str, Any]], *, measured: bool = False
) -> float | None:
    """The larger noise in shadow, if many pixels say it is above the warning level: the root
    mean square of the estimate, whose median can be far too low; the median of a measured one."""
    shadowed = summary["shadowed"]
    if shadowed["pixels"] < NOISE_MIN_PIXELS:
        return None
    values = shadowed["median" if measured else "rms"]
    worst = max((v for v in values if v is not None), default=0.0)
    return float(worst) if worst > NOISE_WARNING else None


def _samples_needed(worst: float, samples_per_pixel: int) -> int:
    return int(2 ** math.ceil(math.log2(samples_per_pixel * (worst / NOISE_WARNING) ** 2)))


def noise_brief(
    summary: Mapping[str, Mapping[str, Any]],
    samples_per_pixel: int,
    *,
    preview: bool = False,
    measured: bool = False,
) -> str | None:
    """:func:`noise_text` in one line, for a terminal."""
    worst = _worst_noise(summary, measured=measured)
    if worst is None:
        return None
    needed = _samples_needed(worst, samples_per_pixel)
    more = ""
    if preview:
        more = "; a full run has more samples"
    elif needed <= MAX_SAMPLES:
        more = f"; samples_per_pixel: {needed} should bring it to {NOISE_WARNING:.0%}"
    how = "typically about" if measured else "about"
    kind = "measured" if measured else "estimated, root mean square"
    return f"Shadows are noisy: {how} {worst:.0%} of radiance there ({kind}){more}."


def view_angle_brief(found: ViewAngleError) -> str:
    """:func:`view_angle_text` in one line, for a terminal."""
    direction = "high" if found.error > 0 else "low"
    return (
        f"One view angle for the frame: dark targets at the {found.place} read about "
        f"{100 * abs(found.error):.1f} % too {direction} at {found.wavelength_nm:.0f} nm."
    )


def noise_text(
    summary: Mapping[str, Mapping[str, Any]],
    wavelength_nm: Sequence[float],
    samples_per_pixel: int,
    *,
    measured: bool = False,
) -> str | None:
    """The key note on noise in shadow, or None where it is small or too few pixels tell."""
    worst = _worst_noise(summary, measured=measured)
    if worst is None:
        return None
    shadowed = summary["shadowed"]
    levels = " and ".join(
        f"{v:.0%} at {w:g} nm"
        for w, v in zip(wavelength_nm, shadowed["median" if measured else "rms"], strict=True)
    )
    # Noise falls as one over the square root of the samples (stratified samples a little
    # faster) and an estimated root mean square is high, so from it this errs towards too many;
    # nets like powers of two.
    needed = _samples_needed(worst, samples_per_pixel)
    how = (
        f"{needed} samples per pixel (samples_per_pixel) should bring it to "
        f"{NOISE_WARNING:.0%}"
        + ("" if measured else ", a conservative figure since this estimate is high")
        if needed <= MAX_SAMPLES
        else f"even {MAX_SAMPLES} samples per pixel would not bring it to {NOISE_WARNING:.0%}"
    )
    said = (
        f"their typical (median) sampling noise, measured, is about {levels} of the radiance"
        if measured
        else f"their sampling noise, estimated (root mean square), is about {levels} of the "
        "radiance (1.2 to 1.9 times the true noise in calibration at 64 samples)"
    )
    return (
        f"Pixels in full shadow are noisy: {said}. It is shared between bands, so it can pass "
        f"for real variation and averaging bands does not remove it; {how}."
    )
