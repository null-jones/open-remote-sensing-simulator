"""A run check as short plain text, for a terminal."""

from orss.atmosphere.spec.models import StandardProfileAtmosphere
from orss.services.atmosphere import describe_air, surface_pressure_of
from orss.services.geometry.models import PixelSize
from orss.services.geometry.run import RunCheck

__all__ = ["render_check"]


def _pair(point: tuple[float, float]) -> str:
    return f"({point[0]:g}, {point[1]:g})"


def _pixel(size: PixelSize | None) -> str:
    return "none" if size is None else f"{size.horizontal_m:g} x {size.vertical_m:g} m"


def _air(check: RunCheck, verbose: bool) -> list[str]:
    model = check.bundle.atmosphere.model
    if not isinstance(model, StandardProfileAtmosphere):
        return []
    stated = model.surface_pressure_hpa is not None or model.surface_elevation_m is not None
    unknown = check.terrain is not None and not stated
    pressure = None if unknown else surface_pressure_of(model, check.bundle.acquisition)
    return [describe_air(model, pressure, verbose=verbose)]


def render_check(check: RunCheck, *, verbose: bool = False) -> str:
    """The summary, the problems and any document warnings, one fact a line; with ``verbose``
    what is behind them too."""
    s, g = check.summary, check.geometry
    c, image, bands = s.camera, s.image, s.bands
    lines = [
        "Summary (east, north, up in metres; azimuths clockwise from north)",
        f"  camera: ({c.position_m[0]:g}, {c.position_m[1]:g}, {c.position_m[2]:g}), "
        f"view zenith {c.view_zenith_deg:g} deg, from azimuth {c.view_azimuth_deg:g} deg, "
        f"range {c.slant_range_m:g} m",
        f"  image centre on the ground: {_pair(c.image_centre_ground_m)}",
        f"  image: {image.columns} x {image.rows} pixels; top points to azimuth "
        f"{image.top_points_to_azimuth_deg}, right to {image.right_points_to_azimuth_deg}",
        f"  pixel on the ground (left-right x top-bottom): centre {_pixel(s.pixel.at_centre)}, "
        f"from {_pixel(s.pixel.smallest)} to {_pixel(s.pixel.largest)}",
    ]
    f = s.footprint
    if f is None:
        lines.append("  footprint: unbounded (the horizon is in view)")
    else:
        lines.append(
            f"  footprint: top-left {_pair(f.top_left_m)}, top-right {_pair(f.top_right_m)}, "
            f"bottom-right {_pair(f.bottom_right_m)}, bottom-left {_pair(f.bottom_left_m)}"
        )
    lines.append(
        f"  bands: {bands.count}, centres {bands.first_center_nm:g} to "
        f"{bands.last_center_nm:g} nm, FWHM {bands.narrowest_fwhm_nm:g} to "
        f"{bands.widest_fwhm_nm:g} nm"
    )
    for name, grid in (("spectral", s.spectral_grid), ("transfer", s.transfer_grid)):
        lines.append(
            f"  {name} grid: {grid.start_nm:g} to {grid.stop_nm:g} nm, step {grid.step_nm:g} nm "
            f"({grid.count} points)"
        )
    lines += [f"  {line}" for line in _air(check, verbose)]
    sun = s.sun
    if sun is None:
        lines.append("  sun: unknown (a time without a place)")
    else:
        shadow = (
            "below the horizon"
            if sun.shadow_azimuth_deg is None
            else f"shadows fall towards azimuth {sun.shadow_azimuth_deg:g}, "
            f"{sun.shadow_length_m_per_m_height:g} m per metre of height"
        )
        lines.append(
            f"  sun: zenith {sun.solar_zenith_deg:g}, azimuth {sun.solar_azimuth_deg:g}; {shadow}"
        )
    lines.append(f"  outputs: {', '.join(s.outputs)}")
    lines.append(
        f"  size: {s.samples_per_pixel} samples per pixel, {s.camera_rays:.3g} camera rays "
        "(no cost estimate yet)"
    )
    counts = g.counts
    lines.append(
        f"Objects: {counts.total} ({counts.in_view} in view, {counts.partly_in_view} partly, "
        f"{counts.out_of_view} out of view)"
    )
    if counts.partly_in_view:
        named = counts.partly_in_view_names
        more = counts.partly_in_view - len(named)
        lines.append(f"  partly: {', '.join(named)}" + (f" and {more} more" if more else ""))
    if g.extent is not None:
        low, high = g.extent.min_m, g.extent.max_m
        lines.append(
            f"  extent: east {low[0]:g} to {high[0]:g}, north {low[1]:g} to {high[1]:g}, "
            f"up {low[2]:g} to {high[2]:g} m"
        )
    if (terrain := check.terrain_text()) is not None:
        lines.append(f"  {terrain}")
    lines += [f"  note: {note}" for note in g.notes]
    if not g.problems:
        lines.append("No geometry problems.")
    else:
        lines.append(f"Geometry warnings ({len(g.problems)}):")
        lines += [f"  [{p.code}] {p.message}" for p in g.problems]
    if check.warnings:
        lines.append(f"Document warnings ({len(check.warnings)}):")
        lines += [f"  [{w.code.value}] {w.document}{w.path}: {w.message}" for w in check.warnings]
    return "\n".join(lines)
