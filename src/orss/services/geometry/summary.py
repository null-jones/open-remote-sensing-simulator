"""What a run will produce, said before anything is rendered."""

import math
from dataclasses import replace

from orss.geo import TerrainSurface
from orss.services.geometry.camera import Camera, azimuth_deg
from orss.services.geometry.models import (
    Band,
    BandSummary,
    CameraSummary,
    Footprint,
    Grid,
    ImageSummary,
    PixelSize,
    PixelSummary,
    RunSummary,
    SunSummary,
)
from orss.services.geometry.sun import sun_angles
from orss.services.specs.crosscheck import RunBundle

__all__ = ["summarise_run"]

_LISTED_BANDS = 32


def _round(value: float, digits: int = 3) -> float:
    return round(value, digits) + 0.0  # no negative zero


def _point(point: tuple[float, float]) -> tuple[float, float]:
    return _round(point[0]), _round(point[1])


def _size(size: tuple[float, float]) -> PixelSize:
    return PixelSize(horizontal_m=_round(size[0], 4), vertical_m=_round(size[1], 4))


def _pixels(camera: Camera) -> PixelSummary:
    centre = camera.pixel_size_m(camera.columns / 2, camera.rows / 2)
    found = []
    for u in (0.5, camera.columns / 2, camera.columns - 0.5):
        for v in (0.5, camera.rows / 2, camera.rows - 0.5):
            size = camera.pixel_size_m(u, v)
            if size is not None:
                found.append(size)
    smallest = largest = None
    if found:
        smallest = _size((min(s[0] for s in found), min(s[1] for s in found)))
        largest = _size((max(s[0] for s in found), max(s[1] for s in found)))
    return PixelSummary(
        nadir_gsd_m=_round(camera.nadir_gsd_m, 4),
        at_centre=None if centre is None else _size(centre),
        smallest=smallest,
        largest=largest,
    )


def _heading(camera: Camera, du: float, dv: float) -> float | None:
    u, v = camera.columns / 2, camera.rows / 2
    start, end = camera.ground(u, v), camera.ground(u + du, v + dv)
    if start is None or end is None:
        return None
    return _round(azimuth_deg(end[0] - start[0], end[1] - start[1]), 1) % 360


def _footprint(camera: Camera) -> Footprint | None:
    corners = camera.footprint()
    if corners is None:
        return None
    top_left, top_right, bottom_right, bottom_left = (_point(c) for c in corners)
    east = [c[0] for c in (top_left, top_right, bottom_right, bottom_left)]
    north = [c[1] for c in (top_left, top_right, bottom_right, bottom_left)]
    return Footprint(
        top_left_m=top_left,
        top_right_m=top_right,
        bottom_right_m=bottom_right,
        bottom_left_m=bottom_left,
        east_range_m=(min(east), max(east)),
        north_range_m=(min(north), max(north)),
    )


def _bands(bundle: RunBundle) -> BandSummary:
    table = bundle.sensor.band_table()
    shown = table if len(table) <= _LISTED_BANDS else (*table[:3], *table[-3:])
    return BandSummary(
        count=len(table),
        first_center_nm=table[0].center_nm,
        last_center_nm=table[-1].center_nm,
        narrowest_fwhm_nm=min(b.fwhm_nm for b in table),
        widest_fwhm_nm=max(b.fwhm_nm for b in table),
        bands=tuple(Band(id=b.id, center_nm=b.center_nm, fwhm_nm=b.fwhm_nm) for b in shown),
    )


def _sun(bundle: RunBundle) -> SunSummary | None:
    angles = sun_angles(bundle.acquisition)
    if angles is None:
        return None
    zenith, azimuth = angles
    up = zenith < 90
    return SunSummary(
        solar_zenith_deg=_round(zenith, 2),
        solar_azimuth_deg=_round(azimuth, 2),
        shadow_azimuth_deg=_round((azimuth + 180) % 360, 2) if up else None,
        shadow_length_m_per_m_height=_round(math.tan(math.radians(zenith))) if up else None,
    )


def summarise_run(bundle: RunBundle, terrain: TerrainSurface | None = None) -> RunSummary:
    """The camera, pixels, footprint, bands, grids, sun and outputs of a loaded run.

    Lengths are metres and angles degrees, in the scene frame (x east, y north, z up).
    The conventions of :class:`~orss.services.geometry.camera.Camera`, on flat ground or on
    ``terrain``.
    """
    camera = replace(Camera.of(bundle.sensor, bundle.acquisition), terrain=terrain)
    run, grid = bundle.run, bundle.spectral_grid
    step = run.transfer_step_nm
    position = camera.position_m
    return RunSummary(
        camera=CameraSummary(
            position_m=(
                _round(float(position[0])),
                _round(float(position[1])),
                _round(float(position[2])),
            ),
            image_centre_ground_m=_point(camera.target_m),
            view_zenith_deg=camera.view_zenith_deg,
            view_azimuth_deg=camera.view_azimuth_deg,
            slant_range_m=_round(camera.slant_range_m),
        ),
        image=ImageSummary(
            columns=camera.columns,
            rows=camera.rows,
            top_points_to_azimuth_deg=_heading(camera, 0.0, -0.5),
            right_points_to_azimuth_deg=_heading(camera, 0.5, 0.0),
        ),
        pixel=_pixels(camera),
        footprint=_footprint(camera),
        bands=_bands(bundle),
        spectral_grid=Grid(
            start_nm=grid.start_nm, stop_nm=grid.stop_nm, step_nm=grid.step_nm, count=grid.count()
        ),
        transfer_grid=Grid(
            start_nm=grid.start_nm,
            stop_nm=grid.stop_nm,
            step_nm=step,
            count=math.ceil((grid.stop_nm - grid.start_nm) / step - 1e-9) + 1,
        ),
        sun=_sun(bundle),
        outputs=tuple(run.outputs),
        samples_per_pixel=run.samples_per_pixel,
        camera_rays=camera.rows * camera.columns * run.samples_per_pixel,
    )
