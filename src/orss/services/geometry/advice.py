"""What Set up says about a run before it starts: a frame much larger than the scene, and a sun
too low for the atmosphere."""

import math
from datetime import timedelta

import numpy as np

from orss.atmosphere.analytic import MAX_ZENITH_DEG
from orss.atmosphere.sun import solar_position
from orss.services.geometry.camera import Camera
from orss.services.geometry.models import Framing, SunLimit
from orss.services.geometry.run import RunCheck
from orss.services.geometry.sun import sun_angles

__all__ = ["MIN_CROP_PX", "SMALL_SCENE_PX", "framing", "framing_line", "sun_limit"]

SMALL_SCENE_PX = 64
"""A scene across fewer pixels than this, and less than a quarter of the image, is small."""
MIN_CROP_PX = 32
"""The smallest side a cropped image is offered with."""


def framing(check: RunCheck) -> Framing | None:
    """How many pixels the scene (the box round its objects) covers, where that is few in a
    much larger image, and the crop offered for it: the image around the same centre in which
    the scene takes the middle half, at the sensor's own pixel size. Also given while the run
    reads only part of the sensor's image (``acquisition.image_size_px``). ``None`` otherwise,
    and for a scene with terrain.

    Pixel counts are lengths on flat ground seen straight down, so approximate for a tilted
    view or a turned image.
    """
    extent = check.geometry.extent
    if extent is None:
        return None
    gsd_m = check.summary.pixel.nadir_gsd_m
    image = check.summary.image
    camera = Camera.of(check.bundle.sensor, check.bundle.acquisition)
    low, high = np.array(extent.min_m[:2]), np.array(extent.max_m[:2])
    scene_px = np.maximum(np.round((high - low) / gsd_m), 1).astype(int)
    cropped = check.bundle.acquisition.image_size_px is not None
    small = scene_px.max() < min(SMALL_SCENE_PX, max(image.columns, image.rows) / 4)
    if not cropped and (not small or check.terrain is not None):
        return None  # terrain is the scene, however few objects stand on it
    crop: tuple[int, int] | None = None
    if not cropped and check.bundle.acquisition.map_grid is None:
        target = np.array(camera.target_m)
        reach_m = float(np.maximum(np.abs(low - target), np.abs(high - target)).max())
        side = max(MIN_CROP_PX, 2 * math.ceil(2 * reach_m / gsd_m))
        offered = (min(side, image.rows), min(side, image.columns))
        if offered != (image.rows, image.columns):
            crop = offered
    return Framing(
        scene_px=(int(scene_px[0]), int(scene_px[1])),
        image_px=(image.columns, image.rows),
        cropped=cropped,
        crop_image_size_px=crop,
    )


def framing_line(check: RunCheck) -> str | None:
    """One line, for a caller that reads text, when the scene fills only a small part of the
    image (see :func:`framing`); ``None`` otherwise, and for an image already cut."""
    found = framing(check)
    if found is None or found.cropped:
        return None
    (across, down), (columns, rows) = found.scene_px, found.image_px
    line = f"Scene is small: about {across} x {down} of {columns} x {rows} pixels"
    if found.crop_image_size_px is None:
        return line + "."
    crop = list(found.crop_image_size_px)
    return line + f"; acquisition.image_size_px: {crop} crops to it, pixel size unchanged."


def sun_limit(check: RunCheck) -> SunLimit | None:
    """The sun too low for the run's atmosphere (more than
    :data:`~orss.atmosphere.analytic.MAX_ZENITH_DEG` degrees from the zenith), with the time of
    the same UTC day nearest to the run's at which it is high enough; ``None`` otherwise, and
    without an atmosphere."""
    if check.bundle.atmosphere.model.type == "none":
        return None
    acquisition = check.bundle.acquisition
    angles = sun_angles(acquisition)
    if angles is None or angles[0] <= MAX_ZENITH_DEG:
        return None
    return SunLimit(
        solar_zenith_deg=round(angles[0], 2),
        max_zenith_deg=MAX_ZENITH_DEG,
        nearest_time_utc=_nearest_time(check),
    )


def _nearest_time(check: RunCheck) -> str | None:
    """Whole minutes; ``None`` for a sun given by angles or never high enough that day."""
    acquisition = check.bundle.acquisition
    asked, place = acquisition.time_utc, acquisition.place
    if asked is None or place is None:
        return None
    start = asked.replace(hour=0, minute=0, second=0, microsecond=0)
    times = [start + timedelta(minutes=m) for m in range(24 * 60)]
    zenith = np.asarray(
        solar_position(
            times,
            place.latitude_deg,
            place.longitude_deg,
            min(max(place.height_m, -500), 1e5),
        ).solar_zenith_deg
    )
    high = np.flatnonzero(zenith <= MAX_ZENITH_DEG)
    if not high.size:
        return None
    best = min((times[i] for i in high), key=lambda t: abs(t - asked))
    return best.strftime("%Y-%m-%dT%H:%M:%SZ")
