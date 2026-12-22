"""The sun of a run, from its effective acquisition."""

from __future__ import annotations

from typing import TYPE_CHECKING

from orss.atmosphere.sun import solar_position
from orss.errors import RenderError

if TYPE_CHECKING:
    from orss.services.specs.acquisition import EffectiveAcquisition

__all__ = ["sun_angles_deg"]


def sun_angles_deg(acquisition: EffectiveAcquisition) -> tuple[float, float]:
    """(zenith, azimuth) of the sun, computed from time and place when the run gives a time."""
    if acquisition.solar_zenith_deg is not None and acquisition.solar_azimuth_deg is not None:
        return acquisition.solar_zenith_deg, acquisition.solar_azimuth_deg
    time, place = acquisition.time_utc, acquisition.place
    if time is None or place is None:
        raise RenderError("the run gives neither sun angles nor a time and place")
    position = solar_position(time, place.latitude_deg, place.longitude_deg, place.height_m)
    return float(position.solar_zenith_deg), float(position.solar_azimuth_deg)
