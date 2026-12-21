"""The sun a run uses, as angles."""

from orss.atmosphere.sun import solar_position
from orss.services.specs.acquisition import EffectiveAcquisition

__all__ = ["sun_angles"]


def sun_angles(acquisition: EffectiveAcquisition) -> tuple[float, float] | None:
    """``(solar_zenith_deg, solar_azimuth_deg)``, computed from the time and place when the
    sun is given that way; ``None`` for a time without a place."""
    zenith, azimuth = acquisition.solar_zenith_deg, acquisition.solar_azimuth_deg
    if zenith is not None and azimuth is not None:
        return zenith, azimuth
    time, place = acquisition.time_utc, acquisition.place
    if time is None or place is None:
        return None
    found = solar_position(
        time, place.latitude_deg, place.longitude_deg, min(max(place.height_m, -500), 1e5)
    )
    return float(found.solar_zenith_deg), float(found.solar_azimuth_deg)
