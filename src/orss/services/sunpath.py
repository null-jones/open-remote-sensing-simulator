"""The sun's path over one day at one place, for a dial that lets the time be chosen."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from orss.atmosphere.sun import solar_position

__all__ = ["HORIZON_ZENITH_DEG", "STEP_MINUTES", "SunPath", "SunPoint", "sun_path"]

STEP_MINUTES = 10
HORIZON_ZENITH_DEG = 90.833
"""Geometric zenith of the sun's centre at sunrise and sunset: 34' of refraction and 16' of the
sun's radius below the horizontal (Meeus, Astronomical Algorithms, 2nd ed., chapter 15)."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SunPoint(_Model):
    time_utc: str
    """``HH:MM``."""
    zenith_deg: float
    """Geometric, without refraction; above 90 below the horizon."""
    azimuth_deg: float
    """Clockwise from north."""


class SunPath(_Model):
    date: date
    latitude_deg: float
    longitude_deg: float
    points: tuple[SunPoint, ...]
    """Every 10 minutes of the UTC day, from 00:00 to 24:00 (the next day's start)."""
    sunrise_utc: str | None
    """``HH:MM``, or ``None`` if the sun does not rise during the UTC day."""
    sunset_utc: str | None
    polar: Literal["day", "night"] | None
    """The sun stays above (``day``) or below (``night``) the horizon all day."""


def _clock(minutes: float) -> str:
    whole = round(minutes) % (24 * 60)
    return f"{whole // 60:02d}:{whole % 60:02d}"


def sun_path(day: date, latitude_deg: float, longitude_deg: float) -> SunPath:
    """Where the sun is on ``day`` (UTC) as seen from a place.

    Positions are :func:`orss.atmosphere.sun.solar_position` (NREL SPA) at height 0 m. Sunrise
    and sunset are where the zenith crosses :data:`HORIZON_ZENITH_DEG`, linearly interpolated
    between samples 10 minutes apart (good to about a minute away from the polar circles). Each
    is the first of its kind in the UTC day, so far from 0 degrees longitude sunset can be
    earlier than sunrise.

    Args:
        day: a date (UTC).
        latitude_deg: degrees north, in [-90, 90].
        longitude_deg: degrees east, in [-180, 360].
    """
    start = datetime.combine(day, time(), tzinfo=UTC)
    minutes = np.arange(0, 24 * 60 + 1, STEP_MINUTES)
    times = [start + timedelta(minutes=int(m)) for m in minutes]
    position = solar_position(times, latitude_deg, longitude_deg)
    zenith = np.asarray(position.solar_zenith_deg, dtype=np.float64)
    azimuth = np.asarray(position.solar_azimuth_deg, dtype=np.float64)
    above = HORIZON_ZENITH_DEG - zenith

    def crossing(rising: bool) -> str | None:
        for i in range(len(above) - 1):
            a, b = float(above[i]), float(above[i + 1])
            if (a < 0 <= b) if rising else (a >= 0 > b):
                return _clock(float(minutes[i]) + STEP_MINUTES * a / (a - b))
        return None

    polar: Literal["day", "night"] | None = None
    if np.all(above >= 0):
        polar = "day"
    elif np.all(above < 0):
        polar = "night"
    return SunPath(
        date=day,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        points=tuple(
            SunPoint(
                time_utc="24:00" if m == 24 * 60 else _clock(float(m)),
                zenith_deg=round(float(z), 2),
                azimuth_deg=round(float(a), 2),
            )
            for m, z, a in zip(minutes, zenith, azimuth, strict=True)
        ),
        sunrise_utc=crossing(True),
        sunset_utc=crossing(False),
        polar=polar,
    )
