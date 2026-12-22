"""The run's ``acquisition`` block: when, where and from where the scene is seen.

The sun is otherwise given by the scene, the view and altitude by the sensor and
the site by the scene's origin. ``acquisition`` overrides any of these for one
run, and :func:`effective_acquisition` is the one place that says which values a
run actually uses and where each came from. Renderers and product metadata take
them from there, never from the documents directly.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, Self

from pydantic import AllowInfNan, BeforeValidator, ConfigDict, Field, Strict, model_validator

from orss.atmosphere.spec.models import AtmosphereSpec, StandardProfileAtmosphere
from orss.instrument.spec.models import SensorSpec
from orss.scene.spec.models import (
    HIGH_ZENITH_DEG,
    GeodeticOrigin,
    SceneSpec,
    SunAngles,
    SunFromTime,
    TerrainGround,
)
from orss.specs.base import (
    FiniteFloat,
    Problem,
    SpecModel,
    UtcTimestamp,
    fixed_length,
    raise_problems,
)
from orss.specs.codes import IssueCode, Severity
from orss.specs.hashing import NEW_FIELD, Added

__all__ = ["Acquisition", "EffectiveAcquisition", "effective_acquisition"]

Offset = Annotated[float, Strict(), AllowInfNan(False), Field(ge=-1e6, le=1e6)]
Offset2 = Annotated[tuple[Offset, Offset], BeforeValidator(fixed_length(2, "[east, north]"))]


class Acquisition(SpecModel):
    """Overrides of the sun, site and viewing geometry for one run. Every field is optional."""

    model_config = ConfigDict(
        json_schema_extra={
            "not": {
                "anyOf": [
                    {"required": ["time_utc", "solar_zenith_deg"]},
                    {"required": ["time_utc", "solar_azimuth_deg"]},
                    {"required": ["time_utc", "earth_sun_distance_au"]},
                ]
            },
            "dependentRequired": {
                "solar_zenith_deg": ["solar_azimuth_deg"],
                "solar_azimuth_deg": ["solar_zenith_deg"],
            },
        }
    )

    time_utc: UtcTimestamp | None = Field(
        default=None,
        description="Acquisition instant in UTC; the sun is computed from it and the place. "
        "Give this or the two solar angles.",
    )
    place: GeodeticOrigin | None = Field(
        default=None,
        description="Where the scene is; overrides the scene's origin.",
    )
    solar_zenith_deg: FiniteFloat | None = Field(
        default=None, ge=0, lt=90, description="Sun zenith angle; give it with solar_azimuth_deg."
    )
    solar_azimuth_deg: FiniteFloat | None = Field(
        default=None, ge=0, lt=360, description="Sun azimuth, clockwise from north."
    )
    earth_sun_distance_au: FiniteFloat | None = Field(
        default=None,
        ge=0.97,
        le=1.03,
        description="Earth-sun distance, only with a sun given by angles (a time implies it).",
    )
    view_zenith_deg: FiniteFloat | None = Field(
        default=None,
        ge=0,
        lt=90,
        description="Off-nadir view angle at the scene centre; overrides the sensor's.",
    )
    view_azimuth_deg: FiniteFloat | None = Field(
        default=None,
        ge=0,
        lt=360,
        description="Direction from the scene to the sensor, clockwise from north.",
    )
    image_top_azimuth_deg: Annotated[FiniteFloat | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        ge=0,
        lt=360,
        description="Compass direction that the top of the image points to, degrees clockwise "
        "from north, as the sun and view azimuths (not as rotation_deg of an object, which "
        "counts counter-clockwise from east): 0 north up (the default), 90 east up.",
    )
    sensor_altitude_m: FiniteFloat | None = Field(
        default=None,
        ge=0.1,
        le=4.0e7,
        description="Sensor height above the ground plane; overrides the sensor's altitude_m.",
    )
    scene_centre_offset_m: Offset2 | None = Field(
        default=None,
        description="Point [east, north] of the scene frame that the image is centred on; "
        "default [0, 0].",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        problems: list[Problem] = []
        angles = [
            n for n in ("solar_zenith_deg", "solar_azimuth_deg") if getattr(self, n) is not None
        ]
        if self.time_utc is not None:
            for name in (*angles, "earth_sun_distance_au"):
                if getattr(self, name) is not None:
                    problems.append(
                        Problem(
                            (name,),
                            IssueCode.CONFLICTING_FIELDS,
                            f"contradicts {{related}}: a time already fixes the sun; give either "
                            f"time_utc or {name}, not both",
                            getattr(self, name),
                            related=("time_utc",),
                        )
                    )
        elif len(angles) == 1:
            missing = "solar_azimuth_deg" if angles[0] == "solar_zenith_deg" else "solar_zenith_deg"
            problems.append(
                Problem(
                    (missing,),
                    IssueCode.MISSING_DEPENDENCY,
                    "is required with {related}: give both solar angles, or neither",
                    related=(angles[0],),
                )
            )
        raise_problems(problems)
        return self

    def spec_warning_problems(self) -> list[Problem]:
        """Sun or view angles beyond the plane-parallel range (paths from the run)."""
        return [
            Problem(
                ("acquisition", name),
                IssueCode.HIGH_ZENITH,
                f"is above {HIGH_ZENITH_DEG:g} degrees; plane-parallel geometry is inaccurate "
                f"here; got {value!r}",
                value,
                severity=Severity.WARNING,
            )
            for name in ("solar_zenith_deg", "view_zenith_deg")
            if (value := getattr(self, name)) is not None and value > HIGH_ZENITH_DEG
        ]


@dataclass(frozen=True, slots=True)
class EffectiveAcquisition:
    """The sun, site and viewing geometry a run uses.

    The sun is given either by ``time_utc`` (angles and Earth-sun distance are
    ``None`` and computed later from the time and place) or by the two angles and
    the distance. ``sources`` names, for each value, the document and pointer it
    came from (``run:/acquisition/...``, ``scene:/sun``, ``sensor:/platform/...``)
    or ``"default"``.
    """

    time_utc: datetime | None
    solar_zenith_deg: float | None
    solar_azimuth_deg: float | None
    earth_sun_distance_au: float | None
    place: GeodeticOrigin | None
    view_zenith_deg: float
    view_azimuth_deg: float
    sensor_altitude_m: float
    scene_centre_offset_m: tuple[float, float]
    sources: Mapping[str, str] = field(default_factory=dict)
    #: compass direction of the image's top, clockwise from north
    image_top_azimuth_deg: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable record for provenance."""
        time = self.time_utc
        # only where the run sets it, so that other runs' records are unchanged
        heading = "image_top_azimuth_deg"
        turned = {heading: self.image_top_azimuth_deg} if heading in self.sources else {}
        return {
            **turned,
            "time_utc": None if time is None else time.isoformat().replace("+00:00", "Z"),
            "solar_zenith_deg": self.solar_zenith_deg,
            "solar_azimuth_deg": self.solar_azimuth_deg,
            "earth_sun_distance_au": self.earth_sun_distance_au,
            "place": None if self.place is None else self.place.model_dump(),
            "view_zenith_deg": self.view_zenith_deg,
            "view_azimuth_deg": self.view_azimuth_deg,
            "sensor_altitude_m": self.sensor_altitude_m,
            "scene_centre_offset_m": list(self.scene_centre_offset_m),
            "sources": dict(self.sources),
        }


def effective_acquisition(
    acquisition: Acquisition | None, scene: SceneSpec, sensor: SensorSpec
) -> EffectiveAcquisition:
    """The values a run uses: ``acquisition`` where it gives them, else the documents'.

    Args:
        acquisition: the run's block (``run.acquisition``), or ``None``.
        scene: supplies the sun and the origin.
        sensor: supplies the view angles and altitude.
    """
    a = acquisition or Acquisition()
    sources: dict[str, str] = {}

    def pick[T](name: str, override: T | None, value: T, source: str) -> T:
        sources[name] = f"run:/acquisition/{name}" if override is not None else source
        return value if override is None else override

    time: datetime | None = None
    zenith = azimuth = distance = None
    sun = scene.sun
    if a.solar_zenith_deg is not None:
        zenith, azimuth = a.solar_zenith_deg, a.solar_azimuth_deg
        sources["solar_zenith_deg"] = "run:/acquisition/solar_zenith_deg"
        sources["solar_azimuth_deg"] = "run:/acquisition/solar_azimuth_deg"
        inherited = sun.earth_sun_distance_au if isinstance(sun, SunAngles) else 1.0
        distance = pick(
            "earth_sun_distance_au",
            a.earth_sun_distance_au,
            inherited,
            "scene:/sun/earth_sun_distance_au" if isinstance(sun, SunAngles) else "default",
        )
    elif a.time_utc is not None:
        time = a.time_utc
        sources["time_utc"] = "run:/acquisition/time_utc"
    elif isinstance(sun, SunFromTime):
        time = sun.time_utc
        sources["time_utc"] = "scene:/sun/time_utc"
    else:
        zenith, azimuth = sun.solar_zenith_deg, sun.solar_azimuth_deg
        sources["solar_zenith_deg"] = "scene:/sun/solar_zenith_deg"
        sources["solar_azimuth_deg"] = "scene:/sun/solar_azimuth_deg"
        distance = pick(
            "earth_sun_distance_au",
            a.earth_sun_distance_au,
            sun.earth_sun_distance_au,
            "scene:/sun/earth_sun_distance_au",
        )
    place = a.place or scene.origin
    if place is not None:
        sources["place"] = "run:/acquisition/place" if a.place is not None else "scene:/origin"
    platform = sensor.platform
    top = 0.0
    if a.image_top_azimuth_deg is not None:
        top = a.image_top_azimuth_deg
        sources["image_top_azimuth_deg"] = "run:/acquisition/image_top_azimuth_deg"
    return EffectiveAcquisition(
        time,
        zenith,
        azimuth,
        distance,
        place,
        pick(
            "view_zenith_deg",
            a.view_zenith_deg,
            platform.view_zenith_deg,
            "sensor:/platform/view_zenith_deg",
        ),
        pick(
            "view_azimuth_deg",
            a.view_azimuth_deg,
            platform.view_azimuth_deg,
            "sensor:/platform/view_azimuth_deg",
        ),
        pick(
            "sensor_altitude_m",
            a.sensor_altitude_m,
            platform.altitude_m,
            "sensor:/platform/altitude_m",
        ),
        pick("scene_centre_offset_m", a.scene_centre_offset_m, (0.0, 0.0), "default"),
        sources,
        top,
    )


def acquisition_problems(
    acquisition: Acquisition | None, scene: SceneSpec, atmosphere: AtmosphereSpec
) -> list[tuple[str, Problem]]:
    """Contradictions between the acquisition and the documents, as (document, problem)."""
    a = acquisition
    problems: list[tuple[str, Problem]] = []
    if a is not None:
        place = a.place or scene.origin
        uses_scene_time = a.solar_zenith_deg is None and isinstance(scene.sun, SunFromTime)
        if a.time_utc is not None and place is None:
            problems.append(
                (
                    "run",
                    Problem(
                        ("acquisition", "place"),
                        IssueCode.MISSING_DEPENDENCY,
                        "is required with run:/acquisition/time_utc, because the scene has no "
                        "scene:/origin: add place: {latitude_deg, longitude_deg}",
                    ),
                )
            )
        if a.earth_sun_distance_au is not None and uses_scene_time:
            problems.append(
                (
                    "run",
                    Problem(
                        ("acquisition", "earth_sun_distance_au"),
                        IssueCode.CONFLICTING_FIELDS,
                        "contradicts scene:/sun, which gives a time and so fixes the distance; "
                        "remove it, or give run:/acquisition/solar_zenith_deg and "
                        "solar_azimuth_deg",
                        a.earth_sun_distance_au,
                    ),
                )
            )
    model = atmosphere.model
    place = (a.place if a is not None else None) or scene.origin
    if (
        place is None
        or not isinstance(model, StandardProfileAtmosphere)
        # on terrain a run checks the elevation against the ground in view
        or isinstance(scene.ground, TerrainGround)
    ):
        return problems
    elevation = model.surface_elevation_m
    if elevation is None or abs(elevation - place.height_m) <= ELEVATION_TOLERANCE_M:
        return problems
    stated = a is not None and a.place is not None
    where = "run:/acquisition/place/height_m" if stated else "the scene origin's height"
    problems.append(
        (
            "atmosphere",
            Problem(
                ("model", "surface_elevation_m"),
                IssueCode.ELEVATION_MISMATCH,
                f"is {elevation:.10g} m but {where} is {place.height_m:.10g} m; they should agree "
                f"within {ELEVATION_TOLERANCE_M:g} m (origin height is above the ellipsoid, "
                "surface elevation above mean sea level)",
                elevation,
                severity=Severity.ERROR if stated else Severity.WARNING,
            ),
        )
    )
    return problems


ELEVATION_TOLERANCE_M = 200.0
"""Largest accepted difference between a place's height and the atmosphere's surface elevation.
The first is ellipsoidal and the second above mean sea level; geoid undulation is within about
±100 m, so a larger difference means the two documents disagree."""
