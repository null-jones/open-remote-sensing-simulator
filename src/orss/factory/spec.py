"""The dataset document: what varies between the scenes of a dataset, and how much.

A dataset is ``count`` scenes numbered from 0, one chip each. Everything drawn for scene ``i``
depends on ``seed``, ``i`` and this document only (:mod:`orss.factory.draws`). The defaults are
the choices of the mini dataset (docs/guides/datasets.md); none of the distributions is a
measurement
of real car parks, lawns or weather.
"""

import importlib
import math
from functools import lru_cache
from typing import Annotated, Any, ClassVar, Literal, Self

import numpy as np
from pydantic import AllowInfNan, Field, PrivateAttr, Strict, model_validator

from orss.errors import OrssError
from orss.factory import sensor as named
from orss.instrument.spec.models import (
    BandList,
    Blur,
    Detector,
    GsdCamera,
    PartsBlur,
    SensorSpec,
)
from orss.scene.recipes import CarParkParams
from orss.scene.recipes.terminal_plan import TERMINAL_SITES
from orss.specs.base import (
    Metadata,
    Problem,
    RelativePath,
    SchemaVersion,
    SpecModel,
    StrictInt,
    raise_problems,
)
from orss.specs.codes import IssueCode
from orss.specs.hashing import NEW_FIELD, Added

__all__ = [
    "SPLITS",
    "DatasetSpec",
    "IntRange",
    "Range",
    "SitePlan",
    "SplitCounts",
    "bay_sites",
    "interleaved",
    "sunny_share",
]

# the package's ``car_park`` is the function; the module has the layout
_CAR_PARK = importlib.import_module("orss.scene.recipes.car_park")

SPLITS = ("train", "val", "test", "test_assets")
"""``test_assets`` scenes are car parks with only the held-out vehicle models."""

AssetId = Annotated[str, Strict(), Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
Number = Annotated[float, Strict(), AllowInfNan(False)]
Share = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=1)]

_BANDS = (
    ("blue", 475.0, 30.0),
    ("green", 560.0, 30.0),
    ("red", 670.0, 20.0),
    ("red_edge", 720.0, 10.0),
    ("nir", 840.0, 40.0),
)


def interleaved(counts: tuple[int, ...]) -> tuple[str, ...]:
    """Split names, each as often as its count, spread evenly (smooth weighted round robin), so
    that walking along bay counts visits every split all the way."""
    total = sum(counts)
    current = [0] * len(counts)
    out = []
    for _ in range(total):
        current = [c + w for c, w in zip(current, counts, strict=True)]
        chosen = current.index(max(current))
        current[chosen] -= total
        out.append(SPLITS[chosen])
    return tuple(out)


@lru_cache(maxsize=64)
def bay_sites(low: int, high: int) -> tuple[tuple[int, ...], ...]:
    """The bay counts from ``low`` to ``high``, grouped by site: counts whose car park has the
    same number of rows and the same outline, with UK or with US bays. Neighbouring counts
    differ by a bay or two on the same site, so one split must take the whole group.

    Groups are in ascending order of their first count.
    """
    group = {n: n for n in range(low, high + 1)}

    def first(n: int) -> int:
        while group[n] != n:
            n = group[n]
        return n

    for standard in ("uk", "us"):
        seen: dict[tuple[int, float, float], int] = {}
        for n in range(low, high + 1):
            plan = _CAR_PARK.layout(CarParkParams.model_validate({"bays": n, "standard": standard}))
            key = (len(plan.rows), round(plan.width_m, 3), round(plan.depth_m, 3))
            a, b = first(seen.setdefault(key, n)), first(n)
            group[max(a, b)] = min(a, b)
    sites: dict[int, list[int]] = {}
    for n in range(low, high + 1):
        sites.setdefault(first(n), []).append(n)
    return tuple(tuple(v) for _, v in sorted(sites.items()))


def _ordered(name: str, low: float, high: float) -> list[Problem]:
    if low <= high:
        return []
    return [
        Problem(
            (name,),
            IssueCode.OUT_OF_RANGE,
            f"must not be above max; got min {low!r} and max {high!r}",
            low,
        )
    ]


class Range(SpecModel):
    """Drawn uniformly from ``min`` to ``max``; equal values fix it."""

    min: Number = Field(description="Lowest value drawn.")
    max: Number = Field(description="Highest value drawn.")

    @model_validator(mode="after")
    def _check(self) -> Self:
        raise_problems(_ordered("min", self.min, self.max))
        return self


class IntRange(SpecModel):
    """A whole number drawn uniformly from ``min`` to ``max``, both included."""

    min: StrictInt = Field(description="Lowest number drawn, included.")
    max: StrictInt = Field(description="Highest number drawn, included.")

    @model_validator(mode="after")
    def _check(self) -> Self:
        raise_problems(_ordered("min", self.min, self.max))
        return self


def _within(name: str, value: Range | IntRange, low: float, high: float) -> list[Problem]:
    if low <= value.min and value.max <= high:
        return []
    return [
        Problem(
            (name,),
            IssueCode.OUT_OF_RANGE,
            f"must lie within {low:g} to {high:g}; got {value.min!r} to {value.max!r}",
            value.min,
        )
    ]


def _span(low: float, high: float, description: str) -> Any:
    return Field(default_factory=lambda: Range(min=low, max=high), description=description)


class SplitCounts(SpecModel):
    """Scenes of each split in every block of consecutive scene numbers. The block is their sum;
    which of its numbers is which split is shuffled with the seed, so a split's share is exact
    for a whole number of blocks and adding scenes moves none."""

    train: StrictInt = Field(default=14, ge=0, le=1000, description="Training scenes per block.")
    val: StrictInt = Field(default=2, ge=0, le=1000, description="Validation scenes per block.")
    test: StrictInt = Field(default=2, ge=0, le=1000, description="Test scenes per block.")
    test_assets: StrictInt = Field(
        default=2,
        ge=0,
        le=1000,
        description="Scenes per block with vehicle models seen nowhere else.",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not any(self.counts()):
            raise_problems(
                [Problem(("train",), IssueCode.OUT_OF_RANGE, "at least one split must be above 0")]
            )
        return self

    def counts(self) -> tuple[int, ...]:
        """In the order of :data:`SPLITS`."""
        return (self.train, self.val, self.test, self.test_assets)


class CarParks(SpecModel):
    """The numbers of the ``car_park`` recipe that vary."""

    bays: IntRange = Field(
        default_factory=lambda: IntRange(min=16, max=48),
        description="Bay counts. Counts with the same rows and outline (a site) go to one "
        "split, the sites interleaved between the splits (bay_sites).",
    )
    occupancy: Range = _span(0.1, 0.95, "Share of the bays with a car.")
    condition: Range = _span(0.0, 1.0, "Wear and dirt, 0 new to 1 worn out.")
    empty_share: Share = Field(
        default=0.05,
        description="Share of the car parks with no car (occupancy 0), so that asphalt does "
        "not mean cars.",
    )
    uk_share: Share = Field(
        default=0.5,
        description="Share with UK bays; the rest are US. test_assets scenes are all US.",
    )

    fill_image: Annotated[bool | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="true: each car park is made to the size of its image (chip_px times the "
        "ground pixel), 1.05 to 1.35 times its side, so that it fills most of the picture: a "
        "large lot with a store, drive-throughs and sections that differ. 'bays' is then not "
        "used. Default: bay counts from 'bays', whatever the image's size.",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        raise_problems(
            _within("bays", self.bays, 4, 400)
            + _within("occupancy", self.occupancy, 0, 1)
            + _within("condition", self.condition, 0, 1)
        )
        return self


class Lawns(SpecModel):
    """The numbers of the ``lawn`` recipe that vary."""

    share: Share = Field(
        default=0.2,
        description="Share of the train, val and test scenes that are lawns (no vehicles); "
        "test_assets scenes are all car parks.",
    )
    width_m: Range = _span(20.0, 45.0, "East-west size in metres.")
    depth_m: Range = _span(20.0, 45.0, "North-south size in metres.")
    trees: IntRange = Field(
        default_factory=lambda: IntRange(min=0, max=6), description="Number of trees."
    )
    condition: Range = _span(0.0, 1.0, "Wear: 0 tended to 1 neglected.")

    @model_validator(mode="after")
    def _check(self) -> Self:
        raise_problems(
            _within("width_m", self.width_m, 12, 200)
            + _within("depth_m", self.depth_m, 12, 200)
            + _within("trees", self.trees, 0, 30)
            + _within("condition", self.condition, 0, 1)
        )
        return self


class Terminals(SpecModel):
    """The numbers of the ``container_terminal`` recipe that vary."""

    share: Share = Field(
        default=0.0,
        description="Share of the train, val and test scenes that are container terminals; "
        "test_assets scenes are all car parks.",
    )
    fill: Range = _span(0.3, 0.95, "Share of the yard's bays that hold containers.")
    max_tiers: IntRange = Field(
        default_factory=lambda: IntRange(min=1, max=4),
        description="Containers stacked at most.",
    )
    traffic: Range = _span(0.3, 1.5, "Trucks, cars and fork-lifts relative to usual.")
    ship_share: Share = Field(default=0.75, description="Share with a ship at the berth.")
    quay_share: Share = Field(
        default=0.3,
        description="Share of each split's scenes whose picture is aimed at the berth, with a "
        "ship in it (if ship_share is above 0): the first of every split, so that each has "
        "ships.",
    )
    surroundings_m: Number = Field(
        default=0.0,
        description="Land beyond the terminal on each side: 0 (none) or 200 to 700. Chips that "
        "reach past the terminal, such as at 5 m, need it.",
    )
    condition: Range = _span(0.0, 1.0, "Wear and dirt, 0 new to 1 worn out.")

    @model_validator(mode="after")
    def _check(self) -> Self:
        problems = (
            _within("fill", self.fill, 0, 1)
            + _within("max_tiers", self.max_tiers, 1, 4)
            + _within("traffic", self.traffic, 0, 2)
            + _within("condition", self.condition, 0, 1)
        )
        if not (self.surroundings_m == 0 or 200 <= self.surroundings_m <= 700):
            problems.append(
                Problem(
                    ("surroundings_m",),
                    IssueCode.OUT_OF_RANGE,
                    f"must be 0 or 200 to 700; got {self.surroundings_m!r}",
                    self.surroundings_m,
                )
            )
        raise_problems(problems)
        return self


_LEAST_SUNNY = 0.01  # below this a draw takes hundreds of tries, or fails


def sunny_share(sun: "Sun") -> float:
    """The share of the times and latitudes of ``sun`` at which the sun is high enough, from
    ``cos z = sin(lat) sin(dec) + cos(lat) cos(dec) cos(15 (hour - 12))`` with Cooper's
    declination ``23.45 sin(2 pi (284 + day) / 365)``. No refraction or equation of time: it
    is for refusing what cannot be drawn, not for the draw."""
    day = np.arange(1, 366, 2)
    dec = np.radians(23.45 * np.sin(2 * np.pi * (284 + day) / 365))[:, None, None]
    latitude = np.radians(np.linspace(sun.latitude_deg.min, sun.latitude_deg.max, 9))
    hours = sun.hour_utc.min + (sun.hour_utc.max - sun.hour_utc.min) * (np.arange(25) + 0.5) / 25
    angle = np.radians(15 * (hours - 12))[None, None, :]
    latitude = latitude[None, :, None]
    cos_zenith = np.sin(latitude) * np.sin(dec) + np.cos(latitude) * np.cos(dec) * np.cos(angle)
    return float(np.mean(cos_zenith >= math.cos(math.radians(sun.max_zenith_deg))))


class Sun(SpecModel):
    """A time and a latitude are drawn and redrawn until the sun is high enough; the sun's
    angles follow from them."""

    year: StrictInt = Field(
        default=2024, ge=1950, le=2100, description="Year the dates are drawn in."
    )
    hour_utc: Range = Field(
        default_factory=lambda: Range(min=8.0, max=16.0),
        description="Hour of the day. The place is at longitude 0, so this is mean solar time.",
    )
    latitude_deg: Range = _span(35.0, 58.0, "Latitude of the site, degrees north.")
    max_zenith_deg: Number = Field(
        default=70.0, ge=20, le=85, description="Highest solar zenith angle accepted."
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        problems = _within("hour_utc", self.hour_utc, 0, 23.999) + _within(
            "latitude_deg", self.latitude_deg, -66, 66
        )
        # noon on the equinox is within a degree of the latitude
        nearest = min(abs(self.latitude_deg.min), abs(self.latitude_deg.max))
        if not problems and nearest - 23.45 >= self.max_zenith_deg:
            problems.append(
                Problem(
                    ("max_zenith_deg",),
                    IssueCode.OUT_OF_RANGE,
                    "is never reached at these latitudes; raise it or lower latitude_deg",
                    self.max_zenith_deg,
                )
            )
        if not problems and (share := sunny_share(self)) < _LEAST_SUNNY:
            problems.append(
                Problem(
                    ("max_zenith_deg",),
                    IssueCode.OUT_OF_RANGE,
                    f"is met by only {share:.1%} of the times and places drawn, under "
                    f"{_LEAST_SUNNY:.0%}; raise it, widen hour_utc or lower latitude_deg",
                    self.max_zenith_deg,
                )
            )
        raise_problems(problems)
        return self


class Air(SpecModel):
    """Aerosol and water vapour. The standard profile is mid-latitude summer from April to
    September and mid-latitude winter otherwise."""

    aod_550nm_median: Number = Field(
        default=0.12, gt=0, le=2, description="Median aerosol optical depth at 550 nm."
    )
    aod_550nm_sigma_ln: Number = Field(
        default=0.5, ge=0, le=2, description="Standard deviation of ln(AOD): log-normal."
    )
    aod_550nm_limits: Range = _span(0.03, 0.6, "The log-normal draw is kept within these.")
    water_vapour_summer_cm: Range = _span(1.5, 3.8, "Water vapour from April, cm.")
    water_vapour_winter_cm: Range = _span(0.4, 1.1, "Water vapour from October, cm.")
    continental_share: Share = Field(default=0.6, description="Share with continental aerosol.")
    urban_share: Share = Field(default=0.25, description="Share with urban aerosol.")
    maritime_share: Share = Field(default=0.15, description="Share with maritime aerosol.")

    @model_validator(mode="after")
    def _check(self) -> Self:
        low, high = self.aod_550nm_limits.min, self.aod_550nm_limits.max
        inside = (
            []
            if low <= self.aod_550nm_median <= high
            else [
                Problem(
                    ("aod_550nm_median",),
                    IssueCode.OUT_OF_RANGE,
                    f"must lie within aod_550nm_limits, {low:g} to {high:g}",
                    self.aod_550nm_median,
                )
            ]
        )
        problems = inside + (
            _within("aod_550nm_limits", self.aod_550nm_limits, 0, 5)
            + _within("water_vapour_summer_cm", self.water_vapour_summer_cm, 0, 10)
            + _within("water_vapour_winter_cm", self.water_vapour_winter_cm, 0, 10)
        )
        total = self.continental_share + self.urban_share + self.maritime_share
        if abs(total - 1.0) > 1e-9:
            problems.append(
                Problem(
                    ("continental_share",),
                    IssueCode.OUT_OF_RANGE,
                    "continental_share, urban_share and maritime_share must add to 1; "
                    f"got {total!r}",
                    total,
                )
            )
        raise_problems(problems)
        return self


class ViewDraws(SpecModel):
    """Where the camera looks from and at. The image's heading is drawn from the whole compass."""

    off_nadir_deg: Range = _span(0.0, 20.0, "View angle from straight down, degrees.")
    gsd_m: Range = Field(
        default_factory=lambda: Range(min=0.10, max=0.15),
        description="Ground pixel at nadir; sets the focal length.",
    )
    offset_share: Share = Field(
        default=0.25,
        description="The image's centre is moved from the scene's by up to this share of the "
        "paved area's (or lawn's) width and depth, each way.",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        raise_problems(
            _within("off_nadir_deg", self.off_nadir_deg, 0, 45)
            + _within("gsd_m", self.gsd_m, 0.02, 10)
        )
        return self


def _bands() -> BandList:
    items = [{"id": i, "center_nm": c, "fwhm_nm": w} for i, c, w in _BANDS]
    return BandList.model_validate({"type": "list", "items": items})


_SILICON_NM = (400.0, 1000.0)  # what a silicon camera detects, roughly


_OWN_FIELDS = (
    "bands",
    "detector",
    "f_number",
    "transmission",
    "altitude_m",
    "pixel_pitch_um",
    "blur",
)
"""What a named sensor brings itself."""


class ChipSensor(SpecModel):
    """The one camera of the dataset. Either the bands and numbers below (a framing camera
    whose focal length follows from the ground pixel drawn; the default is the generic
    five-band camera of examples/sensors/uav_multispectral.yaml, illustrative numbers, not a
    product), or a sensor named by ``preset`` or ``document``, with ``chip_px`` only."""

    null_means_none: ClassVar[frozenset[str]] = frozenset({"blur"})

    bands: BandList = Field(
        default_factory=_bands, description="Spectral bands, within 400 to 1000 nm."
    )
    detector: Detector = Field(
        default_factory=lambda: Detector(
            quantum_efficiency=0.6,
            integration_time_s=0.0005,
            full_well_electrons=20000,
            read_noise_electrons=5,
            bit_depth=12,
        ),
        description="The camera's detector.",
    )
    f_number: Number = Field(
        default=2.2,
        ge=1,
        le=32,
        description="Focal length over aperture, the same whatever ground pixel is drawn, so "
        "that the exposure does not depend on it.",
    )
    transmission: Share = Field(default=0.85, description="Share of light the lens passes.")
    altitude_m: Number = Field(
        default=120.0, ge=20, le=10_000, description="Height of the camera above ground."
    )
    pixel_pitch_um: Number = Field(
        default=3.75, ge=0.5, le=100, description="Detector pixel size, micrometres."
    )
    chip_px: StrictInt = Field(
        default=256, ge=16, le=2048, description="Rows and columns of a chip."
    )
    blur: Blur | None = Field(
        default_factory=lambda: PartsBlur(type="parts", diffraction=True, gaussian_px=0.45),
        description="Spatial blur of the camera, as in a sensor document. The default is our "
        "assumption for a small aerial camera, not a measurement: diffraction of the aperture "
        "and a Gaussian of 0.45 pixels for the optics, as in the example UAV sensor. null: none, "
        "and the images are sharper than any camera's.",
    )

    preset: Annotated[str | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="A shipped sensor, such as 'sentinel2a_msi' or 'generic_vnir_swir_10nm', "
        "instead of bands and the camera's numbers: its bands, noise or detector, blur, "
        "altitude and ground pixel.",
    )
    document: Annotated[RelativePath | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="A sensor document, a path from the folder of the dataset document; "
        "instead of 'preset'.",
    )

    def is_named(self) -> bool:
        return self.preset is not None or self.document is not None

    def _named_problems(self) -> list[Problem]:
        problems = []
        if self.preset is not None and self.document is not None:
            problems.append(
                Problem(
                    ("document",),
                    IssueCode.CONFLICTING_FIELDS,
                    "give preset or document, not both",
                    self.document,
                )
            )
        for name in _OWN_FIELDS:
            if name in self.model_fields_set:
                problems.append(
                    Problem(
                        (name,),
                        IssueCode.CONFLICTING_FIELDS,
                        "must be left out with a named sensor, which has its own; only chip_px "
                        "goes with preset or document",
                        None,
                    )
                )
        if self.preset is not None and self.preset not in named.preset_names():
            problems.append(
                Problem(
                    ("preset",),
                    IssueCode.REFERENCE_NOT_FOUND,
                    "there is no such sensor preset; sensor presets are "
                    + ", ".join(named.preset_names()),
                    self.preset[:80],
                )
            )
        return problems

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.is_named():
            raise_problems(self._named_problems())
            return self
        low, high = _SILICON_NM
        problems = [
            Problem(
                ("bands", "items", i, "center_nm"),
                IssueCode.OUT_OF_RANGE,
                f"the band must lie within {low:g} to {high:g} nm, a silicon camera's range",
                band.center_nm,
            )
            for i, band in enumerate(self.bands.items)
            if not (low <= band.center_nm - (band.fwhm_nm or 0) / 2)
            or not (band.center_nm + (band.fwhm_nm or 0) / 2 <= high)
        ]
        whole: set[int] = set()
        for i, band in enumerate(self.bands.items):
            if round(band.center_nm) in whole:
                problems.append(
                    Problem(
                        ("bands", "items", i, "center_nm"),
                        IssueCode.OUT_OF_RANGE,
                        "rounds to the same nanometre as another band; the run's noise layers "
                        "are named by whole nanometres",
                        band.center_nm,
                    )
                )
            whole.add(round(band.center_nm))
        raise_problems(problems)
        return self


class Samples(SpecModel):
    """Samples per pixel by recipe. More is less noise; docs/guides/datasets.md gives the measured
    figures. A set without the camera's blur needs more."""

    car_park: StrictInt = Field(
        default=96, ge=4, le=4096, description="Samples per pixel of car parks."
    )
    lawn: StrictInt = Field(default=32, ge=4, le=4096, description="Samples per pixel of lawns.")
    terminal: StrictInt = Field(
        default=32, ge=4, le=4096, description="Samples per pixel of container terminals."
    )


Area = tuple[Number, Number, Number, Number]


class SitePlan(SpecModel):
    """Chips of one saved scene (recipe 'site'). Of each chip the camera's place, the turn of
    the picture and the view are drawn (``view``), and what is switched on here. Objects the
    scene places by hand or by table stay where they are."""

    scene: RelativePath = Field(
        description="The saved scene, a path from the folder of the dataset document; in a "
        "project 'scenes/<name>.yaml'."
    )
    area_m: Area | None = Field(
        default=None,
        description="The site's ground [west, south, east, north] in scene metres. Default: "
        "the bounds of what the scene places (objects and scatter regions). No chip sees "
        "ground beyond it.",
    )
    vary_sun: Annotated[bool, Strict()] = Field(
        default=True,
        description="Draw date and hour (sun) at the scene's latitude; without an origin the "
        "latitude too. false: the scene's own sun for every chip.",
    )
    vary_scatter: Annotated[bool, Strict()] = Field(
        default=True,
        description="Draw a new seed for each scatter entry that is not a table, so that its "
        "copies stand elsewhere in every chip.",
    )
    vary_air: Annotated[bool, Strict()] = Field(
        default=True,
        description="Draw the atmosphere (air), as the other recipes do. false: the same for "
        "every chip, the median aerosol and the middle of the summer's water vapour.",
    )
    buffer_m: float = Field(
        default=5.0,
        ge=0,
        le=1000,
        allow_inf_nan=False,
        description="Least distance between the ground that chips of different splits see. 5 m "
        "covers cars, not halls. 0: the grounds may touch.",
    )
    samples_per_pixel: StrictInt = Field(
        default=64, ge=4, le=4096, description="Render samples of a chip."
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.area_m is not None:
            west, south, east, north = self.area_m
            if not (west < east and south < north and max(map(abs, self.area_m)) <= 50_000):
                raise_problems(
                    [
                        Problem(
                            ("area_m",),
                            IssueCode.OUT_OF_RANGE,
                            "must be [west, south, east, north] with west below east, south "
                            "below north and none beyond 50000 m",
                            list(self.area_m),
                        )
                    ]
                )
        return self


class DatasetSpec(SpecModel):
    """Dataset document v0."""

    kind: Literal["dataset"] = Field(description="Document kind; always 'dataset'.")
    schema_version: SchemaVersion = Field(description="Version of the dataset document; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    seed: StrictInt = Field(ge=0, le=2**63 - 1, description="Same seed, same draws.")
    recipe: Annotated[Literal["site"] | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="'site': chips of one saved scene, described by 'site' (splits then "
        "default to 14 : 2 : 2 with no test_assets). Without it, scenes are generated.",
    )
    site: Annotated[SitePlan | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description="The saved scene and what varies; with recipe 'site'."
    )
    count: StrictInt = Field(default=100, ge=1, le=100_000, description="Scenes, one chip each.")
    splits: SplitCounts = Field(
        default_factory=SplitCounts, description="How scenes are shared between splits."
    )
    held_out_assets: tuple[AssetId, ...] = Field(
        default=(
            "hatchback_supermini",
            "saloon_compact",
            "estate_large_1980s",
            "offroad_short",
            "sports_car_mid_engine",
            "van_full_size",
            "pickup_dual_rear_wheel",
            # the same truck with and without its deflector: both or neither
            "truck_box_cabover",
            "truck_box_cabover_deflector",
        ),
        max_length=100,
        description="Vehicle models of the asset library that only test_assets scenes park, "
        "and the only ones they park. Each kind of vehicle must keep a model for the others.",
    )
    car_park: CarParks = Field(default_factory=CarParks, description="The car park scenes.")
    lawn: Lawns = Field(default_factory=Lawns, description="The lawn scenes.")
    terminal: Terminals = Field(
        default_factory=Terminals, description="The container terminal scenes."
    )
    sun: Sun = Field(default_factory=Sun, description="Dates, hours and latitudes drawn.")
    air: Air = Field(default_factory=Air, description="Aerosol and water vapour drawn.")
    view: ViewDraws = Field(default_factory=ViewDraws, description="Where the camera looks.")
    sensor: ChipSensor = Field(default_factory=ChipSensor, description="The camera.")
    samples_per_pixel: Samples = Field(
        default_factory=Samples, description="Render samples; more is less noise."
    )

    _sensor_document: SensorSpec | None = PrivateAttr(default=None)

    def named_sensor(self) -> SensorSpec | None:
        """The sensor document the set names, or None for one of ``bands``.

        Raises:
            OrssError: a ``sensor.document`` that was not read (load with its folder).
        """
        if self.sensor.preset is not None:
            return named.preset_sensor(self.sensor.preset)
        if self.sensor.document is None:
            return None
        if self._sensor_document is None:
            raise OrssError(
                f"the sensor document {self.sensor.document} has not been read; load the "
                "dataset with its folder"
            )
        return self._sensor_document

    def with_sensor_document(self, sensor: SensorSpec) -> "DatasetSpec":
        """A copy that holds what ``sensor.document`` says, checked against the set."""
        copy = self.model_copy()
        copy._sensor_document = sensor
        raise_problems(copy.sensor_fit_problems(sensor))
        return copy

    def fixed_pixel(self) -> bool:
        """Whether the ground pixel is the named sensor's own and cannot be drawn."""
        sensor = self.named_sensor()
        return sensor is not None and isinstance(sensor.camera, GsdCamera)

    def gsd_range(self) -> Range:
        """The ground pixels drawn: ``view.gsd_m``, or the named sensor's own."""
        sensor = self.named_sensor()
        if sensor is None or (not self.fixed_pixel() and "gsd_m" in self.view.model_fields_set):
            return self.view.gsd_m
        gsd = named.gsd_of(sensor)
        return Range(min=gsd, max=gsd)

    def altitude_m(self) -> float:
        sensor = self.named_sensor()
        return self.sensor.altitude_m if sensor is None else sensor.platform.altitude_m

    def band_count(self) -> int:
        sensor = self.named_sensor()
        return len(self.sensor.bands.items) if sensor is None else len(sensor.band_table())

    def _scene_sizes(self, gsd_m: float) -> dict[str, float]:
        lawn = max(self.lawn.width_m.max, self.lawn.depth_m.max)
        return named.scene_sizes_m(
            self.car_park.bays.max,
            bool(self.car_park.fill_image),
            gsd_m * self.sensor.chip_px,
            lawn,
            self.terminal.surroundings_m,
            self.lawn.share,
            self.terminal.share,
            self.splits.test_assets,
        )

    def scale_warnings(self) -> tuple[str, ...]:
        """What to know about a named sensor whose chips are much larger than the scenes."""
        if self.named_sensor() is None or self.recipe == "site":
            return ()
        gsd = self.gsd_range().max
        found = named.small_scene_warnings(self._scene_sizes(gsd), gsd, self.sensor.chip_px)
        return tuple(found)

    def sensor_fit_problems(self, sensor: SensorSpec) -> list[Problem]:
        """What keeps ``sensor`` from this set."""
        field = "document" if self.sensor.preset is None else "preset"
        problems = []
        if isinstance(sensor.camera, GsdCamera) and "gsd_m" in self.view.model_fields_set:
            problems.append(
                Problem(
                    ("view", "gsd_m"),
                    IssueCode.CONFLICTING_FIELDS,
                    f"must be left out: the sensor records pixels of {sensor.camera.gsd_m:g} m",
                    None,
                )
            )
        gsd = named.gsd_of(sensor)
        low = gsd
        if not isinstance(sensor.camera, GsdCamera) and "gsd_m" in self.view.model_fields_set:
            low, gsd = self.view.gsd_m.min, self.view.gsd_m.max
        for said in named.band_problems(sensor, low, gsd):
            problems.append(Problem(("sensor", field), IssueCode.OUT_OF_RANGE, said, None))
        judged = self.recipe != "site" and not problems
        if judged and (why := named.small_scene_problem(self._scene_sizes(gsd), gsd)):
            problems.append(Problem(("sensor", field), IssueCode.OUT_OF_RANGE, why, gsd))
        return problems

    @model_validator(mode="before")
    @classmethod
    def _site_defaults(cls, data: Any) -> Any:
        """A site's vehicles are the scene's own, so no model is held out."""
        if isinstance(data, dict) and data.get("recipe") == "site":
            data = dict(data)
            data.setdefault("held_out_assets", ())
            splits = data.get("splits", {})
            if isinstance(splits, dict):
                data["splits"] = {"test_assets": 0} | splits
        return data

    def samples_of(self, recipe: str) -> int:
        """Samples per pixel of the chips of ``recipe``."""
        if recipe == "site":
            assert self.site is not None  # noqa: S101 - checked by the model
            return self.site.samples_per_pixel
        return int(getattr(self.samples_per_pixel, recipe))

    def _site_problems(self) -> list[Problem]:
        problems: list[Problem] = []
        if self.site is None:
            problems.append(
                Problem(
                    ("site",),
                    IssueCode.MISSING_DEPENDENCY,
                    "is required with recipe 'site': give site: {scene: scenes/<name>.yaml}",
                )
            )
        if self.splits.test_assets:
            problems.append(
                Problem(
                    ("splits", "test_assets"),
                    IssueCode.CONFLICTING_FIELDS,
                    "must be 0 with recipe 'site': the vehicles of a saved scene are its own, "
                    "so no chip has models seen nowhere else",
                    self.splits.test_assets,
                )
            )
        return problems

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.sensor.preset is not None:
            raise_problems(self.sensor_fit_problems(named.preset_sensor(self.sensor.preset)))
        if self.recipe == "site":
            raise_problems(self._site_problems())
            return self
        problems: list[Problem] = []
        if self.site is not None:
            problems.append(
                Problem(("site",), IssueCode.CONFLICTING_FIELDS, "goes with recipe 'site'; add it")
            )
        if len(set(self.held_out_assets)) != len(self.held_out_assets):
            problems.append(
                Problem(
                    ("held_out_assets",), IssueCode.DUPLICATE_VALUE, "must name each model once"
                )
            )
        if self.splits.test_assets and not self.held_out_assets:
            problems.append(
                Problem(
                    ("held_out_assets",),
                    IssueCode.MISSING_DEPENDENCY,
                    "needs a model while splits.test_assets is above 0",
                )
            )
        if self.lawn.share + self.terminal.share > 1:
            problems.append(
                Problem(
                    ("terminal", "share"),
                    IssueCode.OUT_OF_RANGE,
                    "lawn.share and terminal.share must add to at most 1; got "
                    f"{self.lawn.share + self.terminal.share!r}",
                    self.terminal.share,
                )
            )
        # every split that has car parks needs a site of its own
        if self.terminal.share > 0:
            pattern = interleaved(self.splits.counts())
            found = {pattern[i % len(pattern)] for i in range(len(TERMINAL_SITES))}
            if missing := sorted(set(pattern) - found - {"test_assets"}):
                problems.append(
                    Problem(
                        ("splits",),
                        IssueCode.OUT_OF_RANGE,
                        f"a block has too many scenes for the {len(TERMINAL_SITES)} terminal "
                        f"sites: none for {', '.join(missing)}; use smaller numbers",
                        len(pattern),
                    )
                )
        # a car park made to its image is its own site: every scene draws another
        if not self.car_park.fill_image and (
            self.lawn.share + self.terminal.share < 1 or self.splits.test_assets
        ):
            pattern = interleaved(self.splits.counts())
            count = len(bay_sites(self.car_park.bays.min, self.car_park.bays.max))
            found = {pattern[i % len(pattern)] for i in range(count)}
            if missing := sorted(set(pattern) - found):
                problems.append(
                    Problem(
                        ("car_park", "bays"),
                        IssueCode.OUT_OF_RANGE,
                        f"has {count} sites, too few for every split to have one of its own "
                        f"(none for {', '.join(missing)}); widen min to max",
                        count,
                    )
                )
        raise_problems(problems)
        return self
