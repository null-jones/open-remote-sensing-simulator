"""The kinds of dataset a person can start from, with what a page needs to draw each one:
scenes, sensors, controls over the ranges of variation, label layers and classes
(docs/development/design/studio-datasets.md, sections 2 and 4).

A kind is data: a new scene is a new entry with its document patch, not a new screen.
"""

from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.errors import UnknownDatasetKindError
from orss.factory.spec import ChipSensor, DatasetSpec, ViewDraws

__all__ = [
    "ClassForecast",
    "Control",
    "DatasetKind",
    "KindClass",
    "Layer",
    "SensorChoice",
    "TimeEstimate",
    "dataset_document",
    "dataset_kinds",
    "kind_of",
    "require_kind",
]

FIRST_COUNT = 100


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NumberRange(_Model):
    min: float
    max: float


class SensorChoice(_Model):
    """A sensor a set can use; ``patch`` is a JSON Merge Patch of the dataset document."""

    id: str
    title: str
    gsd_m: NumberRange = Field(description="Ground pixel at nadir, metres.")
    bands: int
    patch: dict[str, Any]


class Control(_Model):
    """One control over what varies, at ``path`` (a JSON Pointer) of the dataset document.

    ``range`` and ``int_range`` set ``{"min": a, "max": b}`` there; ``share`` (a fraction) and
    ``number`` set one value. Any value or pair from ``min`` to ``max`` gives a valid document.
    """

    id: str
    title: str
    group: Literal["scene", "light", "air", "view"]
    type: Literal["range", "int_range", "share", "number"]
    path: str
    min: float
    max: float
    step: float
    unit: str | None = None
    ends: tuple[str, str] | None = Field(
        default=None, description="Words for the two ends of the scale."
    )
    about: str


class Layer(_Model):
    """A label layer a picture can show."""

    id: str
    title: str
    type: Literal["boxes", "classes", "amount"]
    unit: str | None = None


class KindClass(_Model):
    id: str
    title: str
    boxes: bool = Field(description="Whether objects of the class have boxes to count.")


class TimeEstimate(_Model):
    low_s: float
    high_s: float
    measured_here: bool = Field(description="Whether this computer's own images were timed.")


class ClassForecast(_Model):
    """How many objects and images of one class a set is expected to have, by split."""

    id: str
    boxes: bool
    objects: dict[str, int] | None = None
    images: dict[str, int]
    few: Literal["test", "train"] | None = None
    images_needed: int | None = None


class Need(_Model):
    """Something to be got before a set can be built as it should."""

    what: Literal["data", "models"]
    title: str
    bytes: int = Field(description="About what is downloaded.")
    licence: str
    required: bool = Field(description="Whether the build refuses without it.")


class FirstSet(_Model):
    """What a set of this kind, as first chosen, would be: shown before one exists."""

    count: int
    time: TimeEstimate
    bytes: int
    classes: tuple[ClassForecast, ...] = ()


class DatasetKind(_Model):
    id: str
    title: str
    about: str
    sensors: tuple[SensorChoice, ...]
    controls: tuple[Control, ...]
    layers: tuple[Layer, ...]
    classes: tuple[KindClass, ...]
    unavailable: str | None = None
    first: FirstSet


_LAYERS = {
    "objects": Layer(id="objects", title="Objects", type="boxes"),
    "classes": Layer(id="classes", title="Classes", type="classes"),
    "materials": Layer(id="materials", title="Materials", type="classes"),
    "shadow": Layer(id="shadow", title="Shadow", type="amount", unit="fraction"),
}
_GROUND_CLASSES = (
    ("ground", "Ground"),
    ("vegetation", "Vegetation"),
    ("tree", "Tree"),
    ("shrub", "Shrub"),
)
_CAR_PARK_CLASSES = (
    ("vehicle", "Vehicle"),
    ("truck", "Truck"),
    ("building", "Building"),
    *_GROUND_CLASSES,
    ("kerb", "Kerb"),
    ("island", "Island"),
    ("pole", "Pole"),
    ("bench", "Bench"),
)


def _control(
    identifier: str,
    title: str,
    group: str,
    kind: str,
    path: str,
    low: float,
    high: float,
    step: float,
    about: str,
    unit: str | None = None,
    ends: tuple[str, str] | None = None,
) -> Control:
    return Control(
        id=identifier,
        title=title,
        group=group,  # type: ignore[arg-type]
        type=kind,  # type: ignore[arg-type]
        path=path,
        min=low,
        max=high,
        step=step,
        unit=unit,
        ends=ends,
        about=about,
    )


_SHARED = (
    _control(
        "light",
        "Light",
        "light",
        "range",
        "/sun/hour_utc",
        7,
        17,
        0.5,
        "Hours of the day the sun is drawn from (mean solar time). Not a measurement.",
        unit="h",
    ),
    _control(
        "air",
        "Air",
        "air",
        "number",
        "/air/aod_550nm_median",
        0.03,
        0.6,
        0.01,
        "Median aerosol optical depth at 550 nm; each image draws around it. Not a measurement.",
        ends=("clear", "hazy"),
    ),
    _control(
        "view",
        "View",
        "view",
        "range",
        "/view/off_nadir_deg",
        0,
        45,
        1,
        "View angle from straight down, drawn for each image.",
        unit="deg",
    ),
)

_CAR_PARK_CONTROLS = (
    _control(
        "cars",
        "Cars",
        "scene",
        "range",
        "/car_park/occupancy",
        0,
        1,
        0.05,
        "Share of the bays with a car, drawn for each car park. Not measured from real ones.",
        unit="fraction",
    ),
    _control(
        "wear",
        "Wear",
        "scene",
        "range",
        "/car_park/condition",
        0,
        1,
        0.05,
        "Wear and dirt of the pavement, drawn for each car park. Not a measurement.",
        unit="fraction",
        ends=("new", "worn"),
    ),
    *_SHARED,
)

_LAWN_CONTROLS = (
    _control(
        "wear",
        "Wear",
        "scene",
        "range",
        "/lawn/condition",
        0,
        1,
        0.05,
        "How neglected the lawn is, drawn for each image. Not a measurement.",
        unit="fraction",
        ends=("tended", "neglected"),
    ),
    _control(
        "trees",
        "Trees",
        "scene",
        "int_range",
        "/lawn/trees",
        0,
        30,
        1,
        "Number of trees in a lawn scene.",
    ),
    *_SHARED,
)

_LAWNS_PATCH: dict[str, Any] = {
    "lawn": {"share": 1.0},
    "splits": {"test_assets": 0},
    "held_out_assets": [],
}
_KIND_PATCH: dict[str, dict[str, Any]] = {"car-parks": {}, "lawns": _LAWNS_PATCH}


def _sensor() -> SensorChoice:
    gsd = ViewDraws().gsd_m
    camera = ChipSensor()
    return SensorChoice(
        id="drone-camera",
        title="Drone camera",
        gsd_m=NumberRange(min=gsd.min, max=gsd.max),
        bands=len(camera.bands.items),
        patch={
            "view": {"gsd_m": {"min": gsd.min, "max": gsd.max}},
            "sensor": camera.model_dump(mode="json"),
        },
    )


def kind_of(spec: DatasetSpec) -> str:
    """The kind a dataset document belongs to."""
    return "lawns" if spec.lawn.share >= 1 and spec.splits.test_assets == 0 else "car-parks"


def require_kind(kind: str) -> str:
    if kind not in _KIND_PATCH:
        raise UnknownDatasetKindError(
            f"there is no dataset kind {kind[:40]!r}; the kinds are {', '.join(_KIND_PATCH)}"
        )
    return kind


def dataset_document(kind: str, seed: int, count: int = FIRST_COUNT) -> DatasetSpec:
    """The document of a new set of ``kind``, every field written out."""
    patch = _KIND_PATCH[require_kind(kind)]
    base: dict[str, Any] = {"kind": "dataset", "schema_version": 0, "seed": seed, "count": count}
    return DatasetSpec.model_validate({**base, **patch})


def _first(kind: str) -> FirstSet:
    from orss.services.dataset_jobs import estimate_of_spec

    seconds, disk, _, _ = estimate_of_spec(dataset_document(kind, 1))
    time = TimeEstimate(low_s=round(seconds), high_s=round(seconds), measured_here=False)
    return FirstSet(count=FIRST_COUNT, time=time, bytes=disk)


@lru_cache(maxsize=1)
def dataset_kinds() -> tuple[DatasetKind, ...]:
    """The kinds, the default first."""
    classes = tuple(
        KindClass(id=i, title=t, boxes=i in ("vehicle", "truck")) for i, t in _CAR_PARK_CLASSES
    )
    ground = tuple(KindClass(id=i, title=t, boxes=False) for i, t in _GROUND_CLASSES)
    sensors = (_sensor(),)
    return (
        DatasetKind(
            id="car-parks",
            title="Car parks",
            about="Car parks with vehicles, one in five scenes a lawn without any.",
            sensors=sensors,
            controls=_CAR_PARK_CONTROLS,
            layers=tuple(_LAYERS.values()),
            classes=classes,
            first=_first("car-parks"),
        ),
        DatasetKind(
            id="lawns",
            title="Lawns",
            about="Lawns with trees and no vehicles: images without objects.",
            sensors=sensors,
            controls=_LAWN_CONTROLS,
            layers=tuple(_LAYERS[i] for i in ("classes", "materials", "shadow")),
            classes=ground,
            first=_first("lawns"),
        ),
    )
